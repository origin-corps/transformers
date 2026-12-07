#pragma once

// ===========================================================================
// server_kv_paging.h — multi-sequence paged KV block accounting +
// continuous-batching scheduler for the Fusion model server.
//
// Clean-room C++20 implementation of the paged-KV / continuous-batching
// ideas recorded in the alternatives research (paged block tables with
// prefix sharing, chunked prefill, decode-first scheduling, preemption by
// recompute, speculative draft rollback). No code is taken from any
// alternative project; the design follows the written verdicts in
// docs/alternatives-ideas-closure.md.
//
// Scope honesty: this layer owns the *block table* (which physical block
// backs which logical position of which sequence, refcounts, prefix-cache
// hits, free/cached accounting). It deliberately does not own KV tensors —
// the real KV data lives in the tensor-core context of the running slot.
// The model server wires this manager to slot launch (prompt tokens),
// generated-token sampling and slot release, and reports its stats on
// GET /props ("kv_paging"). Real KV storage remains where it already was;
// this manager is the admission/accounting layer the slot loop lacked,
// and the scheduler below is the planning layer (chunked prefill +
// decode-first stepping + preemption + speculative rollback) expressed
// against the same block table.
//
// Threading: the block manager is internally mutex-guarded (the HTTP
// thread reads stats while the server main thread mutates). The scheduler
// is single-caller by design (it is meant to run on the server main loop,
// like the slot scheduler it complements) and takes no lock of its own.
// ===========================================================================

#include <cstdint>
#include <deque>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace quant {

struct ServerKVBlockStats {
    bool     enabled           = false; // a pool has been configured
    int64_t  total_blocks      = 0;
    int64_t  tokens_per_block  = 0;
    int64_t  free_blocks       = 0;     // empty, allocatable now
    int64_t  cached_blocks     = 0;     // refcount 0 but hash-retained (evictable)
    int64_t  active_blocks     = 0;     // distinct blocks with refcount >= 1
    int64_t  shared_blocks     = 0;     // distinct blocks with refcount > 1
    int64_t  active_sequences  = 0;
    int64_t  tracked_tokens    = 0;     // sum of live sequence lengths
};

// ---------------------------------------------------------------------------
// ServerPagedKVBlockManager
//
// Fixed pool of physical blocks, each holding `tokens_per_block` logical
// token slots for one sequence position range. Sequences own an ordered
// block table; a physical block may be shared by several sequences when it
// is *full* and its token ids are known (prefix sharing). Shared blocks
// are immutable: appending into a shared block copies it first
// (copy-on-write). When a sequence is released, its full known blocks
// stay resident as prefix-cache entries (refcount 0) until evicted LRU
// when the pool runs dry; partial/unknown blocks return to the free list.
// Token ids are stored per block (4 bytes/token) purely as block-table
// metadata so hashes, rollback and copy-on-write stay correct; no KV
// tensors are stored here.
// ---------------------------------------------------------------------------
class ServerPagedKVBlockManager {
public:
    ServerPagedKVBlockManager() = default;
    ServerPagedKVBlockManager(int64_t total_blocks, int64_t tokens_per_block);
    ServerPagedKVBlockManager(const ServerPagedKVBlockManager &) = delete;
    ServerPagedKVBlockManager & operator=(const ServerPagedKVBlockManager &) = delete;
    ServerPagedKVBlockManager(ServerPagedKVBlockManager &&) = delete;
    ServerPagedKVBlockManager & operator=(ServerPagedKVBlockManager &&) = delete;

    // (Re)initialise the pool. Fails (false) on non-positive sizes without
    // touching existing state. Sequences are cleared on success.
    bool configure(int64_t total_blocks, int64_t tokens_per_block);
    bool enabled() const;
    int64_t total_blocks() const;
    int64_t tokens_per_block() const;

    bool create_sequence(int64_t seq_id);
    bool has_sequence(int64_t seq_id) const;
    bool release_sequence(int64_t seq_id);
    int64_t sequence_len(int64_t seq_id) const; // -1 when the sequence is absent

    // Append one token. token_id < 0 means "unknown/generated elsewhere":
    // the slot is accounted but the block can never be prefix-shared.
    // Atomic: returns false with no state change when a needed block
    // cannot be allocated (pool dry and nothing cached to evict).
    bool append_token(int64_t seq_id, int32_t token_id);
    // Not atomic: on pool exhaustion mid-append the already-appended
    // prefix stays (callers that need atomicity roll back with
    // truncate_sequence, as the scheduler does).
    bool append_tokens(int64_t seq_id, const std::vector<int32_t> & token_ids);
    bool append_unknown_tokens(int64_t seq_id, int64_t count);

    // Drop every token at position >= new_len (speculative rollback).
    // new_len < 0 clamps to 0; new_len >= current length is a no-op (true).
    bool truncate_sequence(int64_t seq_id, int64_t new_len);

    // Rotating-window support: drop the oldest `n_drop` tokens rounded
    // down to a whole number of blocks (remaining blocks keep their data;
    // their prefix hashes are unregistered because the chain that
    // produced them no longer starts at position 0). Returns the number
    // of tokens actually dropped (0 for an absent sequence).
    int64_t drop_prefix_tokens(int64_t seq_id, int64_t n_drop);

    // Adopt cached/shared full blocks matching the head of `token_ids`.
    // The sequence must exist and be empty. Returns matched token count
    // (0 when nothing matches), or -1 on misuse.
    int64_t attach_prefix(int64_t seq_id, const std::vector<int32_t> & token_ids);
    // Dry-run of attach_prefix: how many leading tokens could be adopted.
    int64_t prefix_match_tokens(const std::vector<int32_t> & token_ids) const;

    std::vector<int64_t> block_table(int64_t seq_id) const; // {} when absent
    int64_t block_refcount(int64_t physical_block) const;   // -1 when invalid
    ServerKVBlockStats stats() const;

private:
    struct Block {
        int      refcount   = 0;
        bool     hash_valid = false; // full, all tokens known, chain hash stored
        uint64_t hash       = 0;
        std::vector<int32_t> tokens; // filled slots, in append order
    };
    struct Sequence {
        std::vector<int64_t> blocks;
        int64_t  len          = 0;
        uint64_t chain_hash   = 0; // hash of the whole known prefix chain
        bool     chain_valid  = true;
    };

    // helpers; each requires mutex_ to be held by the caller
    int64_t acquire_block_locked();
    void    release_block_locked(int64_t physical_block);
    void    maybe_register_block_locked(Sequence & seq, int64_t block_index);
    void    recompute_chain_locked(Sequence & seq);
    bool    ensure_tail_block_locked(int64_t seq_id, Sequence & seq);
    void    unregister_block_locked(int64_t physical_block);

    bool configure_locked(int64_t total_blocks, int64_t tokens_per_block);

    mutable std::mutex mutex_;
    bool     enabled_          = false;
    int64_t  total_blocks_     = 0;
    int64_t  tokens_per_block_ = 0;
    std::vector<Block> blocks_;
    std::deque<int64_t> free_blocks_;
    std::deque<int64_t> cached_lru_; // front = least recently released
    std::unordered_map<uint64_t, int64_t> hash_index_; // chain hash -> block
    std::unordered_map<int64_t, Sequence> sequences_;
};

// ---------------------------------------------------------------------------
// ContinuousBatchScheduler
//
// FCFS admission against the block manager, decode-first stepping with a
// per-step token budget, chunked prefill (default chunk 2048, the value
// the alternatives research recorded), preemption of the newest sequence
// when decode growth cannot allocate, and speculative draft bookkeeping
// (begin/accept with block-table rollback on rejection).
// ---------------------------------------------------------------------------

enum class ContinuousBatchPhase { Waiting, Prefilling, Decoding, Finished };
enum class ContinuousBatchStepKind { Prefill, Decode };

struct ContinuousBatchStepItem {
    int64_t                 sequence_id = -1;
    ContinuousBatchStepKind kind        = ContinuousBatchStepKind::Decode;
    int64_t                 n_tokens    = 0;
};

struct ContinuousBatchStep {
    std::vector<ContinuousBatchStepItem> items;
    int64_t total_tokens = 0;
};

struct ContinuousBatchConfig {
    int64_t max_running_sequences = 4;
    int64_t max_tokens_per_step   = 2048;
    int64_t prefill_chunk_tokens  = 2048;
};

struct ContinuousBatchStats {
    int64_t waiting     = 0;
    int64_t prefilling  = 0;
    int64_t decoding    = 0;
    int64_t finished    = 0;
    int64_t preemptions = 0;
    ServerKVBlockStats kv;
};

class ContinuousBatchScheduler {
public:
    ContinuousBatchScheduler(ServerPagedKVBlockManager & kv, ContinuousBatchConfig config);

    // prompt_tokens empty + prompt_len form: length-only submission
    // (blocks are accounted with unknown token ids, no prefix sharing).
    bool submit(int64_t seq_id, int64_t prompt_len, int64_t max_new_tokens = -1);
    bool submit(int64_t seq_id, const std::vector<int32_t> & prompt_tokens,
                int64_t max_new_tokens = -1);

    // Release the sequence's blocks and mark it Finished. False when the
    // sequence is unknown or already finished.
    bool finish(int64_t seq_id);

    // One scheduling iteration: admit waiting sequences while the pool
    // can hold their prompts, then spend the token budget decode-first,
    // then on one FCFS prefill chunk. Bookkeeping (block appends,
    // generated counts, preemption, auto-finish at max_new_tokens) is
    // applied immediately; the caller executes the returned items.
    ContinuousBatchStep step();

    // Speculative assist: optimistically append draft tokens to a
    // Decoding sequence (no generated count change yet).
    bool begin_speculative(int64_t seq_id, const std::vector<int32_t> & draft_tokens);
    bool begin_speculative(int64_t seq_id, int64_t n_draft_tokens);
    // Keep `n_accepted` of the pending draft tokens, roll the rest back
    // in the block table. Returns the clamped accepted count, -1 when no
    // draft is pending for the sequence.
    int64_t accept_speculative(int64_t seq_id, int64_t n_accepted);

    ContinuousBatchPhase phase(int64_t seq_id) const; // Finished for unknown ids
    int64_t generated_tokens(int64_t seq_id) const;   // -1 for unknown ids
    int64_t pending_draft_tokens(int64_t seq_id) const;
    ContinuousBatchStats stats() const;

private:
    struct ScheduledSequence {
        int64_t id = -1;
        int64_t prompt_len = 0;
        std::vector<int32_t> prompt_tokens; // may be empty (length-only)
        int64_t n_computed = 0;             // tokens materialised in the block table
        int64_t recompute_len = 0;          // prompt + generated to (re)compute
        int64_t n_generated = 0;
        int64_t max_new_tokens = -1;
        int64_t pending_draft = 0;
        ContinuousBatchPhase phase = ContinuousBatchPhase::Waiting;
    };

    bool preempt_locked(std::vector<ScheduledSequence>::iterator it);
    bool finish_locked(std::vector<ScheduledSequence>::iterator it);
    int64_t blocks_needed_locked(int64_t n_tokens) const;

    ServerPagedKVBlockManager & kv_;
    ContinuousBatchConfig config_;
    std::vector<ScheduledSequence> sequences_; // submission order = priority order
    int64_t preemptions_ = 0;
};

} // namespace quant

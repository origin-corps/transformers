// server_kv_paging.cpp — see include/quant/server_kv_paging.h for the
// design contract. Clean-room C++20 implementation of the paged-KV /
// continuous-batching ideas from the alternatives research verdicts
// (docs/alternatives-ideas-closure.md); no alternative-project code.
#include "quant/server_kv_paging.h"

#include <algorithm>
#include <utility>

namespace quant {
namespace {

// Chain hash over a full block: mixes the prefix hash with every token id
// (FNV-1a style), so identical prefixes hash identically and any token
// change diverges. Stored hashes are only ever compared for equality
// after a token-by-token collision check in attach_prefix.
uint64_t mix_block_hash(uint64_t chain, const int32_t * tokens, int64_t n) {
    uint64_t h = chain ^ 1469598103934665603ULL;
    for (int64_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(tokens[i])) + 0x9e3779b97f4a7c15ULL;
        h *= 1099511628211ULL;
    }
    return h;
}

bool all_known(const std::vector<int32_t> & tokens) {
    for (int32_t t : tokens) {
        if (t < 0) return false;
    }
    return true;
}

int64_t ceil_div(int64_t a, int64_t b) { return b > 0 ? (a + b - 1) / b : 0; }

} // namespace

// ---------------------------------------------------------------------------
// ServerPagedKVBlockManager
// ---------------------------------------------------------------------------

ServerPagedKVBlockManager::ServerPagedKVBlockManager(int64_t total_blocks, int64_t tokens_per_block) {
    configure_locked(total_blocks, tokens_per_block);
}

bool ServerPagedKVBlockManager::configure_locked(int64_t total_blocks, int64_t tokens_per_block) {
    if (total_blocks <= 0 || tokens_per_block <= 0) return false;
    enabled_          = true;
    total_blocks_     = total_blocks;
    tokens_per_block_ = tokens_per_block;
    blocks_.assign(static_cast<size_t>(total_blocks), Block{});
    free_blocks_.clear();
    for (int64_t i = 0; i < total_blocks; ++i) free_blocks_.push_back(i);
    cached_lru_.clear();
    hash_index_.clear();
    sequences_.clear();
    return true;
}

bool ServerPagedKVBlockManager::configure(int64_t total_blocks, int64_t tokens_per_block) {
    std::lock_guard<std::mutex> lock(mutex_);
    return configure_locked(total_blocks, tokens_per_block);
}

bool ServerPagedKVBlockManager::enabled() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return enabled_;
}

int64_t ServerPagedKVBlockManager::total_blocks() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return total_blocks_;
}

int64_t ServerPagedKVBlockManager::tokens_per_block() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return tokens_per_block_;
}

bool ServerPagedKVBlockManager::create_sequence(int64_t seq_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!enabled_ || sequences_.find(seq_id) != sequences_.end()) return false;
    sequences_.emplace(seq_id, Sequence{});
    return true;
}

bool ServerPagedKVBlockManager::has_sequence(int64_t seq_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return sequences_.find(seq_id) != sequences_.end();
}

int64_t ServerPagedKVBlockManager::sequence_len(int64_t seq_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = sequences_.find(seq_id);
    return it == sequences_.end() ? -1 : it->second.len;
}

void ServerPagedKVBlockManager::unregister_block_locked(int64_t physical_block) {
    const Block & b = blocks_[static_cast<size_t>(physical_block)];
    if (!b.hash_valid) return;
    const auto it = hash_index_.find(b.hash);
    if (it != hash_index_.end() && it->second == physical_block) hash_index_.erase(it);
}

int64_t ServerPagedKVBlockManager::acquire_block_locked() {
    if (!free_blocks_.empty()) {
        const int64_t id = free_blocks_.front();
        free_blocks_.pop_front();
        Block & b = blocks_[static_cast<size_t>(id)];
        b.refcount   = 1;
        b.hash_valid = false;
        b.hash       = 0;
        b.tokens.clear();
        return id;
    }
    // Evict the least recently released cached block (unindexed or stale
    // LRU entries are skipped).
    while (!cached_lru_.empty()) {
        const int64_t id = cached_lru_.front();
        cached_lru_.pop_front();
        Block & b = blocks_[static_cast<size_t>(id)];
        if (b.refcount != 0 || !b.hash_valid) continue;
        unregister_block_locked(id);
        b.refcount   = 1;
        b.hash_valid = false;
        b.hash       = 0;
        b.tokens.clear();
        return id;
    }
    return -1;
}

void ServerPagedKVBlockManager::release_block_locked(int64_t physical_block) {
    Block & b = blocks_[static_cast<size_t>(physical_block)];
    if (b.refcount <= 0) return;
    b.refcount -= 1;
    if (b.refcount > 0) return;
    if (b.hash_valid && static_cast<int64_t>(b.tokens.size()) == tokens_per_block_) {
        cached_lru_.push_back(physical_block); // prefix-cache resident
    } else {
        unregister_block_locked(physical_block);
        b.hash_valid = false;
        b.hash       = 0;
        b.tokens.clear();
        free_blocks_.push_back(physical_block);
    }
}

bool ServerPagedKVBlockManager::release_sequence(int64_t seq_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = sequences_.find(seq_id);
    if (it == sequences_.end()) return false;
    for (int64_t bid : it->second.blocks) release_block_locked(bid);
    sequences_.erase(it);
    return true;
}

void ServerPagedKVBlockManager::maybe_register_block_locked(Sequence & seq, int64_t block_index) {
    Block & b = blocks_[static_cast<size_t>(seq.blocks[static_cast<size_t>(block_index)])];
    if (!seq.chain_valid || !all_known(b.tokens)) {
        seq.chain_valid = false;
        b.hash_valid    = false;
        return;
    }
    const uint64_t h = mix_block_hash(seq.chain_hash, b.tokens.data(), tokens_per_block_);
    b.hash       = h;
    b.hash_valid = true;
    seq.chain_hash = h;
    hash_index_.emplace(h, seq.blocks[static_cast<size_t>(block_index)]); // keep first on ties
}

void ServerPagedKVBlockManager::recompute_chain_locked(Sequence & seq) {
    seq.chain_hash  = 0;
    seq.chain_valid = true;
    for (int64_t bid : seq.blocks) {
        const Block & b = blocks_[static_cast<size_t>(bid)];
        if (static_cast<int64_t>(b.tokens.size()) < tokens_per_block_) break; // partial tail
        if (!b.hash_valid || !all_known(b.tokens)) { seq.chain_valid = false; break; }
        if (mix_block_hash(seq.chain_hash, b.tokens.data(), tokens_per_block_) != b.hash) {
            seq.chain_valid = false;
            break;
        }
        seq.chain_hash = b.hash;
    }
}

// Prepare the block that will receive the next token(s) for `seq`:
// a fresh block at a boundary, or the (possibly copied-on-write) tail.
bool ServerPagedKVBlockManager::ensure_tail_block_locked(int64_t /*seq_id*/, Sequence & seq) {
    const int64_t bs = tokens_per_block_;
    if (seq.len % bs == 0) {
        const int64_t id = acquire_block_locked();
        if (id < 0) return false;
        seq.blocks.push_back(id);
        return true;
    }
    const int64_t idx = static_cast<int64_t>(seq.blocks.size()) - 1;
    int64_t bid = seq.blocks[static_cast<size_t>(idx)];
    if (blocks_[static_cast<size_t>(bid)].refcount > 1) {
        // Shared blocks are immutable: copy the retained prefix, then
        // drop our reference to the original (it stays with its owners).
        const int64_t fresh = acquire_block_locked();
        if (fresh < 0) return false;
        const int64_t retained = seq.len - idx * bs;
        Block & nb = blocks_[static_cast<size_t>(fresh)];
        nb.tokens.assign(blocks_[static_cast<size_t>(bid)].tokens.begin(),
                         blocks_[static_cast<size_t>(bid)].tokens.begin() + static_cast<size_t>(retained));
        nb.hash_valid = false;
        nb.hash       = 0;
        blocks_[static_cast<size_t>(bid)].refcount -= 1;
        seq.blocks[static_cast<size_t>(idx)] = fresh;
        recompute_chain_locked(seq);
    }
    return true;
}

bool ServerPagedKVBlockManager::append_token(int64_t seq_id, int32_t token_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = sequences_.find(seq_id);
    if (it == sequences_.end()) return false;
    Sequence & seq = it->second;
    if (!ensure_tail_block_locked(seq_id, seq)) return false;
    const int64_t idx = static_cast<int64_t>(seq.blocks.size()) - 1;
    Block & b = blocks_[static_cast<size_t>(seq.blocks[static_cast<size_t>(idx)])];
    b.tokens.push_back(token_id);
    seq.len += 1;
    if (static_cast<int64_t>(b.tokens.size()) == tokens_per_block_) {
        maybe_register_block_locked(seq, idx);
    }
    return true;
}

bool ServerPagedKVBlockManager::append_tokens(int64_t seq_id, const std::vector<int32_t> & token_ids) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = sequences_.find(seq_id);
    if (it == sequences_.end()) return false;
    Sequence & seq = it->second;
    for (int32_t t : token_ids) {
        if (!ensure_tail_block_locked(seq_id, seq)) return false; // partial appends stay (documented)
        const int64_t idx = static_cast<int64_t>(seq.blocks.size()) - 1;
        Block & b = blocks_[static_cast<size_t>(seq.blocks[static_cast<size_t>(idx)])];
        b.tokens.push_back(t);
        seq.len += 1;
        if (static_cast<int64_t>(b.tokens.size()) == tokens_per_block_) {
            maybe_register_block_locked(seq, idx);
        }
    }
    return true;
}

bool ServerPagedKVBlockManager::append_unknown_tokens(int64_t seq_id, int64_t count) {
    if (count < 0) return false;
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = sequences_.find(seq_id);
    if (it == sequences_.end()) return false;
    Sequence & seq = it->second;
    const int64_t bs = tokens_per_block_;
    while (count > 0) {
        if (!ensure_tail_block_locked(seq_id, seq)) return false;
        const int64_t idx = static_cast<int64_t>(seq.blocks.size()) - 1;
        Block & b = blocks_[static_cast<size_t>(seq.blocks[static_cast<size_t>(idx)])];
        const int64_t room = bs - static_cast<int64_t>(b.tokens.size());
        const int64_t take = std::min(room, count);
        b.tokens.insert(b.tokens.end(), static_cast<size_t>(take), int32_t{-1});
        seq.len += take;
        count -= take;
        if (static_cast<int64_t>(b.tokens.size()) == bs) {
            maybe_register_block_locked(seq, idx); // all-unknown block: marks chain invalid
        }
    }
    return true;
}

bool ServerPagedKVBlockManager::truncate_sequence(int64_t seq_id, int64_t new_len) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = sequences_.find(seq_id);
    if (it == sequences_.end()) return false;
    Sequence & seq = it->second;
    new_len = std::clamp(new_len, int64_t{0}, seq.len);
    if (new_len == seq.len) return true;
    const int64_t keep_blocks = ceil_div(new_len, tokens_per_block_);
    for (int64_t i = static_cast<int64_t>(seq.blocks.size()) - 1; i >= keep_blocks; --i) {
        release_block_locked(seq.blocks[static_cast<size_t>(i)]);
    }
    seq.blocks.resize(static_cast<size_t>(keep_blocks));
    seq.len = new_len;
    if (keep_blocks > 0) {
        const int64_t retained = new_len - (keep_blocks - 1) * tokens_per_block_;
        Block & b = blocks_[static_cast<size_t>(seq.blocks.back())];
        if (b.refcount == 1 && retained < tokens_per_block_) {
            // Our private tail: shrink the stored tokens to the retained
            // prefix. A shared (refcount > 1) block is never resized —
            // ensure_tail_block_locked shadow-copies it on next append.
            b.tokens.resize(static_cast<size_t>(retained));
            b.hash_valid = false;
            b.hash       = 0;
        }
    }
    recompute_chain_locked(seq);
    return true;
}

int64_t ServerPagedKVBlockManager::drop_prefix_tokens(int64_t seq_id, int64_t n_drop) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = sequences_.find(seq_id);
    if (it == sequences_.end() || n_drop <= 0) return 0;
    Sequence & seq = it->second;
    const int64_t bs = tokens_per_block_;
    const int64_t aligned = std::min((n_drop / bs) * bs, (seq.len / bs) * bs);
    if (aligned == 0) return 0;
    const int64_t drop_blocks = aligned / bs;
    for (int64_t i = 0; i < drop_blocks; ++i) {
        release_block_locked(seq.blocks[static_cast<size_t>(i)]);
    }
    seq.blocks.erase(seq.blocks.begin(), seq.blocks.begin() + static_cast<size_t>(drop_blocks));
    seq.len -= aligned;
    // Remaining blocks were hashed against the dropped prefix: they can
    // no longer be found by a from-position-0 prefix lookup.
    for (int64_t bid : seq.blocks) unregister_block_locked(bid);
    recompute_chain_locked(seq);
    return aligned;
}

int64_t ServerPagedKVBlockManager::attach_prefix(int64_t seq_id, const std::vector<int32_t> & token_ids) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = sequences_.find(seq_id);
    if (it == sequences_.end()) return -1;
    Sequence & seq = it->second;
    if (seq.len != 0 || !seq.blocks.empty()) return -1;
    const int64_t bs = tokens_per_block_;
    uint64_t rolling = 0;
    int64_t matched = 0;
    for (int64_t off = 0; off + bs <= static_cast<int64_t>(token_ids.size()); off += bs) {
        const int32_t * chunk = token_ids.data() + off;
        const uint64_t h = mix_block_hash(rolling, chunk, bs);
        const auto hit = hash_index_.find(h);
        if (hit == hash_index_.end()) break;
        const int64_t bid = hit->second;
        const Block & b = blocks_[static_cast<size_t>(bid)];
        if (!b.hash_valid || static_cast<int64_t>(b.tokens.size()) != bs) break;
        if (!std::equal(b.tokens.begin(), b.tokens.end(), chunk)) break; // collision guard
        blocks_[static_cast<size_t>(bid)].refcount += 1;
        seq.blocks.push_back(bid);
        rolling = h;
        matched += bs;
    }
    seq.len         = matched;
    seq.chain_hash  = rolling;
    seq.chain_valid = true;
    return matched;
}

int64_t ServerPagedKVBlockManager::prefix_match_tokens(const std::vector<int32_t> & token_ids) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!enabled_) return 0;
    const int64_t bs = tokens_per_block_;
    uint64_t rolling = 0;
    int64_t matched = 0;
    for (int64_t off = 0; off + bs <= static_cast<int64_t>(token_ids.size()); off += bs) {
        const int32_t * chunk = token_ids.data() + off;
        const uint64_t h = mix_block_hash(rolling, chunk, bs);
        const auto hit = hash_index_.find(h);
        if (hit == hash_index_.end()) break;
        const Block & b = blocks_[static_cast<size_t>(hit->second)];
        if (!b.hash_valid || static_cast<int64_t>(b.tokens.size()) != bs) break;
        if (!std::equal(b.tokens.begin(), b.tokens.end(), chunk)) break;
        rolling = h;
        matched += bs;
    }
    return matched;
}

std::vector<int64_t> ServerPagedKVBlockManager::block_table(int64_t seq_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = sequences_.find(seq_id);
    return it == sequences_.end() ? std::vector<int64_t>{} : it->second.blocks;
}

int64_t ServerPagedKVBlockManager::block_refcount(int64_t physical_block) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (physical_block < 0 || physical_block >= static_cast<int64_t>(blocks_.size())) return -1;
    return blocks_[static_cast<size_t>(physical_block)].refcount;
}

ServerKVBlockStats ServerPagedKVBlockManager::stats() const {
    std::lock_guard<std::mutex> lock(mutex_);
    ServerKVBlockStats s;
    s.enabled          = enabled_;
    s.total_blocks     = total_blocks_;
    s.tokens_per_block = tokens_per_block_;
    s.active_sequences = static_cast<int64_t>(sequences_.size());
    for (const auto & seq : sequences_) s.tracked_tokens += seq.second.len;
    for (const Block & b : blocks_) {
        if (b.refcount > 0) {
            s.active_blocks += 1;
            if (b.refcount > 1) s.shared_blocks += 1;
        } else if (b.hash_valid) {
            s.cached_blocks += 1;
        } else {
            s.free_blocks += 1;
        }
    }
    return s;
}

// ---------------------------------------------------------------------------
// ContinuousBatchScheduler
// ---------------------------------------------------------------------------

ContinuousBatchScheduler::ContinuousBatchScheduler(ServerPagedKVBlockManager & kv, ContinuousBatchConfig config)
    : kv_(kv), config_(config) {
    config_.max_running_sequences = std::max<int64_t>(config_.max_running_sequences, 1);
    config_.max_tokens_per_step   = std::max<int64_t>(config_.max_tokens_per_step, 1);
    config_.prefill_chunk_tokens  = std::max<int64_t>(config_.prefill_chunk_tokens, 1);
}

int64_t ContinuousBatchScheduler::blocks_needed_locked(int64_t n_tokens) const {
    const int64_t bs = kv_.tokens_per_block();
    return bs > 0 ? ceil_div(std::max<int64_t>(n_tokens, 0), bs) : 0;
}

bool ContinuousBatchScheduler::submit(int64_t seq_id, int64_t prompt_len, int64_t max_new_tokens) {
    if (prompt_len < 0) return false;
    for (const auto & s : sequences_) {
        if (s.id == seq_id) return false;
    }
    ScheduledSequence s;
    s.id             = seq_id;
    s.prompt_len     = prompt_len;
    s.recompute_len  = prompt_len;
    s.max_new_tokens = max_new_tokens;
    sequences_.push_back(std::move(s));
    return true;
}

bool ContinuousBatchScheduler::submit(int64_t seq_id, const std::vector<int32_t> & prompt_tokens,
                                      int64_t max_new_tokens) {
    if (!submit(seq_id, static_cast<int64_t>(prompt_tokens.size()), max_new_tokens)) return false;
    sequences_.back().prompt_tokens = prompt_tokens;
    return true;
}

bool ContinuousBatchScheduler::preempt_locked(std::vector<ScheduledSequence>::iterator it) {
    if (kv_.has_sequence(it->id)) kv_.release_sequence(it->id);
    it->n_computed   = 0;
    it->recompute_len = it->prompt_len + it->n_generated; // recompute prompt + already generated
    it->pending_draft = 0;
    it->phase        = ContinuousBatchPhase::Waiting;
    preemptions_ += 1;
    return true;
}

bool ContinuousBatchScheduler::finish_locked(std::vector<ScheduledSequence>::iterator it) {
    if (kv_.has_sequence(it->id)) kv_.release_sequence(it->id);
    it->pending_draft = 0;
    it->phase         = ContinuousBatchPhase::Finished;
    return true;
}

bool ContinuousBatchScheduler::finish(int64_t seq_id) {
    for (auto it = sequences_.begin(); it != sequences_.end(); ++it) {
        if (it->id != seq_id) continue;
        if (it->phase == ContinuousBatchPhase::Finished) return false;
        return finish_locked(it);
    }
    return false;
}

ContinuousBatchStep ContinuousBatchScheduler::step() {
    ContinuousBatchStep out;
    int64_t budget = config_.max_tokens_per_step;

    // Admission, strict FCFS: the head waiting sequence must fit before
    // any later sequence is considered, so a huge prompt cannot be
    // starved by smaller ones arriving behind it.
    while (true) {
        int64_t running = 0;
        std::vector<ScheduledSequence>::iterator head = sequences_.end();
        for (auto it = sequences_.begin(); it != sequences_.end(); ++it) {
            if (it->phase == ContinuousBatchPhase::Prefilling ||
                it->phase == ContinuousBatchPhase::Decoding) running += 1;
            if (head == sequences_.end() && it->phase == ContinuousBatchPhase::Waiting) head = it;
        }
        if (head == sequences_.end() || running >= config_.max_running_sequences) break;
        if (!kv_.has_sequence(head->id) && !kv_.create_sequence(head->id)) break;
        int64_t matched = 0;
        if (!head->prompt_tokens.empty()) {
            matched = kv_.attach_prefix(head->id, head->prompt_tokens);
            if (matched < 0) matched = 0;
        }
        const int64_t already = matched / std::max<int64_t>(kv_.tokens_per_block(), 1);
        const int64_t needed  = blocks_needed_locked(head->recompute_len) - already;
        const ServerKVBlockStats ks = kv_.stats();
        const int64_t available = ks.free_blocks + ks.cached_blocks; // cached blocks are evictable
        if (needed > available) {
            kv_.release_sequence(head->id); // keep waiting; retry next step
            break;
        }
        head->n_computed = matched;
        head->phase = head->n_computed >= head->recompute_len ? ContinuousBatchPhase::Decoding
                                                              : ContinuousBatchPhase::Prefilling;
    }

    // Decode first: running sequences make progress every step before
    // any new prefill work consumes the budget.
    for (auto it = sequences_.begin(); it != sequences_.end() && budget > 0; ++it) {
        if (it->phase != ContinuousBatchPhase::Decoding || it->pending_draft > 0) continue;
        bool appended = kv_.append_token(it->id, -1);
        if (!appended) {
            // Preempt newest-first until the append fits (or we preempted
            // this sequence itself, which is the last resort).
            while (!appended) {
                std::vector<ScheduledSequence>::iterator victim = sequences_.end();
                for (auto v = sequences_.begin(); v != sequences_.end(); ++v) {
                    if (v->phase == ContinuousBatchPhase::Decoding) victim = v; // newest wins the scan
                }
                if (victim == sequences_.end()) break;
                const bool self = victim == it;
                preempt_locked(victim);
                if (self) break;
                appended = kv_.append_token(it->id, -1);
            }
            if (!appended) continue;
        }
        budget -= 1;
        it->n_generated += 1;
        it->n_computed += 1;
        out.items.push_back(ContinuousBatchStepItem{it->id, ContinuousBatchStepKind::Decode, 1});
        if (it->max_new_tokens >= 0 && it->n_generated >= it->max_new_tokens) {
            finish_locked(it);
        }
    }

    // Chunked prefill: one sequence (FCFS) advances by at most
    // prefill_chunk_tokens per step, interleaved with decode above.
    if (budget > 0) {
        for (auto it = sequences_.begin(); it != sequences_.end(); ++it) {
            if (it->phase != ContinuousBatchPhase::Prefilling) continue;
            const int64_t remaining = it->recompute_len - it->n_computed;
            if (remaining <= 0) {
                it->phase = ContinuousBatchPhase::Decoding;
                continue;
            }
            const int64_t chunk = std::min({config_.prefill_chunk_tokens, budget, remaining});
            const int64_t len_before = kv_.sequence_len(it->id);
            bool ok = true;
            int64_t done = 0;
            if (!it->prompt_tokens.empty() && it->n_computed < it->prompt_len) {
                const int64_t known = std::min(chunk, it->prompt_len - it->n_computed);
                const auto first = it->prompt_tokens.begin() + static_cast<size_t>(it->n_computed);
                ok = kv_.append_tokens(it->id, std::vector<int32_t>(first, first + static_cast<size_t>(known)));
                done = ok ? known : 0;
            }
            if (ok && done < chunk) {
                ok = kv_.append_unknown_tokens(it->id, chunk - done);
                done = chunk;
            }
            if (!ok) {
                // Roll the partial chunk back and preempt by recompute.
                if (len_before >= 0) kv_.truncate_sequence(it->id, len_before);
                preempt_locked(it);
                continue;
            }
            it->n_computed += chunk;
            budget -= chunk;
            out.items.push_back(ContinuousBatchStepItem{it->id, ContinuousBatchStepKind::Prefill, chunk});
            if (it->n_computed >= it->recompute_len) it->phase = ContinuousBatchPhase::Decoding;
            break; // one prefill sequence per step
        }
    }

    for (const auto & item : out.items) out.total_tokens += item.n_tokens;
    return out;
}

bool ContinuousBatchScheduler::begin_speculative(int64_t seq_id, const std::vector<int32_t> & draft_tokens) {
    if (draft_tokens.empty()) return false;
    for (auto & s : sequences_) {
        if (s.id != seq_id) continue;
        if (s.phase != ContinuousBatchPhase::Decoding || s.pending_draft > 0) return false;
        const int64_t before = kv_.sequence_len(seq_id);
        if (before < 0 || !kv_.append_tokens(seq_id, draft_tokens)) {
            if (before >= 0) kv_.truncate_sequence(seq_id, before);
            return false;
        }
        s.pending_draft = static_cast<int64_t>(draft_tokens.size());
        s.n_computed += s.pending_draft;
        return true;
    }
    return false;
}

bool ContinuousBatchScheduler::begin_speculative(int64_t seq_id, int64_t n_draft_tokens) {
    if (n_draft_tokens <= 0) return false;
    for (auto & s : sequences_) {
        if (s.id != seq_id) continue;
        if (s.phase != ContinuousBatchPhase::Decoding || s.pending_draft > 0) return false;
        const int64_t before = kv_.sequence_len(seq_id);
        if (before < 0 || !kv_.append_unknown_tokens(seq_id, n_draft_tokens)) {
            if (before >= 0) kv_.truncate_sequence(seq_id, before);
            return false;
        }
        s.pending_draft = n_draft_tokens;
        s.n_computed += n_draft_tokens;
        return true;
    }
    return false;
}

int64_t ContinuousBatchScheduler::accept_speculative(int64_t seq_id, int64_t n_accepted) {
    for (auto it = sequences_.begin(); it != sequences_.end(); ++it) {
        if (it->id != seq_id) continue;
        if (it->pending_draft <= 0) return -1;
        const int64_t accepted = std::clamp(n_accepted, int64_t{0}, it->pending_draft);
        const int64_t cur = kv_.sequence_len(seq_id);
        if (cur >= 0) kv_.truncate_sequence(seq_id, cur - (it->pending_draft - accepted));
        it->n_generated += accepted;
        it->pending_draft = 0;
        it->n_computed = kv_.sequence_len(seq_id);
        if (it->max_new_tokens >= 0 && it->n_generated >= it->max_new_tokens) {
            finish_locked(it);
        }
        return accepted;
    }
    return -1;
}

ContinuousBatchPhase ContinuousBatchScheduler::phase(int64_t seq_id) const {
    for (const auto & s : sequences_) {
        if (s.id == seq_id) return s.phase;
    }
    return ContinuousBatchPhase::Finished;
}

int64_t ContinuousBatchScheduler::generated_tokens(int64_t seq_id) const {
    for (const auto & s : sequences_) {
        if (s.id == seq_id) return s.n_generated;
    }
    return -1;
}

int64_t ContinuousBatchScheduler::pending_draft_tokens(int64_t seq_id) const {
    for (const auto & s : sequences_) {
        if (s.id == seq_id) return s.pending_draft;
    }
    return 0;
}

ContinuousBatchStats ContinuousBatchScheduler::stats() const {
    ContinuousBatchStats s;
    for (const auto & seq : sequences_) {
        switch (seq.phase) {
            case ContinuousBatchPhase::Waiting:    s.waiting += 1; break;
            case ContinuousBatchPhase::Prefilling: s.prefilling += 1; break;
            case ContinuousBatchPhase::Decoding:   s.decoding += 1; break;
            case ContinuousBatchPhase::Finished:   s.finished += 1; break;
        }
    }
    s.preemptions = preemptions_;
    s.kv = kv_.stats();
    return s;
}

} // namespace quant

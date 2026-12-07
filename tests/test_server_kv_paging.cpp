// test_server_kv_paging.cpp — alternatives-closure proof for the
// multi-sequence paged KV block manager + continuous-batching scheduler
// (include/quant/server_kv_paging.h): block-table accounting, prefix
// sharing and cache retention, copy-on-write after truncate-into-shared,
// pool exhaustion and LRU eviction of cached blocks, rotating-window
// prefix drop, chunked prefill with decode-first stepping, FCFS admission
// gated by the pool, preemption by recompute, and speculative draft
// rollback. Deterministic, single-threaded, synthetic token ids only.
#undef NDEBUG // keep assert() live in Release (see paged_kv_4m_test.cpp)
#include "quant/server_kv_paging.h"

#include <cassert>
#include <cstdint>
#include <iostream>
#include <vector>

using namespace quant;

namespace {

void check_partition(const ServerPagedKVBlockManager & kv) {
    const auto s = kv.stats();
    if (!s.enabled) return;
    assert(s.free_blocks + s.cached_blocks + s.active_blocks == s.total_blocks);
    assert(s.shared_blocks <= s.active_blocks);
}

std::vector<int32_t> seq_tokens(int32_t first, int n) {
    std::vector<int32_t> out;
    for (int i = 0; i < n; ++i) out.push_back(first + i);
    return out;
}

const char * phase_name(ContinuousBatchPhase p) {
    switch (p) {
        case ContinuousBatchPhase::Waiting: return "waiting";
        case ContinuousBatchPhase::Prefilling: return "prefilling";
        case ContinuousBatchPhase::Decoding: return "decoding";
        case ContinuousBatchPhase::Finished: return "finished";
    }
    return "?";
}

} // namespace

int main() {
    // -- 1. basic block accounting --------------------------------------
    {
        ServerPagedKVBlockManager kv(8, 4);
        assert(kv.enabled());
        assert(kv.create_sequence(1));
        assert(!kv.create_sequence(1)); // duplicate
        assert(!kv.append_token(99, 7)); // absent sequence
        assert(kv.append_tokens(1, seq_tokens(0, 10)));
        assert(kv.sequence_len(1) == 10);
        const auto table = kv.block_table(1);
        assert(table.size() == 3); // 4 + 4 + 2
        assert(table[0] != table[1] && table[1] != table[2]);
        const auto s = kv.stats();
        assert(s.active_blocks == 3 && s.tracked_tokens == 10);
        check_partition(kv);
        std::cout << "[ok] basic block accounting\n";
    }

    // -- 2. prefix sharing, cache retention, reuse after release -------
    {
        ServerPagedKVBlockManager kv(16, 4);
        const auto toks = seq_tokens(0, 10);
        assert(kv.create_sequence(1));
        assert(kv.append_tokens(1, toks));
        assert(kv.create_sequence(2));
        assert(kv.prefix_match_tokens(toks) == 8); // two full shared blocks
        assert(kv.attach_prefix(2, toks) == 8);
        const auto t1 = kv.block_table(1);
        const auto t2 = kv.block_table(2);
        assert(t2.size() == 2 && t2[0] == t1[0] && t2[1] == t1[1]);
        assert(kv.block_refcount(t1[0]) == 2);
        assert(kv.append_token(2, 99));
        const auto t2b = kv.block_table(2);
        assert(t2b.size() == 3 && t2b[2] != t1[2]); // diverging tail is private
        assert(kv.sequence_len(1) == 10);          // owner untouched
        check_partition(kv);

        assert(kv.release_sequence(1));
        assert(kv.block_refcount(t1[0]) == 1); // still owned by seq 2
        assert(kv.release_sequence(2));
        const auto s = kv.stats();
        assert(s.active_sequences == 0);
        assert(s.cached_blocks >= 2); // full known blocks retained as prefix cache
        check_partition(kv);

        // A later sequence adopts the retained cache after release.
        assert(kv.create_sequence(3));
        assert(kv.attach_prefix(3, toks) == 8);
        assert(kv.block_table(3)[0] == t1[0]);
        assert(kv.release_sequence(3));
        check_partition(kv);
        std::cout << "[ok] prefix sharing + cache retention\n";
    }

    // -- 3. copy-on-write when appending into a truncated shared block --
    {
        ServerPagedKVBlockManager kv(16, 4);
        const auto toks = seq_tokens(0, 12);
        assert(kv.create_sequence(1));
        assert(kv.append_tokens(1, toks));
        assert(kv.create_sequence(2));
        assert(kv.attach_prefix(2, toks) == 12);
        const auto t1 = kv.block_table(1);
        assert(kv.truncate_sequence(2, 6)); // inside shared block 1
        assert(kv.sequence_len(2) == 6);
        assert(kv.append_token(2, 77)); // must CoW, never mutate seq 1's block
        const auto t2 = kv.block_table(2);
        assert(t2.size() == 2);
        assert(t2[0] == t1[0]);  // untouched shared block still shared
        assert(t2[1] != t1[1]);  // truncated block copied on write
        assert(kv.sequence_len(1) == 12);
        assert(kv.prefix_match_tokens(toks) == 12); // seq 1 chain intact
        check_partition(kv);
        std::cout << "[ok] copy-on-write after truncate into shared block\n";
    }

    // -- 4. exhaustion + LRU eviction of cached blocks ------------------
    {
        ServerPagedKVBlockManager kv(3, 4);
        const auto a_toks = seq_tokens(0, 12);
        assert(kv.create_sequence(1));
        assert(kv.append_tokens(1, a_toks));
        assert(kv.create_sequence(2));
        assert(!kv.append_token(2, 5)); // pool dry, nothing cached to evict
        assert(kv.sequence_len(2) == 0);
        assert(kv.release_sequence(1));
        assert(kv.stats().cached_blocks == 3);
        // Filling seq 2 evicts every cached block of seq 1.
        assert(kv.append_tokens(2, seq_tokens(100, 12)));
        assert(kv.stats().cached_blocks == 0);
        assert(kv.prefix_match_tokens(a_toks) == 0);
        check_partition(kv);
        std::cout << "[ok] exhaustion + cached-block eviction\n";
    }

    // -- 5. truncate rollback (speculative reject shape) ----------------
    {
        ServerPagedKVBlockManager kv(16, 4);
        assert(kv.create_sequence(7));
        assert(kv.append_tokens(7, seq_tokens(0, 10)));
        assert(kv.truncate_sequence(7, 4));
        assert(kv.sequence_len(7) == 4);
        assert(kv.block_table(7).size() == 1);
        assert(kv.append_tokens(7, seq_tokens(50, 4)));
        assert(kv.sequence_len(7) == 8);
        assert(kv.truncate_sequence(7, 0));
        assert(kv.sequence_len(7) == 0 && kv.block_table(7).empty());
        check_partition(kv);
        std::cout << "[ok] truncate rollback\n";
    }

    // -- 6. rotating-window prefix drop ----------------------------------
    {
        ServerPagedKVBlockManager kv(16, 4);
        const auto toks = seq_tokens(0, 12);
        assert(kv.create_sequence(1));
        assert(kv.append_tokens(1, toks));
        assert(kv.drop_prefix_tokens(1, 6) == 4); // block-aligned
        assert(kv.sequence_len(1) == 8);
        assert(kv.block_table(1).size() == 2);
        // The dropped block stays in the prefix cache (reusable from
        // position 0: 4 tokens), but the remaining blocks were chained
        // on the dropped prefix and are unindexed, so the match stops.
        assert(kv.prefix_match_tokens(toks) == 4);
        assert(kv.drop_prefix_tokens(1, 100) == 8);
        assert(kv.sequence_len(1) == 0);
        check_partition(kv);
        std::cout << "[ok] rotating-window prefix drop\n";
    }

    // -- 7. unknown tokens are never prefix-shared -----------------------
    {
        ServerPagedKVBlockManager kv(16, 4);
        assert(kv.create_sequence(1));
        assert(kv.append_unknown_tokens(1, 8));
        assert(kv.create_sequence(2));
        const std::vector<int32_t> unknowns(8, -1);
        assert(kv.prefix_match_tokens(unknowns) == 0);
        assert(kv.attach_prefix(2, unknowns) == 0);
        check_partition(kv);
        std::cout << "[ok] unknown tokens not shared\n";
    }

    // -- 8. scheduler: chunked prefill, decode-first, FCFS admission ----
    {
        ServerPagedKVBlockManager kv(64, 4);
        ContinuousBatchScheduler sched(kv, ContinuousBatchConfig{2, 8, 4});
        const auto a_toks = seq_tokens(100, 10);
        const auto b_toks = seq_tokens(200, 6);
        const auto c_toks = seq_tokens(300, 6);
        assert(sched.submit(1, a_toks, 3));
        assert(sched.submit(2, b_toks, 2));
        assert(sched.submit(3, c_toks, 1));
        assert(!sched.submit(3, c_toks, 1)); // duplicate id

        int step_a_finished = -1, step_c_admitted = -1;
        for (int step = 0; step < 60; ++step) {
            const ContinuousBatchStep st = sched.step();
            assert(st.total_tokens <= 8);
            for (const auto & item : st.items) {
                if (item.kind == ContinuousBatchStepKind::Prefill) assert(item.n_tokens <= 4);
            }
            if (step_a_finished < 0 && sched.phase(1) == ContinuousBatchPhase::Finished) step_a_finished = step;
            if (step_c_admitted < 0 && sched.phase(3) != ContinuousBatchPhase::Waiting &&
                sched.phase(3) != ContinuousBatchPhase::Finished) step_c_admitted = step;
            check_partition(kv);
            if (sched.stats().finished == 3) break;
        }
        assert(sched.stats().finished == 3);
        assert(step_a_finished >= 0 && step_c_admitted > step_a_finished); // max_running gate
        assert(sched.generated_tokens(1) == 3);
        assert(sched.generated_tokens(2) == 2);
        assert(sched.generated_tokens(3) == 1);

        // Same prompt again: the first two blocks come from the prefix
        // cache, so the first prefill chunk covers only the remainder.
        assert(sched.submit(4, a_toks, 1));
        const ContinuousBatchStep first = sched.step();
        bool saw_prefill_2 = false;
        for (const auto & item : first.items) {
            if (item.sequence_id == 4 && item.kind == ContinuousBatchStepKind::Prefill && item.n_tokens == 2) {
                saw_prefill_2 = true;
            }
        }
        assert(saw_prefill_2);
        for (int i = 0; i < 10 && sched.phase(4) != ContinuousBatchPhase::Finished; ++i) sched.step();
        assert(sched.phase(4) == ContinuousBatchPhase::Finished);
        std::cout << "[ok] scheduler chunked prefill/admission (" << phase_name(sched.phase(4)) << ")\n";
    }

    // -- 9. scheduler: speculative draft rollback ------------------------
    {
        ServerPagedKVBlockManager kv(32, 4);
        ContinuousBatchScheduler sched(kv, ContinuousBatchConfig{2, 16, 4});
        assert(sched.submit(1, seq_tokens(1, 4), 10));
        sched.step(); // prefill 4
        assert(sched.phase(1) == ContinuousBatchPhase::Decoding);
        sched.step(); // one decode
        assert(sched.generated_tokens(1) == 1);
        assert(kv.sequence_len(1) == 5);

        assert(sched.begin_speculative(1, std::vector<int32_t>{50, 51, 52}));
        assert(sched.pending_draft_tokens(1) == 3);
        assert(kv.sequence_len(1) == 8);
        assert(sched.generated_tokens(1) == 1); // not counted until accepted
        const ContinuousBatchStep skipped = sched.step(); // pending draft: no decode for seq 1
        for (const auto & item : skipped.items) assert(item.sequence_id != 1);

        assert(sched.accept_speculative(1, 1) == 1);
        assert(kv.sequence_len(1) == 6);
        assert(sched.generated_tokens(1) == 2);

        assert(sched.begin_speculative(1, int64_t{2}));
        assert(sched.accept_speculative(1, 0) == 0); // reject all: roll back
        assert(kv.sequence_len(1) == 6);
        assert(sched.generated_tokens(1) == 2);
        assert(sched.accept_speculative(1, 0) == -1); // nothing pending
        assert(sched.finish(1));
        assert(!sched.finish(1));
        check_partition(kv);
        std::cout << "[ok] speculative draft rollback\n";
    }

    // -- 10. scheduler: preemption by recompute when the pool dries up --
    {
        ServerPagedKVBlockManager kv(5, 4);
        ContinuousBatchScheduler sched(kv, ContinuousBatchConfig{2, 64, 64});
        assert(sched.submit(1, seq_tokens(1, 8), 100));
        assert(sched.submit(2, seq_tokens(101, 8), 100));
        sched.step(); // admit both, prefill seq 1
        sched.step(); // decode 1, prefill 2
        const int64_t gen1_before = sched.generated_tokens(1);
        sched.step(); // decode 1 ok; decode 2 cannot allocate -> preempt newest (2)
        assert(sched.stats().preemptions >= 1);
        assert(sched.phase(2) == ContinuousBatchPhase::Waiting);
        assert(sched.generated_tokens(1) > gen1_before);
        assert(sched.generated_tokens(2) == 0);
        for (int i = 0; i < 10; ++i) {
            sched.step();
            check_partition(kv);
            assert(kv.stats().active_blocks <= kv.total_blocks());
        }
        std::cout << "[ok] preemption by recompute\n";
    }

    // -- 11. invalid inputs leave state untouched ------------------------
    {
        ServerPagedKVBlockManager kv(4, 4);
        assert(!kv.configure(0, 4));
        assert(!kv.configure(4, 0));
        assert(kv.stats().total_blocks == 4);
        assert(kv.create_sequence(1));
        assert(kv.append_tokens(1, seq_tokens(0, 4)));
        assert(!kv.configure(-1, -1));
        assert(kv.sequence_len(1) == 4);
        assert(kv.prefix_match_tokens(seq_tokens(0, 4)) == 4);
        check_partition(kv);
        std::cout << "[ok] invalid inputs\n";
    }

    std::cout << "test_server_kv_paging: all checks passed\n";
    return 0;
}

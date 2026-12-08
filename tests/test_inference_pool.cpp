// test_inference_pool.cpp - A1 HIGH regression for InferenceMemoryPool.
//
// The pool constructor used `pool_(block_size * num_blocks)` with size_t math,
// so a zero/negative block count or a wrapping product produced a vector
// smaller than the advertised capacity and alloc() handed out pointers past
// the end. The constructor now validates the product and rejects bad counts.
#undef NDEBUG   // keep assert() live in Release (NDEBUG would erase the test)
#include "quant/inference_opt.h"

#include <cassert>
#include <cstdint>
#include <limits>
#include <stdexcept>

static void test_pool_rejects_bad_shapes() {
    bool threw = false;
    try { quant::InferenceMemoryPool p(0, 4); }
    catch (const std::invalid_argument&) { threw = true; }
    assert(threw);

    threw = false;
    try { quant::InferenceMemoryPool p(16, 0); }
    catch (const std::invalid_argument&) { threw = true; }
    assert(threw);

    threw = false;
    try { quant::InferenceMemoryPool p(16, -1); }
    catch (const std::invalid_argument&) { threw = true; }
    assert(threw);

    threw = false;
    try {
        quant::InferenceMemoryPool p(std::numeric_limits<size_t>::max() / 2, 4);
    } catch (const std::overflow_error&) { threw = true; }
    assert(threw);
}

static void test_pool_honours_capacity() {
    quant::InferenceMemoryPool ok(16, 2);
    void* a = ok.alloc();
    void* b = ok.alloc();
    assert(a != nullptr && b != nullptr && a != b);
    assert(ok.capacity() == 2);
    assert(ok.used() == 2);
    assert(ok.alloc() == nullptr);   // exhausted, must not hand out past-the-end
    ok.free(a);
    assert(ok.used() == 1);
    ok.free(b);
    assert(ok.used() == 0);
    ok.free(nullptr);                // defensive: no crash, no double-free
    assert(ok.used() == 0);
}

int main() {
    test_pool_rejects_bad_shapes();
    test_pool_honours_capacity();
    return 0;
}

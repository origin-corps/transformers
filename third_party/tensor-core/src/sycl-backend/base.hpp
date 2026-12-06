#ifndef QUANT_TENSOR_SYCL_BASE_HPP
#define QUANT_TENSOR_SYCL_BASE_HPP

/**
 * Module: base
 *
 * Description:
 * Provides zero-dependency, foundational primitives, core abstractions,
 * and low-level system interfaces. This module acts as the lowest layer
 * of the architecture and is consumed globally across all subsystems.
 *
 * Constraints:
 * - STRICTLY zero upstream dependencies (leaf module).
 * - High stability and backward compatibility required.
 */

#include <cstdio>

extern int g_quant_tensor_sycl_debug;
extern int g_quant_tensor_sycl_dev_debug;
extern int g_quant_tensor_sycl_fa_tile_debug;

#if defined(__clang__) && __has_builtin(__builtin_expect)
// Hint the optimizer to pipeline the more likely following instruction in branches
#    define LIKELY(expr)   __builtin_expect(expr, true)
#    define UNLIKELY(expr) __builtin_expect(expr, false)
#else
#    define LIKELY(expr)   (expr)
#    define UNLIKELY(expr) (expr)
#endif

#define QUANT_TENSOR_SYCL_DEBUG(...)              \
    do {                                  \
        if (UNLIKELY(g_quant_tensor_sycl_debug))  \
            fprintf(stderr, __VA_ARGS__); \
    } while (0)

#define QUANT_TENSOR_SYCL_DEV_DEBUG(...)          \
    do {                                  \
        if (UNLIKELY(g_quant_tensor_sycl_dev_debug))  \
            fprintf(stderr, __VA_ARGS__); \
    } while (0)

#define QUANT_TENSOR_SYCL_FA_TILE_DEBUG(...)          \
    do {                                      \
        if (UNLIKELY(g_quant_tensor_sycl_fa_tile_debug))  \
            fprintf(stderr, __VA_ARGS__);     \
    } while (0)

#endif  // QUANT_TENSOR_SYCL_BASE_HPP

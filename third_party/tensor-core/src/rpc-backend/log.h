#pragma once

// Log infrastructure for the RPC backend: LOG_* are unconditional, LOG_DBG* are gated by QUANT_TENSOR_RPC_DEBUG

#include "quant_tensor_impl.h"

#include <cstddef>
#include <cstdlib>
#include <string>

// QUANT_TENSOR_RPC_DEBUG verbosity: unset / 0 disabled, 1 connections and allocations, 2 per-command trace,
// 3 per-message detail. Non-numeric values fall back to 1
static inline int rpc_log_debug_level() {
    static const int level = [] {
        const char * env = std::getenv("QUANT_TENSOR_RPC_DEBUG");
        if (env == nullptr) {
            return 0;
        }
        if (env[0] == '\0') {
            return 1;
        }
        int value = 0;
        for (const char * p = env; *p != '\0'; p++) {
            if (*p < '0' || *p > '9') {
                return 1;
            }
            value = value * 10 + (*p - '0');
            if (value > 3) {
                value = 3;
            }
        }
        return value;
    }();
    return level;
}

// Byte counts in binary units, e.g. 8208 -> "8.02 KiB". Sizes below 1 KiB stay in plain bytes
std::string rpc_log_format_size(size_t size);

// Tensor identity: "blk.0.attn_q.weight [NONE, f16, [4096, 4096, 1, 1]]"
std::string rpc_log_format_tensor(const quant_tensor_tensor * tensor);

#define LOG_INFO(...)  QUANT_TENSOR_LOG_INFO(__VA_ARGS__)
#define LOG_WARN(...)  QUANT_TENSOR_LOG_WARN(__VA_ARGS__)
#define LOG_ERROR(...) QUANT_TENSOR_LOG_ERROR(__VA_ARGS__)

#define LOG_DBG(...)  do { if (rpc_log_debug_level() >= 1) QUANT_TENSOR_LOG_DEBUG(__VA_ARGS__); } while (0)
#define LOG_DBG2(...) do { if (rpc_log_debug_level() >= 2) QUANT_TENSOR_LOG_DEBUG(__VA_ARGS__); } while (0)
#define LOG_DBG3(...) do { if (rpc_log_debug_level() >= 3) QUANT_TENSOR_LOG_DEBUG(__VA_ARGS__); } while (0)

#pragma once

// wire_dequant.h - shared GGUF wire-tensor dequantize-on-load decoder.
//
// One implementation used by both load paths that materialize executor
// F32/I32 weights from a GGUF container:
//   - src/model_server/model_shim_runtime.cpp (server GGUF loader)
//   - src/fusion_mtmd/fusion_mtmd_text_glue.cpp (multimodal text glue)
//
// Wire type codes are the numeric GGUF tensor type codes stored in the
// file (0 = F32, 12 = Q4_K-class code, ...). Every live code the pinned
// tensor-core type table defines (block size > 0) is decoded here with
// arithmetic faithful to the pinned dequantize kernels; the removed
// codes (4, 5, 31, 32, 33, 36, 37, 38 - block size 0 in the pinned type
// table) and any out-of-range code fail by name. Code 26 (I32) decodes
// to the int32 output; every other supported code decodes to float.

#include <cstdint>
#include <string>
#include <vector>

namespace quant {

// Block layout for a wire type code: elements per block and bytes per
// block (scalar types are 1 x element-size). Returns false for removed
// or out-of-range codes.
bool wire_tensor_layout(uint32_t wire_type, uint64_t & elems_per_block, uint64_t & bytes_per_block);

// Exact payload byte count for `elems` elements of a wire type.
// Returns false for removed/out-of-range codes, element counts not
// divisible by the block size, and overflow.
bool wire_tensor_expected_bytes(uint32_t wire_type, uint64_t elems, uint64_t & bytes_out);

// Wire type name string as stored in GGUF files ("F32", "Q4_K", ...).
// Removed codes return "REMOVED"; out-of-range codes return "UNKNOWN".
const char * wire_tensor_type_name(uint32_t wire_type);

// Decode one wire tensor payload to F32 (is_i32 = false) or I32
// (is_i32 = true, code 26 only). On failure returns false with a named
// error (unsupported/removed wire type code included).
bool dequantize_wire_tensor(uint32_t wire_type, uint64_t elems, const uint8_t * bytes, uint64_t nbytes,
                            std::vector<float> & f32_out, std::vector<int32_t> & i32_out, bool & is_i32,
                            std::string & error);

} // namespace quant

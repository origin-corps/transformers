// ============================================================================
// quant_wire.h — ModelWireFile <-> native .quant (QUA1) container bridge
// ----------------------------------------------------------------------------
// FORMAT DECISION (additive, versioned, lossless — read before changing):
//
// The native QUA1 container (quant/quant_format.h: header + config blob +
// format table + tensor table + codec blocks + optional SHA256 trailer) has
// no room for ModelWireFile metadata, wire tensor type codes, wire-order
// dimensions, or verbatim non-native payloads. Rather than redesigning the
// container (which DenseModel::save/load, HybridMoeModel and every trainer
// depend on), wire-carrying .quant files EXTEND it additively:
//
//   [QUA1 header+config][format table][tensor table][native blocks]
//   [wire section "QW01" ...][footer "QWFE" 20B][SHA256 trailer 32B]
//
// - Header version stays 1 (existing readers ignore it); presence of the
//   wire section is signalled by QUANT_FLAG_WIRE_SECTION (flags bit 1).
// - The wire section is inside the D-45 SHA256 payload, so integrity covers
//   metadata and tensor bytes exactly like native blocks.
// - Legacy/native readers (QuantReader) walk only header/config/tables/
//   blocks and never look at trailing bytes: they accept these files
//   unchanged (valid_ == true). No existing reader changes behaviour.
// - The wire section is AUTHORITATIVE for ModelWireFile tensors+metadata:
//   every tensor's name, wire-order dims, data_type code and raw bytes, plus
//   version/alignment and ordered metadata, round-trip bitwise. Nothing is
//   re-encoded, dequantized, or dropped.
// - Native blocks mirror ONLY tensors whose wire data_type is F32 (code 0)
//   and whose byte length is a multiple of 4, stored as Q_32 blocks under
//   their wire names in the native tensor table (chunked at 32768 weights,
//   exactly like DenseModel::save). This lets native consumers
//   (QuantReader::read_tensor, DenseModel::load via load_model_any) read
//   those tensors without the wire reader. Non-F32 wire tensors get a
//   zero-block native table entry and live ONLY in the wire section —
//   labelling their bytes with a native format id would lie about the
//   payload, so it is never done.
// - For llama-architecture files the config blob carries a TransformerConfig
//   mapped from llama.* metadata (same fields/defaults as the GGUF runtime
//   loader), and mirrored F32 tensors additionally get DenseModel-name alias
//   entries (token_embd.weight -> tok_embeddings.weight, blk.* -> layers.*,
//   output_norm.weight -> norm.weight, output.weight -> lm_head.weight,
//   tied-embedding lm_head alias) sharing the same blocks. DenseModel only
//   looks up its own names, so aliases make converter .quant files loadable
//   via load_model_any; non-llama files simply have no aliases and fail
//   there loudly (missing weights), never silently.
// - GGUF remains the adapter/bridge container: write_model_wire_file and
//   read_model_wire_file are unchanged (reader now sniffs QUA1 magic and
//   delegates here). .quant is the primary converter output whenever the
//   output path ends in ".quant".
//
// Loud failures (never silent loss): duplicate metadata keys/tensor names,
// nested metadata arrays, array element-type mismatch, empty/NUL names,
// zero dims, >4 dims, non-power-of-two alignment, wire version not in
// {2,3}, tensor names exceeding the native u16 table field, missing wire
// flag/footer/section magic, unsupported section version, truncated or
// trailing section bytes, SHA256 mismatch.
// ============================================================================
#pragma once

#include "adapters/model_wire.h"

#include <string>

namespace quant {
namespace adapters {

// Write `file` as a native .quant (QUA1) container with a wire section.
void write_quant_wire_file(const std::string& path, const ModelWireFile& file,
                           ModelWireIoResult& result);

// Read a wire-carrying .quant file back into a ModelWireFile (bitwise).
void read_quant_wire_file(const std::string& path, ModelWireFile& out,
                          ModelWireIoResult& result);

// True when `path` starts with the QUA1 magic (sniff only, no validation).
bool model_wire_file_is_quant(const std::string& path);

// True when the .quant at `path` carries a wire section (magic + flag).
// False for legacy/native .quant files and for unreadable paths.
bool quant_file_has_wire_section(const std::string& path);

// Loud native-load diagnostic: "" when every tensor in the wire-carrying
// .quant at `path` has native blocks; otherwise a message naming the first
// tensor that exists only in the wire section (name + wire type code/name),
// so native-load failures can name the exact tensor+type instead of a
// generic missing-weight error. Returns a "cannot read" message when the
// file has no readable wire section.
std::string quant_wire_unmirrored_message(const std::string& path);

} // namespace adapters
} // namespace quant

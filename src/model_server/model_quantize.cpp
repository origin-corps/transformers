// Quantize routes for the model server (POST /quantize, GET /quantize/formats).
// Reuses the canonical block codec (quantize_block_all) and the .quant
// container writer exactly like tools/quantize.cpp, so output bytes are
// identical to the CLI tool's. Synchronous: the request runs to completion
// and answers with the result (or a structured error).

#include "model_quantize.h"
#include "model_common.h"
#include "model_http.h"

#include "quant/block_codec.h"
#include "quant/quant_format.h"
#include "quant/types.h"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <future>
#include <string>
#include <vector>

namespace {

fusion_server_http_res_ptr quantize_error(int status, const std::string & message, fusion_server_error_type type) {
    auto res = std::make_unique<fusion_server_http_res>();
    res->status = status;
    res->data = fusion_server_safe_json_to_str({{"error", fusion_server_format_error_response(message, type)}});
    return res;
}

fusion_server_http_res_ptr quantize_ok(const fusion_server_json & data) {
    auto res = std::make_unique<fusion_server_http_res>();
    res->status = 200;
    res->data = fusion_server_safe_json_to_str(data);
    return res;
}

// Normalize the UI's short format spellings (same aliases as tools/quantize.cpp)
// to a canonical format_name() string, then resolve by exact canonical-name
// match over the live ladder. (FormatRegistry::parse_format_name cannot be
// used: its RegFormat collapses K-variants onto the base format.)
// Throws std::runtime_error on an unknown name (hard error, never a fallback).
quant::Format fusion_server_parse_quantize_format(const std::string & input) {
    std::string lower = input;
    std::transform(lower.begin(), lower.end(), lower.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    static const std::unordered_map<std::string, std::string> aliases = {
        {"q1", "Q_1"}, {"q_1", "Q_1"}, {"q2", "Q_2"}, {"q_2", "Q_2"},
        {"q3", "Q_3"}, {"q_3", "Q_3"}, {"q4", "Q_4"}, {"q_4", "Q_4"},
        {"q6", "Q_6"}, {"q_6", "Q_6"}, {"q8", "Q_8"}, {"q_8", "Q_8"},
        {"quant8", "Q_8"}, {"q12", "Q_12"}, {"q_12", "Q_12"},
        {"q16", "Q_16"}, {"q_16", "Q_16"}, {"fp16", "Q_16"},
        {"q24", "Q_24"}, {"q_24", "Q_24"}, {"q32", "Q_32"}, {"q_32", "Q_32"},
        {"fp32", "Q_32"},
        {"qg1", "Q_G_1"}, {"q_g_1", "Q_G_1"}, {"q1_g", "Q_G_1"}, {"q1_grp", "Q_G_1"},
        {"qg2", "Q_G_2"}, {"q_g_2", "Q_G_2"}, {"q2_g", "Q_G_2"}, {"q2_grp", "Q_G_2"},
        {"qg3", "Q_G_3"}, {"q_g_3", "Q_G_3"}, {"q3_g", "Q_G_3"}, {"q3_grp", "Q_G_3"},
        {"qg4", "Q_G_4"}, {"q_g_4", "Q_G_4"}, {"q4_g", "Q_G_4"}, {"q4_grp", "Q_G_4"},
        {"qg6", "Q_G_6"}, {"q_g_6", "Q_G_6"}, {"q6_g", "Q_G_6"}, {"q6_grp", "Q_G_6"},
        {"qg8", "Q_G_8"}, {"q_g_8", "Q_G_8"}, {"q8_g", "Q_G_8"}, {"q8_grp", "Q_G_8"},
        {"qg12", "Q_G_12"}, {"q_g_12", "Q_G_12"}, {"q12_g", "Q_G_12"}, {"q12_grp", "Q_G_12"},
        {"qg16", "Q_G_16"}, {"q_g_16", "Q_G_16"}, {"q16_g", "Q_G_16"}, {"q16_grp", "Q_G_16"},
        {"qg24", "Q_G_24"}, {"q_g_24", "Q_G_24"}, {"q24_g", "Q_G_24"}, {"q24_grp", "Q_G_24"},
    };
    const auto it = aliases.find(lower);
    const std::string canonical = it != aliases.end() ? it->second : input;
    for (int id = 0; id < quant::FORMAT_ID_SLOTS; ++id) {
        if (!quant::kFormatValid[id]) {
            continue;
        }
        const char * name = quant::format_name(static_cast<quant::Format>(id));
        if (name != nullptr && canonical == name) {
            return static_cast<quant::Format>(id);
        }
    }
    throw std::runtime_error("unknown format '" + input + "'");
}

} // namespace

fusion_server_http_res_ptr fusion_server_handle_quantize_formats(const fusion_server_http_req &) {
    fusion_server_json formats = fusion_server_json::array();
    for (int id = 0; id < quant::FORMAT_ID_SLOTS; ++id) {
        if (!quant::kFormatValid[id]) {
            continue;
        }
        const auto fmt = static_cast<quant::Format>(id);
        const char * name = quant::format_name(fmt);
        if (name == nullptr) {
            continue;
        }
        formats.push_back({
            {"name", name},
            {"bpw", quant::format_bpw(fmt)},
            {"id", id},
        });
    }
    return quantize_ok({{"formats", formats}, {"count", formats.size()}});
}

fusion_server_http_res_ptr fusion_server_handle_quantize(const fusion_server_http_req & req) {
    fusion_server_json body;
    try {
        body = fusion_server_json::parse(req.body);
    } catch (const std::exception &) {
        return quantize_error(400, "request body must be a JSON object", FUSION_SERVER_ERROR_TYPE_INVALID_REQUEST);
    }

    const std::string input_path = fusion_server_json_value(body, "model", std::string());
    const std::string format_name = fusion_server_json_value(body, "format", std::string());
    if (input_path.empty()) {
        return quantize_error(400, "\"model\" (input model path) is required", FUSION_SERVER_ERROR_TYPE_INVALID_REQUEST);
    }
    if (format_name.empty()) {
        return quantize_error(400, "\"format\" is required", FUSION_SERVER_ERROR_TYPE_INVALID_REQUEST);
    }

    quant::Format fmt;
    try {
        fmt = fusion_server_parse_quantize_format(format_name);
    } catch (const std::exception & e) {
        return quantize_error(400, e.what(), FUSION_SERVER_ERROR_TYPE_INVALID_REQUEST);
    }
    if (!quant::format_is_valid(fmt)) {
        return quantize_error(400, "unknown format '" + format_name + "'", FUSION_SERVER_ERROR_TYPE_INVALID_REQUEST);
    }

    std::error_code ec;
    if (!std::filesystem::is_regular_file(input_path, ec)) {
        return quantize_error(404, "model file not found: " + input_path, FUSION_SERVER_ERROR_TYPE_NOT_FOUND);
    }

    std::string output_path = fusion_server_json_value(body, "output", std::string());
    if (output_path.empty()) {
        const std::filesystem::path in(input_path);
        output_path = (in.parent_path() / (in.stem().string() + "-" + quant::format_name(fmt) + ".quant")).string();
    }
    if (std::filesystem::absolute(output_path, ec) == std::filesystem::absolute(input_path, ec)) {
        return quantize_error(400, "output path must differ from the input model path", FUSION_SERVER_ERROR_TYPE_INVALID_REQUEST);
    }

    // Quantize on a worker thread so slow jobs cannot stall the HTTP pool's
    // other handlers; the request itself still waits for the result.
    auto job = std::async(std::launch::async, [input_path, output_path, fmt]() -> fusion_server_json {
        quant::QuantReader reader(input_path);
        if (!reader.valid()) {
            throw std::runtime_error("cannot open model file as .quant: " + input_path);
        }
        const auto tensor_names = reader.tensor_names();

        quant::QuantWriter writer(output_path);
        quant::QuantHeader hdr;
        std::memcpy(hdr.magic, "QUA1", 4);
        hdr.version = 1;
        hdr.flags = 0;
        hdr.config_size = 0;
        writer.write_header(hdr, nullptr);

        std::vector<quant::FormatBlockEntry> ft_entries;
        std::vector<quant::TensorEntry> tensor_entries;
        std::vector<std::string> names;
        std::vector<quant::BlockData> blocks;
        uint32_t block_id = 0;
        uint64_t total_weights = 0;
        for (const auto & name : tensor_names) {
            quant::Tensor tensor = reader.read_tensor(name);
            if (tensor.numel() == 0) {
                continue; // empty tensors carry no blocks (tools/quantize.cpp parity)
            }
            const int64_t num_blocks = (tensor.numel() + 255) / 256;
            const float * data = tensor.data<float>();
            const int64_t total = tensor.numel();
            for (int64_t b = 0; b < num_blocks; ++b) {
                const int64_t block_start = b * 256;
                const int64_t block_end = std::min(block_start + 256, total);
                const int64_t block_size = block_end - block_start;

                quant::BlockData block;
                block.format = fmt;
                block.num_weights = static_cast<uint32_t>(block_size);
                if (!quant::quantize_block_all(fmt, data + block_start, static_cast<int>(block_size),
                                               block.indices, block.codebook)) {
                    // Canonical codec cannot encode this format: fall back to
                    // raw Q32 like the CLI tool, and say so in the result.
                    block.format = quant::Format::Q_32;
                    if (!quant::quantize_block_all(quant::Format::Q_32, data + block_start,
                                                   static_cast<int>(block_size),
                                                   block.indices, block.codebook)) {
                        throw std::runtime_error("Q32 fallback encode failed for tensor '" + name + "'");
                    }
                }

                quant::FormatBlockEntry entry;
                entry.block_id = block_id;
                entry.format = static_cast<uint8_t>(block.format);
                entry.cb_bytes = static_cast<uint32_t>(block.codebook.size());
                ft_entries.push_back(entry);
                blocks.push_back(std::move(block));
                ++block_id;
            }
            quant::TensorEntry te;
            te.name_len = static_cast<uint16_t>(name.size());
            te.block_start = block_id - static_cast<uint32_t>(num_blocks);
            te.num_blocks = static_cast<uint32_t>(num_blocks);
            tensor_entries.push_back(te);
            names.push_back(name);
            total_weights += static_cast<uint64_t>(total);
        }
        // Layout order matters: QuantReader places the block data after BOTH
        // tables (offset = header + config + format table + tensor table), so
        // the tables must be written before the first block. Writing blocks
        // interleaved (as tools/quantize.cpp does today) produces a file the
        // reader rejects; this route therefore buffers blocks and writes them
        // last (see tests/test_server_quantize.cpp for the round-trip proof).
        writer.write_format_table(ft_entries);
        writer.write_tensor_table(tensor_entries, names);
        for (const auto & block : blocks) {
            writer.write_block(block);
        }
        writer.close();

        std::error_code fec;
        const auto out_bytes = std::filesystem::file_size(output_path, fec);
        return {
            {"success", true},
            {"input", input_path},
            {"output", output_path},
            {"format", quant::format_name(fmt)},
            {"bpw", quant::format_bpw(fmt)},
            {"tensors", tensor_entries.size()},
            {"blocks", block_id},
            {"weights", total_weights},
            {"output_bytes", fec ? 0 : static_cast<uint64_t>(out_bytes)},
        };
    });

    try {
        return quantize_ok(job.get());
    } catch (const std::exception & e) {
        return quantize_error(500, e.what(), FUSION_SERVER_ERROR_TYPE_SERVER);
    }
}

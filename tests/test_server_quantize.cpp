// test_server_quantize.cpp — unit proof for the model server's quantize
// routes (src/model_server/model_quantize.cpp): the synthetic `.quant` file
// written here round-trips through fusion_server_handle_quantize into a
// Q_4 output whose bytes are read back and dequantized block by block, and
// whose accounting (tensors, blocks, weights, sizes) matches the input.
// Every failure path is probed too: unknown format, missing file, bad JSON,
// same-path output, and the GET /quantize/formats ladder agreeing with the
// canonical codec's format_name()/format_bpw(). No sockets: the handlers are
// called directly with a request struct.
#undef NDEBUG // keep assert() live in Release
#include "model_quantize.h"

#include "quant/block_codec.h"
#include "quant/quant_format.h"
#include "quant/test.h"
#include "quant/types.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace quant;

namespace {

// One synthetic tensor "w" of 512 weights in two Q_32 blocks: the same
// layout tools/quantize.cpp and the route both accept (legacy QUA1).
std::string write_synthetic_quant(const std::filesystem::path & path, int num_weights = 512) {
    std::vector<float> w((size_t)num_weights);
    for (int i = 0; i < num_weights; ++i) {
        w[(size_t)i] = std::sin((float)i * 0.05f) * (0.5f + 0.5f * std::cos((float)i * 0.01f));
    }
    const int num_blocks = (num_weights + 255) / 256;

    std::ofstream out(path, std::ios::binary);
    QuantHeader hdr{};
    std::memcpy(hdr.magic, "QUA1", 4);
    hdr.version = 1;
    hdr.flags = 0;
    hdr.config_size = 0;
    out.write((const char *)&hdr, sizeof(hdr));

    // format table: every block is raw Q_32
    uint32_t n = (uint32_t)num_blocks;
    out.write((const char *)&n, sizeof(n));
    for (uint32_t b = 0; b < n; ++b) {
        FormatBlockEntry e{};
        e.block_id = b;
        e.format = (uint8_t)Format::Q_32;
        e.cb_bytes = 0;
        out.write((const char *)&e, sizeof(e));
    }
    // tensor table: one tensor "w" over blocks [0, n)
    uint32_t num_tensors = 1;
    out.write((const char *)&num_tensors, sizeof(num_tensors));
    uint16_t name_len = 1;
    out.write((const char *)&name_len, sizeof(name_len));
    out.write("w", 1);
    uint32_t start = 0;
    out.write((const char *)&start, sizeof(start));
    out.write((const char *)&n, sizeof(n));
    // blocks: nw, cb_bytes, cb, idx_bytes, raw fp32
    for (int b = 0; b < num_blocks; ++b) {
        const int block_start = b * 256;
        const int block_size = std::min(256, num_weights - block_start);
        uint32_t nw = (uint32_t)block_size, cb = 0;
        uint32_t idx = (uint32_t)block_size * 4;
        out.write((const char *)&nw, sizeof(nw));
        out.write((const char *)&cb, sizeof(cb));
        out.write((const char *)&idx, sizeof(idx));
        out.write((const char *)&w[(size_t)block_start], idx);
    }
    out.close();
    return path.string();
}

// escape a path for a JSON string literal: the bodies below are built by
// concatenation, and Windows paths carry backslashes ('\\' and '\"' are the
// only two that appear, but every control character is handled for safety)
std::string json_escape(const std::string & text) {
    std::string out;
    out.reserve(text.size() + 8);
    for (const char c : text) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if ((unsigned char)c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                    out += buf;
                } else {
                    out += c;
                }
        }
    }
    return out;
}

fusion_server_http_req make_req(const std::string & body) {
    // the struct holds a reference to the stop predicate; keep a stable target
    static const std::function<bool()> never_stop = [] { return false; };
    fusion_server_http_req req{ {}, {}, {}, {}, body, {}, never_stop };
    return req;
}

std::string body_of(const fusion_server_http_res_ptr & res) {
    return res ? res->data : std::string();
}

} // namespace

static void test_quantize_round_trip(const std::filesystem::path & dir) {
    TEST_SUITE("server quantize: synthetic .quant -> Q_4 -> read-back");
    const auto input = write_synthetic_quant(dir / "in.quant", 512);
    const auto output = (dir / "out-Q_4.quant").string();

    fusion_server_http_req req = make_req(
        "{\"model\":\"" + json_escape(input) + "\",\"format\":\"q4\",\"output\":\"" +
        json_escape(output) + "\"}");
    auto res = fusion_server_handle_quantize(req);

    TEST_CHECK(res != nullptr, "handler answers");
    TEST_CHECK(res && res->status == 200, "200 on success");
    const std::string body = body_of(res);
    TEST_CHECK(body.find("\"success\":true") != std::string::npos, "success flag true");
    TEST_CHECK(body.find("\"tensors\":1") != std::string::npos, "one tensor encoded");
    TEST_CHECK(body.find("\"blocks\":2") != std::string::npos, "two blocks encoded");
    TEST_CHECK(body.find("\"weights\":512") != std::string::npos, "all weights counted");

    // read the output back with the canonical reader: the bytes must decode
    QuantReader reader(output);
    TEST_CHECK(reader.valid(), "output is a valid .quant");
    TEST_CHECK(reader.num_blocks() == 2, "output carries two blocks");
    const auto names = reader.tensor_names();
    TEST_CHECK(names.size() == 1 && names[0] == "w", "tensor name survives");

    const auto ft = reader.read_format_table();
    TEST_CHECK(ft.size() == 2, "format table covers both blocks");
    for (const auto & e : ft) {
        TEST_CHECK(e.format == (uint8_t)Format::Q_4, "each block claims Q_4");
    }

    Tensor t = reader.read_tensor("w");
    TEST_CHECK(t.numel() == 512, "decoded tensor keeps its size");

    // the decode must approximate the synthetic input: Q4 on this signal
    // stays well inside +/-0.5 absolute error
    const float * data = t.data<float>();
    bool all_close = true;
    for (int i = 0; i < 512; ++i) {
        const float want = std::sin((float)i * 0.05f) * (0.5f + 0.5f * std::cos((float)i * 0.01f));
        if (std::fabs(data[i] - want) > 0.5f) all_close = false;
    }
    TEST_CHECK(all_close, "Q_4 decode stays within 0.5 absolute error");

    // deterministic: the same call writes the same bytes
    const auto output2 = (dir / "out-Q_4-again.quant").string();
    auto req2 = make_req("{\"model\":\"" + json_escape(input) + "\",\"format\":\"Q_4\",\"output\":\"" +
                         json_escape(output2) + "\"}");
    auto res2 = fusion_server_handle_quantize(req2);
    TEST_CHECK(res2 && res2->status == 200, "second run succeeds");
    std::ifstream a(output, std::ios::binary), b(output2, std::ios::binary);
    const std::vector<char> ba((std::istreambuf_iterator<char>(a)), std::istreambuf_iterator<char>());
    const std::vector<char> bb((std::istreambuf_iterator<char>(b)), std::istreambuf_iterator<char>());
    TEST_CHECK(!ba.empty() && ba == bb, "output bytes are deterministic");
}

static void test_quantize_errors(const std::filesystem::path & dir) {
    TEST_SUITE("server quantize: failure paths answer honestly");
    const auto input = write_synthetic_quant(dir / "err.quant", 256);

    auto res = fusion_server_handle_quantize(make_req("not json"));
    TEST_CHECK(res && res->status == 400, "bad JSON is a 400");
    TEST_CHECK(body_of(res).find("invalid_request_error") != std::string::npos,
               "bad JSON carries the invalid_request error type");

    res = fusion_server_handle_quantize(make_req("{\"format\":\"q4\"}"));
    TEST_CHECK(res && res->status == 400, "missing model is a 400");

    res = fusion_server_handle_quantize(make_req("{\"model\":\"" + json_escape(input) + "\"}"));
    TEST_CHECK(res && res->status == 400, "missing format is a 400");

    res = fusion_server_handle_quantize(
        make_req("{\"model\":\"" + json_escape(input) + "\",\"format\":\"q99\"}"));
    TEST_CHECK(res && res->status == 400, "unknown format is a 400");
    TEST_CHECK(body_of(res).find("unknown format") != std::string::npos,
               "unknown format names the problem");

    res = fusion_server_handle_quantize(make_req("{\"model\":\"definitely-not-there.quant\",\"format\":\"q4\"}"));
    TEST_CHECK(res && res->status == 404, "missing file is a 404");

    res = fusion_server_handle_quantize(make_req("{\"model\":\"" + json_escape(input) + "\",\"format\":\"q4\",\"output\":\"" +
                                                              json_escape(input) + "\"}"));
    TEST_CHECK(res && res->status == 400, "same input and output path is a 400");
}

static void test_quantize_formats() {
    TEST_SUITE("server quantize: GET /quantize/formats agrees with the ladder");
    auto res = fusion_server_handle_quantize_formats(make_req(""));
    TEST_CHECK(res && res->status == 200, "formats answers 200");
    const std::string body = body_of(res);

    // every live format id appears with its canonical name and claimed bpw
    int live = 0;
    for (int id = 0; id < FORMAT_ID_SLOTS; ++id) {
        if (!kFormatValid[id]) continue;
        const char * name = format_name((Format)id);
        if (name == nullptr) continue;
        ++live;
        TEST_CHECK(body.find(std::string("\"name\":\"") + name + "\"") != std::string::npos,
                   name);
    }
    TEST_CHECK(body.find("\"count\":" + std::to_string(live)) != std::string::npos,
               "count matches the live ladder");
    TEST_CHECK(body.find("\"name\":\"Q_4\",\"bpw\":4.0") != std::string::npos,
               "Q_4 advertises 4.00 bpw");
}

int main() {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / "fusion_server_quantize_test";
    fs::remove_all(dir);
    fs::create_directories(dir);

    test_quantize_round_trip(dir);
    test_quantize_errors(dir);
    test_quantize_formats();

    fs::remove_all(dir);
    return quant::test::TestRunner::instance().report();
}

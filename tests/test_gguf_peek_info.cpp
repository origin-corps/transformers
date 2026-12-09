// test_gguf_peek_info.cpp - Proof for the extended header peek used by
// server model listing (engine marker round 6, E-106 in
// docs/engine-todo-census.md): a minimal GGUF yields architecture wire
// name, chat-template presence, and trained context length.
#include "quant/test.h"

#include "model_shim_common.h"
#include "model_shim_runtime.h"

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

static void push32(std::vector<uint8_t> & buf, uint32_t v) {
    for (int i = 0; i < 4; ++i) buf.push_back(uint8_t((v >> (8 * i)) & 0xFF));
}
static void push64(std::vector<uint8_t> & buf, uint64_t v) {
    for (int i = 0; i < 8; ++i) buf.push_back(uint8_t((v >> (8 * i)) & 0xFF));
}
static void push_str(std::vector<uint8_t> & buf, const std::string & s) {
    push64(buf, s.size());
    for (char c : s) buf.push_back(uint8_t(c));
}

static std::string write_gguf(const std::string & path, bool with_template) {
    std::vector<uint8_t> buf;
    buf.push_back('G'); buf.push_back('G'); buf.push_back('U'); buf.push_back('F');
    push32(buf, 3); // version
    push64(buf, 0); // tensors
    const uint64_t n_kv = with_template ? 3 : 2;
    push64(buf, n_kv);
    push_str(buf, "general.architecture");
    push32(buf, 8); // string
    push_str(buf, "llama");
    push_str(buf, "llama.context_length");
    push32(buf, 4); // u32
    push32(buf, 131072);
    if (with_template) {
        push_str(buf, "tokenizer.chat_template");
        push32(buf, 8); // string
        push_str(buf, "{{ bos_token }}");
    }
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char *>(buf.data()), static_cast<std::streamsize>(buf.size()));
    return path;
}

int main() {
    TEST_SUITE("GGUF Peek Info");

    const std::string tmp = "test_gguf_peek_tmp.gguf";

    {
        write_gguf(tmp, true);
        const auto info = fusion_common_get_gguf_info(tmp);
        TEST_CHECK(info.architecture_wire == "llama", "architecture wire name peeked");
        TEST_CHECK(info.has_chat_tmpl, "chat template presence peeked");
        TEST_CHECK(info.n_ctx_train == 131072, "context length peeked");
    }
    {
        write_gguf(tmp, false);
        const auto info = fusion_common_get_gguf_info(tmp);
        TEST_CHECK(info.architecture_wire == "llama", "architecture without template");
        TEST_CHECK(!info.has_chat_tmpl, "no chat template reported");
        TEST_CHECK(info.n_ctx_train == 131072, "context length without template");
    }

    std::remove(tmp.c_str());
    return ::quant::test::TestRunner::instance().report();
}

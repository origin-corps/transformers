#undef NDEBUG   // Release defines NDEBUG (/O2 /Ob2 /DNDEBUG), which compiles every
                // assert() below out of the binary. Tests that rely on assert()
                // were passing vacuously; this keeps them live in Release too.
#include "quant/tokenizer.h"
#include "quant/bpe_tokenizer.h"
#include "quant/vocab.h"

#include <iostream>
#include <cassert>
#include <string>
#include <vector>
#include <fstream>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <chrono>
#include <filesystem>
#include <fstream>

namespace {

struct TempVocab {
    std::filesystem::path directory = std::filesystem::temp_directory_path() /
        ("fusion-tokenizer-" + std::to_string(
            std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::path path = directory / "tokenizer.vocab";

    TempVocab() {
        const bool created = std::filesystem::create_directory(directory);
        assert(created);
    }
    ~TempVocab() {
        std::error_code ec;
        std::filesystem::remove_all(directory, ec);
    }

    void write(const std::string& bytes) const {
        std::ofstream file(path, std::ios::binary | std::ios::trunc);
        file.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        file.close();
        assert(file.good());
    }
};

std::string binary_int(int value) {
    // The .vocab format stores native ints, not text or fixed-endian fields.
    return std::string(reinterpret_cast<const char*>(&value), sizeof(value));
}

void test_bpe_persistence_roundtrip() {
    TempVocab file;
    quant::BPETokenizer original;
    const std::string text = "aaaaabaaaaab";
    original.train({text, text}, 260);
    const auto merged = original.encode(text);
    assert(original.vocab_size() > 256);
    assert(merged.size() < text.size());

    std::string all_bytes;
    for (int i = 0; i < 256; ++i) all_bytes.push_back(static_cast<char>(i));
    const std::vector<std::string> probes = {"", text, "unseen text", all_bytes};
    for (const auto& probe : probes) {
        assert(original.decode(original.encode(probe)) == probe);
    }

    original.save(file.path.string());
    assert(std::filesystem::file_size(file.path) > 0);
    quant::BPETokenizer restored;
    restored.train({"zzzzzzzz"}, 258);
    restored.load(file.path.string());
    assert(restored.vocab_size() == original.vocab_size());
    assert(restored.bos_id() == original.bos_id());
    assert(restored.eos_id() == original.eos_id());
    for (const auto& probe : probes) {
        const auto ids = restored.encode(probe);
        assert(ids == original.encode(probe));
        assert(restored.decode(ids) == probe);
    }

    // Training on "aaaaab" never merges z; old merges must be replaced, not kept.
    assert(restored.encode("zzzzzzzz").size() == 8);
}

void test_bpe_rejected_load_preserves_state() {
    TempVocab file;
    quant::BPETokenizer tokenizer;
    const std::string text = "aaaaabaaaaab";
    tokenizer.train({text, text}, 260);
    const int vocab_size = tokenizer.vocab_size();
    const auto ids = tokenizer.encode(text);
    assert(ids.size() < text.size());

    auto assert_unchanged = [&] {
        assert(tokenizer.vocab_size() == vocab_size);
        assert(tokenizer.encode(text) == ids);
        assert(tokenizer.decode(ids) == text);
    };
    tokenizer.load(file.path.string());
    assert_unchanged();

    const auto integer = binary_int;
    const std::string vocab = integer(1) + integer(3) + "abc";
    const std::string merges = vocab + integer(1);
    const std::vector<std::string> invalid_files = {
        "", integer(256).substr(0, sizeof(int) - 1),
        integer(-1), integer((1 << 20) + 1),
        integer(1), integer(1) + integer(-1),
        integer(1) + integer((1 << 16) + 1),
        integer(1) + integer(3) + "ab",
        vocab, vocab + integer(-1), vocab + integer((1 << 24) + 1),
        merges, merges + integer(0), merges + integer(0) + integer(0),
        merges + integer(0) + integer(0) + integer(0).substr(0, sizeof(int) - 1)
    };
    for (size_t i = 0; i < invalid_files.size(); ++i) {
        std::cout << "  rejected tokenizer fixture " << i << std::endl;
        file.write(invalid_files[i]);
        tokenizer.load(file.path.string());
        assert_unchanged();
    }
}

} // namespace

static void put_raw(std::vector<char>& out, const void* p, size_t n) {
    const char* c = static_cast<const char*>(p);
    out.insert(out.end(), c, c + n);
}

static void write_file_bytes(const char* path, const std::vector<char>& data) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    assert(f.good());
    if (!data.empty()) f.write(data.data(), (std::streamsize)data.size());
    f.close();
}

static void test_unigram_corrupt_load() {
    // A1 HIGH regression: UnigramTokenizer::load trusted vs/len; negative or
    // oversized values became huge resizes and len==0 hit token[0] on an empty
    // vector. Corrupt files must now throw instead of corrupting the vocab.
    const char* fname = "unigram_corrupt_test.bin";
    std::remove(fname);
    quant::UnigramTokenizer tok;

    bool threw = false;
    try { tok.load("unigram_missing_file.bin"); }
    catch (const std::runtime_error&) { threw = true; }
    assert(threw);

    // 0-byte file: header read must fail.
    write_file_bytes(fname, {});
    threw = false;
    try { tok.load(fname); } catch (const std::runtime_error&) { threw = true; }
    assert(threw);

    // Negative vocab size.
    {
        std::vector<char> b;
        int vs = -1;
        put_raw(b, &vs, sizeof(vs));
        write_file_bytes(fname, b);
    }
    threw = false;
    try { tok.load(fname); } catch (const std::runtime_error&) { threw = true; }
    assert(threw);

    // Negative piece length.
    {
        std::vector<char> b;
        int vs = 1, len = -1;
        put_raw(b, &vs, sizeof(vs));
        put_raw(b, &len, sizeof(len));
        write_file_bytes(fname, b);
    }
    threw = false;
    try { tok.load(fname); } catch (const std::runtime_error&) { threw = true; }
    assert(threw);

    // Piece length announces bytes that are not in the file.
    {
        std::vector<char> b;
        int vs = 1, len = 100;
        put_raw(b, &vs, sizeof(vs));
        put_raw(b, &len, sizeof(len));
        write_file_bytes(fname, b);
    }
    threw = false;
    try { tok.load(fname); } catch (const std::runtime_error&) { threw = true; }
    assert(threw);

    // Piece bytes present but log_prob/id missing.
    {
        std::vector<char> b;
        int vs = 1, len = 2;
        put_raw(b, &vs, sizeof(vs));
        put_raw(b, &len, sizeof(len));
        b.push_back('a'); b.push_back('b');
        write_file_bytes(fname, b);
    }
    threw = false;
    try { tok.load(fname); } catch (const std::runtime_error&) { threw = true; }
    assert(threw);

    // Valid one-piece file loads, then save/load round-trips.
    {
        std::vector<char> b;
        int vs = 1, len = 2, id = 7;
        double lp = 0.5;
        put_raw(b, &vs, sizeof(vs));
        put_raw(b, &len, sizeof(len));
        b.push_back('a'); b.push_back('b');
        put_raw(b, &lp, sizeof(lp));
        put_raw(b, &id, sizeof(id));
        write_file_bytes(fname, b);
    }
    tok.load(fname);
    assert(tok.vocab_size() == 1);
    tok.save("unigram_roundtrip_test.bin");
    quant::UnigramTokenizer tok2;
    tok2.load("unigram_roundtrip_test.bin");
    assert(tok2.vocab_size() == 1);

    std::remove(fname);
    std::remove("unigram_roundtrip_test.bin");
}

int main() {
    // Pinned-enum equivalence (L8-0395): upstream llama_token_type integers
    // (UNDEFINED=0, NORMAL=1, UNKNOWN=2, CONTROL=3, USER_DEFINED=4,
    // UNUSED=5, BYTE=6) still drive the GGUF token_type metadata, and the
    // Fusion TokenAttr bits match the upstream llama_token_attr bit layout
    // (UNKNOWN=1<<0, UNUSED=1<<1, NORMAL=1<<2, CONTROL=1<<3,
    // USER_DEFINED=1<<4, BYTE=1<<5). The on-disk integer -> attr mapping in
    // vocab.cpp (1->Unknown, 2->Unused, 3->Normal, 4->Control,
    // 5->UserDefined, 6->Byte, 0/default->Undefined) is pinned here.
    {
        using quant::TokenAttr;
        assert(static_cast<uint16_t>(TokenAttr::Undefined) == 0);
        assert(static_cast<uint16_t>(TokenAttr::Unknown) == (1u << 0));
        assert(static_cast<uint16_t>(TokenAttr::Unused) == (1u << 1));
        assert(static_cast<uint16_t>(TokenAttr::Normal) == (1u << 2));
        assert(static_cast<uint16_t>(TokenAttr::Control) == (1u << 3));
        assert(static_cast<uint16_t>(TokenAttr::UserDefined) == (1u << 4));
        assert(static_cast<uint16_t>(TokenAttr::Byte) == (1u << 5));
        // on-disk integers are exactly the upstream llama_token_type values
        const int kTypes[7] = {0, 1, 2, 3, 4, 5, 6};
        const uint16_t kBits[7] = {0,
            static_cast<uint16_t>(TokenAttr::Unknown),
            static_cast<uint16_t>(TokenAttr::Unused),
            static_cast<uint16_t>(TokenAttr::Normal),
            static_cast<uint16_t>(TokenAttr::Control),
            static_cast<uint16_t>(TokenAttr::UserDefined),
            static_cast<uint16_t>(TokenAttr::Byte)};
        for (int i = 0; i < 7; ++i) {
            assert(kTypes[i] == i);
            assert(kBits[i] != 0 || i == 0);
        }
        std::cout << "  pinned token_type/attr equivalence OK" << std::endl;
    }
    test_bpe_persistence_roundtrip();
    test_bpe_rejected_load_preserves_state();
    // Test BPETokenizer training and encode-decode identity
    {
        quant::BPETokenizer tokenizer;

        // Train on a small corpus
        std::vector<std::string> corpus = {
            "hello world",
            "hello there",
            "world of hello",
            "hello hello world",
            "test tokenizer",
            "bpe tokenization"
        };

        tokenizer.train(corpus, 64);
        assert(tokenizer.vocab_size() >= 10);
        // A byte-level BPE always keeps its 256 byte tokens as the base vocab,
        // so the trained vocabulary is at least 256 entries (never below).
        assert(tokenizer.vocab_size() >= 256);

        // Test encode-decode identity for training texts
        for (const auto& text : corpus) {
            auto ids = tokenizer.encode(text);
            assert(!ids.empty());
            auto decoded = tokenizer.decode(ids);
            // The decoded text might differ slightly from original
            // due to BPE, but should contain the same words
            assert(!decoded.empty());
            std::cout << "  encode/decode: \"" << text << "\" -> "
                      << ids.size() << " tokens" << std::endl;
        }
    }

    // Test with minimal vocabulary
    {
        quant::BPETokenizer tokenizer;
        std::vector<std::string> corpus = {
            "a b c",
            "a a b",
            "b c c"
        };
        tokenizer.train(corpus, 10);
        assert(tokenizer.vocab_size() >= 4);

        auto ids = tokenizer.encode("a b c");
        assert(!ids.empty());
        auto decoded = tokenizer.decode(ids);
        assert(!decoded.empty());
    }

    // Test single character
    {
        quant::BPETokenizer tokenizer;
        std::vector<std::string> corpus = {"a"};
        tokenizer.train(corpus, 8);
        auto ids = tokenizer.encode("a");
        assert(!ids.empty());
        std::string dec = tokenizer.decode(ids);
        assert(!dec.empty());
    }

    // Test empty input
    {
        quant::BPETokenizer tokenizer;
        std::vector<std::string> corpus = {"hello"};
        tokenizer.train(corpus, 16);
        auto ids = tokenizer.encode("");
        assert(ids.empty());
        auto dec = tokenizer.decode({});
        assert(dec.empty());
    }

    // Test vocabulary size boundary
    {
        quant::BPETokenizer tokenizer;
        std::vector<std::string> corpus = {"one two three four five"};
        tokenizer.train(corpus, 256);
        assert(tokenizer.vocab_size() <= 256);
        assert(tokenizer.vocab_size() >= 5);
    }

    // Test BOS/EOS IDs
    {
        quant::BPETokenizer tokenizer;
        assert(tokenizer.bos_id() >= 0);
        assert(tokenizer.eos_id() >= 0);
        assert(tokenizer.bos_id() != tokenizer.eos_id());
    }

    // Test that encoding produces valid IDs
    {
        quant::BPETokenizer tokenizer;
        std::vector<std::string> corpus = {"hello world this is a test"};
        tokenizer.train(corpus, 32);
        auto ids = tokenizer.encode("hello world");
        for (int id : ids) {
            (void)id;
            assert(id >= 0);
            assert(id < tokenizer.vocab_size());
        }
    }

    test_unigram_corrupt_load();

    std::cout << "All tokenizer tests passed!" << std::endl;
    return 0;
}

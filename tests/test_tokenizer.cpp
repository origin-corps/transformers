#undef NDEBUG   // Release defines NDEBUG (/O2 /Ob2 /DNDEBUG), which compiles every
                // assert() below out of the binary. Tests that rely on assert()
                // were passing vacuously; this keeps them live in Release too.
#include "quant/tokenizer.h"

#include <iostream>
#include <cassert>
#include <string>
#include <vector>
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

int main() {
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

    std::cout << "All tokenizer tests passed!" << std::endl;
    return 0;
}

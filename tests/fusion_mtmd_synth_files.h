// SPDX-License-Identifier: Apache-2.0
// Fusion change notice: new Fusion-authored shared synthetic-file builders
// for the fusion_mtmd CLI/media smoke tests.
//
// Builds tiny deterministic GGUF files in-test (hand-rolled v3 writer):
//   - a tiny qwen3 text model (F32 payloads, SPM vocab incl. byte tokens),
//     the same shape tests/test_fusion_mtmd_text_glue.cpp proves loadable;
//   - a tiny MLP-projector mmproj (llava graph, vision) whose output width
//     matches the text model (16);
//   - a tiny VOXTRAL audio mmproj (whisper-enc graph, audio) likewise.
// These are SYNTHETIC weights only: they prove the public load/encode/
// decode paths end-to-end, never real publisher weights.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

namespace fusion_mtmd_synth {

inline void put_u32(std::vector<uint8_t> & out, uint32_t v) {
    for (int i = 0; i < 4; ++i) out.push_back((uint8_t) ((v >> (8 * i)) & 0xff));
}
inline void put_u64(std::vector<uint8_t> & out, uint64_t v) {
    for (int i = 0; i < 8; ++i) out.push_back((uint8_t) ((v >> (8 * i)) & 0xff));
}
inline void put_i32(std::vector<uint8_t> & out, int32_t v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    put_u32(out, u);
}
inline void put_f32(std::vector<uint8_t> & out, float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    put_u32(out, u);
}
inline void put_str(std::vector<uint8_t> & out, const std::string & s) {
    put_u64(out, (uint64_t) s.size());
    out.insert(out.end(), s.begin(), s.end());
}
inline void put_bool(std::vector<uint8_t> & out, bool v) { out.push_back(v ? 1 : 0); }

enum : uint32_t { WT_U32 = 4, WT_I32 = 5, WT_F32 = 6, WT_BOOL = 7, WT_STR = 8, WT_ARR = 9 };

inline void kv_u32(std::vector<uint8_t> & out, const std::string & k, uint32_t v) {
    put_str(out, k); put_u32(out, WT_U32); put_u32(out, v);
}
inline void kv_i32(std::vector<uint8_t> & out, const std::string & k, int32_t v) {
    put_str(out, k); put_u32(out, WT_I32); put_i32(out, v);
}
inline void kv_f32(std::vector<uint8_t> & out, const std::string & k, float v) {
    put_str(out, k); put_u32(out, WT_F32); put_f32(out, v);
}
inline void kv_bool(std::vector<uint8_t> & out, const std::string & k, bool v) {
    put_str(out, k); put_u32(out, WT_BOOL); put_bool(out, v);
}
inline void kv_str(std::vector<uint8_t> & out, const std::string & k, const std::string & v) {
    put_str(out, k); put_u32(out, WT_STR); put_str(out, v);
}
inline void kv_str_arr(std::vector<uint8_t> & out, const std::string & k, const std::vector<std::string> & v) {
    put_str(out, k); put_u32(out, WT_ARR); put_u32(out, WT_STR); put_u64(out, (uint64_t) v.size());
    for (const auto & s : v) put_str(out, s);
}
inline void kv_f32_arr(std::vector<uint8_t> & out, const std::string & k, const std::vector<float> & v) {
    put_str(out, k); put_u32(out, WT_ARR); put_u32(out, WT_F32); put_u64(out, (uint64_t) v.size());
    for (float f : v) put_f32(out, f);
}
inline void kv_i32_arr(std::vector<uint8_t> & out, const std::string & k, const std::vector<int32_t> & v) {
    put_str(out, k); put_u32(out, WT_ARR); put_u32(out, WT_I32); put_u64(out, (uint64_t) v.size());
    for (int32_t f : v) put_i32(out, f);
}

struct XorShift {
    uint64_t s;
    float next(float scale) {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        const double u = (double) (s % 2000001ull) / 1000000.0 - 1.0;
        return (float) (u * scale);
    }
};

struct TensorSpec {
    std::string name;
    std::vector<int64_t> dims; // GGUF wire order (ne[0] first)
    std::vector<float> data;
};

// Deterministic fill: norm weights are ~1, everything else small random.
inline TensorSpec make_tensor(const std::string & name, std::vector<int64_t> dims, uint64_t seed, bool is_norm_w = false) {
    TensorSpec t;
    t.name = name;
    t.dims = std::move(dims);
    int64_t n = 1;
    for (int64_t d : t.dims) n *= d;
    t.data.resize((size_t) n);
    XorShift rng{seed ? seed : 1};
    const float scale = is_norm_w ? 0.01f : 0.05f;
    for (int64_t i = 0; i < n; ++i) {
        t.data[(size_t) i] = (is_norm_w ? 1.0f : 0.0f) + rng.next(scale);
    }
    return t;
}

// Serialize tensors + prebuilt kv blob as a GGUF v3 file (32-byte aligned).
inline bool write_gguf(const std::string & path, const std::vector<uint8_t> & kv, uint64_t n_kv,
                       const std::vector<TensorSpec> & tensors) {
    std::vector<uint8_t> out;
    out.insert(out.end(), {'G', 'G', 'U', 'F'});
    put_u32(out, 3);
    put_u64(out, (uint64_t) tensors.size());
    put_u64(out, n_kv);
    out.insert(out.end(), kv.begin(), kv.end());

    auto align32 = [](uint64_t v) { return (v + 31) / 32 * 32; };
    std::vector<uint64_t> offsets;
    uint64_t offset = 0;
    for (const auto & t : tensors) {
        offset = align32(offset);
        offsets.push_back(offset);
        offset += (uint64_t) t.data.size() * 4;
    }
    for (size_t i = 0; i < tensors.size(); ++i) {
        put_str(out, tensors[i].name);
        put_u32(out, (uint32_t) tensors[i].dims.size());
        for (int64_t d : tensors[i].dims) put_u64(out, (uint64_t) d);
        put_u32(out, 0); // F32
        put_u64(out, offsets[i]);
    }
    while (out.size() % 32 != 0) out.push_back(0);
    uint64_t payload_at = 0;
    for (size_t i = 0; i < tensors.size(); ++i) {
        while (payload_at < offsets[i]) {
            out.push_back(0);
            ++payload_at;
        }
        for (float f : tensors[i].data) {
            uint32_t u = 0;
            std::memcpy(&u, &f, 4);
            for (int b = 0; b < 4; ++b) out.push_back((uint8_t) ((u >> (8 * b)) & 0xff));
            ++payload_at;
        }
    }
    std::ofstream fout(path, std::ios::binary | std::ios::trunc);
    if (!fout) {
        return false;
    }
    fout.write(reinterpret_cast<const char *>(out.data()), (std::streamsize) out.size());
    return fout.good();
}

// Tiny text model: qwen3 arch, embd 16, 1 layer, vocab 264, F32 payloads.
inline bool build_tiny_text_gguf(const std::string & path) {
    const int64_t E = 16, V = 264, FF = 32, HD = 4, NH = 4, NHKV = 2;
    const int64_t GQA = HD * NHKV;
    std::vector<TensorSpec> tensors;
    uint64_t seed = 0x1000;
    auto add = [&](const std::string & name, std::vector<int64_t> dims, bool norm_w = false) {
        tensors.push_back(make_tensor(name, std::move(dims), seed += 0x111, norm_w));
    };
    add("token_embd.weight", {E, V});
    add("output_norm.weight", {E}, true);
    add("output.weight", {E, V});
    const std::string p = "blk.0.";
    add(p + "attn_norm.weight", {E}, true);
    add(p + "attn_q.weight", {E, HD * NH});
    add(p + "attn_k.weight", {E, GQA});
    add(p + "attn_v.weight", {E, GQA});
    add(p + "attn_output.weight", {HD * NH, E});
    add(p + "attn_k_norm.weight", {HD}, true);
    add(p + "attn_q_norm.weight", {HD}, true);
    add(p + "ffn_norm.weight", {E}, true);
    add(p + "ffn_gate.weight", {E, FF});
    add(p + "ffn_down.weight", {FF, E});
    add(p + "ffn_up.weight", {E, FF});

    std::vector<uint8_t> kv;
    kv_u32(kv, "qwen3.context_length", 512);
    kv_u32(kv, "qwen3.embedding_length", (uint32_t) E);
    kv_u32(kv, "qwen3.block_count", 1);
    kv_u32(kv, "qwen3.feed_forward_length", (uint32_t) FF);
    kv_u32(kv, "qwen3.attention.head_count", (uint32_t) NH);
    kv_u32(kv, "qwen3.attention.head_count_kv", (uint32_t) NHKV);
    kv_u32(kv, "qwen3.attention.key_length", (uint32_t) HD);
    kv_u32(kv, "qwen3.attention.value_length", (uint32_t) HD);
    kv_u32(kv, "qwen3.rope.dimension_count", (uint32_t) HD);
    kv_f32(kv, "qwen3.rope.freq_base", 10000.0f);
    kv_f32(kv, "qwen3.attention.layer_norm_rms_epsilon", 1e-5f);
    kv_u32(kv, "qwen3.vocab_size", (uint32_t) V);
    kv_str(kv, "general.architecture", "qwen3");
    kv_str(kv, "tokenizer.ggml.model", "llama");
    const std::string sp = "\xE2\x96\x81";
    std::vector<std::string> tok_texts = {"<unk>", "<s>", "</s>", sp + "hello", sp + "world",
                                          "hello", "!", sp + "foo"};
    std::vector<float> tok_scores = {0.0f, -1.0f, -1.0f, -2.0f, -2.1f, -3.0f, -3.0f, -2.5f};
    std::vector<int32_t> tok_types = {1, 4, 4, 3, 3, 3, 3, 3};
    {
        const char * hex = "0123456789ABCDEF";
        for (int b = 0; b < 256; ++b) {
            std::string t = "<0x";
            t += hex[(b >> 4) & 0xf];
            t += hex[b & 0xf];
            t += ">";
            tok_texts.push_back(t);
            tok_scores.push_back(-20.0f);
            tok_types.push_back(6);
        }
    }
    kv_str_arr(kv, "tokenizer.ggml.tokens", tok_texts);
    kv_f32_arr(kv, "tokenizer.ggml.scores", tok_scores);
    kv_i32_arr(kv, "tokenizer.ggml.token_type", tok_types);
    kv_i32(kv, "tokenizer.ggml.bos_token_id", 1);
    kv_i32(kv, "tokenizer.ggml.eos_token_id", 2);
    kv_i32(kv, "tokenizer.ggml.unknown_token_id", 0);
    kv_bool(kv, "tokenizer.ggml.add_bos_token", true);
    kv_bool(kv, "tokenizer.ggml.add_eos_token", false);
    kv_bool(kv, "tokenizer.ggml.add_space_prefix", true);
    const uint64_t n_kv = 23;
    return write_gguf(path, kv, n_kv, tensors);
}

inline void add_dense_vit_layer(std::vector<TensorSpec> & tensors, const std::string & prefix, int il,
                                int64_t embd, int64_t ff, uint64_t & seed, bool qkv_bias) {
    const std::string base = prefix + ".blk." + std::to_string(il) + ".";
    auto add = [&](const std::string & suffix, std::vector<int64_t> dims, bool norm_w = false) {
        tensors.push_back(make_tensor(base + suffix, std::move(dims), seed += 0x9e37, norm_w));
    };
    add("ln1.weight", {embd}, true);
    add("ln1.bias", {embd});
    add("attn_q.weight", {embd, embd});
    if (qkv_bias) add("attn_q.bias", {embd});
    add("attn_k.weight", {embd, embd});
    if (qkv_bias) add("attn_k.bias", {embd});
    add("attn_v.weight", {embd, embd});
    if (qkv_bias) add("attn_v.bias", {embd});
    add("attn_out.weight", {embd, embd});
    add("attn_out.bias", {embd});
    add("ln2.weight", {embd}, true);
    add("ln2.bias", {embd});
    add("ffn_up.weight", {embd, ff});
    add("ffn_up.bias", {ff});
    add("ffn_down.weight", {ff, embd});
    add("ffn_down.bias", {embd});
}

// Tiny MLP (llava-graph) vision mmproj: embd 32, ff 64, patch 16, output 16.
// block_count=2: the llava graph runs layers [0, n_layer-1), both are loaded.
inline bool build_tiny_mlp_mmproj(const std::string & path) {
    const int64_t E = 32, FF = 64, TEXT = 16, PATCH = 16;
    std::vector<TensorSpec> tensors;
    uint64_t seed = 0x2000;
    auto add = [&](const std::string & name, std::vector<int64_t> dims, bool norm_w = false) {
        tensors.push_back(make_tensor(name, std::move(dims), seed += 0x77, norm_w));
    };
    add("v.patch_embd.weight", {PATCH, PATCH, 3, E});
    // generous row count: preprocessed patch counts vary by image size
    // (tensor-name prefix is "v" for vision, "a" for audio in the loader)
    add("v.position_embd.weight", {E, 4096});
    for (int il = 0; il < 2; ++il) {
        add_dense_vit_layer(tensors, "v", il, E, FF, seed, false);
    }
    add("mm.0.weight", {E, FF});
    add("mm.0.bias", {FF});
    add("mm.2.weight", {FF, TEXT});
    add("mm.2.bias", {TEXT});

    std::vector<uint8_t> kv;
    uint64_t n_kv = 0;
    auto K = [&](auto && fn) { fn(); ++n_kv; };
    K([&] { kv_str(kv, "general.name", "synthetic-mlp-mmproj"); });
    K([&] { kv_str(kv, "general.description", "tiny synthetic MLP projector for fusion_mtmd smoke tests"); });
    K([&] { kv_bool(kv, "clip.has_vision_encoder", true); });
    K([&] { kv_str(kv, "clip.projector_type", "mlp"); });
    K([&] { kv_u32(kv, "clip.vision.embedding_length", (uint32_t) E); });
    K([&] { kv_u32(kv, "clip.vision.feed_forward_length", (uint32_t) FF); });
    K([&] { kv_u32(kv, "clip.vision.block_count", 2); });
    K([&] { kv_u32(kv, "clip.vision.projection_dim", (uint32_t) TEXT); });
    K([&] { kv_u32(kv, "clip.vision.attention.head_count", 4); });
    K([&] { kv_f32(kv, "clip.vision.attention.layer_norm_epsilon", 1e-6f); });
    K([&] { kv_u32(kv, "clip.vision.image_size", 64); });
    K([&] { kv_u32(kv, "clip.vision.patch_size", (uint32_t) PATCH); });
    K([&] { kv_f32_arr(kv, "clip.vision.image_mean", {0.0f, 0.0f, 0.0f}); });
    K([&] { kv_f32_arr(kv, "clip.vision.image_std", {1.0f, 1.0f, 1.0f}); });
    K([&] { kv_bool(kv, "clip.use_gelu", true); });
    return write_gguf(path, kv, n_kv, tensors);
}

// Tiny VOXTRAL audio mmproj: embd 32, ff 64, mel 8, stack 2, output 16.
// Mirrors tests/test_fusion_mtmd_runtime_verify.cpp's VOXTRAL case shapes
// (q/v biases present, k bias absent: the whisper graph asserts that).
inline bool build_tiny_voxtral_mmproj(const std::string & path) {
    const int64_t E = 32, FF = 64, TEXT = 16, MEL = 8;
    std::vector<TensorSpec> tensors;
    uint64_t seed = 0x3000;
    auto add = [&](const std::string & name, std::vector<int64_t> dims, bool norm_w = false) {
        tensors.push_back(make_tensor(name, std::move(dims), seed += 0x55, norm_w));
    };
    add("a.conv1d.1.weight", {3, MEL, E});
    add("a.conv1d.1.bias", {1, E});
    add("a.conv1d.2.weight", {3, E, E});
    add("a.conv1d.2.bias", {1, E});
    // generous row count: the loader warmup encodes a 3000-frame dummy
    // audio image, so position rows must cover (3000+1)/2 conv positions
    add("a.position_embd.weight", {E, 4096});
    {
        const std::string base = "a.blk.0.";
        auto ladd = [&](const std::string & suffix, std::vector<int64_t> dims, bool norm_w = false) {
            tensors.push_back(make_tensor(base + suffix, std::move(dims), seed += 0x99, norm_w));
        };
        ladd("ln1.weight", {E}, true);
        ladd("ln1.bias", {E});
        ladd("attn_q.weight", {E, E});
        ladd("attn_q.bias", {E});
        ladd("attn_k.weight", {E, E});
        ladd("attn_v.weight", {E, E});
        ladd("attn_v.bias", {E});
        ladd("attn_out.weight", {E, E});
        ladd("attn_out.bias", {E});
        ladd("ln2.weight", {E}, true);
        ladd("ln2.bias", {E});
        ladd("ffn_up.weight", {E, FF});
        ladd("ffn_down.weight", {FF, E});
    }
    add("mm.a.mlp.1.weight", {E * 2, FF});
    add("mm.a.mlp.2.weight", {FF, TEXT});

    std::vector<uint8_t> kv;
    uint64_t n_kv = 0;
    auto K = [&](auto && fn) { fn(); ++n_kv; };
    K([&] { kv_str(kv, "general.name", "synthetic-voxtral-mmproj"); });
    K([&] { kv_str(kv, "general.description", "tiny synthetic VOXTRAL projector for fusion_mtmd smoke tests"); });
    K([&] { kv_bool(kv, "clip.has_audio_encoder", true); });
    K([&] { kv_str(kv, "clip.audio.projector_type", "voxtral"); });
    K([&] { kv_u32(kv, "clip.audio.embedding_length", (uint32_t) E); });
    K([&] { kv_u32(kv, "clip.audio.feed_forward_length", (uint32_t) FF); });
    K([&] { kv_u32(kv, "clip.audio.block_count", 1); });
    K([&] { kv_u32(kv, "clip.audio.projection_dim", (uint32_t) TEXT); });
    K([&] { kv_u32(kv, "clip.audio.attention.head_count", 4); });
    K([&] { kv_f32(kv, "clip.audio.attention.layer_norm_epsilon", 1e-6f); });
    K([&] { kv_u32(kv, "clip.audio.num_mel_bins", (uint32_t) MEL); });
    K([&] { kv_u32(kv, "clip.audio.projector.stack_factor", 2); });
    return write_gguf(path, kv, n_kv, tensors);
}

inline void put_u16(std::vector<uint8_t> & b, size_t off, uint16_t v) {
    b[off] = (uint8_t) (v & 0xff);
    b[off + 1] = (uint8_t) ((v >> 8) & 0xff);
}
inline void put_u32_at(std::vector<uint8_t> & b, size_t off, uint32_t v) {
    for (int i = 0; i < 4; ++i) b[off + (size_t) i] = (uint8_t) ((v >> (8 * i)) & 0xff);
}
inline void put_i32_at(std::vector<uint8_t> & b, size_t off, int32_t v) {
    put_u32_at(b, off, (uint32_t) v);
}

// Minimal 24-bit uncompressed BMP, deterministic gradient pattern.
inline std::vector<uint8_t> make_bmp(int32_t w, int32_t h) {
    const uint32_t row = ((uint32_t) w * 3u + 3u) & ~3u;
    const uint32_t pixels = row * (uint32_t) h;
    std::vector<uint8_t> b(54 + pixels, 0);
    b[0] = 'B'; b[1] = 'M';
    put_u32_at(b, 2, (uint32_t) b.size());
    put_u32_at(b, 10, 54);
    put_u32_at(b, 14, 40);
    put_i32_at(b, 18, w);
    put_i32_at(b, 22, h);
    put_u16(b, 26, 1);
    put_u16(b, 28, 24);
    put_u32_at(b, 30, 0);
    put_u32_at(b, 34, pixels);
    put_i32_at(b, 38, 2835);
    put_i32_at(b, 42, 2835);
    for (int32_t y = 0; y < h; y++) {
        for (int32_t x = 0; x < w; x++) {
            const size_t o = 54 + (size_t) y * row + (size_t) x * 3;
            b[o + 0] = (uint8_t) ((x * 37 + y * 11) & 0xff);
            b[o + 1] = (uint8_t) ((x * 13 + y * 53) & 0xff);
            b[o + 2] = (uint8_t) ((x * 71 + y * 7) & 0xff);
        }
    }
    return b;
}

// Minimal PCM16 mono WAV: sine sweep at the given sample rate.
inline std::vector<uint8_t> make_wav(uint32_t rate, uint32_t n_samples) {
    const uint32_t data_bytes = n_samples * 2;
    std::vector<uint8_t> b(44 + data_bytes, 0);
    std::memcpy(b.data() + 0, "RIFF", 4);
    put_u32_at(b, 4, 36 + data_bytes);
    std::memcpy(b.data() + 8, "WAVE", 4);
    std::memcpy(b.data() + 12, "fmt ", 4);
    put_u32_at(b, 16, 16);
    put_u16(b, 20, 1);
    put_u16(b, 22, 1);
    put_u32_at(b, 24, rate);
    put_u32_at(b, 28, rate * 2);
    put_u16(b, 32, 2);
    put_u16(b, 34, 16);
    std::memcpy(b.data() + 36, "data", 4);
    put_u32_at(b, 40, data_bytes);
    for (uint32_t i = 0; i < n_samples; i++) {
        const int16_t v = (int16_t) std::lround(12000.0 * std::sin((double) i * 0.05));
        put_u16(b, 44 + (size_t) i * 2, (uint16_t) v);
    }
    return b;
}

inline bool write_bytes(const std::string & path, const std::vector<uint8_t> & bytes) {
    std::ofstream fout(path, std::ios::binary | std::ios::trunc);
    if (!fout) {
        return false;
    }
    fout.write(reinterpret_cast<const char *>(bytes.data()), (std::streamsize) bytes.size());
    return fout.good();
}

} // namespace fusion_mtmd_synth

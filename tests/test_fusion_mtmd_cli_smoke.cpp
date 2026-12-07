// SPDX-License-Identifier: Apache-2.0
// Fusion change notice: new Fusion-authored end-to-end smoke test for the
// fusion_mtmd_cli generation loop (src/fusion_mtmd/fusion_mtmd_cli.cpp).
//
// Everything here uses SYNTHETIC weights built in-test (see
// tests/fusion_mtmd_synth_files.h): a tiny F32 qwen3 text GGUF and a tiny
// MLP-projector mmproj whose output width matches the text model, plus a
// generated 64x64 BMP. No real weights are involved or claimed.
//
// Proof points:
//   - in-process public path identical to the CLI's: bitmap from file ->
//     tokenize_from_parts -> encode_chunk (finite, bitwise deterministic
//     across two encodes) -> helper_eval_chunks -> greedy logits step;
//   - the real fusion_mtmd_cli binary, run twice as a subprocess with
//     -m <tiny text> --mmproj <tiny mmproj> --image <bmp> -p hello -n 4,
//     exits 0 both times and produces byte-identical stdout (the greedy
//     loop on fixed synthetic weights is deterministic).

#include "fusion_mtmd_synth_files.h"

#include "quant/fusion_mtmd.h"
#include "quant/fusion_mtmd_helper.h"
#include "quant/fusion_mtmd_text.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

int g_failures = 0;
int g_checks = 0;

void check(bool ok, const char * what) {
    g_checks++;
    std::printf("  [%s] %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) {
        g_failures++;
    }
}

bool all_finite(const float * data, size_t n) {
    for (size_t i = 0; i < n; i++) {
        if (!std::isfinite(data[i])) {
            return false;
        }
    }
    return true;
}

std::string read_file_text(const std::string & path) {
    std::ifstream fin(path, std::ios::binary);
    if (!fin) {
        return {};
    }
    return std::string(std::istreambuf_iterator<char>(fin), std::istreambuf_iterator<char>());
}

std::string quote(const std::string & path) {
    // Quote only when needed: cmd.exe strips the outer quotes of a
    // system() command that starts with a quoted path, which would
    // corrupt the command line (the classic cmd quote-stripping trap).
    if (path.find_first_of(" \t\"") == std::string::npos) {
        return path;
    }
    return "\"" + path + "\"";
}

} // namespace

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("fusion_mtmd_cli synthetic smoke (SYNTHETIC weights only)\n");

    namespace fs = std::filesystem;
    const fs::path exe_dir = fs::absolute(argv[0]).parent_path();
#ifdef _WIN32
    const std::string cli_name = "fusion_mtmd_cli.exe";
#else
    const std::string cli_name = "fusion_mtmd_cli";
#endif
    const fs::path cli_path = exe_dir / cli_name;

    const fs::path work = fs::temp_directory_path() / "fusion_mtmd_cli_smoke";
    std::error_code ec;
    fs::remove_all(work, ec);
    fs::create_directories(work, ec);
    check(!ec, "temp work directory created");

    const std::string text_path = (work / "tiny-text.gguf").string();
    const std::string mmproj_path = (work / "tiny-mlp-mmproj.gguf").string();
    const std::string bmp_path = (work / "tiny.bmp").string();
    check(fusion_mtmd_synth::build_tiny_text_gguf(text_path), "tiny text GGUF written");
    check(fusion_mtmd_synth::build_tiny_mlp_mmproj(mmproj_path), "tiny MLP mmproj GGUF written");
    check(fusion_mtmd_synth::write_bytes(bmp_path, fusion_mtmd_synth::make_bmp(64, 64)), "tiny BMP written");

    fusion_mtmd_helper_log_set(nullptr, nullptr);
    quant_tensor_backend_load_all();

    // ---- in-process: load + tokenize + encode (the CLI's own path) ----
    fusion_mtmd_text_model_ptr text_model(
        fusion_mtmd_text_model_load_from_file(text_path.c_str(), fusion_mtmd_text_model_default_params()));
    check(text_model != nullptr, "tiny text model loads through fusion_mtmd_text glue");
    if (!text_model) {
        std::printf("FUSION_MTMD_CLI_SMOKE_FAIL (text load)\n");
        return 1;
    }
    auto cparams = fusion_mtmd_text_context_default_params();
    cparams.n_threads = 1;
    cparams.n_threads_batch = 1;
    fusion_mtmd_text_context_ptr lctx(fusion_mtmd_text_init_from_model(text_model.get(), cparams));
    check(lctx != nullptr, "tiny text context initializes");

    auto mparams = fusion_mtmd_context_params_default();
    mparams.use_gpu = false;
    mparams.n_threads = 1;
    fusion_mtmd_context * ctx = fusion_mtmd_init_from_file(mmproj_path.c_str(), text_model.get(), mparams);
    check(ctx != nullptr, "tiny synthetic MLP mmproj loads (fusion_mtmd_init_from_file)");
    if (!ctx) {
        std::printf("FUSION_MTMD_CLI_SMOKE_FAIL (mmproj load)\n");
        return 1;
    }
    check(fusion_mtmd_support_vision(ctx), "synthetic mmproj supports vision");

    const auto opt = fusion_mtmd_helper_init_opt_default();
    auto bmp_res = fusion_mtmd_helper_bitmap_init_from_file(ctx, bmp_path.c_str(), false, opt);
    check(bmp_res.bitmap != nullptr, "BMP decoded to bitmap through helper (stb_image)");
    if (!bmp_res.bitmap) {
        fusion_mtmd_free(ctx);
        std::printf("FUSION_MTMD_CLI_SMOKE_FAIL (bitmap)\n");
        return 1;
    }
    fusion_mtmd::bitmap_ptr bmp_guard(bmp_res.bitmap);

    // tokenize: prompt text part + image part (same assembly the CLI uses
    // when the prompt carries no media marker)
    fusion_mtmd_input_text prompt{"hello", 5, true, true};
    fusion_mtmd_input_part part_text{&prompt, nullptr};
    fusion_mtmd_input_part part_bmp{nullptr, bmp_guard.get()};
    const fusion_mtmd_input_part * parts[] = {&part_text, &part_bmp};
    fusion_mtmd::input_chunks_ptr chunks(fusion_mtmd_input_chunks_init());
    const int32_t tok_res = fusion_mtmd_tokenize_from_parts(ctx, chunks.get(), parts, 2, true);
    check(tok_res == 0, "tokenize_from_parts succeeds for text+image");
    size_t n_chunks = fusion_mtmd_input_chunks_size(chunks.get());
    check(n_chunks >= 2, "prompt produced text + media chunks");
    const size_t n_tokens = fusion_mtmd_helper_get_n_tokens(chunks.get());
    std::printf("  chunks=%zu tokens=%zu\n", n_chunks, n_tokens);
    check(n_tokens > 0, "chunk token count is positive");

    // encode the media chunk twice: finite + bitwise deterministic
    const fusion_mtmd_input_chunk * media_chunk = nullptr;
    for (size_t i = 0; i < n_chunks; i++) {
        const auto * c = fusion_mtmd_input_chunks_get(chunks.get(), i);
        if (fusion_mtmd_input_chunk_get_type(c) == FUSION_MTMD_INPUT_CHUNK_TYPE_IMAGE) {
            media_chunk = c;
            break;
        }
    }
    check(media_chunk != nullptr, "an image chunk exists");
    std::vector<float> embd1;
    std::vector<float> embd2;
    if (media_chunk) {
        const size_t n_tok = fusion_mtmd_input_chunk_get_n_tokens(media_chunk);
        const size_t n_embd = (size_t) fusion_mtmd_text_model_n_embd_inp(text_model.get());
        check(fusion_mtmd_encode_chunk(ctx, media_chunk) == 0, "encode_chunk pass 1 succeeds");
        float * out1 = fusion_mtmd_get_output_embd(ctx);
        check(out1 != nullptr, "output embeddings available after encode");
        if (out1) {
            embd1.assign(out1, out1 + n_tok * n_embd);
        }
        check(fusion_mtmd_encode_chunk(ctx, media_chunk) == 0, "encode_chunk pass 2 succeeds");
        float * out2 = fusion_mtmd_get_output_embd(ctx);
        if (out2) {
            embd2.assign(out2, out2 + n_tok * n_embd);
        }
        check(!embd1.empty() && all_finite(embd1.data(), embd1.size()), "media embeddings are finite");
        check(embd1 == embd2, "repeat encode is bitwise deterministic");
    }

    // full eval through the helper the CLI uses, then one greedy step
    fusion_mtmd_text_pos n_past = 0;
    const int32_t eval_res = fusion_mtmd_helper_eval_chunks(ctx, lctx.get(), chunks.get(), 0, 0, 512, true, &n_past);
    check(eval_res == 0, "helper_eval_chunks (encode+decode) succeeds");
    check(n_past > 0, "positions advanced after chunk eval");
    const fusion_mtmd_text_vocab * vocab = fusion_mtmd_text_model_get_vocab(text_model.get());
    const int32_t n_vocab = fusion_mtmd_text_vocab_n_tokens(vocab);
    float * logits = fusion_mtmd_text_get_logits_ith(lctx.get(), -1);
    check(logits != nullptr && all_finite(logits, (size_t) n_vocab), "post-eval logits are finite (greedy argmax available)");
    fusion_mtmd_free(ctx);

    // ---- subprocess: the real fusion_mtmd_cli binary, twice ----
    check(fs::exists(cli_path), "fusion_mtmd_cli binary exists next to the test");
    std::string out1_path = (work / "cli-out1.txt").string();
    std::string out2_path = (work / "cli-out2.txt").string();
    auto run_cli = [&](const std::string & out_path) {
        const std::string cmd = quote(cli_path.string()) + " -m " + quote(text_path) +
                                " --mmproj " + quote(mmproj_path) +
                                " --image " + quote(bmp_path) +
                                " -p \"hello\" -n 4 -t 1 --no-mmproj-offload > " + quote(out_path) + " 2> " +
                                quote((work / "cli-stderr.txt").string());
        const int rc = std::system(cmd.c_str());
#ifdef _WIN32
        return rc == 0;
#else
        return rc == 0;
#endif
    };
    check(run_cli(out1_path), "fusion_mtmd_cli run 1 exits 0 (full generation loop)");
    // second run overwrites stderr capture; stdout compared below
    check(run_cli(out2_path), "fusion_mtmd_cli run 2 exits 0");
    const std::string stdout1 = read_file_text(out1_path);
    const std::string stdout2 = read_file_text(out2_path);
    std::printf("  cli stdout run1 (%zu bytes): %s\n", stdout1.size(), stdout1.c_str());
    check(!stdout1.empty(), "CLI produced generated output on stdout");
    check(stdout1 == stdout2, "CLI output is deterministic across runs");

    if (g_failures) {
        std::printf("  (work dir kept for debugging: %s)\n", work.string().c_str());
    } else {
        fs::remove_all(work, ec);
    }
    std::printf("summary: %d checks, %d failures\n", g_checks, g_failures);
    if (g_failures) {
        std::printf("FUSION_MTMD_CLI_SMOKE_FAIL\n");
        return 1;
    }
    std::printf("FUSION_MTMD_CLI_SMOKE_OK\n");
    return 0;
}

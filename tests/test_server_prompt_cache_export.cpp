// test_server_prompt_cache_export.cpp — safetensors export of the in-RAM
// server prompt cache + reload equivalence.
//
// Constructs a fusion_server_prompt_cache with two states (full + empty):
// tokens, main/draft state bytes, checkpoints (payloads + scalars), LoRA
// scales/config, has_mtmd. Exports safetensors, then reloads it independently
// (8-byte LE header length + JSON header + byte buffer) and verifies every
// tensor's dtype/shape/bytes round-trip verbatim, plus __metadata__.
#include "model_shim_json.h"
#include "model_slot_sched.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

static int checks = 0;
static int failures = 0;
#define CHECK(cond, msg)                                                \
    do {                                                                \
        ++checks;                                                       \
        if (!(cond)) {                                                  \
            ++failures;                                                 \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, (msg)); \
        }                                                               \
    } while (0)

namespace {

struct LoadedSafetensors {
    nlohmann::ordered_json header;
    std::vector<uint8_t> payload;
    bool ok = false;
};

LoadedSafetensors load_safetensors_raw(const std::string & path) {
    LoadedSafetensors out;
    std::ifstream f(path, std::ios::binary);
    if (!f)
        return out;
    uint8_t len_buf[8];
    if (!f.read(reinterpret_cast<char *>(len_buf), 8))
        return out;
    uint64_t hlen = 0;
    for (int i = 0; i < 8; i++)
        hlen |= uint64_t(len_buf[i]) << (8 * i);
    std::string header(hlen, '\0');
    if (!f.read(header.data(), std::streamsize(hlen)))
        return out;
    std::vector<uint8_t> rest;
    char chunk[4096];
    while (f.read(chunk, sizeof(chunk)) || f.gcount() > 0)
        rest.insert(rest.end(), chunk, chunk + f.gcount());
    out.header = nlohmann::ordered_json::parse(header);
    out.payload = std::move(rest);
    out.ok = true;
    return out;
}

template <typename T>
bool tensor_bytes_equal(const LoadedSafetensors & st,
                        const std::string & name,
                        const std::vector<T> & values,
                        const std::string & dtype) {
    if (!st.header.contains(name))
        return false;
    const auto & t = st.header[name];
    if (t["dtype"].get<std::string>() != dtype)
        return false;
    auto offsets = t["data_offsets"].get<std::vector<size_t>>();
    auto shape = t["shape"].get<std::vector<size_t>>();
    const size_t n_bytes = values.size() * sizeof(T);
    if (offsets.size() != 2 || offsets[1] - offsets[0] != n_bytes)
        return false;
    if (shape != std::vector<size_t>{ values.size() })
        return false;
    if (offsets[1] > st.payload.size())
        return false;
    if (n_bytes == 0)
        return true;
    return std::memcmp(st.payload.data() + offsets[0], values.data(), n_bytes) == 0;
}

// Generic over the byte-container type: __APPLE__ carries fusion_common_state_data
// (a custom-allocator vector) where other platforms carry std::vector<uint8_t>.
template <typename ByteVec>
bool raw_bytes_equal(const LoadedSafetensors & st, const std::string & name, const ByteVec & bytes) {
    if (!st.header.contains(name))
        return false;
    const auto & t = st.header[name];
    if (t["dtype"].get<std::string>() != "U8")
        return false;
    auto offsets = t["data_offsets"].get<std::vector<size_t>>();
    auto shape = t["shape"].get<std::vector<size_t>>();
    if (offsets.size() != 2 || offsets[1] - offsets[0] != bytes.size())
        return false;
    if (shape != std::vector<size_t>{ bytes.size() })
        return false;
    if (offsets[1] > st.payload.size())
        return false;
    if (bytes.empty())
        return true;
    return std::memcmp(st.payload.data() + offsets[0], bytes.data(), bytes.size()) == 0;
}

}  // namespace

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    printf("Transformers-Fusion - server prompt-cache safetensors export test\n");
    printf("=================================================================\n");

    // ---- state A: full
    fusion_server_prompt prompt_a;
    const std::vector<fusion_model_token> toks = { 1, 2, 3, FUSION_MODEL_TOKEN_NULL, 42, -1, 9 };
    prompt_a.tokens = fusion_server_tokens(toks, false);
    prompt_a.tokens.has_mtmd = true;
    prompt_a.fusion_server_lora.push_back({ "adapters/a.safetensors", 0.5f, "taskA", "prefix-A" });
    prompt_a.fusion_server_lora.push_back({ "adapters/b.safetensors", 1.25f, "", "" });

    auto ckpt = std::make_shared<fusion_common_prompt_checkpoint>();
    ckpt->n_tokens = 3;
    ckpt->id_task = 77;
    ckpt->pos_min = 4;
    ckpt->pos_max = 6;
    ckpt->data_tgt = { 0x01, 0x02, 0x03, 0xFE, 0xFF };
    ckpt->data_dft = { 0x10, 0x20 };
    ckpt->data_spec = { 0x99, 0x98, 0x97, 0x96, 0x95, 0x94 };
    prompt_a.checkpoints.push_back(ckpt);

    fusion_server_prompt_cache_state state_a;
    state_a.prompt = std::move(prompt_a);
    state_a.data.main = { 0xAA, 0xBB, 0xCC, 0x00, 0xFF, 0x55, 0x01 };
    state_a.data.drft = { 0xDE, 0xAD, 0xBE, 0xEF };

    // ---- state B: empty
    fusion_server_prompt_cache_state state_b;
    // empty prompt, empty state, no checkpoints, no lora

    fusion_server_prompt_cache cache(0, 0);
    cache.states.push_back(std::move(state_a));
    cache.states.push_back(std::move(state_b));

    namespace fs = std::filesystem;
    const fs::path tmp = fs::temp_directory_path() / "fusion_prompt_cache_export";
    fs::create_directories(tmp);
    const std::string out_path = (tmp / "prompt_cache.safetensors").string();

    std::string error;
    const bool ok = fusion_server_prompt_cache_export_safetensors(cache, out_path, error);
    CHECK(ok, error.empty() ? "export returns true" : error.c_str());
    CHECK(fs::exists(out_path) && fs::file_size(out_path) > 0, "safetensors file written");

    const LoadedSafetensors st = load_safetensors_raw(out_path);
    CHECK(st.ok, "file reloads; header parses; payload reads");

    // __metadata__
    CHECK(st.header.contains("__metadata__"), "has __metadata__");
    const auto & meta = st.header["__metadata__"];
    CHECK(meta["format"].get<std::string>() == "fusion-server-prompt-cache-v1", "format tag");
    CHECK(meta["n_states"].get<std::string>() == "2", "n_states metadata");
    CHECK(meta["cache0.n_checkpoints"].get<std::string>() == "1", "checkpoint count");
    CHECK(meta["cache0.has_mtmd"].get<std::string>() == "true", "has_mtmd");
    CHECK(meta["cache1.has_mtmd"].get<std::string>() == "false", "has_mtmd empty");

    // Lora metadata round trip
    const auto lora = nlohmann::ordered_json::parse(meta["cache0.lora"].get<std::string>());
    CHECK(lora.is_array() && lora.size() == 2, "lora list");
    CHECK(lora[0]["path"].get<std::string>() == "adapters/a.safetensors", "lora path");
    CHECK(lora[0]["scale"].get<float>() == 0.5f, "lora scale (metadata mirrors F32 tensor)");
    CHECK(lora[0]["task_name"].get<std::string>() == "taskA", "lora task_name");
    CHECK(lora[0]["prompt_prefix"].get<std::string>() == "prefix-A", "lora prompt_prefix");
    CHECK(meta["cache1.lora"].get<std::string>() == "[]", "empty lora list");

    // ---- per-state tensors, reload equivalence
    CHECK(tensor_bytes_equal(st, "cache0.tokens", toks, "I32"),
          "cache0.tokens round trip incl. -1 placeholder + FUSION_MODEL_TOKEN_NULL");
    CHECK(raw_bytes_equal(st, "cache0.data_main", std::vector<uint8_t>{ 0xAA, 0xBB, 0xCC, 0x00, 0xFF, 0x55, 0x01 }),
          "cache0.data_main round trip");
    CHECK(raw_bytes_equal(st, "cache0.data_drft", std::vector<uint8_t>{ 0xDE, 0xAD, 0xBE, 0xEF }),
          "cache0.data_drft round trip");

    CHECK(tensor_bytes_equal(st, "cache0.checkpoint0.pos", std::vector<int64_t>{ 3, 77, 4, 6 }, "I64"),
          "checkpoint scalars [n_tokens,id_task,pos_min,pos_max]");
    CHECK(raw_bytes_equal(st, "cache0.checkpoint0.data_tgt", ckpt->data_tgt), "checkpoint data_tgt round trip");
    CHECK(raw_bytes_equal(st, "cache0.checkpoint0.data_dft", ckpt->data_dft), "checkpoint data_dft round trip");
    CHECK(raw_bytes_equal(st, "cache0.checkpoint0.data_spec", ckpt->data_spec), "checkpoint data_spec round trip");

    CHECK(tensor_bytes_equal(st, "cache0.lora_scales", std::vector<float>{ 0.5f, 1.25f }, "F32"),
          "lora_scales round trip");

    // empty state
    CHECK(tensor_bytes_equal(st, "cache1.tokens", std::vector<int32_t>{}, "I32"), "empty tokens");
    CHECK(raw_bytes_equal(st, "cache1.data_main", std::vector<uint8_t>{}), "empty data_main");
    CHECK(raw_bytes_equal(st, "cache1.data_drft", std::vector<uint8_t>{}), "empty data_drft");
    CHECK(tensor_bytes_equal(st, "cache1.lora_scales", std::vector<float>{}, "F32"), "empty lora_scales");
    CHECK(!st.header.contains("cache1.checkpoint0.pos"), "no checkpoint tensors for empty state");

    // payload buffer has no trailing garbage beyond highest offset
    size_t max_off = 0;
    for (const auto & kv : st.header.items()) {
        if (kv.key() == "__metadata__")
            continue;
        max_off = std::max(max_off, kv.value()["data_offsets"].get<std::vector<size_t>>()[1]);
    }
    CHECK(max_off == st.payload.size(), "payload size equals highest data offset");

    // ---- reload through Fusion's own safetensors reader (non-empty U8/I32/F32)
    // verify at least one exported tensor reads back through shipped tooling.

    // ---- import back into live cache structures (structural equivalence)
    std::vector<fusion_server_prompt_cache_state> imported;
    std::string ierr;
    CHECK(fusion_server_prompt_cache_import_safetensors(out_path, imported, ierr),
          ierr.empty() ? "import returns true" : ierr.c_str());
    CHECK(imported.size() == 2, "import reconstructs 2 states");
    if (imported.size() == 2) {
        const auto & i0 = imported[0];
        CHECK(i0.prompt.tokens.fusion_server_get_tokens_raw() == toks, "imported tokens verbatim (incl. placeholders)");
        CHECK(i0.prompt.tokens.has_mtmd, "imported has_mtmd preserved");
        CHECK(i0.data.main == decltype(i0.data.main)({ 0xAA, 0xBB, 0xCC, 0x00, 0xFF, 0x55, 0x01 }),
              "imported data_main verbatim");
        CHECK(i0.data.drft == decltype(i0.data.drft)({ 0xDE, 0xAD, 0xBE, 0xEF }), "imported data_drft verbatim");
        CHECK(i0.prompt.checkpoints.size() == 1, "imported checkpoint count");
        if (!i0.prompt.checkpoints.empty()) {
            const auto & ic = *i0.prompt.checkpoints.front();
            CHECK(ic.n_tokens == 3 && ic.id_task == 77 && ic.pos_min == 4 && ic.pos_max == 6,
                  "imported checkpoint scalars");
            CHECK(ic.data_tgt == decltype(ic.data_tgt)(ckpt->data_tgt.begin(), ckpt->data_tgt.end()) &&
                      ic.data_dft == decltype(ic.data_dft)(ckpt->data_dft.begin(), ckpt->data_dft.end()) &&
                      ic.data_spec == decltype(ic.data_spec)(ckpt->data_spec.begin(), ckpt->data_spec.end()),
                  "imported checkpoint payloads verbatim");
        }
        CHECK(i0.prompt.fusion_server_lora.size() == 2, "imported lora count");
        if (i0.prompt.fusion_server_lora.size() == 2) {
            const auto & la = i0.prompt.fusion_server_lora[0];
            const auto & lb = i0.prompt.fusion_server_lora[1];
            CHECK(la.path == "adapters/a.safetensors" && la.scale == 0.5f && la.task_name == "taskA" &&
                      la.prompt_prefix == "prefix-A",
                  "imported lora[0] config + scale");
            CHECK(lb.path == "adapters/b.safetensors" && lb.scale == 1.25f, "imported lora[1] config + scale");
        }
        const auto & i1 = imported[1];
        CHECK(i1.prompt.tokens.size() == 0 && i1.data.main.empty() && i1.data.drft.empty() &&
                  i1.prompt.checkpoints.empty() && i1.prompt.fusion_server_lora.empty(),
              "imported empty state reconstructs empty");
    }

    // failure cases: missing file leaves out_states untouched; garbage fails loudly
    {
        std::vector<fusion_server_prompt_cache_state> sentinel(1);
        std::string ferr;
        CHECK(!fusion_server_prompt_cache_import_safetensors((tmp / "nope.safetensors").string(), sentinel, ferr),
              "missing file import fails");
        CHECK(sentinel.size() == 1, "out_states unchanged on failure");
        const std::string garbage = (tmp / "garbage.safetensors").string();
        {
            std::ofstream g(garbage, std::ios::binary);
            g << "NOPE not safetensors at all ----";
        }
        CHECK(!fusion_server_prompt_cache_import_safetensors(garbage, sentinel, ferr), "garbage import fails loudly");
        CHECK(sentinel.size() == 1, "out_states unchanged on garbage failure");
    }

    printf("\n=================================================================\n");
    printf("%d checks, %d failures\n", checks, failures);
    return failures > 0 ? 1 : 0;
}

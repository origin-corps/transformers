// SPDX-License-Identifier: Apache-2.0
// Fusion change notice (Apache-2.0 s.4(b)): adapted from pinned upstream
// common/speculative.cpp @4f96610ea3b7f35e27e16664dd5f3ece21cde843.
// Carries the pure-logic helpers (type names/maps, n_max, synth rates,
// output limits, base-params derivation) with the pinned logic on the
// Fusion params subset. The draft GGUF type inference below is a small
// self-contained GGUF KV/tensor-name reader (the pinned code used the
// core GGUF reader, which is owned by the core slice).
// DEFERRED-CORE: the engine entry points declared in fusion_speculative.h
// (init/process/draft/accept/state, init-result carrier) are not
// implemented here; they need engine contexts owned by the core slice.

#include "fusion/common/fusion_speculative.h"

#include "adapters/model_wire.h"
#include "adapters/quant_wire.h"
#include "fusion/common/fusion_common.h"
#include "fusion/common/fusion_json.h"
#include "fusion/common/fusion_log.h"
#include "quant/quant_format.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>

static const std::map<std::string, fusion_speculative_type> fusion_speculative_type_from_name_map = {
    {"none",           FUSION_SPECULATIVE_TYPE_NONE},
    {"draft-simple",   FUSION_SPECULATIVE_TYPE_DRAFT_SIMPLE},
    {"draft-eagle3",   FUSION_SPECULATIVE_TYPE_DRAFT_EAGLE3},
    {"draft-mtp",      FUSION_SPECULATIVE_TYPE_DRAFT_MTP},
    {"draft-dflash",   FUSION_SPECULATIVE_TYPE_DRAFT_DFLASH},
    {"draft-dspark",   FUSION_SPECULATIVE_TYPE_DRAFT_DSPARK},
    {"draft-dflash2",  FUSION_SPECULATIVE_TYPE_DRAFT_DFLASH2},
    {"draft-lilicorr", FUSION_SPECULATIVE_TYPE_DRAFT_LILICORR},
    {"ngram-simple",   FUSION_SPECULATIVE_TYPE_NGRAM_SIMPLE},
    {"ngram-map-k",    FUSION_SPECULATIVE_TYPE_NGRAM_MAP_K},
    {"ngram-map-k4v",  FUSION_SPECULATIVE_TYPE_NGRAM_MAP_K4V},
    {"ngram-mod",      FUSION_SPECULATIVE_TYPE_NGRAM_MOD},
    {"ngram-cache",    FUSION_SPECULATIVE_TYPE_NGRAM_CACHE}
};

std::string fusion_speculative_type_name_str(const std::vector<fusion_speculative_type> & types) {
    std::string result;
    for (size_t i = 0; i < types.size(); i++) {
        if (i > 0) {
            result += ",";
        }
        result += fusion_speculative_type_to_str(types[i]);
    }
    return result;
}

const char * fusion_speculative_all_types_str() {
    static std::string all_types_str = []() {
        std::vector<fusion_speculative_type> types;
        types.reserve(FUSION_SPECULATIVE_TYPE_COUNT);
        for (int i = 0; i < FUSION_SPECULATIVE_TYPE_COUNT; i++) {
            types.push_back((fusion_speculative_type) i);
        }
        return fusion_speculative_type_name_str(types);
    }();
    return all_types_str.c_str();
}

std::string fusion_speculative_type_to_str(fusion_speculative_type type) {
    switch (type) {
        case FUSION_SPECULATIVE_TYPE_NONE:           return "none";
        case FUSION_SPECULATIVE_TYPE_DRAFT_SIMPLE:   return "draft-simple";
        case FUSION_SPECULATIVE_TYPE_DRAFT_EAGLE3:   return "draft-eagle3";
        case FUSION_SPECULATIVE_TYPE_DRAFT_MTP:      return "draft-mtp";
        case FUSION_SPECULATIVE_TYPE_DRAFT_DFLASH:   return "draft-dflash";
        case FUSION_SPECULATIVE_TYPE_DRAFT_DSPARK:   return "draft-dspark";
        case FUSION_SPECULATIVE_TYPE_DRAFT_DFLASH2:  return "draft-dflash2";
        case FUSION_SPECULATIVE_TYPE_DRAFT_LILICORR: return "draft-lilicorr";
        case FUSION_SPECULATIVE_TYPE_NGRAM_SIMPLE:   return "ngram-simple";
        case FUSION_SPECULATIVE_TYPE_NGRAM_MAP_K:    return "ngram-map-k";
        case FUSION_SPECULATIVE_TYPE_NGRAM_MAP_K4V:  return "ngram-map-k4v";
        case FUSION_SPECULATIVE_TYPE_NGRAM_MOD:      return "ngram-mod";
        case FUSION_SPECULATIVE_TYPE_NGRAM_CACHE:    return "ngram-cache";
        default:                                     return "unknown";
    }
}

std::vector<fusion_speculative_type> fusion_speculative_types_from_names(const std::vector<std::string> & names) {
    std::vector<fusion_speculative_type> types;
    types.reserve(names.size());
    for (const auto & name : names) {
        auto type = fusion_speculative_type_from_name_map.find(name);
        if (type != fusion_speculative_type_from_name_map.end()) {
            if (type->second == FUSION_SPECULATIVE_TYPE_NONE) {
                return std::vector<fusion_speculative_type> { FUSION_SPECULATIVE_TYPE_NONE };
            }
            types.push_back(type->second);
            continue;
        }
        throw std::invalid_argument("unknown speculative type: " + name);
    }
    return types;
}

fusion_speculative_type fusion_speculative_type_from_name(const std::string & name) {
    const auto it = fusion_speculative_type_from_name_map.find(name);
    if (it == fusion_speculative_type_from_name_map.end()) {
        return FUSION_SPECULATIVE_TYPE_COUNT;
    }
    return it->second;
}

namespace {

// Minimal GGUF header reader: magic/version/counts, key-value walk and
// tensor-info walk, enough for architecture/block_count/tensor-name
// lookups. Returns false on any malformed/truncated input.
struct gguf_reader {
    std::ifstream in;
    bool ok = false;

    bool read_exact(void * dst, size_t n) {
        return (bool) in.read((char *) dst, (std::streamsize) n);
    }
    template <typename T> bool read_val(T & v) { return read_exact(&v, sizeof(T)); }
    bool read_str(std::string & s) {
        uint64_t len = 0;
        if (!read_val(len)) { return false; }
        s.assign((size_t) len, '\0');
        return len == 0 || read_exact(s.data(), (size_t) len);
    }
    bool skip_exact(uint64_t n) {
        in.seekg((std::streamoff) n, std::ios::cur);
        return (bool) in;
    }
    // GGUF value types (subset): 0 u8, 1 i8, 2 u16, 3 i16, 4 u32, 5 i32,
    // 6 f32, 7 bool, 8 string, 9 array, 10 u64, 11 i64, 12 f64
    bool skip_value(uint32_t type) {
        switch (type) {
            case 0: case 1: case 7: return skip_exact(1);
            case 2: case 3:         return skip_exact(2);
            case 4: case 5: case 6: return skip_exact(4);
            case 10: case 11: case 12: return skip_exact(8);
            case 8: { std::string s; return read_str(s); }
            case 9: {
                uint32_t etype = 0; uint64_t n = 0;
                if (!read_val(etype) || !read_val(n)) { return false; }
                if (etype == 8) {
                    for (uint64_t i = 0; i < n; ++i) { std::string s; if (!read_str(s)) { return false; } }
                    return true;
                }
                size_t sz = 0;
                switch (etype) {
                    case 0: case 1: case 7: sz = 1; break;
                    case 2: case 3: sz = 2; break;
                    case 4: case 5: case 6: sz = 4; break;
                    case 10: case 11: case 12: sz = 8; break;
                    default: return false;
                }
                return skip_exact(sz * n);
            }
            default: return false;
        }
    }
};

} // namespace

namespace {

std::vector<fusion_speculative_type> fusion_speculative_types_from_quant(const std::string & path);

} // namespace

// Draft auto-detection (E-121 resolved): GGUF wire layout via the
// hand-rolled gguf_reader above; .quant (QUA1) drafts via the QUA1
// branch below (FQM1 envelope or QW01 wire section, shared
// spec_types_from_arch_tensors tail), so .quant twins detect
// identically to their GGUF originals. Entry point name kept for
// API compatibility.
std::vector<fusion_speculative_type> fusion_speculative_types_from_gguf(const std::string & path) {
    {
        std::ifstream sniff(path, std::ios::binary);
        char magic4[4] = {};
        if (sniff && sniff.read(magic4, 4) && std::memcmp(magic4, "QUA1", 4) == 0) {
            return fusion_speculative_types_from_quant(path);
        }
    }
    gguf_reader r;
    r.in.open(path, std::ios::binary);
    if (!r.in) {
        return {};
    }
    char magic[4] = {0, 0, 0, 0};
    uint32_t version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!r.read_exact(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0 ||
        !r.read_val(version) || !r.read_val(n_tensors) || !r.read_val(n_kv)) {
        return {};
    }
    std::string arch;
    uint32_t block_count = 0;
    bool have_block_count = false;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t type = 0;
        if (!r.read_str(key) || !r.read_val(type)) {
            return {};
        }
        if (key == "general.architecture" && type == 8) {
            if (!r.read_str(arch)) { return {}; }
        } else if (key.size() > 12 && key.compare(key.size() - 12, 12, ".block_count") == 0 && type == 4) {
            if (!r.read_val(block_count)) { return {}; }
            have_block_count = true;
        } else {
            if (!r.skip_value(type)) { return {}; }
        }
    }
    if (arch == "dflash") {
        FUSION_LOG_INF("auto-detected speculative type '%s' from the draft model metadata\n",
                       fusion_speculative_type_to_str(FUSION_SPECULATIVE_TYPE_DRAFT_DFLASH).c_str());
        return { FUSION_SPECULATIVE_TYPE_DRAFT_DFLASH };
    }
    if (arch == "eagle3") {
        FUSION_LOG_INF("auto-detected speculative type '%s' from the draft model metadata\n",
                       fusion_speculative_type_to_str(FUSION_SPECULATIVE_TYPE_DRAFT_EAGLE3).c_str());
        return { FUSION_SPECULATIVE_TYPE_DRAFT_EAGLE3 };
    }
    if (!have_block_count || block_count == 0) {
        return {};
    }
    const std::string want = "blk." + std::to_string(block_count - 1) + ".nextn.eh_proj.weight";
    for (uint64_t i = 0; i < n_tensors; ++i) {
        std::string name;
        uint32_t n_dims = 0;
        if (!r.read_str(name) || !r.read_val(n_dims)) {
            return {};
        }
        for (uint32_t d = 0; d < n_dims; ++d) {
            uint64_t dim = 0;
            if (!r.read_val(dim)) { return {}; }
        }
        uint32_t ttype = 0;
        uint64_t offset = 0;
        if (!r.read_val(ttype) || !r.read_val(offset)) {
            return {};
        }
        if (name == want) {
            return { FUSION_SPECULATIVE_TYPE_DRAFT_MTP };
        }
    }
    return {};
}

namespace {

// Shared detection tail (E-121): arch dflash/eagle3 shortcuts, else
// MTP when block_count>0 and tensor blk.{bc-1}.nextn.eh_proj.weight
// exists. GGUF, FQM1-envelope .quant and QW01 wire .quant all feed
// (arch, block_count, tensor names) here so twins detect identically.
std::vector<fusion_speculative_type> spec_types_from_arch_tensors(
        const std::string & arch, uint32_t block_count, bool have_block_count,
        const std::vector<std::string> & tensor_names) {
    if (arch == "dflash") {
        FUSION_LOG_INF("auto-detected speculative type '%s' from the draft model metadata\n",
                       fusion_speculative_type_to_str(FUSION_SPECULATIVE_TYPE_DRAFT_DFLASH).c_str());
        return { FUSION_SPECULATIVE_TYPE_DRAFT_DFLASH };
    }
    if (arch == "eagle3") {
        FUSION_LOG_INF("auto-detected speculative type '%s' from the draft model metadata\n",
                       fusion_speculative_type_to_str(FUSION_SPECULATIVE_TYPE_DRAFT_EAGLE3).c_str());
        return { FUSION_SPECULATIVE_TYPE_DRAFT_EAGLE3 };
    }
    if (!have_block_count || block_count == 0) {
        return {};
    }
    const std::string want = "blk." + std::to_string(block_count - 1) + ".nextn.eh_proj.weight";
    for (const auto & name : tensor_names) {
        if (name == want) {
            return { FUSION_SPECULATIVE_TYPE_DRAFT_MTP };
        }
    }
    return {};
}

bool json_u32(const fusion_json & obj, const std::string & key, uint32_t & out) {
    if (!obj.contains(key) || !obj.at(key).is_number()) return false;
    out = static_cast<uint32_t>(obj.at(key).get<uint64_t>());
    return true;
}

// .quant (QUA1) draft auto-detection (E-121): FQM1 envelope metadata
// (arch/block_count + QuantReader tensor names) or QW01 wire-section
// metadata (quant_wire_peek_info arch + wire block_count/tensor
// names). Bare flat .quant carrying neither section loud-fails by
// name (named error log; empty result keeps the historical
// no-detection contract of this entry point).
std::vector<fusion_speculative_type> fusion_speculative_types_from_quant(const std::string & path) {
    quant::QuantReader reader(path);
    if (!reader.valid()) {
        FUSION_LOG_ERR("fusion_speculative_types_from_gguf: '.quant' draft model '%s' is not a readable "
                       "QUA1 container (missing op: .quant container parse)\n", path.c_str());
        return {};
    }
    const std::vector<uint8_t> config = reader.read_config();
    const bool has_fqm1 = config.size() >= 4 && std::memcmp(config.data(), "FQM1", 4) == 0;
    if (has_fqm1) {
        fusion_json env;
        try {
            if (config.size() < 8) throw std::runtime_error("truncated FQM1 envelope");
            uint32_t json_len = 0;
            std::memcpy(&json_len, config.data() + 4, sizeof(json_len));
            if (json_len == 0 || size_t(json_len) > config.size() - 8) {
                throw std::runtime_error("FQM1 envelope JSON length out of range");
            }
            env = fusion_json::parse(std::string(reinterpret_cast<const char *>(config.data() + 8), size_t(json_len)));
        } catch (const std::exception & e) {
            FUSION_LOG_ERR("fusion_speculative_types_from_gguf: FQM1 envelope in '.quant' draft model '%s': %s\n",
                           path.c_str(), e.what());
            return {};
        }
        if (!env.is_object() || !env.contains("metadata") || !env.at("metadata").is_object()) {
            FUSION_LOG_ERR("fusion_speculative_types_from_gguf: FQM1 envelope in '.quant' draft model '%s' "
                           "has no metadata object\n", path.c_str());
            return {};
        }
        const fusion_json & meta = env.at("metadata");
        std::string arch;
        if (meta.contains("general.architecture") && meta.at("general.architecture").is_string()) {
            arch = meta.at("general.architecture").get<std::string>();
        }
        uint32_t block_count = 0;
        const bool have_bc = json_u32(meta, arch + ".block_count", block_count);
        return spec_types_from_arch_tensors(arch, block_count, have_bc, reader.tensor_names());
    }
    if (quant::adapters::quant_file_has_wire_section(path)) {
        std::string arch;
        uint32_t ctx = 0;
        bool has_chat = false;
        if (!quant::adapters::quant_wire_peek_info(path, arch, ctx, has_chat)) {
            FUSION_LOG_ERR("fusion_speculative_types_from_gguf: QW01 wire peek failed for '.quant' draft model '%s'\n",
                           path.c_str());
            return {};
        }
        quant::adapters::ModelWireFile wire;
        quant::adapters::ModelWireIoResult io;
        quant::adapters::read_model_wire_file(path, wire, io);
        if (!io.ok) {
            FUSION_LOG_ERR("fusion_speculative_types_from_gguf: QW01 wire read failed for '.quant' draft model '%s': %s\n",
                           path.c_str(), io.error.c_str());
            return {};
        }
        uint32_t block_count = 0;
        bool have_bc = false;
        if (const auto * v = wire.find_metadata(arch + ".block_count")) {
            if (auto u = v->as_unsigned()) { block_count = static_cast<uint32_t>(*u); have_bc = true; }
            else if (auto s = v->as_signed()) { block_count = static_cast<uint32_t>(*s); have_bc = true; }
        }
        std::vector<std::string> names;
        names.reserve(wire.tensors.size());
        for (const auto & t : wire.tensors) names.push_back(t.name);
        return spec_types_from_arch_tensors(arch, block_count, have_bc, names);
    }
    FUSION_LOG_ERR("fusion_speculative_types_from_gguf: '.quant' draft model '%s': missing op: .quant "
                   "container metadata section: no FQM1 metadata envelope in config blob and no QW01 wire "
                   "section (bare flat .quant files carry no arch/block_count metadata for auto-detection)\n",
                   path.c_str());
    return {};
}

} // namespace

int32_t fusion_speculative_n_max(const fusion_params_speculative * spec) {
    int32_t n_max = 0;
    if (spec == nullptr) {
        return n_max;
    }
    for (const auto type : spec->types) {
        switch (type) {
            case FUSION_SPECULATIVE_TYPE_DRAFT_SIMPLE:
            case FUSION_SPECULATIVE_TYPE_DRAFT_EAGLE3:
            case FUSION_SPECULATIVE_TYPE_DRAFT_MTP:
            case FUSION_SPECULATIVE_TYPE_DRAFT_DFLASH:
            case FUSION_SPECULATIVE_TYPE_DRAFT_DSPARK:
            case FUSION_SPECULATIVE_TYPE_DRAFT_DFLASH2:
            case FUSION_SPECULATIVE_TYPE_DRAFT_LILICORR:
                n_max = std::max(n_max, std::max(0, spec->draft.n_max));
                break;
            case FUSION_SPECULATIVE_TYPE_NGRAM_SIMPLE:
                n_max = std::max(n_max, (int32_t) spec->ngram_simple.size_m);
                break;
            case FUSION_SPECULATIVE_TYPE_NGRAM_MAP_K:
                n_max = std::max(n_max, (int32_t) spec->ngram_map_k.size_m);
                break;
            case FUSION_SPECULATIVE_TYPE_NGRAM_MAP_K4V:
                n_max = std::max(n_max, (int32_t) spec->ngram_map_k4v.size_m);
                break;
            case FUSION_SPECULATIVE_TYPE_NGRAM_MOD:
                n_max = std::max(n_max, std::max(0, spec->ngram_mod.n_max));
                break;
            case FUSION_SPECULATIVE_TYPE_NGRAM_CACHE:
                n_max = std::max(n_max, (int32_t) 8);
                break;
            case FUSION_SPECULATIVE_TYPE_NONE:
            case FUSION_SPECULATIVE_TYPE_COUNT:
                break;
        }
    }
    return n_max;
}

int32_t fusion_speculative_n_max(const fusion_speculative * spec) {
    (void) spec;
    return 0; // DEFERRED-CORE: engine impls are owned by the core slice
}

std::vector<double> fusion_speculative_synth_rates_resolve(const fusion_params_speculative * spec, int32_t n_max) {
    const bool has_length = spec->synth_len != -1.0;
    const bool has_rates  = !spec->synth_rates.empty();

    if (!has_length && !has_rates) {
        return {};
    }
    if (has_length && has_rates) {
        throw std::invalid_argument("synthetic acceptance length and rates are mutually exclusive");
    }
    if (n_max <= 0) {
        throw std::invalid_argument("synthetic acceptance requires at least one speculative token");
    }

    if (has_rates) {
        const auto & rates = spec->synth_rates;
        if (rates.size() != (size_t) n_max) {
            throw std::invalid_argument(string_format(
                    "synthetic acceptance rates must contain %d values, got %zu", n_max, rates.size()));
        }
        for (size_t i = 0; i < rates.size(); ++i) {
            if (!std::isfinite(rates[i]) || rates[i] < 0.0 || rates[i] > 1.0) {
                throw std::invalid_argument("synthetic acceptance rates must be finite and within [0, 1]");
            }
            if (i > 0 && rates[i] > rates[i - 1]) {
                throw std::invalid_argument("synthetic acceptance rates must be monotonically non-increasing");
            }
        }
        return rates;
    }

    const double length = spec->synth_len;
    const double length_max = (double) n_max + 1.0;
    if (!std::isfinite(length) || length < 1.0 || length > length_max) {
        throw std::invalid_argument(string_format(
                "synthetic acceptance length must be finite and within [1, %.0f]", length_max));
    }

    double p = 0.0;
    if (length == length_max) {
        p = 1.0;
    } else if (length > 1.0) {
        double p_min = 0.0;
        double p_max = 1.0;
        for (int i = 0; i < 32; ++i) {
            const double p_mid = 0.5 * (p_min + p_max);
            double sum = 0.0;
            double term = p_mid;
            for (int32_t j = 0; j < n_max; ++j) {
                sum += term;
                term *= p_mid;
            }
            if (sum < length - 1.0) {
                p_min = p_mid;
            } else {
                p_max = p_mid;
            }
        }
        p = 0.5 * (p_min + p_max);
    }

    std::vector<double> rates;
    rates.reserve(n_max);
    double rate = p;
    for (int32_t i = 0; i < n_max; ++i) {
        rates.push_back(rate);
        rate *= p;
    }
    return rates;
}

const std::vector<double> & fusion_speculative_get_synth_probs(const fusion_speculative * spec) {
    FUSION_ASSERT(spec != nullptr);
    // Empty until the core engine object exists (DEFERRED-CORE).
    static const std::vector<double> empty;
    (void) spec;
    return empty;
}

fusion_params fusion_base_params_to_speculative(const fusion_params & params) {
    const bool has_draft = params.speculative.has_dft();
    const auto & params_spec = params.speculative.draft;
    fusion_params result = params;

    result.embedding    = false;
    result.pooling_type = FUSION_POOLING_TYPE_UNSPECIFIED;

    if (has_draft) {
        if (!params_spec.devices.empty()) {
            result.devices = params_spec.devices;
        }
        result.model                 = params_spec.mparams;
        result.n_gpu_layers          = params_spec.n_gpu_layers;
        result.tensor_buft_overrides = params_spec.tensor_buft_overrides;

        const size_t n_devs = std::count_if(params_spec.devices.begin(), params_spec.devices.end(),
                [](struct fusion_backend_dev * d) { return d != nullptr; });
        if (n_devs == 1) {
            result.split_mode = FUSION_SPLIT_MODE_LAYER;
        }

        if (params_spec.cpuparams.n_threads > 0) {
            result.cpuparams.n_threads       = params_spec.cpuparams.n_threads;
            result.cpuparams_batch.n_threads = params_spec.cpuparams_batch.n_threads;
        }
    }

    result.cache_type_k  = params_spec.cache_type_k;
    result.cache_type_v  = params_spec.cache_type_v;
    result.n_outputs_max = params.n_parallel;
    result.n_outputs_max_per_seq = 1;

    if (params_spec.n_ubatch > 0) {
        result.n_ubatch = params_spec.n_ubatch;
    }

    result.moe_cache_size = 0;

    const bool has_block_draft = std::any_of(
        params.speculative.types.begin(), params.speculative.types.end(),
        [](fusion_speculative_type t) {
            return t == FUSION_SPECULATIVE_TYPE_DRAFT_DFLASH  ||
                   t == FUSION_SPECULATIVE_TYPE_DRAFT_DSPARK  ||
                   t == FUSION_SPECULATIVE_TYPE_DRAFT_DFLASH2 ||
                   t == FUSION_SPECULATIVE_TYPE_DRAFT_LILICORR;
        });
    if (has_block_draft) {
        const int32_t per_seq = std::max(1, params_spec.n_max + 1);
        result.n_outputs_max = params.n_parallel * per_seq;
        if (params_spec.backend_sampling) {
            result.n_outputs_max_per_seq = per_seq;
        }
    }

    return result;
}

fusion_speculative_output_limits fusion_speculative_get_output_limits(
        int32_t n_batch, int32_t n_parallel, int32_t n_draft) {
    const int64_t per_seq = 1 + (int64_t) std::max(0, n_draft);
    const int64_t total   = (int64_t) n_parallel * per_seq;
    return {
        /* .total   = */ (int32_t) std::min<int64_t>(n_batch, total),
        /* .per_seq = */ (int32_t) std::min<int64_t>(n_batch, per_seq),
    };
}

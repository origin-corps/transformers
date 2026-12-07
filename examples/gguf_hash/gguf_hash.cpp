// ============================================================================
// gguf_hash.cpp — model-wire file hashing (xxh64 / sha1 / sha256 / uuidv5)
// ----------------------------------------------------------------------------
// Translation of the pinned upstream `examples/gguf-hash/gguf-hash.cpp`
// (commit 4f96610ea3b7f35e27e16664dd5f3ece21cde843) to Fusion C++20 on top
// of `quant::adapters::read_model_wire_file`. Identifiers are Fusion-native;
// CLI flags, output columns, manifest format, per-tensor/model chaining and
// verification exit codes match the pinned example. Upstream hashes vendored
// XXH64/SHA1/SHA256; here xxh64/sha1 are the in-tree `quant::Xxh64` /
// `quant::Sha1`, sha256 reuses `fusion_mtmd_hash`, and UUIDv5 uses a
// documented Fusion namespace (not upstream's), so UUID output differs from
// upstream by construction.
//
// Usage: gguf_hash [--xxh64] [--sha1] [--sha256] [--all] [--no-layer]
//                  [--uuid] [-c|--check manifest] MODEL_IN
// ============================================================================

#include "adapters/model_wire.h"
#include "quant/hash_digest.h"

#include <algorithm>
#include <clocale>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

extern "C" {
#include "sha256.h"
}

using quant::Sha1;
using quant::Xxh64;
using quant::adapters::ModelWireFile;
using quant::adapters::ModelWireIoResult;
using quant::adapters::ModelWireTensor;

namespace {

constexpr const char* kHashTypeSha256 = "sha256";
constexpr const char* kHashTypeSha1   = "sha1";
constexpr const char* kHashTypeXxh64  = "xxh64";
constexpr const char* kHashTypeUuid   = "uuid";

// Fixed Fusion project namespace for UUIDv5 (RFC 9562 section 5.5). Distinct
// from upstream's UUID_NAMESPACE_LLAMA_CPP; documented so digests are stable.
constexpr uint8_t kUuidNamespaceFusion[16] = {0x4f, 0x9c, 0x1a, 0x7e, 0x2b, 0x66, 0x5a, 0x11,
                                              0x9e, 0x0b, 0xf1, 0x5a, 0x1d, 0x7c, 0x9a, 0x11};

enum hash_exit_code_t {
    HASH_EXIT_SUCCESS = 0,
    HASH_EXIT_FAILURE = 1,
    HASH_EXIT_MISMATCH = 2,          // reserved parity with upstream
    HASH_EXIT_MANIFEST_MISSING_ENTRY = 3,
    HASH_EXIT_MANIFEST_UNKNOWN_HASH = 4,
    HASH_EXIT_MANIFEST_FILE_ERROR   = 5,
};

enum hash_manifest_result_t {
    HASH_MANIFEST_NOT_FOUND,
    HASH_MANIFEST_MISMATCH,
    HASH_MANIFEST_OK,
};

struct hash_params {
    std::string input;
    bool xxh64 = false;
    bool sha1 = false;
    bool sha256 = false;
    bool uuid = false;
    bool no_layer = false;
    bool manifest_is_usable = false;
    std::string manifest_file;
};

struct manifest_check_params {
    bool xxh64 = false;
    bool sha1 = false;
    bool sha256 = false;
    bool uuid = false;
};

const char* hash_manifest_result_to_str(hash_manifest_result_t value) {
    switch (value) {
        case HASH_MANIFEST_NOT_FOUND: return "Not Found";
        case HASH_MANIFEST_MISMATCH:  return "Mismatch";
        case HASH_MANIFEST_OK:        return "Ok";
    }
    return "?";
}

const char* hash_exit_code_to_str(hash_exit_code_t value) {
    switch (value) {
        case HASH_EXIT_SUCCESS: return "Success";
        case HASH_EXIT_FAILURE: return "Failure";
        case HASH_EXIT_MISMATCH: return "Mismatch";
        case HASH_EXIT_MANIFEST_MISSING_ENTRY: return "Manifest Missing Entry";
        case HASH_EXIT_MANIFEST_UNKNOWN_HASH: return "Manifest Unknown Hash";
        case HASH_EXIT_MANIFEST_FILE_ERROR: return "Manifest File Error";
    }
    return "?";
}

void hash_print_usage(const char* executable) {
    printf("\n");
    printf("usage: %s [options] MODEL_IN\n", executable);
    printf("\n");
    printf("Hash a model-wire (GGUF) file\n");
    printf("\n");
    printf("options:\n");
    printf("  -h, --help              show this help message and exit\n");
    printf("      --xxh64             use xxh64 hash\n");
    printf("      --sha1              use sha1 hash\n");
    printf("      --sha256            use sha256 hash\n");
    printf("      --all               use all hash\n");
    printf("      --no-layer          exclude per layer hash\n");
    printf("      --uuid              generate UUIDv5 ID\n");
    printf("  -c, --check <manifest>  verify against a manifest\n");
    printf("\n");
}

[[noreturn]] void invalid(const char* executable, const std::string& message) {
    fprintf(stderr, "%s\n", message.c_str());
    hash_print_usage(executable);
    exit(EXIT_FAILURE);
}

void hash_params_parse(int argc, const char** argv, hash_params& params) {
    std::string arg;
    bool invalid_param = false;

    int arg_idx = 1;
    while (arg_idx < argc) {
        arg = argv[arg_idx];
        if (arg == "-h" || arg == "--help") { hash_print_usage(argv[0]); exit(0); }

        if (arg.size() >= 2 && arg[0] == '-' && arg[1] == '-') {
            std::string flag = arg;
            std::replace(flag.begin(), flag.end(), '_', '-');
            bool arg_found = false;
            if (flag == "--xxh64")  { arg_found = true; params.xxh64 = true; }
            if (flag == "--sha1")   { arg_found = true; params.sha1 = true; }
            if (flag == "--uuid")   { arg_found = true; params.uuid = true; }
            if (flag == "--sha256") { arg_found = true; params.sha256 = true; }
            if (flag == "--all")    { arg_found = true; params.sha256 = params.sha1 = params.xxh64 = true; }
            if (flag == "--no-layer") { arg_found = true; params.no_layer = true; }
            if (flag == "--check") {
                if (++arg_idx >= argc) { invalid_param = true; break; }
                arg_found = true;
                params.manifest_file = argv[arg_idx];
            }
            if (!arg_found) invalid(argv[0], "error: unknown argument: " + arg);
            arg_idx++;
            continue;
        }
        if (arg == "-c") {
            if (arg_idx + 1 >= argc) invalid(argv[0], "error: invalid parameter for argument:" + arg);
            params.manifest_file = argv[arg_idx + 1];
            arg_idx += 2;
            continue;
        }
        break; // first non-option token: model path
    }

    if (invalid_param) invalid(argv[0], "error: invalid parameter for argument:" + arg);
    if (arg_idx >= argc) invalid(argv[0], "error: bad arguments");
    params.input = argv[arg_idx++];
}

bool manifest_type(const std::string& manifest_file, manifest_check_params& manifest_check) {
    if (manifest_file.empty()) return false;
    std::ifstream file(manifest_file);
    if (!file.is_open()) return false;
    std::string line;
    while (std::getline(file, line)) {
        std::istringstream line_stream(line);
        std::string file_hash_type;
        if (line_stream >> file_hash_type) {
            if (file_hash_type == kHashTypeSha256)      manifest_check.sha256 = true;
            else if (file_hash_type == kHashTypeSha1)   manifest_check.sha1 = true;
            else if (file_hash_type == kHashTypeXxh64)  manifest_check.xxh64 = true;
            else if (file_hash_type == kHashTypeUuid)   manifest_check.uuid = true;
        }
    }
    return true;
}

hash_manifest_result_t manifest_verify(const std::string& manifest_file, const std::string& hash_type_str,
                                       const std::string& hash_str, const std::string& tensor_name) {
    if (manifest_file.empty()) return HASH_MANIFEST_NOT_FOUND;
    std::ifstream file(manifest_file);
    if (!file.is_open()) return HASH_MANIFEST_NOT_FOUND;
    std::string line;
    while (std::getline(file, line)) {
        std::istringstream line_stream(line);
        std::string file_hash_type, file_hash, file_tensor_name;
        if (line_stream >> file_hash_type >> file_hash >> file_tensor_name) {
            if (file_hash_type != hash_type_str) continue;
            if (file_tensor_name != tensor_name) continue;
            return (file_hash == hash_str) ? HASH_MANIFEST_OK : HASH_MANIFEST_MISMATCH;
        }
    }
    return HASH_MANIFEST_NOT_FOUND;
}

// Emit one output line. In verification mode attach the verdict, recording
// per-layer/model match + mismatch flags (same accounting as upstream).
void emit(const hash_params& params, const char* type, const std::string& hash, const std::string& name,
          bool& in_manifest, bool& has_mismatch) {
    if (!params.manifest_is_usable) {
        printf("%-8s  %-s  %s\n", type, hash.c_str(), name.c_str());
        return;
    }
    hash_manifest_result_t verify_result = manifest_verify(params.manifest_file, type, hash, name);
    switch (verify_result) {
        case HASH_MANIFEST_NOT_FOUND: break;
        case HASH_MANIFEST_MISMATCH:  in_manifest = true; has_mismatch = true; break;
        case HASH_MANIFEST_OK:        in_manifest = true; break;
    }
    printf("%-8s  %-s  %s  -  %s\n", type, hash.c_str(), name.c_str(), hash_manifest_result_to_str(verify_result));
}

hash_exit_code_t gguf_hash(const hash_params& params) {
    ModelWireFile file;
    ModelWireIoResult io;
    quant::adapters::read_model_wire_file(params.input, file, io);
    if (!io.ok) {
        fprintf(stderr, "failed to read model wire file '%s': %s\n", params.input.c_str(), io.error.c_str());
        return HASH_EXIT_FAILURE;
    }

    const std::string& fname = params.input;

    // Streaming accumulators over every tensor's raw payload, in file order,
    // matching upstream's concatenated-weights chained digest.
    Xxh64 xxh64_model;  if (params.xxh64)  xxh64_model.reset(0);
    Sha1  sha1_model;   if (params.sha1)   sha1_model.reset();
    sha256_t sha256_model; if (params.sha256) sha256_init(&sha256_model);
    Sha1  sha1_for_uuid; if (params.uuid)  { sha1_for_uuid.reset(); sha1_for_uuid.update(kUuidNamespaceFusion, sizeof(kUuidNamespaceFusion)); }

    bool tensor_layer_in_manifest = false;
    bool model_in_manifest = false;
    bool tensor_layer_has_mismatch = false;
    bool model_has_mismatch = false;

    for (const ModelWireTensor& cur : file.tensors) {
        const uint8_t* raw_data = cur.bytes.data();
        const size_t n_bytes = cur.bytes.size();
        const bool has_data = n_bytes > 0 && raw_data != nullptr;
        const std::string tensor_layer_name = fname + ":" + cur.name;

        if (params.xxh64) {
            if (!params.no_layer) {
                Xxh64 per; per.reset(0); if (has_data) per.update(raw_data, n_bytes);
                emit(params, kHashTypeXxh64, quant::hex_u64(per.digest()), tensor_layer_name,
                     tensor_layer_in_manifest, tensor_layer_has_mismatch);
            }
            if (has_data) xxh64_model.update(raw_data, n_bytes);
        }

        if (params.sha1) {
            if (!params.no_layer) {
                Sha1 per; per.reset(); if (has_data) per.update(raw_data, n_bytes);
                const auto digest = per.digest();
                emit(params, kHashTypeSha1, quant::hex_bytes(digest.data(), digest.size()), tensor_layer_name,
                     tensor_layer_in_manifest, tensor_layer_has_mismatch);
            }
            if (has_data) sha1_model.update(raw_data, n_bytes);
        }

        if (params.sha256) {
            if (!params.no_layer) {
                sha256_t per; sha256_init(&per); if (has_data) sha256_update(&per, raw_data, n_bytes);
                unsigned char result[SHA256_DIGEST_SIZE];
                sha256_final(&per, result);
                emit(params, kHashTypeSha256, quant::hex_bytes(result, SHA256_DIGEST_SIZE), tensor_layer_name,
                     tensor_layer_in_manifest, tensor_layer_has_mismatch);
            }
            if (has_data) sha256_update(&sha256_model, raw_data, n_bytes);
        }

        if (params.uuid) {
            if (has_data) sha1_for_uuid.update(raw_data, n_bytes);
        }
    }

    if (params.xxh64) emit(params, kHashTypeXxh64, quant::hex_u64(xxh64_model.digest()), fname, model_in_manifest, model_has_mismatch);
    if (params.sha1)  { const auto d = sha1_model.digest(); emit(params, kHashTypeSha1, quant::hex_bytes(d.data(), d.size()), fname, model_in_manifest, model_has_mismatch); }
    if (params.sha256) { unsigned char result[SHA256_DIGEST_SIZE]; sha256_final(&sha256_model, result); emit(params, kHashTypeSha256, quant::hex_bytes(result, SHA256_DIGEST_SIZE), fname, model_in_manifest, model_has_mismatch); }
    if (params.uuid)  emit(params, kHashTypeUuid, quant::uuid_v5_from_sha1(sha1_for_uuid.digest()), fname, model_in_manifest, model_has_mismatch);

    if (!params.manifest_is_usable) return HASH_EXIT_SUCCESS;

    // Verification mode; exit contract identical to upstream.
    if (!model_in_manifest) {
        if (!tensor_layer_in_manifest) return HASH_EXIT_MANIFEST_MISSING_ENTRY;
        if (tensor_layer_has_mismatch) return HASH_EXIT_FAILURE;
        return HASH_EXIT_SUCCESS;
    }
    if (tensor_layer_in_manifest && tensor_layer_has_mismatch) return HASH_EXIT_FAILURE;
    if (model_has_mismatch) return HASH_EXIT_FAILURE;
    return HASH_EXIT_SUCCESS;
}

} // namespace

int main(int argc, const char** argv) {
    std::setlocale(LC_NUMERIC, "C");

    hash_params params;
    manifest_check_params manifest_check;
    hash_params_parse(argc, argv, params);

    if (!params.manifest_file.empty()) {
        if (!manifest_type(params.manifest_file, manifest_check)) {
            printf("ERROR cannot open manifest %s\n", params.manifest_file.c_str());
            return HASH_EXIT_MANIFEST_FILE_ERROR;
        }
        if (!manifest_check.sha256 && !manifest_check.sha1 && !manifest_check.xxh64 && !manifest_check.uuid) {
            printf("ERROR manifest does not have any known hash format in %s\n", params.manifest_file.c_str());
            return HASH_EXIT_MANIFEST_UNKNOWN_HASH;
        }
        printf("manifest  %s", params.manifest_file.c_str());
        if (manifest_check.sha256) printf("  sha256");
        if (manifest_check.sha1)   printf("  sha1");
        if (manifest_check.xxh64)  printf("  xxh64");
        if (manifest_check.uuid)   printf("  uuid");
        printf("\n");

        if (!params.xxh64 && !params.sha1 && !params.uuid && !params.sha256) {
            if (manifest_check.sha256)      params.sha256 = true;
            else if (manifest_check.sha1)   params.sha1 = true;
            else if (manifest_check.xxh64)  params.xxh64 = true;
            else if (manifest_check.uuid)   params.uuid = true;
        }
        params.manifest_is_usable = true;
    }

    if (!params.xxh64 && !params.sha1 && !params.uuid && !params.sha256) params.xxh64 = true;

    hash_exit_code_t exit_code = gguf_hash(params);
    if (params.manifest_is_usable) printf("\nVerification results for %s - %s\n", params.manifest_file.c_str(), hash_exit_code_to_str(exit_code));
    return exit_code;
}

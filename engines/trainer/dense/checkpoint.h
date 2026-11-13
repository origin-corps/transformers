#pragma once
#include "quant/model.h"
#include "quant/optimizer.h"
#include <cstdint>
#include <string>
#include <vector>

namespace quant {
namespace dense_engine {

struct CheckpointHeader {
    int64_t magic = 0x494e4652434b5054ull; // "INFRCkPT"
    int64_t version = 1;
    int64_t param_count = 0;
    int64_t vocab_size = 0;
    int64_t hidden_size = 0;
    int64_t num_layers = 0;
};

class Checkpoint {
public:
    static bool save(const std::string& path, Model* model,
                     Optimizer* opt = nullptr);
    static bool load(const std::string& path, Model* model,
                     Optimizer* opt = nullptr);
    static bool save_sharded(const std::string& dir, Model* model, int shards);
    static bool load_sharded(const std::string& dir, Model* model);
    static bool write_header(const std::string& path, const CheckpointHeader& h);
    static bool read_header(const std::string& path, CheckpointHeader& h);
    static std::string shard_path(const std::string& dir, int shard);
private:
    static bool write_tensor_file(const std::string& path, const Tensor& t);
    static bool read_tensor_file(const std::string& path, Tensor& t);
};

} // namespace dense_engine
} // namespace quant

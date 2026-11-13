#include "checkpoint.h"
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace quant {
namespace dense_engine {

bool Checkpoint::write_tensor_file(const std::string& path, const Tensor& t) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    int64_t rank = t.rank();
    f.write((const char*)&rank, sizeof(rank));
    std::vector<int64_t> dims(rank);
    for (int i = 0; i < rank; i++) dims[(size_t)i] = t.dim(i);
    f.write((const char*)dims.data(), rank * sizeof(int64_t));
    int32_t dtype = (int32_t)t.dtype();
    f.write((const char*)&dtype, sizeof(dtype));
    f.write((const char*)t.data(), t.size_bytes());
    return f.good();
}

bool Checkpoint::read_tensor_file(const std::string& path, Tensor& t) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    int64_t rank = 0;
    f.read((char*)&rank, sizeof(rank));
    std::vector<int64_t> dims(rank);
    f.read((char*)dims.data(), rank * sizeof(int64_t));
    int32_t dtype = 0;
    f.read((char*)&dtype, sizeof(dtype));
    Shape s;
    s.rank = (int)rank;
    for (int i = 0; i < rank; i++) s.dims[(size_t)i] = dims[(size_t)i];
    t = Tensor(s, static_cast<DType>(dtype));
    f.read((char*)t.data(), t.size_bytes());
    return f.good();
}

bool Checkpoint::save(const std::string& path, Model* model, Optimizer* opt) {
    if (!model) return false;
    std::vector<Tensor*> params;
    if (auto* dm = dynamic_cast<DenseModel*>(model)) dm->get_parameters(params);
    CheckpointHeader h;
    h.param_count = (int64_t)params.size();
    h.vocab_size = model->vocab_size();
    if (auto* dm = dynamic_cast<DenseModel*>(model)) {
        h.hidden_size = dm->config.hidden_size;
        h.num_layers = (int64_t)dm->layers.size();
    }
    if (!write_header(path + ".head", h)) return false;
    for (size_t i = 0; i < params.size(); i++) {
        if (!write_tensor_file(path + "." + std::to_string(i), *params[i]))
            return false;
    }
    return true;
}

bool Checkpoint::load(const std::string& path, Model* model, Optimizer* opt) {
    if (!model) return false;
    CheckpointHeader h;
    if (!read_header(path + ".head", h)) return false;
    std::vector<Tensor*> params;
    if (auto* dm = dynamic_cast<DenseModel*>(model)) dm->get_parameters(params);
    if ((int64_t)params.size() != h.param_count) return false;
    for (int64_t i = 0; i < h.param_count; i++) {
        Tensor t;
        if (!read_tensor_file(path + "." + std::to_string(i), t)) return false;
        params[(size_t)i]->copy_from(t);
    }
    return true;
}

std::string Checkpoint::shard_path(const std::string& dir, int shard) {
    return dir + "/shard_" + std::to_string(shard) + ".pt";
}

bool Checkpoint::save_sharded(const std::string& dir, Model* model, int shards) {
    if (!model || shards <= 0) return false;
    std::vector<Tensor*> params;
    if (auto* dm = dynamic_cast<DenseModel*>(model)) dm->get_parameters(params);
    int64_t total = (int64_t)params.size();
    int64_t per = (total + shards - 1) / shards;
    for (int s = 0; s < shards; s++) {
        int64_t begin = s * per, end = std::min(begin + per, total);
        for (int64_t i = begin; i < end; i++) {
            if (!write_tensor_file(shard_path(dir, s) + "." + std::to_string(i),
                                   *params[(size_t)i]))
                return false;
        }
    }
    return true;
}

bool Checkpoint::load_sharded(const std::string& dir, Model* model) {
    if (!model) return false;
    std::vector<Tensor*> params;
    if (auto* dm = dynamic_cast<DenseModel*>(model)) dm->get_parameters(params);
    int64_t total = (int64_t)params.size();
    for (int64_t i = 0; i < total; i++) {
        Tensor t;
        std::string p = shard_path(dir, 0) + "." + std::to_string(i);
        if (!read_tensor_file(p, t)) return false;
        params[(size_t)i]->copy_from(t);
    }
    return true;
}

bool Checkpoint::write_header(const std::string& path, const CheckpointHeader& h) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f.write((const char*)&h, sizeof(h));
    return f.good();
}

bool Checkpoint::read_header(const std::string& path, CheckpointHeader& h) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    f.read((char*)&h, sizeof(h));
    return f.good() && h.magic == 0x494e4652434b5054ull;
}

} // namespace dense_engine
} // namespace quant

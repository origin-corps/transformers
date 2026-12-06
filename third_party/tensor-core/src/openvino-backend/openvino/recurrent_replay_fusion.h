#pragma once
#include "../quant_tensor_decoder.h"
#include "node_context.h"

#include <set>
#include <string_view>

namespace ov::frontend::quant_tensor {
// Assign variables with this prefix opt a caller-owned remote bank into writable-input fusion.
inline constexpr std::string_view replay_cache_state_prefix = "__quant_tensor_replay_cache_";

class RecurrentReplayFusion {
public:
    RecurrentReplayFusion(const std::shared_ptr<Quant-tensorDecoder> &, const std::shared_ptr<TensorMap> &);
    OutputVector translate(int index, const NodeContext & context);

    const std::map<std::string, Output<Node>> & updated_banks() const { return m_updated_banks; }
private:
    struct Group {
        int compute = -1;
        bool conv = false;
        const quant_tensor_tensor * current = nullptr;
        std::vector<const quant_tensor_tensor *> banks;
        std::set<const quant_tensor_tensor *> consumed;
    };

    std::shared_ptr<Quant-tensorDecoder> m_decoder;
    std::shared_ptr<TensorMap> m_tensors;
    const quant_tensor_cgraph * m_graph = nullptr;
    std::vector<Group> m_groups;
    std::map<int, size_t> m_nodes;
    std::map<std::string, Output<Node>> m_updated_banks;
};
}  // namespace ov::frontend::quant_tensor

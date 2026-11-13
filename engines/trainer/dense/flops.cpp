#include "flops.h"
#include <cmath>
#include <sstream>

namespace quant {
namespace dense_engine {

int64_t flops_gemm(int64_t m, int64_t n, int64_t k) {
    return 2 * m * n * k;
}

int64_t flops_attention(int64_t batch, int64_t heads, int64_t seq,
                        int64_t head_dim, bool causal) {
    int64_t qk = 2 * batch * heads * seq * seq * head_dim;
    if (causal) qk /= 2;
    int64_t av = 2 * batch * heads * seq * seq * head_dim;
    if (causal) av /= 2;
    int64_t proj = 2 * 2 * batch * seq * heads * head_dim * heads * head_dim /
                   std::max<int64_t>(1, heads * head_dim);
    return qk + av + proj;
}

int64_t flops_mlp(int64_t tokens, int64_t d_model, int64_t d_ff) {
    return 2 * tokens * d_model * d_ff + 2 * tokens * d_ff * d_model;
}

int64_t flops_transformer_layer(const TransformerConfig& cfg, int64_t batch,
                                int64_t seq) {
    int64_t tokens = batch * seq;
    int64_t d = cfg.hidden_size;
    int64_t heads = cfg.num_heads;
    int64_t hd = d / std::max<int64_t>(1, heads);
    int64_t attn = flops_attention(batch, heads, seq, hd, true);
    int64_t attn_proj = 4 * flops_gemm(tokens, d, d);
    int64_t mlp = flops_mlp(tokens, d, cfg.ffn_hidden_size);
    return attn + attn_proj + mlp;
}

int64_t flops_transformer(const TransformerConfig& cfg, int64_t batch, int64_t seq) {
    int64_t layers = flops_transformer_layer(cfg, batch, seq) * (int64_t)cfg.num_layers;
    int64_t emb = 2 * batch * seq * cfg.hidden_size * cfg.vocab_size;
    return layers + emb;
}

ModelSummary summarize_params(const std::vector<Tensor*>& params, int64_t total_flops) {
    ModelSummary s;
    for (auto* p : params) {
        if (!p) continue;
        LayerInfo li;
        li.params = p->numel();
        for (int i = 0; i < p->rank() && i < 3; i++) li.shape[i] = p->dim(i);
        s.layers.push_back(li);
        s.total_params += p->numel();
        s.trainable_params += p->numel();
    }
    s.total_flops = total_flops;
    s.param_memory_mb = (double)s.total_params * 4.0 / (1024.0 * 1024.0);
    return s;
}

ModelSummary summarize_model(Model* model, int64_t batch, int64_t seq) {
    ModelSummary s;
    if (!model) return s;
    std::vector<Tensor*> params;
    if (auto* dm = dynamic_cast<DenseModel*>(model)) dm->get_parameters(params);
    s = summarize_params(params, flops_transformer(model->config, batch, seq));
    return s;
}

std::string format_summary(const ModelSummary& s) {
    std::ostringstream os;
    os << "Model summary:\n";
    os << "  layers: " << s.layers.size() << "\n";
    os << "  total params: " << s.total_params << "\n";
    os << "  trainable params: " << s.trainable_params << "\n";
    os << "  total FLOPs: " << s.total_flops << "\n";
    os << "  param memory: " << s.param_memory_mb << " MB\n";
    os << "  activation memory: " << s.activation_memory_mb << " MB\n";
    return os.str();
}

} // namespace dense_engine
} // namespace quant

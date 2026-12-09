// test_qckpt.cpp — .qckpt training checkpoint container proofs (D-63):
// native low-bit blocks + named sections, SHA256 integrity, DenseModel /
// MoEModel save->load bitwise roundtrips (params + optimizer state),
// resume-step parity, Trainer .qckpt suffix opt-in, loud failures.
#include "quant/block_codec.h"
#include "quant/model.h"
#include "quant/moe_model.h"
#include "quant/optimizer.h"
#include "quant/qckpt_format.h"
#include "quant/trainer.h"
#include "quant/transformer.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

using namespace quant;

namespace {

int failures = 0;

void check(bool condition, const std::string& message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message.c_str());
        ++failures;
    }
}

void fill_det(Tensor& t, float start) {
    float* d = t.data<float>();
    for (int64_t i = 0; i < t.numel(); ++i) d[i] = start + static_cast<float>(i) * 0.01f;
}

bool tensors_bitwise_eq(const Tensor& a, const Tensor& b) {
    if (a.numel() != b.numel()) return false;
    if (a.numel() == 0) return true;
    if (a.data<float>() == nullptr || b.data<float>() == nullptr) return false;
    return std::memcmp(a.data<float>(), b.data<float>(),
                       static_cast<size_t>(a.numel()) * sizeof(float)) == 0;
}

std::vector<uint8_t> read_file_bytes(const std::string& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) return {};
    std::vector<uint8_t> out(static_cast<size_t>(in.tellg()));
    in.seekg(0);
    if (!out.empty())
        in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size()));
    return out;
}

void write_file_bytes(const std::string& path, const std::vector<uint8_t>& bytes) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
}

void test_container_roundtrip_and_loud() {
    // Fabricated optimizer state (det tensors) roundtrips through QOPT codec.
    QckptOptimizerState state;
    state.step = 7;
    state.lr = 0.001f;
    state.weight_decay = 0.01f;
    {
        QckptOptimizerEntry e;
        e.name = "layers.0.attention.q_proj.weight";
        e.m = Tensor(Shape{8}, DType::F32);
        e.v = Tensor(Shape{8}, DType::F32);
        fill_det(e.m, 0.5f);
        fill_det(e.v, 0.25f);
        state.entries.push_back(std::move(e));
        QckptOptimizerEntry empty;
        empty.name = "norm.weight"; // no moments yet
        state.entries.push_back(std::move(empty));
    }
    std::vector<uint8_t> opt_bytes;
    std::string err;
    check(qckpt_serialize_optimizer(state, opt_bytes, err), "optimizer serialize: " + err);
    QckptOptimizerState parsed;
    const bool parse_ok = qckpt_parse_optimizer(opt_bytes.data(), opt_bytes.size(), parsed, err);
    check(parse_ok, "optimizer parse: " + err);
    check(parsed.step == 7 && parsed.lr == state.lr && parsed.entries.size() == 2 &&
              tensors_bitwise_eq(parsed.entries[0].m, state.entries[0].m) &&
              tensors_bitwise_eq(parsed.entries[0].v, state.entries[0].v) &&
              parsed.entries[1].m.numel() == 0,
          "optimizer section roundtrip bitwise");

    // Container: Q_32 tensors + sections.
    const std::string path32 = "fixture_qckpt_container.quant";
    {
        std::vector<std::pair<std::string, Tensor>> named;
        Tensor a(Shape{8}, DType::F32);
        fill_det(a, 1.0f);
        Tensor b(Shape{5}, DType::F32);
        fill_det(b, 2.0f);
        named.emplace_back("a.weight", a);
        named.emplace_back("b.weight", b);
        QckptHeader hdr{};
        std::memcpy(hdr.magic, "QCK1", 4);
        hdr.version = QCKPT_VERSION;
        hdr.flags = 0;
        hdr.num_tensors = 2;
        hdr.num_sections = 2;
        hdr.config_size = 0;
        QckptWriter writer(path32);
        writer.write_header(hdr, nullptr);
        check(qckpt_encode_tensors_into(writer, named, Format::Q_32, err),
              "qckpt encode Q_32: " + err);
        writer.write_sections({{"optimizer.adamw", opt_bytes},
                               {"trainer.meta", {9, 8, 7, 6, 5}}});
        writer.close();
    }
    QckptReader reader(path32);
    check(reader.valid(), "qckpt reader valid: " + reader.error());
    check(reader.verify_integrity(), "qckpt SHA256 verifies");
    check(reader.has_sha256_tag(), "qckpt SHA tag present");
    check(reader.tensor_names() == std::vector<std::string>({"a.weight", "b.weight"}),
          "qckpt tensor names");
    {
        Tensor a(Shape{8}, DType::F32);
        fill_det(a, 1.0f);
        check(tensors_bitwise_eq(reader.read_tensor("a.weight"), a),
              "qckpt Q_32 tensor bitwise roundtrip");
    }
    const auto sections = reader.sections();
    check(sections.size() == 2 && sections.at("optimizer.adamw") == opt_bytes &&
              sections.at("trainer.meta") == std::vector<uint8_t>({9, 8, 7, 6, 5}),
          "qckpt sections bitwise roundtrip");
    check(qckpt_require_sections(sections, {"optimizer.adamw", "trainer.meta"}, err),
          "qckpt require_sections accepts known set");
    check(!qckpt_require_sections(sections, {"optimizer.adamw"}, err) &&
              err.find("trainer.meta") != std::string::npos,
          "qckpt require_sections loud on unsupported section: " + err);

    // Q_8 native low-bit blocks: dequantized load equals codec roundtrip.
    const std::string pathq8 = "fixture_qckpt_q8.qckpt";
    {
        Tensor w(Shape{300}, DType::F32);
        fill_det(w, -1.5f);
        std::vector<std::pair<std::string, Tensor>> named;
        named.emplace_back("w", w);
        QckptHeader hdr{};
        std::memcpy(hdr.magic, "QCK1", 4);
        hdr.version = QCKPT_VERSION;
        hdr.flags = 0;
        hdr.num_tensors = 1;
        hdr.num_sections = 0;
        hdr.config_size = 0;
        QckptWriter writer(pathq8);
        writer.write_header(hdr, nullptr);
        check(qckpt_encode_tensors_into(writer, named, Format::Q_8, err),
              "qckpt encode Q_8: " + err);
        writer.write_sections({});
        writer.close();

        QckptReader rq(pathq8);
        check(rq.valid() && rq.verify_integrity(), "qckpt Q_8 valid+SHA: " + rq.error());
        // Independent expected: quantize+dequantize per 256-chunk via codec.
        Tensor expected(Shape{300}, DType::F32);
        {
            std::vector<uint8_t> idx, cb;
            check(quantize_block_all(Format::Q_8, w.data<float>(), 256, idx, cb),
                  "test-side Q_8 quantize block0");
            dequantize_block_all(Format::Q_8, idx.data(), idx.size(), cb.data(), cb.size(), 256,
                                 expected.data<float>());
            std::vector<uint8_t> idx2, cb2;
            check(quantize_block_all(Format::Q_8, w.data<float>() + 256, 44, idx2, cb2),
                  "test-side Q_8 quantize tail");
            dequantize_block_all(Format::Q_8, idx2.data(), idx2.size(), cb2.data(), cb2.size(),
                                 44, expected.data<float>() + 256);
        }
        check(tensors_bitwise_eq(rq.read_tensor("w"), expected),
              "qckpt Q_8 native blocks dequantize-identical (no FP master copy)");
        const auto blocks = rq.read_blocks("w");
        check(blocks.size() == 2 && blocks[0].format == Format::Q_8,
              "qckpt Q_8 two native blocks with Format id preserved");
    }

    // Loud failures: corrupt payload byte (SHA), bad version, bad magic,
    // truncated file, bad optimizer magic.
    {
        std::vector<uint8_t> bytes = read_file_bytes(path32);
        bytes[bytes.size() / 2] ^= 0xFF;
        write_file_bytes("fixture_qckpt_corrupt.qckpt", bytes);
        QckptReader bad("fixture_qckpt_corrupt.qckpt");
        check(bad.valid() && !bad.verify_integrity(),
              "qckpt corrupt payload fails SHA256 verification");
    }
    {
        std::vector<uint8_t> bytes = read_file_bytes(path32);
        bytes[6] = 0x80; // version major 1 -> 2
        write_file_bytes("fixture_qckpt_badver.qckpt", bytes);
        QckptReader bad("fixture_qckpt_badver.qckpt");
        check(!bad.valid() && bad.error().find("version") != std::string::npos,
              "qckpt bad version loud: " + bad.error());
    }
    {
        std::vector<uint8_t> bytes = read_file_bytes(path32);
        bytes[0] = 'X';
        write_file_bytes("fixture_qckpt_badmagic.qckpt", bytes);
        QckptReader bad("fixture_qckpt_badmagic.qckpt");
        check(!bad.valid() && bad.error().find("magic") != std::string::npos,
              "qckpt bad magic loud: " + bad.error());
    }
    {
        std::vector<uint8_t> bytes = read_file_bytes(path32);
        bytes.resize(bytes.size() / 2);
        write_file_bytes("fixture_qckpt_trunc.qckpt", bytes);
        QckptReader bad("fixture_qckpt_trunc.qckpt");
        check(!bad.valid(), "qckpt truncated file rejected: " + bad.error());
    }
    {
        QckptOptimizerState dummy;
        std::vector<uint8_t> junk = {'B', 'A', 'D', '!'};
        junk.resize(32, 0);
        check(!qckpt_parse_optimizer(junk.data(), junk.size(), dummy, err) &&
                  err.find("QOPT") != std::string::npos,
              "optimizer section bad magic loud: " + err);
    }
}

void set_det_grad(Tensor& t, float start) {
    Tensor g(t.shape(), DType::F32);
    fill_det(g, start);
    t.set_grad(std::move(g));
}

void test_dense_roundtrip_resume() {
    TransformerConfig cfg;
    cfg.vocab_size = 5;
    cfg.hidden_size = 8;
    cfg.num_layers = 1;
    cfg.num_heads = 2;
    cfg.num_kv_heads = 1;
    cfg.head_dim = 4;
    cfg.ffn_hidden_size = 16;
    cfg.max_seq_len = 64;
    cfg.rope_theta = 1000000.0f;

    DenseModel model(cfg);
    fill_det(model.tok_embeddings->weight, 1.0f);
    auto& blk = *model.layers[0];
    fill_det(blk.attention_norm.weight, 2.0f);
    blk.attention.q_norm.emplace(cfg.head_dim, cfg.norm_eps);
    fill_det(blk.attention.q_norm->weight, 3.0f);
    blk.attention.k_norm.emplace(cfg.head_dim, cfg.norm_eps);
    fill_det(blk.attention.k_norm->weight, 4.0f);
    fill_det(blk.attention.q_proj.weight, 5.0f);
    fill_det(blk.attention.q_proj.bias, 6.0f);
    fill_det(blk.attention.k_proj.weight, 7.0f);
    fill_det(blk.attention.k_proj.bias, 8.0f);
    fill_det(blk.attention.v_proj.weight, 9.0f);
    fill_det(blk.attention.o_proj.weight, 10.0f);
    fill_det(blk.ffn_norm.weight, 11.0f);
    fill_det(blk.ffn.gate_proj.weight, 12.0f);
    fill_det(blk.ffn.up_proj.weight, 13.0f);
    fill_det(blk.ffn.down_proj.weight, 14.0f);
    fill_det(model.norm->weight, 15.0f);
    fill_det(model.lm_head->weight, 16.0f);

    // Name map over every saved param (same names collect_named_tensors uses).
    std::unordered_map<const Tensor*, std::string> names;
    std::unordered_map<std::string, Tensor*> by_name;
    auto reg = [&](Tensor& t, const std::string& n) {
        names[&t] = n;
        by_name[n] = &t;
        t.requires_grad(true);
        set_det_grad(t, 0.5f);
    };
    reg(model.tok_embeddings->weight, "tok_embeddings.weight");
    reg(blk.attention_norm.weight, "layers.0.attention_norm.weight");
    reg(blk.attention.q_proj.weight, "layers.0.attention.q_proj.weight");
    reg(blk.attention.q_proj.bias, "layers.0.attention.q_proj.bias");
    reg(blk.attention.k_proj.weight, "layers.0.attention.k_proj.weight");
    reg(blk.attention.k_proj.bias, "layers.0.attention.k_proj.bias");
    reg(blk.attention.v_proj.weight, "layers.0.attention.v_proj.weight");
    reg(blk.attention.v_proj.bias, "layers.0.attention.v_proj.bias");
    reg(blk.attention.o_proj.weight, "layers.0.attention.o_proj.weight");
    reg(blk.attention.o_proj.bias, "layers.0.attention.o_proj.bias");
    reg(blk.attention.q_norm->weight, "layers.0.attention.q_norm.weight");
    reg(blk.attention.k_norm->weight, "layers.0.attention.k_norm.weight");
    reg(blk.ffn_norm.weight, "layers.0.ffn_norm.weight");
    reg(blk.ffn.gate_proj.weight, "layers.0.ffn.gate_proj.weight");
    reg(blk.ffn.up_proj.weight, "layers.0.ffn.up_proj.weight");
    reg(blk.ffn.down_proj.weight, "layers.0.ffn.down_proj.weight");
    reg(model.norm->weight, "norm.weight");
    reg(model.lm_head->weight, "lm_head.weight");

    AdamW opt(0.01f, 0.9f, 0.999f, 1e-8f, 0.01f);
    for (auto& kv : by_name) opt.add_param(kv.second);
    opt.step();
    opt.step();
    opt.step();
    check(opt.step_count() == 3, "dense fixture optimizer stepped 3x");

    QckptOptimizerState ostate;
    std::string err;
    check(qckpt_optimizer_from_adamw(opt, names, ostate, err),
          "dense optimizer section build: " + err);
    std::vector<uint8_t> opt_bytes;
    check(qckpt_serialize_optimizer(ostate, opt_bytes, err), "dense optimizer serialize: " + err);

    model.save_qckpt("fixture_dense_rt.qckpt", Format::Q_32,
                     {{"optimizer.adamw", opt_bytes}, {"trainer.meta", {1, 2, 3}}});

    // A continues one more step; snapshot params.
    opt.step();
    Tensor snapshot_qnorm = blk.attention.q_norm->weight.clone();

    DenseModel loaded;
    const auto sections = loaded.load_qckpt("fixture_dense_rt.qckpt");
    check(sections.count("optimizer.adamw") == 1 &&
              sections.at("optimizer.adamw") == opt_bytes,
          "dense load_qckpt returns optimizer section bitwise");
    AdamW opt2(0.01f, 0.9f, 0.999f, 1e-8f, 0.01f);
    std::unordered_map<std::string, Tensor*> by_name2;
    auto reg2 = [&](Tensor& t, const std::string& n) {
        by_name2[n] = &t;
        t.requires_grad(true);
        set_det_grad(t, 0.5f);
        opt2.add_param(&t);
    };
    auto& blk2 = *loaded.layers[0];
    reg2(loaded.tok_embeddings->weight, "tok_embeddings.weight");
    reg2(blk2.attention_norm.weight, "layers.0.attention_norm.weight");
    reg2(blk2.attention.q_proj.weight, "layers.0.attention.q_proj.weight");
    reg2(blk2.attention.q_proj.bias, "layers.0.attention.q_proj.bias");
    reg2(blk2.attention.k_proj.weight, "layers.0.attention.k_proj.weight");
    reg2(blk2.attention.k_proj.bias, "layers.0.attention.k_proj.bias");
    reg2(blk2.attention.v_proj.weight, "layers.0.attention.v_proj.weight");
    reg2(blk2.attention.v_proj.bias, "layers.0.attention.v_proj.bias");
    reg2(blk2.attention.o_proj.weight, "layers.0.attention.o_proj.weight");
    reg2(blk2.attention.o_proj.bias, "layers.0.attention.o_proj.bias");
    reg2(blk2.attention.q_norm->weight, "layers.0.attention.q_norm.weight");
    reg2(blk2.attention.k_norm->weight, "layers.0.attention.k_norm.weight");
    reg2(blk2.ffn_norm.weight, "layers.0.ffn_norm.weight");
    reg2(blk2.ffn.gate_proj.weight, "layers.0.ffn.gate_proj.weight");
    reg2(blk2.ffn.up_proj.weight, "layers.0.ffn.up_proj.weight");
    reg2(blk2.ffn.down_proj.weight, "layers.0.ffn.down_proj.weight");
    reg2(loaded.norm->weight, "norm.weight");
    reg2(loaded.lm_head->weight, "lm_head.weight");

    QckptOptimizerState parsed;
    check(qckpt_parse_optimizer(opt_bytes.data(), opt_bytes.size(), parsed, err),
          "dense optimizer parse: " + err);
    check(qckpt_restore_adamw(opt2, parsed, by_name2, err),
          "dense optimizer restore: " + err);
    check(opt2.step_count() == 3, "dense restored optimizer step == 3");
    opt2.step();

    check(tensors_bitwise_eq(blk.attention.q_norm->weight, snapshot_qnorm),
          "dense resume: A q_norm snapshot sane");
    check(tensors_bitwise_eq(blk2.attention.q_norm->weight, snapshot_qnorm),
          "dense resume-step params bitwise equal (q_norm)");
    check(tensors_bitwise_eq(blk.attention.q_proj.weight, blk2.attention.q_proj.weight),
          "dense resume-step params bitwise equal (q_proj)");
    check(tensors_bitwise_eq(blk.attention.k_norm->weight, blk2.attention.k_norm->weight),
          "dense resume-step params bitwise equal (k_norm)");

    Tensor ids(Shape{1, 2});
    Tensor pos(Shape{1, 2});
    ids.data<float>()[0] = 3.0f;
    ids.data<float>()[1] = 4.0f;
    pos.data<float>()[0] = 0.0f;
    pos.data<float>()[1] = 1.0f;
    const Tensor la = model.forward(ids, pos, nullptr);
    const Tensor lb = loaded.forward(ids, pos, nullptr);
    bool same = la.numel() == lb.numel();
    for (int64_t i = 0; i < la.numel() && same; ++i)
        same = std::memcmp(&la.data<float>()[i], &lb.data<float>()[i], sizeof(float)) == 0;
    check(same, "dense resume-step logits bitwise equal");
}

void test_moe_roundtrip_and_mismatch() {
    TransformerConfig cfg;
    cfg.vocab_size = 5;
    cfg.hidden_size = 8;
    cfg.num_layers = 1;
    cfg.num_heads = 2;
    cfg.num_kv_heads = 1;
    cfg.head_dim = 4;
    cfg.ffn_hidden_size = 16;
    cfg.max_seq_len = 64;
    quant::moe::MoEAllConfig moe_cfg;
    moe_cfg.num_experts = 2;
    moe_cfg.top_k = 1;
    moe_cfg.expert_hidden_size = 8;
    moe_cfg.use_shared_expert = true;
    moe_cfg.num_shared_experts = 1;

    MoEModel model(cfg, moe_cfg);
    fill_det(model.tok_embeddings->weight, 1.0f);
    auto& blk = model.layers[0];
    fill_det(blk.attention_norm.weight, 2.0f);
    blk.attention.q_norm.emplace(cfg.head_dim, cfg.norm_eps);
    fill_det(blk.attention.q_norm->weight, 3.0f);
    blk.attention.k_norm.emplace(cfg.head_dim, cfg.norm_eps);
    fill_det(blk.attention.k_norm->weight, 4.0f);
    fill_det(blk.attention.q_proj.weight, 5.0f);
    fill_det(blk.attention.q_proj.bias, 6.0f);
    fill_det(blk.attention.k_proj.weight, 7.0f);
    fill_det(blk.attention.v_proj.weight, 9.0f);
    fill_det(blk.attention.o_proj.weight, 10.0f);
    fill_det(blk.ffn_norm.weight, 11.0f);
    fill_det(blk.moe->router_weight.weight, 12.0f);
    for (auto& e : blk.moe->experts) {
        fill_det(e.gate_proj.weight, 13.0f);
        fill_det(e.up_proj.weight, 14.0f);
        fill_det(e.down_proj.weight, 15.0f);
    }
    if (blk.shared_expert) {
        fill_det(blk.shared_expert->gate_proj.weight, 17.0f);
        fill_det(blk.shared_expert->up_proj.weight, 18.0f);
        fill_det(blk.shared_expert->down_proj.weight, 19.0f);
    }
    fill_det(model.norm->weight, 20.0f);
    fill_det(model.lm_head->weight, 21.0f);

    model.save_qckpt("fixture_moe_rt.qckpt", Format::Q_32, {{"trainer.meta", {42}}});

    MoEModel loaded(cfg, moe_cfg);
    bool ok = true;
    try {
        loaded.load_qckpt("fixture_moe_rt.qckpt");
    } catch (const std::exception& e) {
        ok = false;
        check(false, std::string("MoE .qckpt load succeeds: ") + e.what());
    }
    if (ok) {
        check(loaded.layers[0].attention.q_norm.has_value() &&
                  tensors_bitwise_eq(loaded.layers[0].attention.q_norm->weight,
                                     blk.attention.q_norm->weight),
              "MoE roundtrip q_norm bitwise");
        check(tensors_bitwise_eq(loaded.layers[0].moe->experts[1].gate_proj.weight,
                                 blk.moe->experts[1].gate_proj.weight),
              "MoE roundtrip expert.1 gate bitwise");
        check(tensors_bitwise_eq(loaded.layers[0].moe->router_weight.weight,
                                 blk.moe->router_weight.weight),
              "MoE roundtrip router bitwise");
        Tensor ids(Shape{1, 2});
        Tensor pos(Shape{1, 2});
        ids.data<float>()[0] = 3.0f;
        ids.data<float>()[1] = 4.0f;
        pos.data<float>()[0] = 0.0f;
        pos.data<float>()[1] = 1.0f;
        const Tensor la = model.forward(ids, pos, nullptr);
        const Tensor lb = loaded.forward(ids, pos, nullptr);
        bool same = la.numel() == lb.numel();
        for (int64_t i = 0; i < la.numel() && same; ++i)
            same = std::memcmp(&la.data<float>()[i], &lb.data<float>()[i], sizeof(float)) == 0;
        check(same, "MoE save->load logits bitwise equal");
    }

    quant::moe::MoEAllConfig wrong = moe_cfg;
    wrong.num_experts = 3;
    MoEModel mismatched(cfg, wrong);
    bool threw = false;
    std::string what;
    try {
        mismatched.load_qckpt("fixture_moe_rt.qckpt");
    } catch (const std::exception& e) {
        threw = true;
        what = e.what();
    }
    check(threw && what.find("num_experts") != std::string::npos,
          "MoE .qckpt moe_config mismatch loud by field: " + what);
}

void test_trainer_qckpt_suffix() {
    TransformerConfig cfg;
    cfg.vocab_size = 5;
    cfg.hidden_size = 8;
    cfg.num_layers = 1;
    cfg.num_heads = 2;
    cfg.num_kv_heads = 1;
    cfg.head_dim = 4;
    cfg.ffn_hidden_size = 16;
    cfg.max_seq_len = 64;
    DenseModel model(cfg);
    fill_det(model.tok_embeddings->weight, 1.0f);
    fill_det(model.lm_head->weight, 2.0f);
    BPETokenizer tokenizer;
    Trainer trainer(&model, &tokenizer);
    AdamW opt(0.01f, 0.9f, 0.999f, 1e-8f, 0.01f);
    trainer.compile(&opt);
    for (Tensor* p : trainer.get_model_params()) {
        p->requires_grad(true);
        set_det_grad(*p, 0.25f);
    }
    opt.step();
    opt.step();
    const std::string path = "fixture_trainer_rt.qckpt";
    trainer.save_checkpoint(path);
    check(std::filesystem::exists(path), "Trainer .qckpt checkpoint written");
    check(!std::filesystem::exists(path + ".opt"),
          "Trainer .qckpt writes no .opt sidecar");

    DenseModel model2(cfg);
    BPETokenizer tokenizer2;
    Trainer trainer2(&model2, &tokenizer2);
    AdamW opt2(0.01f, 0.9f, 0.999f, 1e-8f, 0.01f);
    trainer2.compile(&opt2);
    bool ok = true;
    try {
        trainer2.load_checkpoint(path);
    } catch (const std::exception& e) {
        ok = false;
        check(false, std::string("Trainer .qckpt load succeeds: ") + e.what());
    }
    if (ok) {
        check(opt2.step_count() == 2, "Trainer .qckpt optimizer step restored");
        check(tensors_bitwise_eq(model2.tok_embeddings->weight, model.tok_embeddings->weight) &&
                  tensors_bitwise_eq(model2.lm_head->weight, model.lm_head->weight),
              "Trainer .qckpt params bitwise after load");
    }
}

} // namespace

int main() {
    // Deterministic fixture reset (stale files from older format iterations
    // must never be reused).
    for (const char* f : {"fixture_qckpt_container.quant", "fixture_qckpt_q8.qckpt",
                          "fixture_qckpt_corrupt.qckpt", "fixture_qckpt_badver.qckpt",
                          "fixture_qckpt_badmagic.qckpt", "fixture_qckpt_trunc.qckpt",
                          "fixture_dense_rt.qckpt", "fixture_moe_rt.qckpt",
                          "fixture_trainer_rt.qckpt"}) {
        std::error_code ec;
        std::filesystem::remove(f, ec);
    }
    test_container_roundtrip_and_loud();
    test_dense_roundtrip_resume();
    test_moe_roundtrip_and_mismatch();
    test_trainer_qckpt_suffix();
    if (failures != 0) {
        std::fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("test_qckpt: all checks passed\n");
    return 0;
}

// SPDX-License-Identifier: Apache-2.0
// Fusion change notice: new Fusion-authored test. Exercises the filled
// L5 core seams (vocab ops + sampler ops) against the landed engines.
#include "fusion/common/fusion_common.h"
#include "fusion/common/fusion_core_seam_bindings.h"
#include "quant/vocab.h"

#include <cmath>
#include <cstdio>
#include <cstring>

static int failures = 0;
#define CHECK(cond)                                                     \
    do {                                                                \
        if (!(cond)) {                                                  \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++failures;                                                 \
        }                                                               \
    } while (0)

int main() {
    // ---- tiny BPE vocab -------------------------------------------------
    quant::VocabConfig cfg;
    cfg.type = quant::VocabType::Bpe;
    cfg.pre_type = quant::PreType::Default;
    cfg.tokens = {
        {"<unk>", 0.0f, quant::TokenAttr::Unknown},
        {"a", 0.0f, quant::TokenAttr::Normal},
        {"b", 0.0f, quant::TokenAttr::Normal},
        {"ab", 0.0f, quant::TokenAttr::Normal},
        {"</s>", 0.0f, quant::TokenAttr::Control},
        {std::string(40, 'x'), 0.0f, quant::TokenAttr::Normal},
    };
    cfg.merges = {"a b"};
    cfg.unk_id = 0;
    cfg.eos_id = 4;
    quant::Vocab vocab(cfg);
    const fusion_vocab * wv = fusion_core_seam_wrap_vocab(&vocab);
    const fusion_vocab_ops * vops = fusion_core_seam_vocab_ops();
    CHECK(vops != nullptr);
    CHECK(vops->n_tokens(wv) == 6);
    CHECK(std::string(vops->get_text(wv, 1)) == "a");
    CHECK((vops->get_attr(wv, 0) & FUSION_TOKEN_ATTR_UNKNOWN) != 0);
    CHECK(vops->is_eog(wv, 4));
    CHECK(vops->eos_token(wv) == 4);
    CHECK(vops->bos_token(wv) == quant::kNoToken);
    fusion_token out[4] = {0, 0, 0, 0};
    const int32_t n = vops->tokenize(wv, "ab", 2, out, 4, false, false);
    CHECK(n == 1 && out[0] == 3);
    char buf[64] = {};
    const int64_t pn = vops->token_to_piece(wv, 3, buf, (int32_t)sizeof(buf), 0, true);
    CHECK(pn == 2 && std::string(buf, buf + pn) == "ab");
    // consumer path incl. >32-char piece resize (negative-need contract)
    const std::string long_piece = fusion_token_to_piece(wv, vops, 5, 0, true);
    CHECK(long_piece == std::string(40, 'x'));
    int32_t n_sup = -1;
    const fusion_token * sup = vops->get_suppress_tokens(wv, &n_sup);
    CHECK(n_sup == 0);
    (void)sup;

    // ---- sampler ops ----------------------------------------------------
    const fusion_core_sampler_ops * sops = fusion_core_seam_sampler_ops();
    CHECK(sops != nullptr && sops->init_greedy && sops->sampler_apply);
    {
        fusion_core_sampler * chain = sops->chain_init(nullptr);
        sops->chain_add(chain, sops->init_greedy());
        fusion_token_data data[3] = {{0, 0.0f, 0.0f}, {1, 5.0f, 0.0f}, {2, 1.0f, 0.0f}};
        fusion_token_data_array arr{data, 3, -1, false};
        sops->sampler_apply(chain, &arr);
        CHECK(arr.selected >= 0 && arr.data[arr.selected].id == 1);
        sops->sampler_free(chain);
    }
    {
        fusion_core_sampler * chain = sops->chain_init(nullptr);
        sops->chain_add(chain, sops->init_top_k(1));
        sops->chain_add(chain, sops->init_dist(42));
        fusion_token_data data[3] = {{0, 0.0f, 0.0f}, {1, 5.0f, 0.0f}, {2, 1.0f, 0.0f}};
        fusion_token_data_array arr{data, 3, -1, false};
        sops->sampler_apply(chain, &arr);
        CHECK(arr.selected >= 0 && arr.data[arr.selected].id == 1);
        sops->sampler_free(chain);
    }
    {
        fusion_core_sampler * pen = sops->init_penalties(6, 0, 2.0f, 0.0f, 0.0f);
        sops->sampler_accept(pen, 1);
        sops->sampler_accept(pen, 1);
        fusion_core_sampler * chain = sops->chain_init(nullptr);
        sops->chain_add(chain, pen);
        sops->chain_add(chain, sops->init_greedy());
        fusion_token_data data[2] = {{1, 4.0f, 0.0f}, {2, 3.0f, 0.0f}};
        fusion_token_data_array arr{data, 2, -1, false};
        sops->sampler_apply(chain, &arr);
        CHECK(arr.selected >= 0 && arr.data[arr.selected].id == 2);
        sops->sampler_free(chain);
    }
    {
        fusion_core_sampler * grmr = sops->init_grammar(wv, "root ::= \"a\" \"b\"\n", "root");
        CHECK(grmr != nullptr);
        if (grmr) {
            fusion_token_data data[4] = {{1, 0.0f, 0.0f}, {2, 10.0f, 0.0f}, {3, 0.0f, 0.0f}, {5, 0.0f, 0.0f}};
            fusion_token_data_array arr{data, 4, -1, false};
            sops->sampler_apply(grmr, &arr);
            CHECK(data[0].logit != -INFINITY);
            CHECK(data[1].logit == -INFINITY);
            sops->sampler_accept(grmr, 1);
            fusion_token_data data2[4] = {{1, 0.0f, 0.0f}, {2, 10.0f, 0.0f}, {3, 0.0f, 0.0f}, {5, 0.0f, 0.0f}};
            fusion_token_data_array arr2{data2, 4, -1, false};
            sops->sampler_apply(grmr, &arr2);
            CHECK(data2[0].logit == -INFINITY);
            CHECK(data2[1].logit != -INFINITY);
            sops->sampler_free(grmr);
        }
    }

    if (failures == 0) {
        std::printf("test_fusion_seams: ALL OK\n");
        return 0;
    }
    std::printf("test_fusion_seams: %d failure(s)\n", failures);
    return 1;
}

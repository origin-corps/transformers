// arch_factory.cpp - QuantArch registry + model factory (W0 completion).
//
// Change notice: new Fusion registry/factory for the pinned upstream
// architecture wave (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843).
// Changed: implemented archs resolve to concrete Fusion models;
// all other catalog entries resolve to explicit Unsupported results
// carrying target wave + test tag (upstream-test-excluded set ported
// from the pinned arch test skip list); GGUF wire strings unchanged.

#include <quant/arch_models.h>
#include <quant/mock_gguf.h>
#include <quant/arch_registry.h>
#include <quant/quant_arch_load.h>

#include <cstring>

#include <array>
#include <stdexcept>

namespace quant {
namespace {

constexpr std::array<const char*, 186> kWireNames = {
#include "arch_wire_names.inc"
};

bool is_implemented_arch(QuantArch arch) {
    switch (arch) {
        case QuantArch::Llama:
        case QuantArch::Qwen:
        case QuantArch::Qwen2:
        case QuantArch::Qwen3:
        case QuantArch::Baichuan:
        case QuantArch::Exaone:
        case QuantArch::Exaone4:
        case QuantArch::Internlm2:
        case QuantArch::Smollm3:
        case QuantArch::Arcee:
        case QuantArch::Qwen2moe:
        case QuantArch::Qwen3moe:
        case QuantArch::Granite:
        case QuantArch::GraniteSwa:
        case QuantArch::GraniteMoe:
        case QuantArch::Minicpm:
        case QuantArch::Olmo:
        case QuantArch::Olmo2:
        case QuantArch::Olmoe:
        case QuantArch::Xverse:
        case QuantArch::SeedOss:
        case QuantArch::Plamo:
        case QuantArch::Plamo3:
        case QuantArch::Bailingmoe:
        case QuantArch::Codeshell:
        case QuantArch::Falcon:
        case QuantArch::Gptneox:
        case QuantArch::Starcoder2:
        case QuantArch::Bloom:
        case QuantArch::Phi2:
        case QuantArch::Orion:
        case QuantArch::Smallthinker:
        case QuantArch::OpenaiMoe:
        case QuantArch::CommandR:
        case QuantArch::Stablelm:
        case QuantArch::Maincoder:
        case QuantArch::Openelm:
        case QuantArch::Cohere2:
        case QuantArch::Gemma:
        case QuantArch::Gemma2:
        case QuantArch::Gemma3:
        case QuantArch::Refact:
        case QuantArch::Mpt:
        case QuantArch::Apertus:
        case QuantArch::Spark25:
        case QuantArch::Talkie:
        case QuantArch::Nanbeige:
        case QuantArch::Deci:
        case QuantArch::Minicpm3:
        case QuantArch::Plamo2:
        case QuantArch::Llada:
        case QuantArch::Bitnet:
        case QuantArch::Arctic:
        case QuantArch::DomynEdge:
        case QuantArch::Ricursive:
        case QuantArch::HyV3:
        case QuantArch::Grok:
        case QuantArch::Limite:
        case QuantArch::Eagle3:
        case QuantArch::Raon1Mini:
        case QuantArch::Llama4:
        case QuantArch::Chatglm:
        case QuantArch::Glm4:
        case QuantArch::Mistral3:
        case QuantArch::Jais:
        case QuantArch::Mellum:
        case QuantArch::HunyuanDense:
        case QuantArch::Jais2:
        case QuantArch::Nemotron:
        case QuantArch::Gpt2:
        case QuantArch::Starcoder:
        case QuantArch::Rnd1:
        case QuantArch::HunyuanMoe:
        case QuantArch::MinimaxM2:
        case QuantArch::Phimoe:
        case QuantArch::Ernie45:
        case QuantArch::Ernie45Moe:
        case QuantArch::Dots1:
        case QuantArch::Phi3:
        case QuantArch::Mamba:
        case QuantArch::Mamba2:
        case QuantArch::FalconH1:
        case QuantArch::Bailingmoe2:
        case QuantArch::Dbrx:
        case QuantArch::Afmoe:
        case QuantArch::Deepseek:
        case QuantArch::Lfm2:
        case QuantArch::Lfm2moe:
        case QuantArch::Glm4Moe:
        case QuantArch::Jamba:
        case QuantArch::GraniteHybrid:
        case QuantArch::Grovemoe:
        case QuantArch::LladaMoe:
        case QuantArch::Minicpm5Moe:
        case QuantArch::NemotronH:
        case QuantArch::NemotronHMoe:
        case QuantArch::Cohere2moe:
        case QuantArch::ExaoneMoe:
        case QuantArch::Laguna:
        case QuantArch::Lfm3:
        case QuantArch::MaionCoder:
        case QuantArch::Deepseek2:
        case QuantArch::GlmDsa:
        case QuantArch::Deepseek32:
        case QuantArch::Dots3note:
        case QuantArch::Dream:
        case QuantArch::Flint:
        case QuantArch::Kolibri1:
        case QuantArch::Beam:
        case QuantArch::Maple:
        case QuantArch::CloverMoe:
        case QuantArch::Ergo:
        case QuantArch::Qwen35:
        case QuantArch::Qwen35moe:
        case QuantArch::Qwen3next:
        case QuantArch::Bailingmoe3:
        case QuantArch::KimiLinear:
        case QuantArch::Minimax01:
        case QuantArch::MuseSpark:
        case QuantArch::Step35:
        case QuantArch::Mimo2:
        case QuantArch::Zaya1:
        case QuantArch::Mistral4:
        case QuantArch::PanguEmbed:
        case QuantArch::HrmText:
        case QuantArch::K2Horizon:
        case QuantArch::Gemma4:
        case QuantArch::Gemma4Assistant:
        case QuantArch::Qwen2vl:
        case QuantArch::Paddleocr:
        case QuantArch::HunyuanVl:
        case QuantArch::Cogvlm:
        case QuantArch::MuseGlimmer:
        case QuantArch::MistralLarge4:
        case QuantArch::Deepseek4:
        case QuantArch::Deepseek41:
        case QuantArch::HyV4:
        case QuantArch::Xing40:
        case QuantArch::KimiK3:
        case QuantArch::KimiK31:
        case QuantArch::MinimaxM3:
        case QuantArch::Dflash:
        case QuantArch::Glm5Next:
        case QuantArch::Metis16:
        case QuantArch::HyV4Flash:
        case QuantArch::Inkling2:
        case QuantArch::Inkling2Loop:
        case QuantArch::Qwen4exp:
            return true;
        default:
            return false;
    }
}

// Upstream arch-test skip set at the pin (unconditional branch of the
// test's arch_supported predicate), kept as data with reasons.
const char* excluded_reason(QuantArch arch) {
    switch (arch) {
        case QuantArch::Clip: return "no usable implementation upstream";
        case QuantArch::Chameleon: return "half-implemented upstream, slated for removal";
        case QuantArch::WavtokenizerDec: return "upstream backend crash";
        case QuantArch::GraniteSwitch: return "upstream adapter fixture";
        case QuantArch::LlamaEmbed:
        case QuantArch::GemmaEmbedding:
        case QuantArch::GemmaEmbedding2:
        case QuantArch::T5encoder:
            return "embedding models inconsistent in upstream test";
        case QuantArch::Rwkv6:
        case QuantArch::Rwkv6qwen2:
        case QuantArch::Rwkv7:
        case QuantArch::Arwkv7:
            return "upstream rwkv tests hang";
        case QuantArch::Bert:
        case QuantArch::ModernBert:
        case QuantArch::NomicBert:
        case QuantArch::NomicBertMoe:
        case QuantArch::NeoBert:
        case QuantArch::JinaBertV2:
        case QuantArch::JinaBertV3:
        case QuantArch::Eurobert:
            return "upstream test lacks vocab for encoder archs";
        case QuantArch::Kokoro:
        case QuantArch::TinyVoca:
            return "encoder without memory in upstream test";
        case QuantArch::Plm: return "upstream tensor shapes";
        case QuantArch::Clef:
        case QuantArch::ClefOmni:
        case QuantArch::VllmDecision2:
            return "decision-head tensors missing upstream";
        case QuantArch::Deepseek2ocr: return "excluded in upstream test";
        default: return nullptr;
    }
}

ArchRegistryEntry make_entry(QuantArch arch) {
    ArchRegistryEntry e;
    e.arch = arch;
    const int idx = static_cast<int>(arch);
    e.wire_name = (idx >= 0 && idx < static_cast<int>(kWireNames.size())) ? kWireNames[static_cast<size_t>(idx)] : "unknown";
    if (arch == QuantArch::Unknown) {
        e.status = ArchStatus::kUnknownSentinel;
        e.wave = 0;
        e.test_tag = "sentinel";
        e.note = "catalog sentinel, never a real arch";
        return e;
    }
    if (arch == QuantArch::Gptj) {
        e.status = ArchStatus::kNoImplementation;
        e.wave = 2;
        e.test_tag = "upstream-test-excluded";
        e.note = "enum-only slot upstream (no builder exists)";
        return e;
    }
    if (is_implemented_arch(arch)) {
        e.status = ArchStatus::kImplemented;
        switch (arch) {
            case QuantArch::Llama:
            case QuantArch::Qwen:
            case QuantArch::Qwen2:
            case QuantArch::Qwen3:
                e.wave = 2;
                break;
            default:
                e.wave = 3;
                break;
        }
        e.test_tag = "mock-verified";
        e.note = "concrete model + builder, mock-file graph test";
        switch (arch) {
            case QuantArch::Codeshell:
            case QuantArch::Falcon:
            case QuantArch::Gptneox:
            case QuantArch::Starcoder2:
            case QuantArch::Bloom:
            case QuantArch::Phi2:
            case QuantArch::Orion:
                e.wave = 4;
                break;
            case QuantArch::Smallthinker:
            case QuantArch::OpenaiMoe:
            case QuantArch::CommandR:
            case QuantArch::Stablelm:
            case QuantArch::Maincoder:
            case QuantArch::Openelm:
            case QuantArch::Jais2:
            case QuantArch::Nemotron:
            case QuantArch::Gpt2:
            case QuantArch::Starcoder:
            case QuantArch::Rnd1:
            case QuantArch::HunyuanMoe:
            case QuantArch::MinimaxM2:
            case QuantArch::Phimoe:
            case QuantArch::Ernie45:
            case QuantArch::Ernie45Moe:
            case QuantArch::Dots1:
            case QuantArch::Phi3:
            case QuantArch::Mamba:
            case QuantArch::Mamba2:
            case QuantArch::FalconH1:
            case QuantArch::Bailingmoe2:
            case QuantArch::Dbrx:
            case QuantArch::Afmoe:
            case QuantArch::Deepseek:
            case QuantArch::Lfm2:
            case QuantArch::Lfm2moe:
            case QuantArch::Glm4Moe:
            case QuantArch::Jamba:
            case QuantArch::GraniteHybrid:
            case QuantArch::Grovemoe:
            case QuantArch::LladaMoe:
            case QuantArch::Minicpm5Moe:
                e.wave = 5;
                break;
            case QuantArch::GraniteSwa:
            case QuantArch::Mellum:
            case QuantArch::Olmo:
            case QuantArch::Exaone4:
            case QuantArch::Plamo3:
            case QuantArch::Gemma:
            case QuantArch::Gemma2:
            case QuantArch::Gemma3:
            case QuantArch::Refact:
            case QuantArch::Mpt:
            case QuantArch::Apertus:
            case QuantArch::Spark25:
            case QuantArch::Talkie:
            case QuantArch::Nanbeige:
            case QuantArch::Deci:
            case QuantArch::Minicpm3:
            case QuantArch::Plamo2:
            case QuantArch::Llada:
            case QuantArch::Bitnet:
            case QuantArch::Arctic:
            case QuantArch::DomynEdge:
            case QuantArch::Ricursive:
            case QuantArch::HyV3:
            case QuantArch::Grok:
            case QuantArch::Limite:
            case QuantArch::Eagle3:
            case QuantArch::Raon1Mini:
            case QuantArch::Llama4:
            case QuantArch::Chatglm:
            case QuantArch::Glm4:
            case QuantArch::Mistral3:
            case QuantArch::HunyuanDense:
            case QuantArch::Cohere2:
            case QuantArch::Jais:
            case QuantArch::NemotronH:
            case QuantArch::NemotronHMoe:
            case QuantArch::Cohere2moe:
            case QuantArch::ExaoneMoe:
            case QuantArch::Laguna:
            case QuantArch::Lfm3:
            case QuantArch::MaionCoder:
            case QuantArch::Deepseek2:
            case QuantArch::GlmDsa:
            case QuantArch::Deepseek32:
            case QuantArch::Dots3note:
            case QuantArch::Dream:
            case QuantArch::Flint:
            case QuantArch::Kolibri1:
            case QuantArch::Beam:
            case QuantArch::Maple:
            case QuantArch::CloverMoe:
            case QuantArch::Ergo:
            case QuantArch::Qwen35:
            case QuantArch::Qwen35moe:
            case QuantArch::Qwen3next:
            case QuantArch::Bailingmoe3:
            case QuantArch::KimiLinear:
            case QuantArch::Minimax01:
            case QuantArch::MuseSpark:
            case QuantArch::Step35:
            case QuantArch::Mimo2:
            case QuantArch::Zaya1:
            case QuantArch::Mistral4:
            case QuantArch::PanguEmbed:
            case QuantArch::HrmText:
            case QuantArch::K2Horizon:
            case QuantArch::Gemma4:
            case QuantArch::Gemma4Assistant:
            case QuantArch::Qwen2vl:
            case QuantArch::Paddleocr:
            case QuantArch::HunyuanVl:
            case QuantArch::Cogvlm:
            case QuantArch::MuseGlimmer:
            case QuantArch::MistralLarge4:
            case QuantArch::Deepseek4:
            case QuantArch::Deepseek41:
            case QuantArch::HyV4:
            case QuantArch::Xing40:
        case QuantArch::KimiK3:
        case QuantArch::KimiK31:
        case QuantArch::MinimaxM3:
        case QuantArch::Dflash:
        case QuantArch::Glm5Next:
        case QuantArch::Metis16:
        case QuantArch::HyV4Flash:
        case QuantArch::Inkling2:
        case QuantArch::Inkling2Loop:
        case QuantArch::Qwen4exp:
                e.wave = 6;
                break;
            default:
                break;
        }
        return e;
    }
    if (const char* reason = excluded_reason(arch)) {
        e.status = ArchStatus::kExcludedUpstreamTest;
        e.wave = 3;
        e.test_tag = "upstream-test-excluded";
        e.note = reason;
        return e;
    }
    e.status = ArchStatus::kPending;
    e.wave = 3;
    e.test_tag = "pending-mock";
    e.note = "catalogued; builder lands in a later wave";
    return e;
}

const std::array<ArchRegistryEntry, 186>& registry_table() {
    static const std::array<ArchRegistryEntry, 186> table = [] {
        std::array<ArchRegistryEntry, 186> t{};
        for (int i = 0; i < 186; ++i) {
            t[static_cast<size_t>(i)] = make_entry(static_cast<QuantArch>(i));
        }
        return t;
    }();
    return table;
}

std::unique_ptr<FusionArchModelBase> make_concrete(QuantArch arch) {
    switch (arch) {
        case QuantArch::Llama: return std::make_unique<FusionDenseArchModelOne>();
        case QuantArch::Qwen: return std::make_unique<FusionQwenModel>();
        case QuantArch::Qwen2: return std::make_unique<FusionQwen2Model>();
        case QuantArch::Qwen3: return std::make_unique<FusionQwen3Model>();
        case QuantArch::Baichuan: return std::make_unique<FusionBaichuanModel>();
        case QuantArch::Exaone: return std::make_unique<FusionExaoneModel>();
        case QuantArch::Exaone4: return std::make_unique<FusionExaone4Model>();
        case QuantArch::Internlm2: return std::make_unique<FusionInternlm2Model>();
        case QuantArch::Smollm3: return std::make_unique<FusionSmolLm3Model>();
        case QuantArch::Arcee: return std::make_unique<FusionArceeModel>();
        case QuantArch::Qwen2moe: return std::make_unique<FusionQwen2MoeModel>();
        case QuantArch::Qwen3moe: return std::make_unique<FusionQwen3MoeModel>();
        case QuantArch::Granite: return std::make_unique<FusionGraniteModel>();
        case QuantArch::GraniteSwa: return std::make_unique<FusionGraniteSwaModel>();
        case QuantArch::GraniteMoe: return std::make_unique<FusionGraniteMoeModel>();
        case QuantArch::Minicpm: return std::make_unique<FusionMiniCpmModel>();
        case QuantArch::Olmo: return std::make_unique<FusionOlmoModel>();
        case QuantArch::Olmo2: return std::make_unique<FusionOlmo2Model>();
        case QuantArch::Olmoe: return std::make_unique<FusionOlmoeModel>();
        case QuantArch::Xverse: return std::make_unique<FusionXverseModel>();
        case QuantArch::SeedOss: return std::make_unique<FusionSeedOssModel>();
        case QuantArch::Plamo: return std::make_unique<FusionPlamoModel>();
        case QuantArch::Plamo3: return std::make_unique<FusionPlamo3Model>();
        case QuantArch::Bailingmoe: return std::make_unique<FusionBailingMoeModel>();
        case QuantArch::Codeshell: return std::make_unique<FusionCodeshellModel>();
        case QuantArch::Falcon: return std::make_unique<FusionFalconModel>();
        case QuantArch::Gptneox: return std::make_unique<FusionGptneoxModel>();
        case QuantArch::Starcoder2: return std::make_unique<FusionStarcoder2Model>();
        case QuantArch::Bloom: return std::make_unique<FusionBloomModel>();
        case QuantArch::Phi2: return std::make_unique<FusionPhi2Model>();
        case QuantArch::Orion: return std::make_unique<FusionOrionModel>();
        case QuantArch::Smallthinker: return std::make_unique<FusionSmallThinkerModel>();
        case QuantArch::OpenaiMoe: return std::make_unique<FusionOpenaiMoeModel>();
        case QuantArch::Cohere2: return std::make_unique<FusionCohere2Model>();
        case QuantArch::CommandR: return std::make_unique<FusionCommandRModel>();
        case QuantArch::Gemma: return std::make_unique<FusionGemmaModel>();
        case QuantArch::Gemma2: return std::make_unique<FusionGemma2Model>();
        case QuantArch::Gemma3: return std::make_unique<FusionGemma3Model>();
        case QuantArch::Refact: return std::make_unique<FusionRefactModel>();
        case QuantArch::Mpt: return std::make_unique<FusionMptModel>();
        case QuantArch::Apertus: return std::make_unique<FusionApertusModel>();
        case QuantArch::Spark25: return std::make_unique<FusionSpark25Model>();
        case QuantArch::Talkie: return std::make_unique<FusionTalkieModel>();
        case QuantArch::Nanbeige: return std::make_unique<FusionNanbeigeModel>();
        case QuantArch::Deci: return std::make_unique<FusionDeciModel>();
        case QuantArch::Minicpm3: return std::make_unique<FusionMiniCpm3Model>();
        case QuantArch::Plamo2: return std::make_unique<FusionPlamo2Model>();
        case QuantArch::Llama4: return std::make_unique<FusionLlama4Model>();
        case QuantArch::Grok: return std::make_unique<FusionGrokModel>();
        case QuantArch::Limite: return std::make_unique<FusionLimiteModel>();
        case QuantArch::Eagle3: return std::make_unique<FusionEagle3Model>();
        case QuantArch::Raon1Mini: return std::make_unique<FusionRaon1MiniModel>();
        case QuantArch::HyV3: return std::make_unique<FusionHyV3Model>();
        case QuantArch::DomynEdge: return std::make_unique<FusionDomynEdgeModel>();
        case QuantArch::Ricursive: return std::make_unique<FusionRicursiveModel>();
        case QuantArch::Llada: return std::make_unique<FusionLladaModel>();
        case QuantArch::Bitnet: return std::make_unique<FusionBitnetModel>();
        case QuantArch::Arctic: return std::make_unique<FusionArcticModel>();
        case QuantArch::Chatglm: return std::make_unique<FusionChatglmModel>();
        case QuantArch::Glm4: return std::make_unique<FusionGlm4Model>();
        case QuantArch::Mistral3: return std::make_unique<FusionMistral3Model>();
        case QuantArch::Mellum: return std::make_unique<FusionMellumModel>();
        case QuantArch::HunyuanDense: return std::make_unique<FusionHunyuanDenseModel>();
        case QuantArch::Stablelm: return std::make_unique<FusionStableLmModel>();
        case QuantArch::Maincoder: return std::make_unique<FusionMaincoderModel>();
        case QuantArch::Openelm: return std::make_unique<FusionOpenelmModel>();
        case QuantArch::Jais: return std::make_unique<FusionJaisModel>();
        case QuantArch::Jais2: return std::make_unique<FusionJais2Model>();
        case QuantArch::Nemotron: return std::make_unique<FusionNemotronModel>();
        case QuantArch::Gpt2: return std::make_unique<FusionGpt2Model>();
        case QuantArch::Starcoder: return std::make_unique<FusionStarcoderModel>();
        case QuantArch::Rnd1: return std::make_unique<FusionRnd1Model>();
        case QuantArch::HunyuanMoe: return std::make_unique<FusionHunyuanMoeModel>();
        case QuantArch::MinimaxM2: return std::make_unique<FusionMinimaxM2Model>();
        case QuantArch::Phimoe: return std::make_unique<FusionPhimoeModel>();
        case QuantArch::Ernie45: return std::make_unique<FusionErnie45Model>();
        case QuantArch::Ernie45Moe: return std::make_unique<FusionErnie45MoeModel>();
        case QuantArch::Dots1: return std::make_unique<FusionDots1Model>();
        case QuantArch::Phi3: return std::make_unique<FusionPhi3Model>();
        case QuantArch::Mamba: return std::make_unique<FusionMambaModel>();
        case QuantArch::Mamba2: return std::make_unique<FusionMamba2Model>();
        case QuantArch::FalconH1: return std::make_unique<FusionFalconH1Model>();
        case QuantArch::Bailingmoe2: return std::make_unique<FusionBailingmoe2Model>();
        case QuantArch::Dbrx: return std::make_unique<FusionDbrxModel>();
        case QuantArch::Afmoe: return std::make_unique<FusionAfmoeModel>();
        case QuantArch::Deepseek: return std::make_unique<FusionDeepseekModel>();
        case QuantArch::Lfm2: return std::make_unique<FusionLfm2Model>();
        case QuantArch::Lfm2moe: return std::make_unique<FusionLfm2MoeModel>();
        case QuantArch::Glm4Moe: return std::make_unique<FusionGlm4MoeModel>();
        case QuantArch::Jamba: return std::make_unique<FusionJambaModel>();
        case QuantArch::GraniteHybrid: return std::make_unique<FusionGraniteHybridModel>();
        case QuantArch::Grovemoe: return std::make_unique<FusionGrovemoeModel>();
        case QuantArch::LladaMoe: return std::make_unique<FusionLladaMoeModel>();
        case QuantArch::Minicpm5Moe: return std::make_unique<FusionMinicpm5MoeModel>();
        case QuantArch::NemotronH: return std::make_unique<FusionNemotronHModel>();
        case QuantArch::NemotronHMoe: return std::make_unique<FusionNemotronHMoeModel>();
        case QuantArch::Cohere2moe: return std::make_unique<FusionCohere2MoeModel>();
        case QuantArch::ExaoneMoe: return std::make_unique<FusionExaoneMoeModel>();
        case QuantArch::Laguna: return std::make_unique<FusionLagunaModel>();
        case QuantArch::Lfm3: return std::make_unique<FusionLfm3Model>();
        case QuantArch::MaionCoder: return std::make_unique<FusionMaionCoderModel>();
        case QuantArch::GlmDsa: return std::make_unique<FusionGlmDsaModel>();
        case QuantArch::Dots3note: return std::make_unique<FusionDots3noteModel>();
        case QuantArch::Zaya1: return std::make_unique<FusionZaya1Model>();
        case QuantArch::Mistral4: return std::make_unique<FusionMistral4Model>();
        case QuantArch::PanguEmbed: return std::make_unique<FusionPanguEmbedModel>();
        case QuantArch::HrmText: return std::make_unique<FusionHrmTextModel>();
        case QuantArch::K2Horizon: return std::make_unique<FusionK2HorizonModel>();
        case QuantArch::Deepseek32: return std::make_unique<FusionDeepseek32Model>();
        case QuantArch::Deepseek2: return std::make_unique<FusionDeepseek2Model>();
        case QuantArch::Dream: return std::make_unique<FusionDreamModel>();
        case QuantArch::Flint: return std::make_unique<FusionFlintModel>();
        case QuantArch::Kolibri1: return std::make_unique<FusionKolibri1Model>();
        case QuantArch::Beam: return std::make_unique<FusionBeamModel>();
        case QuantArch::Maple: return std::make_unique<FusionMapleModel>();
        case QuantArch::CloverMoe: return std::make_unique<FusionCloverMoeModel>();
        case QuantArch::Ergo: return std::make_unique<FusionErgoModel>();
        case QuantArch::Qwen35: return std::make_unique<FusionQwen35Model>();
        case QuantArch::Qwen35moe: return std::make_unique<FusionQwen35moeModel>();
        case QuantArch::Qwen3next: return std::make_unique<FusionQwen3nextModel>();
        case QuantArch::Bailingmoe3: return std::make_unique<FusionBailingmoe3Model>();
        case QuantArch::KimiLinear: return std::make_unique<FusionKimiLinearModel>();
        case QuantArch::Minimax01: return std::make_unique<FusionMinimax01Model>();
        case QuantArch::MuseSpark: return std::make_unique<FusionMuseSparkModel>();
        case QuantArch::Step35: return std::make_unique<FusionStep35Model>();
        case QuantArch::Mimo2: return std::make_unique<FusionMimo2Model>();
        case QuantArch::MuseGlimmer: return std::make_unique<FusionMuseGlimmerModel>();
        case QuantArch::Gemma4: return std::make_unique<FusionGemma4Model>();
        case QuantArch::Gemma4Assistant: return std::make_unique<FusionGemma4AssistantModel>();
        case QuantArch::Qwen2vl: return std::make_unique<FusionQwen2vlModel>();
        case QuantArch::Paddleocr: return std::make_unique<FusionPaddleocrModel>();
        case QuantArch::HunyuanVl: return std::make_unique<FusionHunyuanVlModel>();
        case QuantArch::Cogvlm: return std::make_unique<FusionCogvlmModel>();
        case QuantArch::MistralLarge4: return std::make_unique<FusionMistralLarge4Model>();
        case QuantArch::Deepseek4: return std::make_unique<FusionDeepseek4Model>();
        case QuantArch::Deepseek41: return std::make_unique<FusionDeepseek41Model>();
        case QuantArch::HyV4: return std::make_unique<FusionHyV4Model>();
        case QuantArch::Xing40: return std::make_unique<FusionXing40Model>();
        case QuantArch::KimiK3: return std::make_unique<FusionKimiK3Model>();
        case QuantArch::KimiK31: return std::make_unique<FusionKimiK31Model>();
        case QuantArch::MinimaxM3: return std::make_unique<FusionMinimaxM3Model>();
        case QuantArch::Dflash: return std::make_unique<FusionDflashModel>();
        case QuantArch::Glm5Next: return std::make_unique<FusionGlm5NextModel>();
        case QuantArch::Metis16: return std::make_unique<FusionMetis16Model>();
        case QuantArch::HyV4Flash: return std::make_unique<FusionHyV4FlashModel>();
        case QuantArch::Inkling2: return std::make_unique<FusionInkling2Model>();
        case QuantArch::Inkling2Loop: return std::make_unique<FusionInkling2LoopModel>();
        case QuantArch::Qwen4exp: return std::make_unique<FusionQwen4expModel>();
        default: return nullptr;
    }
}

} // namespace

const ArchRegistryEntry& arch_registry_entry(QuantArch arch) {
    const int idx = static_cast<int>(arch);
    if (idx < 0 || idx >= 186) {
        return registry_table().back();
    }
    return registry_table().at(static_cast<size_t>(idx));
}

bool arch_is_implemented(QuantArch arch) {
    return arch_registry_entry(arch).status == ArchStatus::kImplemented;
}

const char* arch_wire_name(QuantArch arch) {
    return arch_registry_entry(arch).wire_name;
}

std::optional<QuantArch> arch_from_wire_name(const std::string& wire) {
    for (int i = 0; i < 185; ++i) { // sentinel excluded
        if (wire == kWireNames[static_cast<size_t>(i)]) {
            return static_cast<QuantArch>(i);
        }
    }
    return std::nullopt;
}

int arch_status_count(ArchStatus status) {
    int n = 0;
    for (const auto& e : registry_table()) {
        if (e.status == status) {
            ++n;
        }
    }
    return n;
}

ArchFactoryResult make_arch_model(QuantArch arch, const FusionFileManifest& manifest) {
    ArchFactoryResult result;
    result.entry = &arch_registry_entry(arch);
    if (!arch_is_implemented(arch)) {
        result.error = std::string("unsupported arch '") + result.entry->wire_name +
                       "' (status=" + std::to_string(static_cast<int>(result.entry->status)) +
                       ", wave=" + std::to_string(result.entry->wave) +
                       ", test_tag=" + result.entry->test_tag + ")";
        return result;
    }
    try {
        auto model = make_concrete(arch);
        model->hparams().arch_wire = result.entry->wire_name;
        model->load(manifest);
        result.model = std::move(model);
    } catch (const std::exception& ex) {
        result.error = ex.what();
    }
    return result;
}

ArchFactoryResult make_arch_model_from_bytes(const std::vector<uint8_t>& bytes) {
    // .quant (QUA1) bytes dispatch to the native quant manifest loader;
    // everything else takes the GGUF-wire mock parser.
    if (bytes.size() >= 4 && std::memcmp(bytes.data(), "QUA1", 4) == 0) {
        return make_arch_model_from_quant_bytes(bytes);
    }
    ArchFactoryResult result;
    FusionFileManifest manifest;
    try {
        manifest = parse_mock_gguf(bytes);
    } catch (const std::exception& ex) {
        result.error = ex.what();
        return result;
    }
    const FusionKvValue* wire = manifest.find_kv("general.architecture");
    if (wire == nullptr || wire->kind != FusionKvValue::Kind::kStr) {
        result.error = "missing general.architecture metadata";
        return result;
    }
    auto arch = arch_from_wire_name(wire->str);
    if (!arch.has_value()) {
        result.error = "unknown architecture wire name: " + wire->str;
        return result;
    }
    return make_arch_model(*arch, manifest);
}

} // namespace quant

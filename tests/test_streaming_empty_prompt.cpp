#include "quant/generator.h"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

class Checks {
public:
    void expect(bool passed, const char* expression, int line) {
        if (!passed) {
            std::cerr << "FAIL line " << line << ": " << expression << '\n';
            failed_ = true;
        }
    }

    int result() const { return failed_ ? 1 : 0; }

private:
    bool failed_ = false;
};

#define CHECK(checks, expression) \
    (checks).expect(static_cast<bool>(expression), #expression, __LINE__)

class FixedModel final : public quant::Model {
public:
    static constexpr int kVocabSize = 4;

    FixedModel() {
        config.vocab_size = kVocabSize;
        config.hidden_size = 2;
        config.num_layers = 1;
        config.num_heads = 1;
        config.num_kv_heads = 1;
        config.head_dim = 2;
        config.ffn_hidden_size = 4;
        config.max_seq_len = 4;
    }

    quant::Tensor forward(const quant::Tensor& input_ids,
                          const quant::Tensor&,
                          quant::KVCache*) override {
        ++forward_calls;
        last_input.clear();
        const float* ids = input_ids.data<float>();
        for (int64_t i = 0; i < input_ids.numel(); ++i) {
            last_input.push_back(static_cast<int>(ids[i]));
        }
        if (input_ids.numel() == 0) {
            throw std::runtime_error("sentinel empty-prompt forward");
        }

        const int64_t seq_len = input_ids.dim(1);
        quant::Tensor logits(
            quant::Shape{1, seq_len, kVocabSize}, quant::DType::F32);
        float* values = logits.data<float>();
        for (int64_t i = 0; i < logits.numel(); ++i) values[i] = 0.0f;
        for (int64_t token = 0; token < seq_len; ++token) {
            values[token * kVocabSize + 2] = 10.0f;
        }
        return logits;
    }

    int64_t param_count() const override { return 0; }
    int64_t vocab_size() const override { return kVocabSize; }

    int forward_calls = 0;
    std::vector<int> last_input;
};

class EmptyTokenizer final : public quant::Tokenizer {
public:
    std::vector<int> encode(const std::string& text) override {
        return text.empty() ? std::vector<int>{} : std::vector<int>{3};
    }

    std::string decode(const std::vector<int>& ids) override {
        return ids.empty() ? std::string{} : std::to_string(ids.back());
    }

    int vocab_size() const override { return FixedModel::kVocabSize; }
    int bos_id() const override { return 1; }
    int eos_id() const override { return 99; }
};

}  // namespace

int main() {
    Checks checks;
    FixedModel model;
    EmptyTokenizer tokenizer;
    quant::StreamingGenerator generator(&model, &tokenizer, 7);

    std::vector<std::string> events;
    std::vector<std::string> errors;
    bool continue_after_token = false;
    quant::TokenEventHandler handler;
    handler.on_start = [&] { events.push_back("start"); };
    handler.on_token = [&](int token, float) {
        events.push_back("token:" + std::to_string(token));
        return continue_after_token;
    };
    handler.on_stop = [&] { events.push_back("stop"); };
    handler.on_complete = [&](const std::string&) {
        events.push_back("complete");
    };
    handler.on_error = [&](const std::string& message) {
        events.push_back("error");
        errors.push_back(message);
    };
    generator.set_event_handler(handler);

    quant::StreamingConfig config;
    config.max_tokens = 1;
    config.eos_id = 99;
    config.temperature = 0.0f;
    config.top_k = 1;
    config.top_p = 1.0f;
    config.stream_logprobs = true;
    config.logprobs_k = 2;

    const std::vector<int> first_prompt{4};
    const std::vector<int> first_output{4, 2};
    const std::vector<std::string> first_events{
        "start", "token:2", "stop", "complete"};
    const bool first_result = generator.generate(first_prompt, config);
    CHECK(checks, first_result);
    CHECK(checks, events == first_events);
    CHECK(checks, model.forward_calls == 1);
    CHECK(checks, model.last_input == first_prompt);
    CHECK(checks, generator.output_ids() == first_output);
    CHECK(checks, generator.stopped());
    const auto first_logprobs = generator.token_logprobs();
    CHECK(checks, first_logprobs.size() == 1);
    if (first_logprobs.size() == 1) {
        CHECK(checks, first_logprobs[0].size() == 2);
        CHECK(checks, first_logprobs[0][0].first == 2);
    }

    events.clear();
    errors.clear();
    const std::vector<int> empty_prompt;
    const std::vector<std::string> rejected_events{"start", "error"};
    const bool empty_result = generator.generate(empty_prompt, config);
    CHECK(checks, !empty_result);
    CHECK(checks, events == rejected_events);
    CHECK(checks, errors.size() == 1);
    if (errors.size() == 1) {
        CHECK(checks, errors[0] == "prompt_ids must not be empty");
    }
    CHECK(checks, model.forward_calls == 1);
    CHECK(checks, generator.output_ids().empty());
    CHECK(checks, generator.token_logprobs().empty());
    CHECK(checks, generator.num_tokens_generated() == 0);
    CHECK(checks, std::isfinite(generator.tokens_per_sec()));
    CHECK(checks, generator.tokens_per_sec() >= 0.0f);
    CHECK(checks, !generator.stopped());

    events.clear();
    errors.clear();
    continue_after_token = true;
    const std::vector<int> fallback_input{1};
    const std::vector<int> fallback_output{1, 2};
    const std::vector<std::string> fallback_events{
        "start", "token:2", "complete"};
    const bool fallback_result = generator.generate(std::string{}, config);
    CHECK(checks, fallback_result);
    CHECK(checks, events == fallback_events);
    CHECK(checks, errors.empty());
    CHECK(checks, model.forward_calls == 2);
    CHECK(checks, model.last_input == fallback_input);
    CHECK(checks, generator.output_ids() == fallback_output);
    CHECK(checks, generator.num_tokens_generated() == 1);
    CHECK(checks, !generator.stopped());
    const auto fallback_logprobs = generator.token_logprobs();
    CHECK(checks, fallback_logprobs.size() == 1);
    if (fallback_logprobs.size() == 1) {
        CHECK(checks, fallback_logprobs[0].size() == 2);
        CHECK(checks, fallback_logprobs[0][0].first == 2);
    }

    if (checks.result() == 0) {
        std::cout << "Streaming empty-prompt regression passed\n";
    }
    return checks.result();
}

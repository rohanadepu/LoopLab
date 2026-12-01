// A small line-based driver for the patched llama.cpp. One process owns one model.
#include "ggml-backend.h"
#include "llama-ext.h"
#include "llama.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

unsigned number(std::string_view field, unsigned maximum) {
    unsigned value = 0;
    const auto end = field.data() + field.size();
    const auto parsed = std::from_chars(field.data(), end, value);
    if (parsed.ec != std::errc{} || parsed.ptr != end || value > maximum) {
        throw std::runtime_error("invalid_number");
    }
    return value;
}

std::string from_hex(std::string_view field) {
    if (field.empty() || field.size() % 2 != 0 || field.size() > 65536) {
        throw std::runtime_error("invalid_prompt");
    }
    std::string out;
    out.reserve(field.size() / 2);
    for (size_t i = 0; i < field.size(); i += 2) {
        unsigned byte = 0;
        const auto parsed = std::from_chars(field.data() + i, field.data() + i + 2, byte, 16);
        if (parsed.ec != std::errc{} || parsed.ptr != field.data() + i + 2) {
            throw std::runtime_error("invalid_prompt");
        }
        out.push_back(static_cast<char>(byte));
    }
    return out;
}

std::vector<llama_token> tokenize(const llama_vocab * vocab, const std::string & prompt) {
    const auto len = static_cast<int32_t>(prompt.size());
    const int32_t required = llama_tokenize(vocab, prompt.data(), len, nullptr, 0, true, true);
    if (required >= 0 || required == std::numeric_limits<int32_t>::min()) {
        throw std::runtime_error("tokenization_failed");
    }
    std::vector<llama_token> tokens(static_cast<size_t>(-required));
    if (llama_tokenize(vocab, prompt.data(), len, tokens.data(), -required, true, true) != -required) {
        throw std::runtime_error("tokenization_failed");
    }
    return tokens;
}

struct TraceStep {
    llama_token token;
    uint64_t logits_hash;
    float score;
};

TraceStep snapshot(const float * logits, int32_t count, bool fingerprint) {
    if (!logits || count <= 0) {
        throw std::runtime_error("missing_logits");
    }
    uint64_t hash = 14695981039346656037ULL;
    const auto * bytes = reinterpret_cast<const unsigned char *>(logits);
    if (fingerprint) {
        for (size_t i = 0; i < static_cast<size_t>(count) * sizeof(float); ++i) {
            hash = (hash ^ bytes[i]) * 1099511628211ULL;
        }
    }
    const auto * best = std::max_element(logits, logits + count);
    if (!(*best > -std::numeric_limits<float>::infinity()) ||
        !(*best < std::numeric_limits<float>::infinity())) {
        throw std::runtime_error("invalid_logits");
    }
    return {static_cast<llama_token>(best - logits), hash, *best};
}

void add_token(llama_batch_ext * batch, llama_token token, llama_pos position, bool output) {
    const int32_t index = llama_batch_ext_add_token(batch, 0, token);
    if (index < 0 || !llama_batch_ext_set_pos(batch, index, &position) ||
        !llama_batch_ext_set_output_logits(batch, index, output)) {
        throw std::runtime_error("batch_failed");
    }
}

void process(llama_context * ctx, llama_batch_ext * batch) {
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
        throw std::runtime_error("decode_failed");
    }
    llama_batch_ext_clear(batch);
}

std::string visible_hex(const llama_vocab * vocab, const std::vector<TraceStep> & trace) {
    std::vector<llama_token> tokens;
    for (const auto & step : trace) {
        tokens.push_back(step.token);
    }
    const auto n = static_cast<int32_t>(tokens.size());
    const int32_t size = llama_detokenize(vocab, tokens.data(), n, nullptr, 0, false, true);
    if (size >= 0 || size == std::numeric_limits<int32_t>::min()) {
        return {};
    }
    std::string text(static_cast<size_t>(-size), '\0');
    if (llama_detokenize(vocab, tokens.data(), n, text.data(), -size, false, true) != -size) {
        throw std::runtime_error("detokenization_failed");
    }
    constexpr std::string_view marker = "<|content_text|>";
    const auto open = text.rfind(marker);
    if (open == std::string::npos) {
        return {};
    }
    const auto start = open + marker.size();
    const auto end = text.find("<|", start);
    const auto visible = std::string_view(text).substr(start, end - start);
    constexpr char digits[] = "0123456789abcdef";
    std::string hex;
    hex.reserve(visible.size() * 2);
    for (unsigned char byte : visible) {
        hex.push_back(digits[byte >> 4]);
        hex.push_back(digits[byte & 15]);
    }
    return hex;
}

void answer(llama_model * model, const std::string & line, unsigned context_size, bool answers_only) {
    const auto first = line.find('\t');
    const auto second = first == std::string::npos ? first : line.find('\t', first + 1);
    if (second == std::string::npos) {
        throw std::runtime_error("invalid_request");
    }
    const std::string_view request(line);
    const unsigned depth = number(request.substr(0, first), 64);
    const unsigned max_tokens = number(request.substr(first + 1, second - first - 1), context_size);
    if (max_tokens == 0) {
        throw std::runtime_error("invalid_generation_budget");
    }
    const auto * vocab = llama_model_get_vocab(model);
    const auto tokens = tokenize(vocab, from_hex(request.substr(second + 1)));
    if (tokens.size() + max_tokens > context_size) {
        throw std::runtime_error("context_limit");
    }

    auto params = llama_context_default_params();
    params.inkling2_loop_passes = depth;
    params.n_ctx = context_size;
    params.n_batch = 128;
    params.n_ubatch = 64;
    params.n_threads = 4;
    params.n_threads_batch = 4;
    params.swa_full = false;
    const auto started = Clock::now();
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(model, params), llama_free);
    if (!ctx) {
        throw std::runtime_error("context_rejected");
    }
    const double context_ms = elapsed_ms(started);

    size_t cache_bytes = 0;
    for (const auto & entry : llama_get_memory_breakdown(ctx.get())) {
        cache_bytes += entry.second.context;
    }
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
        llama_batch_ext_init(ctx.get()), llama_batch_ext_free);
    if (!batch) {
        throw std::runtime_error("batch_failed");
    }
    const auto inference = Clock::now();
    const auto vocabulary = llama_vocab_n_tokens(vocab);
    for (size_t i = 0; i < tokens.size(); ++i) {
        const bool last = i + 1 == tokens.size();
        add_token(batch.get(), tokens[i], static_cast<llama_pos>(i), last);
        if (last || (i + 1) % params.n_batch == 0) {
            process(ctx.get(), batch.get());
        }
    }
    llama_synchronize(ctx.get());
    const double prefill_ms = elapsed_ms(inference);
    const auto decoding = Clock::now();
    std::vector<TraceStep> trace;
    trace.reserve(max_tokens);
    bool finished = false;
    for (unsigned i = 0; i < max_tokens; ++i) {
        auto step = snapshot(llama_get_logits_ith(ctx.get(), -1), vocabulary, !answers_only);
        trace.push_back(step);
        if (llama_vocab_is_eog(vocab, step.token)) {
            finished = true;
            break;
        }
        if (i + 1 < max_tokens) {
            add_token(batch.get(), step.token, static_cast<llama_pos>(tokens.size() + i), true);
            process(ctx.get(), batch.get());
        }
    }
    const double decode_ms = elapsed_ms(decoding);
    std::cout << "{\"status\":\"ok\",\"requested_depth\":" << depth
              << ",\"prompt_tokens\":" << tokens.size()
              << ",\"cache_bytes\":" << cache_bytes
              << ",\"context_ms\":" << context_ms
              << ",\"prefill_ms\":" << prefill_ms
              << ",\"decode_ms\":" << decode_ms
              << ",\"eos\":" << (finished ? "true" : "false");
    if (answers_only) {
        std::cout << ",\"generated_tokens\":" << trace.size()
                  << ",\"visible_hex\":\"" << visible_hex(vocab, trace) << "\"}" << std::endl;
        return;
    }
    std::cout << ",\"trace\":[";
    for (size_t i = 0; i < trace.size(); ++i) {
        if (i) {
            std::cout << ',';
        }
        const auto & step = trace[i];
        std::cout << "{\"token\":" << step.token << ",\"logits_hash\":\"" << std::hex << std::setw(16)
                  << std::setfill('0') << step.logits_hash << std::dec << "\",\"top_logit\":"
                  << std::setprecision(std::numeric_limits<float>::max_digits10) << step.score << '}';
    }
    std::cout << "]}" << std::endl;
}

int run(int argc, char ** argv) {
    const bool answers_only = argc == 6 && std::string_view(argv[5]) == "--answers";
    if (argc != 5 && !answers_only) {
        std::cerr << "usage: " << argv[0] << " MODEL LOADED_PASSES CPU_EXPERT_LAYERS CONTEXT_SIZE [--answers]\n";
        return 2;
    }
    const unsigned loaded_passes = number(argv[2], 6);
    const unsigned cpu_layers = number(argv[3], 6);
    const unsigned context_size = number(argv[4], 16384);
    if (loaded_passes == 0 || context_size < 128) {
        return 2;
    }
    auto params = llama_model_default_params();
    params.n_gpu_layers = -1;
    llama_model_kv_override overrides[2] {};
    overrides[0].tag = LLAMA_KV_OVERRIDE_TYPE_INT;
    std::strcpy(overrides[0].key, "inkling2_loop.loop.count");
    overrides[0].val_i64 = loaded_passes;
    params.kv_overrides = overrides;
    std::string cpu_pattern;
    llama_model_tensor_buft_override tensors[2] {};
    if (cpu_layers > 0) {
        cpu_pattern = "blk\\.[0-" + std::to_string(cpu_layers - 1) + "]\\.ffn_(gate|up|down|gate_up)_(ch|)exps";
        tensors[0] = {cpu_pattern.c_str(), ggml_backend_cpu_buffer_type()};
        params.tensor_buft_overrides = tensors;
    }
    const auto started = Clock::now();
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(argv[1], params), llama_model_free);
    if (!model) {
        return 1;
    }
    std::cout << "{\"status\":\"ready\",\"loaded_passes\":" << loaded_passes
              << ",\"loaded_layer_slots\":" << llama_model_n_layer(model.get())
              << ",\"load_ms\":" << elapsed_ms(started)
              << ",\"weight_bytes\":" << llama_model_size(model.get())
              << ",\"cpu_expert_layers\":" << cpu_layers << "}" << std::endl;

    std::string line;
    while (std::getline(std::cin, line)) {
        try {
            answer(model.get(), line, context_size, answers_only);
        } catch (const std::runtime_error & err) {
            std::cout << "{\"status\":\"error\",\"reason\":\"" << err.what() << "\"}" << std::endl;
        }
    }
    return 0;
}

int main(int argc, char ** argv) {
    llama_backend_init();
    int status = 1;
    try {
        status = run(argc, argv);
    } catch (const std::exception & err) {
        std::cerr << err.what() << '\n';
    }
    llama_backend_free();
    return status;
}

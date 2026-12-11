#include "deepseek_v2_decoder_layer.hpp"
#include "runtime/runtime.hpp"
#include <exception>
#include <stdexcept>

#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace infinilm::models::deepseek_v2 {

DeepseekV2DecoderLayer::DeepseekV2DecoderLayer(infinilm::runtime::Runtime &runtime,
                                               std::shared_ptr<infinilm::config::ModelConfig> model_config,
                                               size_t layer_idx,
                                               const engine::distributed::RankInfo &rank_info,
                                               backends::AttentionBackend attention_backend,
                                               const layers::moe::EPConfig &ep_config,
                                               bool use_mla) {
    runtime.assertOwnerThread();
    if (runtime.isGraphRecording()) {
        throw std::logic_error("DeepseekV2DecoderLayer construction requires eager Runtime");
    }
    if (!model_config || rank_info.device != runtime.device() || rank_info.tp_size <= 0
        || rank_info.tp_rank < 0 || rank_info.tp_rank >= rank_info.tp_size
        || (rank_info.tp_size > 1 && !rank_info.comm)) {
        throw std::invalid_argument("Invalid explicit Deepseek construction resources");
    }
    try {
        const auto &dtype{model_config->get_dtype()};
        const size_t hidden_size = model_config->get<size_t>("hidden_size");
        const double rms_norm_eps = model_config->get<double>("rms_norm_eps");
        input_layernorm_ = this->bind_child("input_layernorm", std::make_shared<std::remove_reference_t<decltype(*input_layernorm_)>>(runtime, hidden_size, rms_norm_eps, dtype));
        post_attention_layernorm_ = this->bind_child("post_attention_layernorm", std::make_shared<std::remove_reference_t<decltype(*post_attention_layernorm_)>>(runtime, hidden_size, rms_norm_eps, dtype));
        if (use_mla) {
            self_attn_ = std::make_shared<DeepseekV2SelfAttention>(this->bind_child("self_attn", std::make_shared<DeepseekV2MLAAttention>(runtime, model_config, layer_idx, rank_info, attention_backend)));
        } else {
            self_attn_ = std::make_shared<DeepseekV2SelfAttention>(this->bind_child("self_attn", std::make_shared<DeepseekV2Attention>(runtime, model_config, layer_idx, rank_info, attention_backend)));
        }

        const size_t first_k_dense_replace = model_config->get_or<size_t>("first_k_dense_replace", 0);
        const size_t moe_layer_freq = model_config->get_or<size_t>("moe_layer_freq", 1);
        use_moe_ = model_config->get_or<size_t>("n_routed_experts", 0) > 0
                && layer_idx >= first_k_dense_replace
                && (moe_layer_freq == 0 || layer_idx % moe_layer_freq == 0);
        if (use_moe_) {
            moe_mlp_ = this->bind_child("mlp", std::make_shared<DeepseekV2MoE>(runtime, model_config, layer_idx, rank_info, attention_backend, ep_config));
        } else {
            dense_mlp_ = this->bind_child("mlp", std::make_shared<DeepseekV2MLP>(runtime, model_config, layer_idx, rank_info, attention_backend, ep_config));
        }
    } catch (...) {
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        throw;
    }
}

namespace {
// Stage profile for one decode step: thread_local ns accumulators, reported by
// for_causal_lm at step end (INFINILM_STEP_PROFILE=1).
struct StepProbe {
    long long ln{0}, attn{0}, pln{0}, moe{0}, wall{0};
    long long attn_sync{0}, moe_sync{0};
    int count{0};
};
thread_local StepProbe t_probe;
inline long long now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}
} // namespace

extern "C" {
void deepseek_probe_reset() {
    t_probe = StepProbe{};
}
void deepseek_probe_report() {
    if (std::getenv("INFINILM_STEP_PROFILE") == nullptr) return;
    if (t_probe.count == 0) return;
    std::fprintf(stderr,
                 "[step-profile] layers=%d ln=%.3f attn=%.3f pln=%.3f moe=%.3f wall=%.3f asyn=%.3f msyn=%.3f ms\n",
                 t_probe.count, t_probe.ln / 1e6, t_probe.attn / 1e6,
                 t_probe.pln / 1e6, t_probe.moe / 1e6, t_probe.wall / 1e6,
                 t_probe.attn_sync / 1e6, t_probe.moe_sync / 1e6);
    t_probe = StepProbe{};
}
}

std::tuple<infinilm::runtime::Tensor, infinilm::runtime::Tensor>
DeepseekV2DecoderLayer::forward(const infinilm::runtime::Tensor &positions,
                                infinilm::runtime::Tensor &hidden_states,
                                infinilm::runtime::Tensor &residual,
                                infinilm::global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    runtime.assertOwnerThread();
    const bool prof = std::getenv("INFINILM_STEP_PROFILE") != nullptr;
    const long long t0 = prof ? now_ns() : 0;
    input_layernorm_->forward_inplace(runtime, hidden_states, residual);
    const long long t1 = prof ? now_ns() : 0;
    hidden_states = std::visit(
        [&](auto &attn_ptr) { return attn_ptr->forward(positions, hidden_states, forward_context); }, *self_attn_);
    const long long t2 = prof ? now_ns() : 0;
    const long long t2s = prof ? now_ns() : 0;
    // probe-sync disabled (A/B)
    const long long t2e = prof ? now_ns() : 0;
    post_attention_layernorm_->forward_inplace(runtime, hidden_states, residual);
    const long long t3 = prof ? now_ns() : 0;
    hidden_states = use_moe_ ? moe_mlp_->forward(runtime, hidden_states) : dense_mlp_->forward(runtime, hidden_states);
    const long long t4 = prof ? now_ns() : 0;
    const long long t4s = prof ? now_ns() : 0;
    // probe-sync disabled (A/B)
    const long long t4e = prof ? now_ns() : 0;
    if (prof) {
        t_probe.ln += t1 - t0;
        t_probe.attn += t2 - t1;
        t_probe.pln += (t3 - t2) - (t2e - t2s);
        t_probe.moe += (t4 - t3) - (t4e - t4s);
        t_probe.attn_sync += t2e - t2s;
        t_probe.moe_sync += t4e - t4s;
        t_probe.wall += t4 - t0;
        ++t_probe.count;
    }
    return {hidden_states, residual};
}

} // namespace infinilm::models::deepseek_v2

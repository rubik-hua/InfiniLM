#include "deepseek_v2_moe.hpp"
#include "../../layers/linear/dense.hpp"
#include "../../weights/weights.hpp"
#include "execution/submit.hpp"
#include <exception>

#include "../../engine/distributed/communication_group.hpp"
#include "../../utils.hpp"
#include "execution/graph/graph.hpp"
#include "../../layers/moe/ep/ep_config.hpp"
#include <infiniccl/infiniccl.h>

#include "runtime/runtime.hpp"
#include "../../utils.hpp"
#include <atomic>
#include <chrono>
#include <cstdint>
#include <utility>
#include <vector>

#include "spdlog/spdlog.h"
#include <stdexcept>

namespace infinilm::models::deepseek_v2 {
namespace {
// TIMING-ONLY A/B switch: INFINILM_SKIP_EP_AR=1 skips the wide-EP allreduce.
// Results are WRONG when set; only for host-time decomposition.
static bool skip_ep_ar_flag() {
    static const bool v = std::getenv("INFINILM_SKIP_EP_AR") != nullptr;
    return v;
}

bool supports_fused_deepseek_moe(infinilm::runtime::Device::Type device_type) {
    switch (device_type) {
    case infinilm::runtime::Device::Type::kNvidia:
    case infinilm::runtime::Device::Type::kHygon:
    case infinilm::runtime::Device::Type::kIluvatar:
    case infinilm::runtime::Device::Type::kMetax:
    case infinilm::runtime::Device::Type::kMoore:
        return true;
    default:
        return false;
    }
}

} // namespace

DeepseekV2TopKRouter::DeepseekV2TopKRouter(infinilm::runtime::Runtime &runtime,
                                           std::shared_ptr<infinilm::config::ModelConfig> model_config) {
    runtime.assertOwnerThread();
    if (runtime.isGraphRecording()) {
        throw std::logic_error("DeepseekV2TopKRouter construction requires eager Runtime");
    }
    if (!model_config) {
        throw std::invalid_argument("Deepseek construction requires configuration");
    }
    try {
        const auto &dtype{model_config->get_dtype()};
        const size_t hidden_size = model_config->get<size_t>("hidden_size");
        num_experts_ = model_config->get<size_t>("num_experts");
        num_experts_per_tok_ = model_config->get<size_t>("num_experts_per_tok");
        norm_topk_prob_ = model_config->get<bool>("norm_topk_prob");
        const double routed_scaling_factor = model_config->get_or<double>("routed_scaling_factor", 1.0);
        // This router computes ungrouped softmax top-k. When top-k weights are
        // not renormalized, HF multiplies them by routed_scaling_factor, so a
        // non-unit factor requires a post-topk scale (HF MoEGate semantics).
        if (!norm_topk_prob_ && routed_scaling_factor != 1.0) {
            routed_scaling_factor_ = static_cast<float>(routed_scaling_factor);
        }
        if (model_config->get_or<std::string>("scoring_func", "softmax") != "softmax"
            || model_config->get_or<std::string>("topk_method", "greedy") != "greedy"
            || (norm_topk_prob_ && routed_scaling_factor != 1.0f)
            || model_config->get_or<size_t>("n_group", 1) != 1
            || model_config->get_or<size_t>("topk_group", 1) != 1) {
            throw std::invalid_argument("DeepseekV2TopKRouter implements ungrouped softmax top-k with unit routing scale");
        }

        if (!num_experts_ || !num_experts_per_tok_ || num_experts_per_tok_ > num_experts_) {
            throw std::invalid_argument("Deepseek router expert/topk geometry is invalid");
        }
        weight_ = infinilm::weights::Weight(runtime, {num_experts_, hidden_size}, dtype);
        this->bind_weight("weight", weight_);
    } catch (...) {
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        throw;
    }
}

std::tuple<infinilm::runtime::Tensor, infinilm::runtime::Tensor>
DeepseekV2TopKRouter::forward(infinilm::runtime::Runtime &runtime, const infinilm::runtime::Tensor &hidden_states) const {
    runtime.assertOwnerThread();
    ASSERT(hidden_states->ndim() == 2);
    const size_t ntoken = hidden_states->shape()[0];
    auto router_logits = infinilm::layers::linear::dense_projection(runtime, hidden_states, weight_.tensor(), std::nullopt, 1.0f);
    auto router_scores = infinilm::runtime::Tensor::empty(runtime, {ntoken, num_experts_per_tok_}, infinilm::runtime::DataType::kFloat32);
    auto router_indices = infinilm::runtime::Tensor::empty(runtime, {ntoken, num_experts_per_tok_}, infinilm::runtime::DataType::kInt32);
    auto topk_scratch = infinilm::runtime::Tensor::empty(runtime, router_scores->shape(), infinilm::runtime::DataType::kInt32);
    infinilm::execution::submit<infini::ops::TopkSoftmax>(
        runtime, infinilm::execution::RecordingPolicy::AllowHostReplay,
        infini::ops::TopkSoftmax::DefaultConfig(runtime.device().type()),
        router_logits, std::optional<infinilm::runtime::Tensor>{},
        std::optional<infinilm::runtime::Tensor>{}, norm_topk_prob_,
        router_scores, router_indices, topk_scratch);
    INFINILM_TRACE_OP(Topksoftmax, router_scores);
    if (routed_scaling_factor_ != 1.0f) {
        // HF MoEGate semantics: with norm_topk_prob=false the top-k
        // softmax weights are scaled by routed_scaling_factor.
        auto scaled_scores = infinilm::runtime::Tensor::empty(runtime, router_scores->shape(), router_scores->dtype());
        infinilm::execution::submit<infini::ops::Mul>(
            runtime, infinilm::execution::RecordingPolicy::AllowHostReplay,
            infini::ops::Mul::DefaultConfig(runtime.device().type()),
            router_scores, static_cast<double>(routed_scaling_factor_), scaled_scores);
        INFINILM_TRACE_OP(Mul, scaled_scores);
        router_scores = std::move(scaled_scores);
    }
    return {router_scores, router_indices};
}

DeepseekV2Experts::DeepseekV2Experts(infinilm::runtime::Runtime &runtime,
                                     std::shared_ptr<infinilm::config::ModelConfig> model_config,
                                     const engine::distributed::RankInfo &rank_info,
                                     const layers::moe::EPConfig &ep_config) {
    runtime.assertOwnerThread();
    if (runtime.isGraphRecording()) {
        throw std::logic_error("DeepseekV2Experts construction requires eager Runtime");
    }
    if (!model_config || rank_info.device != runtime.device() || rank_info.tp_size <= 0
        || rank_info.tp_rank < 0 || rank_info.tp_rank >= rank_info.tp_size
        || (rank_info.tp_size > 1 && !rank_info.comm)) {
        throw std::invalid_argument("Invalid explicit Deepseek construction resources");
    }
    try {
        const auto &dtype = model_config->get_dtype();
        hidden_size_ = model_config->get<size_t>("hidden_size");
        moe_intermediate_size_ = model_config->get<size_t>("moe_intermediate_size");
        num_experts_ = model_config->get<size_t>("num_experts");
        num_experts_per_tok_ = model_config->get<size_t>("num_experts_per_tok");
        if (!num_experts_ || !num_experts_per_tok_ || num_experts_per_tok_ > num_experts_) {
            throw std::invalid_argument("Deepseek experts/topk geometry is invalid");
        }
        tp_size_ = static_cast<size_t>(rank_info.tp_size);
        communicator_ = rank_info.comm;
        // Honor an explicit --moe-ep-backend disabled: wide-EP dispatch only
        // when the resolved backend is not Disabled AND the world EP actually
        // spans more than the local TP group.
        wide_ep_ = ep_config.backend != layers::moe::EPBackend::Disabled
            && static_cast<size_t>(rank_info.ep_size) != static_cast<size_t>(rank_info.tp_size);
        ep_size_ = static_cast<size_t>(rank_info.ep_size);
        ep_rank_ = static_cast<size_t>(rank_info.ep_rank);
        ep_communicator_ = rank_info.ep_comm;
        const layers::moe::ExpertPlacement placement =
            layers::moe::make_expert_placement(
                layers::moe::EPConfig{wide_ep_ ? layers::moe::EPBackend::AllGatherReduceScatter
                                                : layers::moe::EPBackend::Disabled,
                                      ep_rank_, ep_size_, layers::moe::DeepEPMode::Auto},
                num_experts_);
        local_expert_start_ = placement.local_expert_start;
        local_num_experts_ = placement.local_num_experts;

        const size_t experts_to_materialize = wide_ep_ ? local_num_experts_ : num_experts_;
        experts_.reserve(experts_to_materialize);
        gate_weights_.reserve(experts_to_materialize);
        up_weights_.reserve(experts_to_materialize);
        down_weights_.reserve(experts_to_materialize);
        for (size_t i = 0; i < experts_to_materialize; ++i) {
            // Publish the member owner before registry/vector operations can throw.
            // With wide-EP the materialized slice covers global experts
            // [local_expert_start_, local_expert_start_ + local_num_experts_).
            // Children are named by GLOBAL expert index so checkpoint keys route
            // to the owning rank without loader-side renaming.
            const size_t child_name = wide_ep_ ? local_expert_start_ + i : i;
            experts_.push_back(std::make_shared<DeepseekV2ExpertMLP>(runtime, model_config, rank_info));
            this->bind_child(std::to_string(child_name), experts_.back());
            gate_weights_.push_back(experts_.back()->gate_weight());
            up_weights_.push_back(experts_.back()->up_weight());
            down_weights_.push_back(experts_.back()->down_weight());
        }
        local_moe_intermediate_size_ = gate_weights_.empty() ? moe_intermediate_size_ : gate_weights_.front()->shape()[0];

    } catch (...) {
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        throw;
    }
}

void DeepseekV2Experts::remap_routes_to_local(infinilm::runtime::Runtime &runtime,
                                              const infinilm::runtime::Tensor &top_k_index,
                                              const infinilm::runtime::Tensor &top_k_weights,
                                              infinilm::runtime::Tensor &local_ids,
                                              infinilm::runtime::Tensor &local_weights) const {
    // Host-side remap for the cpu-routed fallback path only (the fused path
    // remaps on device through infini::ops::MoeRemapRoutes). Global ids inside
    // this rank's slice become slice-local ids, everything else becomes -1
    // with weight 0; the executor skips negative ids.
    runtime.assertOwnerThread();
    auto contiguous_ids = top_k_index->contiguous(runtime);
    auto contiguous_weights = top_k_weights->contiguous(runtime);
    const size_t count = contiguous_ids->numel();
    const bool ids_i64 = contiguous_ids->dtype() == infinilm::runtime::DataType::kInt64;
    if (!ids_i64
        && contiguous_ids->dtype() != infinilm::runtime::DataType::kInt32) {
        throw std::runtime_error("remap_routes_to_local: unsupported id dtype");
    }
    std::vector<std::int64_t> raw_ids(count, 0);
    if (ids_i64) {
        runtime.memcpyD2H(raw_ids.data(), contiguous_ids->data(), contiguous_ids->nbytes());
    } else {
        std::vector<std::int32_t> raw_ids_i32(count);
        runtime.memcpyD2H(raw_ids_i32.data(), contiguous_ids->data(), contiguous_ids->nbytes());
        for (size_t i = 0; i < count; ++i) {
            raw_ids[i] = raw_ids_i32[i];
        }
    }
    std::vector<float> raw_weights(count, 0.0f);
    switch (contiguous_weights->dtype()) {
    case infinilm::runtime::DataType::kFloat32:
        runtime.memcpyD2H(raw_weights.data(), contiguous_weights->data(),
                          contiguous_weights->nbytes());
        break;
    case infinilm::runtime::DataType::kBFloat16:
    case infinilm::runtime::DataType::kFloat16: {
        static_assert(sizeof(std::uint16_t) == 2, "16-bit weight decode requires 2-byte host type");
        std::vector<std::uint16_t> packed(count);
        runtime.memcpyD2H(packed.data(), contiguous_weights->data(), count * sizeof(std::uint16_t));
        for (size_t i = 0; i < count; ++i) {
            raw_weights[i] = contiguous_weights->dtype() == infinilm::runtime::DataType::kBFloat16
                ? bf16_to_f32(packed[i])
                : f16_to_f32(packed[i]);
        }
        break;
    }
    default:
        throw std::runtime_error("remap_routes_to_local: unsupported weight dtype");
    }
    // The upload buffer dtype must match the destination tensor: the router
    // hands out int32 ids today, but the contract is dtype-agnostic so an
    // int64 routing path uploads int64 (round-2 review, item 3).
    std::vector<std::int64_t> host_ids_i64;
    std::vector<std::int32_t> host_ids_i32;
    const void *host_ids_ptr = nullptr;
    if (local_ids->dtype() == infinilm::runtime::DataType::kInt64) {
        host_ids_i64.assign(count, -1);
    } else if (local_ids->dtype() == infinilm::runtime::DataType::kInt32) {
        host_ids_i32.assign(count, -1);
    } else {
        throw std::runtime_error("remap_routes_to_local: unsupported destination id dtype");
    }
    std::vector<float> host_weights(count, 0.0f);
    for (size_t i = 0; i < count; ++i) {
        const std::int64_t global = raw_ids[i];
        if (global >= 0 && static_cast<size_t>(global) >= local_expert_start_
            && static_cast<size_t>(global) < local_expert_start_ + local_num_experts_) {
            const auto local = static_cast<std::int64_t>(static_cast<size_t>(global) - local_expert_start_);
            if (host_ids_i64.size()) {
                host_ids_i64[i] = local;
            } else {
                host_ids_i32[i] = static_cast<std::int32_t>(local);
            }
            host_weights[i] = raw_weights[i];
        }
    }
    host_ids_ptr = host_ids_i64.size()
        ? static_cast<const void *>(host_ids_i64.data())
        : static_cast<const void *>(host_ids_i32.data());
    runtime.memcpyH2D(local_ids->data(), host_ids_ptr, local_ids->nbytes(), false);
    if (local_weights->dtype() == infinilm::runtime::DataType::kFloat32) {
        runtime.memcpyH2D(local_weights->data(), host_weights.data(), local_weights->nbytes(), false);
    } else if (local_weights->dtype() == infinilm::runtime::DataType::kBFloat16
               || local_weights->dtype() == infinilm::runtime::DataType::kFloat16) {
        // Convert through the IEEE-accurate helpers so subnormals and overflow
        // follow the standard (round-2 review, item 4); a byte-truncated
        // memcpy would feed the kernel garbage scales.
        std::vector<std::uint16_t> packed(count);
        for (size_t i = 0; i < count; ++i) {
            packed[i] = local_weights->dtype() == infinilm::runtime::DataType::kBFloat16
                ? f32_to_bf16(host_weights[i])
                : f32_to_f16(host_weights[i]);
        }
        runtime.memcpyH2D(local_weights->data(), packed.data(), local_weights->nbytes(), false);
    } else {
        throw std::runtime_error("remap_routes_to_local: unsupported destination weight dtype");
    }
    // No syncStream: the H2D copies land on the runtime stream and the
    // executor reads the tables on that same stream.
}

infinilm::runtime::Tensor DeepseekV2Experts::forward_cpu_routed_(infinilm::runtime::Runtime &runtime,
                                                                 const infinilm::runtime::Tensor &hidden_states,
                                                                 const infinilm::runtime::Tensor &top_k_index,
                                                                 const infinilm::runtime::Tensor &top_k_weights) const {
    runtime.assertOwnerThread();
    // Host-side fallback executor for devices without the fused kernel.
    // On the wide-EP path forward() remaps the routes before calling here,
    // so the ids are already slice-local (negative = not owned).
    auto final_hidden_states = infinilm::runtime::Tensor::empty(runtime, hidden_states->shape(), hidden_states->dtype());
    // One body for eager and explicit host replay. Never read routes while recording.
    const auto execute = [](infinilm::runtime::Runtime &runtime,
                            const infinilm::runtime::Tensor &hidden_states,
                            const infinilm::runtime::Tensor &top_k_index,
                            const infinilm::runtime::Tensor &top_k_weights,
                            infinilm::runtime::Tensor final_hidden_states,
                            const std::vector<std::shared_ptr<DeepseekV2ExpertMLP>> &experts,
                            size_t num_experts_per_tok) {
        runtime.assertOwnerThread();
        auto contiguous_weights = top_k_weights->contiguous(runtime);
        auto contiguous_indices = top_k_index->contiguous(runtime);
        std::vector<float> host_weights(contiguous_weights->numel());
        std::vector<std::int32_t> host_indices(contiguous_indices->numel());
        // memcpyD2H completes this owner stream before host route reads, and
        // drains before unwind on failure while both destination vectors live.
        runtime.memcpyD2H(host_weights.data(), contiguous_weights->data(), contiguous_weights->nbytes());
        runtime.memcpyD2H(host_indices.data(), contiguous_indices->data(), contiguous_indices->nbytes());
        const auto *top_k_index_ptr = host_indices.data();
        const auto *top_k_weights_ptr = host_weights.data();

        const size_t ntoken = hidden_states->shape()[0];
        for (size_t itok = 0; itok < ntoken; ++itok) {
            auto hidden_states_i = hidden_states->narrow({{0, itok, 1}});
            const size_t route_row = itok * num_experts_per_tok;

            infinilm::runtime::Tensor final_hidden_states_i;
            for (size_t k = 0; k < num_experts_per_tok; ++k) {
                const int index = top_k_index_ptr[route_row + k];
                const float score = top_k_weights_ptr[route_row + k];
                // Wide-EP remap marks routes hosted by other EP ranks with -1;
                // this rank simply skips them (their contribution arrives via
                // the EP combine allreduce).
                if (index < 0) {
                    continue;
                }
                ASSERT(static_cast<size_t>(index) < experts.size());
                experts[index]->set_alpha(score);
                auto expert_out = experts[index]->forward(runtime, hidden_states_i);
                if (k == 0) {
                    final_hidden_states_i = expert_out;
                } else {
                    infinilm::execution::submit<infini::ops::Add>(
                        runtime, infini::ops::Add::DefaultConfig(runtime.device().type()), final_hidden_states_i, expert_out, final_hidden_states_i);
                    INFINILM_TRACE_OP(Add, final_hidden_states_i);
                }
            }
            final_hidden_states->narrow({{0, itok, 1}})->copy_from(runtime, final_hidden_states_i);
        }
    };
    if (runtime.isGraphRecording()) {
        infinilm::execution::graph::GraphTensor hidden{runtime, hidden_states};
        infinilm::execution::graph::GraphTensor indices{runtime, top_k_index};
        infinilm::execution::graph::GraphTensor weights{runtime, top_k_weights};
        infinilm::execution::graph::GraphTensor output{runtime, final_hidden_states};
        runtime.addGraphOperator(std::make_shared<infinilm::execution::graph::RecordedCall>(
            [execute, hidden, indices, weights, output,
             experts = experts_, k = num_experts_per_tok_,
             owner = runtime.shared_from_this()]() mutable {
                execute(*owner, hidden, indices, weights, output, experts, k);
            },
            false));
    } else {
        execute(runtime, hidden_states, top_k_index, top_k_weights,
                final_hidden_states, experts_, num_experts_per_tok_);
    }
    if (wide_ep_ && ep_communicator_ != nullptr && ep_size_ > 1 && !skip_ep_ar_flag()) {
        // Fallback path computes only this rank's slice; combine the partial
        // sums across the EP world, matching the fused path.
        infinilm::engine::distributed::allreduce_(runtime, final_hidden_states, final_hidden_states, infinicclSum, ep_communicator_);
    }
    return final_hidden_states;
}



infinilm::runtime::Tensor DeepseekV2Experts::forward(infinilm::runtime::Runtime &runtime,
                                                     const infinilm::runtime::Tensor &hidden_states,
                                                     const infinilm::runtime::Tensor &top_k_index,
                                                     const infinilm::runtime::Tensor &top_k_weights) const {
    runtime.assertOwnerThread();
    ASSERT(hidden_states->ndim() == 2);
    if (hidden_states->device() != runtime.device() || top_k_index->device() != runtime.device() || top_k_weights->device() != runtime.device()) {
        throw std::invalid_argument("Deepseek MoE inputs must belong to the supplied Runtime device");
    }
    // Wide-EP remap happens once here so every downstream path (fused, host
    // fallback) consumes slice-local ids: this rank materialized the expert
    // slice [local_expert_start_, local_expert_start_ + local_num_experts_).
    // Owned experts rebase into the local id space; out-of-slice routes
    // become -1 with weight 0 and every kernel skips them. After the local
    // partial sums, one all-reduce over the EP world combines the slices.
    if (wide_ep_) {
        auto local_ids = infinilm::runtime::Tensor::empty(runtime, top_k_index->shape(), infinilm::runtime::DataType::kInt32);
        auto local_weights = infinilm::runtime::Tensor::empty(runtime, top_k_weights->shape(), top_k_weights->dtype());
        if (supports_fused_deepseek_moe(hidden_states->device().type())
            && (hidden_states->dtype() == infinilm::runtime::DataType::kBFloat16
                || hidden_states->dtype() == infinilm::runtime::DataType::kFloat16)) {
            // Device-side remap: one elementwise kernel, no D2H, no host
            // synchronization, capture-safe for graph recording. This removes
            // the per-layer D2H round trip that dominated decode time.
            infinilm::execution::submit<infini::ops::MoeRemapRoutes>(
                runtime, infini::ops::MoeRemapRoutes::DefaultConfig(runtime.device().type()),
                local_ids, local_weights, top_k_index, top_k_weights,
                local_expert_start_, local_num_experts_);
            INFINILM_TRACE_OP(MoeRemapRoutes, local_ids);
            return forward_fused_(runtime, hidden_states, local_ids, local_weights);
        }
        remap_routes_to_local(runtime, top_k_index, top_k_weights, local_ids, local_weights);
        return forward_cpu_routed_(runtime, hidden_states, local_ids, local_weights);
    }
    if (supports_fused_deepseek_moe(hidden_states->device().type())
        && (hidden_states->dtype() == infinilm::runtime::DataType::kBFloat16
            || hidden_states->dtype() == infinilm::runtime::DataType::kFloat16)) {
        return forward_fused_(runtime, hidden_states, top_k_index, top_k_weights);
    }
    return forward_cpu_routed_(runtime, hidden_states, top_k_index, top_k_weights);
}

infinilm::runtime::Tensor DeepseekV2Experts::forward_fused_(infinilm::runtime::Runtime &runtime,
                                                            const infinilm::runtime::Tensor &hidden_states,
                                                            const infinilm::runtime::Tensor &top_k_index,
                                                            const infinilm::runtime::Tensor &top_k_weights) const {
    runtime.assertOwnerThread();
    auto output = infinilm::runtime::Tensor::empty(runtime, hidden_states->shape(), hidden_states->dtype());
    // Fused DeepseekMoe consumes slice-local ids directly: the routing
    // kernels bounds-check ids against the materialized table and skip
    // negative routes, so the per-rank partial sum covers exactly the local
    // slice. Compute and collective errors propagate.
    infinilm::execution::submit<infini::ops::DeepseekMoe>(
        runtime, infinilm::execution::RecordingPolicy::AllowHostReplay,
        infini::ops::DeepseekMoe::DefaultConfig(runtime.device().type()),
        output, hidden_states, top_k_index, top_k_weights,
        gate_weights_, up_weights_, down_weights_,
        local_moe_intermediate_size_, wide_ep_ ? local_num_experts_ : num_experts_);
    INFINILM_TRACE_OP(DeepseekMoe, output);
    if (wide_ep_) {
        if (ep_communicator_ != nullptr && ep_size_ > 1 && !skip_ep_ar_flag()) {
            infinilm::engine::distributed::allreduce_(runtime, output, output, infinicclSum, ep_communicator_);
        }
    } else if (tp_size_ > 1 && communicator_ != nullptr) {
        infinilm::engine::distributed::allreduce_(runtime, output, output, infinicclSum, communicator_);
    }
    return output;
}

DeepseekV2MoE::DeepseekV2MoE(infinilm::runtime::Runtime &runtime,
                             std::shared_ptr<infinilm::config::ModelConfig> model_config,
                             size_t layer_idx,
                             const engine::distributed::RankInfo &rank_info,
                             backends::AttentionBackend attention_backend,
                             const layers::moe::EPConfig &ep_config) {
    runtime.assertOwnerThread();
    if (runtime.isGraphRecording()) {
        throw std::logic_error("DeepseekV2MoE construction requires eager Runtime");
    }
    if (!model_config || rank_info.device != runtime.device() || rank_info.tp_size <= 0
        || rank_info.tp_rank < 0 || rank_info.tp_rank >= rank_info.tp_size
        || (rank_info.tp_size > 1 && !rank_info.comm)) {
        throw std::invalid_argument("Invalid explicit Deepseek construction resources");
    }
    try {
        gate_ = this->bind_child("gate", std::make_shared<std::remove_reference_t<decltype(*gate_)>>(runtime, model_config));
        experts_ = this->bind_child("experts", std::make_shared<std::remove_reference_t<decltype(*experts_)>>(runtime, model_config, rank_info, ep_config));

        const size_t n_shared_experts = model_config->get_or<size_t>("n_shared_experts", 0);
        has_shared_experts_ = n_shared_experts > 0;
        if (has_shared_experts_) {
            auto shared_config_json = model_config->get_config_json();
            shared_config_json["intermediate_size"] = model_config->get<size_t>("moe_intermediate_size") * n_shared_experts;
            auto shared_config = std::make_shared<infinilm::config::ModelConfig>(shared_config_json);
            shared_experts_ = this->bind_child("shared_experts", std::make_shared<std::remove_reference_t<decltype(*shared_experts_)>>(runtime, shared_config, layer_idx, rank_info, attention_backend, ep_config));
        }
    } catch (...) {
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        throw;
    }
}

namespace {
long long now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
struct MoeProbe {
    long long gate = 0, experts = 0, shared = 0, count = 0;
    long long tokens_max = 0, tokens_last = 0;
};
thread_local MoeProbe t_moe_probe;
extern "C" void deepseek_moe_probe_report() {
    if (t_moe_probe.count == 0) return;
    spdlog::info("[moe-probe] steps={} tokens(max/last)={}/{} gate={:.3f} experts={:.3f} shared+add={:.3f} ms/step",
                 t_moe_probe.count, t_moe_probe.tokens_max, t_moe_probe.tokens_last,
                 t_moe_probe.gate / 1e6, t_moe_probe.experts / 1e6,
                 t_moe_probe.shared / 1e6);
    t_moe_probe = MoeProbe{};
}
} // namespace

infinilm::runtime::Tensor DeepseekV2MoE::forward(infinilm::runtime::Runtime &runtime, const infinilm::runtime::Tensor &hidden_states) const {
    runtime.assertOwnerThread();
    ASSERT(hidden_states->ndim() == 3);
    const bool prof = std::getenv("INFINILM_STEP_PROFILE") != nullptr;
    const long long q0 = prof ? now_ns() : 0;
    const auto shape = hidden_states->shape();
    auto hidden_states_reshaped = hidden_states->view({shape[0] * shape[1], shape[2]});

    auto [routing_weights, selected_experts] = gate_->forward(runtime, hidden_states_reshaped);
    const long long q1 = prof ? now_ns() : 0;
    auto routed_out = experts_->forward(runtime, hidden_states_reshaped, selected_experts, routing_weights);
    const long long q2 = prof ? now_ns() : 0;
    auto final_hidden_states = routed_out->view(shape);
    const long long q3 = prof ? now_ns() : 0;
    if (has_shared_experts_) {
        auto shared_out = shared_experts_->forward(runtime, hidden_states);
        {
            auto ops_output = infinilm::runtime::Tensor::empty(runtime, final_hidden_states->shape(), final_hidden_states->dtype());
            infinilm::execution::submit<infini::ops::Add>(
                runtime, infini::ops::Add::DefaultConfig(runtime.device().type()), final_hidden_states, shared_out, ops_output);
            INFINILM_TRACE_OP(Add, ops_output);
            final_hidden_states = std::move(ops_output);
        }
    }
    if (prof) {
        const long long ntok = static_cast<long long>(shape[0]) * static_cast<long long>(shape[1]);
        t_moe_probe.gate += q1 - q0;
        t_moe_probe.experts += q2 - q1;
        t_moe_probe.shared += now_ns() - q3;
        t_moe_probe.tokens_last = ntok;
        if (ntok > t_moe_probe.tokens_max) t_moe_probe.tokens_max = ntok;
        ++t_moe_probe.count;
    }
    return final_hidden_states;
}

} // namespace infinilm::models::deepseek_v2

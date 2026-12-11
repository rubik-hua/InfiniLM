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

#include <atomic>
#include <cstdlib>
#include "runtime/runtime.hpp"
#include <cstdint>
#include <vector>

#include "spdlog/spdlog.h"
#include <stdexcept>

namespace infinilm::models::deepseek_v2 {
namespace {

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
                                     const engine::distributed::RankInfo &rank_info) {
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
        hidden_size_ = model_config->get<size_t>("hidden_size");
        moe_intermediate_size_ = model_config->get<size_t>("moe_intermediate_size");
        num_experts_ = model_config->get<size_t>("num_experts");
        num_experts_per_tok_ = model_config->get<size_t>("num_experts_per_tok");
        if (!num_experts_ || !num_experts_per_tok_ || num_experts_per_tok_ > num_experts_) {
            throw std::invalid_argument("Deepseek experts/topk geometry is invalid");
        }
        tp_size_ = static_cast<size_t>(rank_info.tp_size);
        communicator_ = rank_info.comm;
        wide_ep_ = static_cast<size_t>(rank_info.ep_size) != static_cast<size_t>(rank_info.tp_size);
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
    // Host-side remap of [ntokens, topk] int32 ids + float weights into this
    // rank's local expert range. Global ids outside the slice become -1 with
    // weight 0; the DeepseekMoe routing kernel skips negative ids, so the
    // per-rank partial sum covers exactly the local expert slice. The batch
    // is tiny (topk entries per token) and this runs once per MoE layer per
    // step; the D2H/H2D round trip stays bounded by k * ntokens * 8 bytes.
    runtime.assertOwnerThread();
    static std::atomic<int> remap_log{0};
    const bool rlog = remap_log.fetch_add(1) < 40;
    if (rlog) spdlog::info("[remap] ep{} start", ep_rank_);
    auto contiguous_ids = top_k_index->contiguous(runtime);
    auto contiguous_weights = top_k_weights->contiguous(runtime);
    const size_t count = contiguous_ids->numel();
    if (rlog) spdlog::info("[remap] ep{} contiguous ok count={}", ep_rank_, count);
    // Device tensors may hold int32/int64 ids and fp32/bf16/fp16 weights; the
    // checkpoint-free routing path picks the dtype, so decode explicitly.
    const bool ids_i64 = contiguous_ids->dtype() == infinilm::runtime::DataType::kInt64;
    if (!ids_i64
        && contiguous_ids->dtype() != infinilm::runtime::DataType::kInt32) {
        throw std::runtime_error("remap_routes_to_local: unsupported id dtype");
    }
    if (rlog) spdlog::info("[remap] ep{} dtype ok ids_i64={}", ep_rank_, ids_i64);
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
            if (contiguous_weights->dtype() == infinilm::runtime::DataType::kBFloat16) {
                // BF16 -> fp32 without relying on hardware conversion.
                const std::uint32_t bits = static_cast<std::uint32_t>(packed[i]) << 16;
                std::memcpy(&raw_weights[i], &bits, sizeof(bits));
            } else {
                // IEEE half -> fp32.
                const std::uint32_t sign = static_cast<std::uint32_t>(packed[i] & 0x8000) << 16;
                const std::uint32_t exp = (packed[i] >> 10) & 0x1F;
                const std::uint32_t man = packed[i] & 0x3FF;
                std::uint32_t bits;
                if (exp == 0) {
                    bits = sign | ((man != 0 ? 1u : 0u) << 23) | (man << 13);
                    std::memcpy(&raw_weights[i], &bits, sizeof(bits));
                } else if (exp == 0x1F) {
                    bits = sign | 0x7F800000u | (man << 13);
                    std::memcpy(&raw_weights[i], &bits, sizeof(bits));
                } else {
                    const std::uint32_t fexp = static_cast<std::uint32_t>(exp - 15 + 127) << 23;
                    bits = sign | fexp | (man << 13);
                    std::memcpy(&raw_weights[i], &bits, sizeof(bits));
                }
            }
        }
        break;
    }
    default:
        throw std::runtime_error("remap_routes_to_local: unsupported weight dtype");
    }
    if (rlog) spdlog::info("[remap] ep{} D2H done", ep_rank_);
    std::vector<std::int32_t> host_ids(count);
    std::vector<float> host_weights(count);
    for (size_t i = 0; i < count; ++i) {
        const std::int64_t global = raw_ids[i];
        if (global >= 0 && static_cast<size_t>(global) >= local_expert_start_
            && static_cast<size_t>(global) < local_expert_start_ + local_num_experts_) {
            host_ids[i] = static_cast<std::int32_t>(static_cast<size_t>(global) - local_expert_start_);
            host_weights[i] = raw_weights[i];
        } else {
            host_ids[i] = -1;
            host_weights[i] = 0.0f;
        }
    }
    if (rlog) spdlog::info("[remap] ep{} remap-loop done", ep_rank_);
    runtime.memcpyH2D(local_ids->data(), host_ids.data(), local_ids->nbytes(), false);
    if (local_weights->dtype() == infinilm::runtime::DataType::kFloat32) {
        runtime.memcpyH2D(local_weights->data(), host_weights.data(), local_weights->nbytes(), false);
    } else if (local_weights->dtype() == infinilm::runtime::DataType::kBFloat16) {
        // Pack fp32 host weights into the tensor's bf16 layout before upload;
        // a byte-truncated memcpy would feed the kernel garbage scales.
        std::vector<std::uint16_t> packed(count);
        for (size_t i = 0; i < count; ++i) {
            std::uint32_t bits = 0;
            std::memcpy(&bits, &host_weights[i], sizeof(bits));
            packed[i] = static_cast<std::uint16_t>((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
        }
        runtime.memcpyH2D(local_weights->data(), packed.data(), local_weights->nbytes(), false);
    } else if (local_weights->dtype() == infinilm::runtime::DataType::kFloat16) {
        std::vector<std::uint16_t> packed(count);
        for (size_t i = 0; i < count; ++i) {
            std::uint32_t bits = 0;
            std::memcpy(&bits, &host_weights[i], sizeof(bits));
            const std::uint32_t sign = (bits >> 16) & 0x8000u;
            std::int32_t exp = static_cast<std::int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
            const std::uint32_t man = bits & 0x007FFFFFu;
            if (exp >= 0x1F) {
                packed[i] = static_cast<std::uint16_t>(sign | 0x7C00u);
            } else if (exp <= 0) {
                packed[i] = static_cast<std::uint16_t>(sign);
            } else {
                packed[i] = static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exp) << 10)
                                                        | (man >> 13));
            }
        }
        runtime.memcpyH2D(local_weights->data(), packed.data(), local_weights->nbytes(), false);
    } else {
        throw std::runtime_error("remap_routes_to_local: unsupported destination weight dtype");
    }
    if (rlog) spdlog::info("[remap] ep{} H2D done", ep_rank_);
    runtime.syncStream();
    if (rlog) spdlog::info("[remap] ep{} sync done", ep_rank_);
}

infinilm::runtime::Tensor DeepseekV2Experts::forward_cpu_routed_(infinilm::runtime::Runtime &runtime,
                                                                 const infinilm::runtime::Tensor &hidden_states,
                                                                 const infinilm::runtime::Tensor &top_k_index,
                                                                 const infinilm::runtime::Tensor &top_k_weights) const {    runtime.assertOwnerThread();
    // Wide-EP: remap global routes to this rank's materialized slice before
    // the host-side executor reads them (out-of-slice routes become -1).
    if (wide_ep_) {
        static std::atomic<int> cpu_log{0};
        if (cpu_log.fetch_add(1) < 8) {
            spdlog::info("[moe-stage] ep{} cpu_routed remap begin", ep_rank_);
        }
        auto local_ids = infinilm::runtime::Tensor::empty(runtime, top_k_index->shape(), top_k_index->dtype());
        auto local_weights = infinilm::runtime::Tensor::empty(runtime, top_k_weights->shape(), top_k_weights->dtype());
        remap_routes_to_local(runtime, top_k_index, top_k_weights, local_ids, local_weights);
        if (cpu_log.fetch_add(0) < 8) {
            spdlog::info("[moe-stage] ep{} cpu_routed remap done", ep_rank_);
        }
        return forward_cpu_routed_(runtime, hidden_states, local_ids, local_weights);
    }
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
    static const bool force_fallback = std::getenv("INFINILM_MOE_FORCE_FALLBACK") != nullptr;
    if (!force_fallback
        && supports_fused_deepseek_moe(hidden_states->device().type())
        && (hidden_states->dtype() == infinilm::runtime::DataType::kBFloat16
            || hidden_states->dtype() == infinilm::runtime::DataType::kFloat16)) {
        // Fallback is selected before entering this branch. Once fused
        // execution is attempted, propagate compute and collective errors.
        auto output = infinilm::runtime::Tensor::empty(runtime, hidden_states->shape(), hidden_states->dtype());
        if (wide_ep_) {
            // Wide-EP: this rank materialized the expert slice
            // [local_expert_start_, local_expert_start_ + local_num_experts_).
            // The kernel drops expert ids outside its materialized table
            // (routing kernel bounds check), so clamp every global id into
            // the local range only when it actually belongs to this rank;
            // out-of-range ids are negated (kernel skips negative ids) and
            // their weight contribution is zeroed. After the local partial
            // sums, one all-reduce over the EP world combines the slices.
            auto local_ids = infinilm::runtime::Tensor::empty(runtime, top_k_index->shape(), top_k_index->dtype());
            auto local_weights = infinilm::runtime::Tensor::empty(runtime, top_k_weights->shape(), top_k_weights->dtype());
            remap_routes_to_local(runtime, top_k_index, top_k_weights, local_ids, local_weights);
            static std::atomic<int> fused_log{0};
            const bool do_fused_log = fused_log.fetch_add(1) < 8;
            if (do_fused_log) {
                spdlog::info("[moe-stage] ep{} fused kernel submit ntok={} experts={} inter={} start={}",
                             ep_rank_, hidden_states->shape()[0], local_num_experts_,
                             local_moe_intermediate_size_, local_expert_start_);
                const size_t nid = local_ids->numel();
                std::vector<std::int32_t> hl(nid);
                runtime.memcpyD2H(hl.data(), local_ids->data(), local_ids->nbytes());
                int valid = 0;
                std::string first;
                for (size_t i = 0; i < nid; ++i) {
                    if (hl[i] >= 0) ++valid;
                    if (i < 7) first += std::to_string(hl[i]) + ",";
                }
                spdlog::info("[moe-stage] ep{} local ids valid={}/{} first: {}",
                             ep_rank_, valid, nid, first);
            }
            infinilm::execution::submit<infini::ops::DeepseekMoe>(
                runtime, infinilm::execution::RecordingPolicy::AllowHostReplay,
                infini::ops::DeepseekMoe::DefaultConfig(runtime.device().type()),
                output, hidden_states, local_ids, local_weights,
                gate_weights_, up_weights_, down_weights_,
                local_moe_intermediate_size_, local_num_experts_);
            INFINILM_TRACE_OP(DeepseekMoe, output);
            if (do_fused_log) {
                spdlog::info("[moe-stage] ep{} fused kernel done", ep_rank_);
            }
            static const bool skip_ep_ar = std::getenv("INFINILM_SKIP_EP_ALLREDUCE") != nullptr;
            if (ep_communicator_ != nullptr && ep_size_ > 1 && !skip_ep_ar) {
                if (do_fused_log) {
                    spdlog::info("[moe-stage] ep{} ep-allreduce begin", ep_rank_);
                }
                infinilm::engine::distributed::allreduce_(runtime, output, output, infinicclSum, ep_communicator_);
                if (do_fused_log) {
                    spdlog::info("[moe-stage] ep{} ep-allreduce done", ep_rank_);
                }
            }
            return output;
        }
        infinilm::execution::submit<infini::ops::DeepseekMoe>(
            runtime, infinilm::execution::RecordingPolicy::AllowHostReplay,
            infini::ops::DeepseekMoe::DefaultConfig(runtime.device().type()),
            output, hidden_states, top_k_index, top_k_weights,
            gate_weights_, up_weights_, down_weights_,
            local_moe_intermediate_size_, num_experts_);
        INFINILM_TRACE_OP(DeepseekMoe, output);
        if (tp_size_ > 1 && communicator_ != nullptr) {
            infinilm::engine::distributed::allreduce_(runtime, output, output, infinicclSum, communicator_);
        }
        return output;
    }
    return forward_cpu_routed_(runtime, hidden_states, top_k_index, top_k_weights);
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
        experts_ = this->bind_child("experts", std::make_shared<std::remove_reference_t<decltype(*experts_)>>(runtime, model_config, rank_info));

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

infinilm::runtime::Tensor DeepseekV2MoE::forward(infinilm::runtime::Runtime &runtime, const infinilm::runtime::Tensor &hidden_states) const {
    runtime.assertOwnerThread();
    ASSERT(hidden_states->ndim() == 3);
    const auto shape = hidden_states->shape();
    auto hidden_states_reshaped = hidden_states->view({shape[0] * shape[1], shape[2]});

    auto [routing_weights, selected_experts] = gate_->forward(runtime, hidden_states_reshaped);
    auto routed_out = experts_->forward(runtime, hidden_states_reshaped, selected_experts, routing_weights);
    auto final_hidden_states = routed_out->view(shape);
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
    static const bool probe = std::getenv("INFINILM_MOE_PROBE") != nullptr;
    if (probe) {
        static std::atomic<int> probe_count{0};
        const int probe_seq = probe_count.fetch_add(1);
        if (probe_seq < 3) {
            // First MoE layer, first rows: dump routed/shared/final norms + router
            // weights so the wide-EP and baseline runs can be compared numerically.
            const size_t n = routed_out->numel();
            std::vector<float> h(n);
            runtime.memcpyD2H(h.data(), routed_out->data(), routed_out->nbytes());
            double sq = 0.0;
            for (size_t i = 0; i < (n < 64 ? n : 64); ++i) sq += double(h[i]) * h[i];
            spdlog::info("[moe-probe] dev{} layer routed[:64]sq={:.6f}", (int)runtime.device().index(),
                         sq);
            const size_t nw = routing_weights->numel();
            std::vector<float> hw(nw);
            runtime.memcpyD2H(hw.data(), routing_weights->data(), routing_weights->nbytes());
            spdlog::info("[moe-probe] dev{} router w0..7: {:.4f} {:.4f} {:.4f} {:.4f} {:.4f} {:.4f} {:.4f} {:.4f}",
                         (int)runtime.device().index(), hw[0], hw[1], hw[2], hw[3], hw[4], hw[5], hw[6], hw[7]);
            // Dump the first-layer routed id histogram the kernel will see.
            {
                const size_t nid = selected_experts->numel();
                std::vector<std::int32_t> hi(nid);
                runtime.memcpyD2H(hi.data(), selected_experts->data(), selected_experts->nbytes());
                std::string ids;
                for (size_t i = 0; i < (nid < 7 ? nid : 7); ++i) {
                    ids += std::to_string(hi[i]) + ",";
                }
                spdlog::info("[moe-probe] dev{} global ids[:7]: {}", (int)runtime.device().index(), ids);
            }
            if (probe_seq == 0) {
                const auto gw = experts_->gate_weight(0);
                const size_t gn = gw->numel();
                std::vector<float> hg(gn);
                runtime.memcpyD2H(hg.data(), gw->data(), gw->nbytes());
                double s = 0.0;
                for (size_t i = 0; i < gn; ++i) s += double(hg[i]) * hg[i];
                spdlog::info("[moe-probe] dev{} gate0 norm2={:.4f} numel={}", (int)runtime.device().index(), s, gn);
            }
        }
    }
    return final_hidden_states;
}

} // namespace infinilm::models::deepseek_v2

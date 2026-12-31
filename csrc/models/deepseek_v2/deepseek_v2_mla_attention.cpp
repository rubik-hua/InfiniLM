#include "deepseek_v2_mla_attention.hpp"
#include "../../execution/paged_cache_checks.hpp"
#include "../../execution/submit.hpp"
#include "../../execution/tensor_expressions.hpp"
#include "../../layers/attention/attention_checks.hpp"
#include "../../weights/weights.hpp"
#include "runtime/runtime.hpp"
#include "runtime/utils.hpp"
#include <algorithm>
#include <base/gemm.h>
#include <base/reshape_and_cache_flash.h>
#include <exception>
#include <limits>

#include "../../layers/attention/attention.hpp"
#include "../../layers/rotary_embedding/rotary_embedding.hpp"
#include "../../utils.hpp"
#include "deepseek_v2_utils.hpp"
#include <base/flash_attn_varlen_func.h>
#include <base/flash_attn_with_kvcache.h>
#include <base/per_channel_quant_i8.h>
#include <base/i8_gemm.h>
#include "execution/graph/graph.hpp"

#include <stdexcept>

extern "C" void infiniops_metax_mla_decode_prep_bf16(
    void* query_out, void* kv_cache, const void* q_latent, const void* q_raw,
    const void* qkv_raw, const void* kv_weight, const void* cos_sin_cache,
    const void* positions, const void* slot_mapping,
    long long cache_block_stride, long long cache_slot_stride,
    long long cache_block_size, int num_tokens, int num_heads,
    int q_lora_rank, int kv_lora_rank, int qk_rope_dim, int q_head_dim,
    int qkv_row_stride, float eps, int is_neox, void* stream);

namespace infinilm::models::deepseek_v2 {

DeepseekV2MLAAttention::DeepseekV2MLAAttention(infinilm::runtime::Runtime &runtime,
                                               std::shared_ptr<infinilm::config::ModelConfig> model_config,
                                               size_t layer_idx,
                                               const engine::distributed::RankInfo &rank_info,
                                               backends::AttentionBackend attention_backend) {
    runtime.assertOwnerThread();
    if (runtime.isGraphRecording()) {
        throw std::logic_error("DeepseekV2MLAAttention construction requires eager Runtime");
    }
    if (!model_config || rank_info.device != runtime.device() || rank_info.tp_size <= 0
        || rank_info.tp_rank < 0 || rank_info.tp_rank >= rank_info.tp_size
        || (rank_info.tp_size > 1 && !rank_info.comm)) {
        throw std::invalid_argument("Invalid explicit Deepseek construction resources");
    }
    if (attention_backend != backends::AttentionBackend::STATIC_ATTN
        && attention_backend != backends::AttentionBackend::PAGED_ATTN
        && attention_backend != backends::AttentionBackend::FLASH_ATTN) {
        throw std::invalid_argument("Unsupported explicit Deepseek attention backend");
    }
    try {
        layer_idx_ = layer_idx;
        hidden_size_ = model_config->get<size_t>("hidden_size");
        qk_nope_head_dim_ = model_config->get<size_t>("qk_nope_head_dim");
        qk_rope_head_dim_ = model_config->get<size_t>("qk_rope_head_dim");
        q_head_dim_ = qk_nope_head_dim_ + qk_rope_head_dim_;
        v_head_dim_ = model_config->get<size_t>("v_head_dim");
        kv_lora_rank_ = model_config->get<size_t>("kv_lora_rank");
        mla_head_dim_ = kv_lora_rank_ + qk_rope_head_dim_;
        q_lora_rank_ = model_config->get_or<size_t>("q_lora_rank", 0);

        const auto &dtype{model_config->get_dtype()};
        const size_t total_num_heads = model_config->get<size_t>("num_attention_heads");
        const bool attention_bias = model_config->get_or<bool>("attention_bias", false);
        const double rms_norm_eps = model_config->get<double>("rms_norm_eps");

        const int tp_rank = rank_info.tp_rank;
        const int tp_size = rank_info.tp_size;
        if ((total_num_heads < static_cast<size_t>(tp_size)) || (total_num_heads % static_cast<size_t>(tp_size) != 0)) {
            throw std::runtime_error("DeepseekV2MLAAttention: num_attention_heads must be divisible by tp_size");
        }
        num_attention_heads_ = total_num_heads / static_cast<size_t>(tp_size);
        attention_backend_ = attention_backend;

        auto quantization_method = model_config->get_quantization_method();
        model_quantization_w8a8_ =
            quantization_method &&
            quantization_method->get_quant_scheme() ==
                infinilm::quantization::QuantScheme::COMPRESSED_TENSOR_W8A8I8;
        // kv_b_proj is consumed as a dense BF16 matrix by the MLA weight-absorb
        // path.  If the checkpoint quantizes it (e.g. llmc W8A8), load the int8
        // weight + per-channel scale and dequantize to BF16 after loading.
        auto kv_b_quantization = quantization_method;
        if (quantization_method->get_quant_scheme() == infinilm::quantization::QuantScheme::COMPRESSED_TENSOR_W8A8I8) {
            kv_b_quantization = std::make_shared<infinilm::quantization::CompressedTensorsDequantize>(quantization_method->get_config());
        }
        if (q_lora_rank_ != 0) {
            // Low-rank q path (DeepSeek-V2/V3 style): hidden -> q_lora -> norm
            // -> heads * q_head_dim. q_a is replicated (small matrix);
            // q_b fans out per head and shards column-parallel like q_proj.
            q_a_proj_ = this->bind_child("q_a_proj", std::make_shared<std::remove_reference_t<decltype(*q_a_proj_)>>(runtime, hidden_size_, q_lora_rank_, quantization_method, attention_bias, dtype));
            q_a_layernorm_ = this->bind_child("q_a_layernorm", std::make_shared<std::remove_reference_t<decltype(*q_a_layernorm_)>>(runtime, q_lora_rank_, rms_norm_eps, dtype));
            q_b_proj_ = this->bind_child("q_b_proj", std::make_shared<std::remove_reference_t<decltype(*q_b_proj_)>>(runtime, q_lora_rank_, total_num_heads * q_head_dim_, quantization_method, false, dtype, tp_rank, tp_size));
        } else {
            q_proj_ = this->bind_child("q_proj", std::make_shared<std::remove_reference_t<decltype(*q_proj_)>>(runtime, hidden_size_, total_num_heads * q_head_dim_, quantization_method, false, dtype, tp_rank, tp_size));
        }
        kv_a_proj_with_mqa_ = this->bind_child("kv_a_proj_with_mqa", std::make_shared<std::remove_reference_t<decltype(*kv_a_proj_with_mqa_)>>(runtime, hidden_size_, kv_lora_rank_ + qk_rope_head_dim_, quantization_method, attention_bias, dtype));
        kv_a_layernorm_ = this->bind_child("kv_a_layernorm", std::make_shared<std::remove_reference_t<decltype(*kv_a_layernorm_)>>(runtime, kv_lora_rank_, rms_norm_eps, dtype));
        kv_b_proj_ = this->bind_child("kv_b_proj", std::make_shared<std::remove_reference_t<decltype(*kv_b_proj_)>>(runtime, kv_lora_rank_, total_num_heads * (qk_nope_head_dim_ + v_head_dim_), kv_b_quantization, false, dtype, tp_rank, tp_size));
        o_proj_ = this->bind_child("o_proj", std::make_shared<std::remove_reference_t<decltype(*o_proj_)>>(runtime, total_num_heads * v_head_dim_, hidden_size_, quantization_method, attention_bias, dtype, tp_rank, tp_size, rank_info.comm));

        rotary_emb_ = infinilm::layers::rotary_embedding::get_rope(runtime, model_config, runtime.device());
        softmax_scale_ = deepseek_v2_attention_softmax_scale(model_config, static_cast<float>(q_head_dim_));

        infinilm::layers::attention::init_kv_cache_quant_params(
            runtime, [this](const std::string &n, infinilm::weights::Weight p) { this->bind_weight(n, std::move(p)); }, kv_cache_k_scale_, kv_cache_v_scale_, model_config->get_kv_quant_scheme());
        latent_attn_ = std::make_shared<infinilm::layers::attention::AttentionLayer>(
            num_attention_heads_, mla_head_dim_, softmax_scale_, 1, layer_idx_,
            kv_cache_k_scale_, kv_cache_v_scale_, attention_backend_,
            model_config->get_kv_quant_scheme());
    } catch (...) {
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        throw;
    }
}

infinilm::runtime::Tensor DeepseekV2MLAAttention::position_ids_for_rope_(infinilm::runtime::Runtime &runtime, const infinilm::runtime::Tensor &position_ids) const {
    auto pos_shape = position_ids->shape();
    if (pos_shape.size() == 2) {
        return position_ids->narrow({{0, 0, 1}})->contiguous(runtime)->view({pos_shape[1]});
    }
    if (pos_shape.size() == 1) {
        return position_ids->contiguous(runtime);
    }
    throw std::runtime_error("DeepseekV2MLAAttention: unexpected position_ids shape");
}

void DeepseekV2MLAAttention::process_weights_after_loading(infinilm::runtime::Runtime &runtime, bool pre_transpose) {
    (void)pre_transpose;
    if (!kv_b_proj_) {
        return;
    }
    auto w = kv_b_proj_->weight();
    if (!w || w->dtype() != infinilm::runtime::DataType::kBFloat16) {
        return;
    }
    auto w3 = w->view({num_attention_heads_, qk_nope_head_dim_ + v_head_dim_, kv_lora_rank_});
    // Materialize the two weight-absorption views once.  Previously these
    // contiguous copies (hundreds of KB per weight per layer) were rebuilt on
    // every decode step.
    w_uk_t_ = w3->narrow({{1, 0, qk_nope_head_dim_}})->contiguous(runtime);
    w_uv_ = w3->narrow({{1, qk_nope_head_dim_, v_head_dim_}})
                ->permute({0, 2, 1})
                ->contiguous(runtime);
    if (runtime.device().type() == infinilm::runtime::Device::Type::kMetax &&
        q_a_proj_ && kv_a_proj_with_mqa_ && q_lora_rank_ > 0 &&
        model_quantization_w8a8_ && !q_a_proj_->has_bias() && !kv_a_proj_with_mqa_->has_bias()) {
        auto qw = q_a_proj_->parameter("weight");
        auto qs = q_a_proj_->parameter("weight_scale");
        auto kw = kv_a_proj_with_mqa_->parameter("weight");
        auto ks = kv_a_proj_with_mqa_->parameter("weight_scale");
        const size_t q_out = q_lora_rank_;
        const size_t k_out = kv_lora_rank_ + qk_rope_head_dim_;
        if (qw && qs && kw && ks &&
            qw->dtype() == infinilm::runtime::DataType::kInt8 &&
            kw->dtype() == infinilm::runtime::DataType::kInt8 &&
            qs->dtype() == infinilm::runtime::DataType::kFloat32 &&
            ks->dtype() == infinilm::runtime::DataType::kFloat32 &&
            qw->shape() == infinilm::runtime::Shape{q_out, hidden_size_} &&
            kw->shape() == infinilm::runtime::Shape{k_out, hidden_size_} &&
            qs->shape() == infinilm::runtime::Shape{q_out, 1} &&
            ks->shape() == infinilm::runtime::Shape{k_out, 1}) {
            fused_qkv_a_weight_ = infinilm::runtime::Tensor::empty(
                runtime, {q_out + k_out, hidden_size_}, infinilm::runtime::DataType::kInt8);
            fused_qkv_a_scale_ = infinilm::runtime::Tensor::empty(
                runtime, {q_out + k_out, 1}, infinilm::runtime::DataType::kFloat32);
            fused_qkv_a_weight_->narrow({{0, 0, q_out}})->copy_from(runtime, qw);
            fused_qkv_a_weight_->narrow({{0, q_out, k_out}})->copy_from(runtime, kw);
            fused_qkv_a_scale_->narrow({{0, 0, q_out}})->copy_from(runtime, qs);
            fused_qkv_a_scale_->narrow({{0, q_out, k_out}})->copy_from(runtime, ks);
            runtime.syncStream();
            q_a_proj_->release_weights();
            kv_a_proj_with_mqa_->release_weights();
            fused_qkv_a_ = true;
        }
    }
    runtime.syncStream();
}

infinilm::runtime::Tensor DeepseekV2MLAAttention::kv_b_weight_3d_() const {
    return kv_b_proj_->weight()->view({num_attention_heads_, qk_nope_head_dim_ + v_head_dim_, kv_lora_rank_});
}

infinilm::runtime::Tensor DeepseekV2MLAAttention::project_q_(infinilm::runtime::Runtime &runtime, const infinilm::runtime::Tensor &hidden_states) const {
    // The linear layers take a mutable Tensor&; hand them an owned copy.
    auto input = hidden_states;
    // Fused path: one column-parallel projection straight to heads*q_head_dim.
    if (!q_a_proj_) {
        return q_proj_->forward(runtime, input);
    }
    // Low-rank path: hidden -> q_lora -> RMSNorm -> heads*q_head_dim
    // (DeepSeek-V2/V3; kimi_k3_mla_attention uses the same sequence).
    auto q_lora = q_a_proj_->forward(runtime, input);
    q_lora = q_a_layernorm_->forward(runtime, q_lora);
    return q_b_proj_->forward(runtime, q_lora);
}

infinilm::runtime::Tensor DeepseekV2MLAAttention::project_q_from_lora_(infinilm::runtime::Runtime &runtime,
                                                                    const infinilm::runtime::Tensor &q_lora_input) const {
    auto q_lora = q_a_layernorm_->forward(runtime, q_lora_input);
    return q_b_proj_->forward(runtime, q_lora);
}

infinilm::runtime::Tensor DeepseekV2MLAAttention::forward_qkv_a_(infinilm::runtime::Runtime &runtime,
                                                               const infinilm::runtime::Tensor &hidden_states) const {
    runtime.assertOwnerThread();
    const size_t out_dim = q_lora_rank_ + kv_lora_rank_ + qk_rope_head_dim_;
    auto input_contiguous = hidden_states->contiguous(runtime);
    const size_t ntokens = static_cast<size_t>(input_contiguous->numel()) / hidden_size_;
    auto input_view = input_contiguous->view({ntokens, hidden_size_});
    auto input_packed = infinilm::runtime::Tensor::empty(
        runtime, {ntokens, hidden_size_}, infinilm::runtime::DataType::kInt8);
    auto input_scale = infinilm::runtime::Tensor::empty(
        runtime, {ntokens, 1}, infinilm::runtime::DataType::kFloat32);
    auto output = infinilm::runtime::Tensor::empty(
        runtime, {ntokens, out_dim}, hidden_states->dtype());
    infinilm::execution::submit<infini::ops::PerChannelQuantI8>(
        runtime, infinilm::execution::RecordingPolicy::AllowHostReplay,
        infini::ops::PerChannelQuantI8::DefaultConfig(runtime.device().type()),
        input_view, input_packed, input_scale);
    INFINILM_TRACE_OP(PerChannelQuantI8, input_view);
    auto weight_view = fused_qkv_a_weight_->permute({1, 0});
    infinilm::execution::submit<infini::ops::I8Gemm>(
        runtime, infinilm::execution::RecordingPolicy::AllowHostReplay,
        infini::ops::I8Gemm::DefaultConfig(runtime.device().type()),
        output, input_packed, input_scale, weight_view, fused_qkv_a_scale_,
        std::optional<infinilm::runtime::Tensor>{});
    INFINILM_TRACE_OP(I8Gemm, output);
    return output;
}

infinilm::runtime::Tensor DeepseekV2MLAAttention::project_q_nope_to_latent_(infinilm::runtime::Runtime &runtime, const infinilm::runtime::Tensor &q_nope) const {
    const size_t ntokens = q_nope->shape()[0];
    auto w_uk_t = w_uk_t_;
    if (!w_uk_t) {
        w_uk_t = kv_b_weight_3d_()->narrow({{1, 0, qk_nope_head_dim_}})->contiguous(runtime);
    }
    // Strided batched views: q_nope [T, H, D] -> [H, T, D] without copies;
    // result [H, T, L] is written directly into a [T, H, L] allocation via a
    // strided output view.  This removes three per-step copy kernels.
    auto q_nope_by_head = q_nope->permute({1, 0, 2});
    auto q_latent = infinilm::runtime::Tensor::empty(runtime, {ntokens, num_attention_heads_, kv_lora_rank_}, q_nope->dtype());
    auto q_latent_by_head = q_latent->permute({1, 0, 2});
    infinilm::execution::submit<infini::ops::Gemm>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Gemm::DefaultConfig(runtime.device().type()), q_nope_by_head, w_uk_t,
        std::optional<infinilm::runtime::Tensor>{}, std::optional<float>{1.0F},
        std::optional<float>{0.0F}, std::optional<int>{}, std::optional<int>{}, q_latent_by_head);
    INFINILM_TRACE_OP(Gemm, q_latent);
    return q_latent;
}

infinilm::runtime::Tensor DeepseekV2MLAAttention::project_latent_to_value_(infinilm::runtime::Runtime &runtime, const infinilm::runtime::Tensor &attn_output,
                                                                           size_t batch_size,
                                                                           size_t seq_len) const {
    const size_t ntokens = batch_size * seq_len;
    const auto out_shape = attn_output->shape();
    const size_t out_head_dim = out_shape.back();
    infinilm::runtime::Tensor latent;
    if (out_head_dim == kv_lora_rank_) {
        latent = attn_output->view({ntokens, num_attention_heads_, kv_lora_rank_});
    } else {
        latent = attn_output->view({ntokens, num_attention_heads_, mla_head_dim_})
                     ->narrow({{2, 0, kv_lora_rank_}})
                     ->contiguous(runtime);
    }
    auto latent_by_head = latent->permute({1, 0, 2});
    auto w_uv = w_uv_;
    if (!w_uv) {
        w_uv = kv_b_weight_3d_()
                   ->narrow({{1, qk_nope_head_dim_, v_head_dim_}})
                   ->permute({0, 2, 1})
                   ->contiguous(runtime);
    }
    auto value = infinilm::runtime::Tensor::empty(runtime, {ntokens, num_attention_heads_, v_head_dim_}, latent->dtype());
    auto value_by_head = value->permute({1, 0, 2});
    infinilm::execution::submit<infini::ops::Gemm>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Gemm::DefaultConfig(runtime.device().type()), latent_by_head, w_uv,
        std::optional<infinilm::runtime::Tensor>{}, std::optional<float>{1.0F},
        std::optional<float>{0.0F}, std::optional<int>{}, std::optional<int>{}, value_by_head);
    INFINILM_TRACE_OP(Gemm, value);
    value = value->view({batch_size, seq_len, num_attention_heads_ * v_head_dim_});
    return o_proj_->forward(runtime, value);
}

infinilm::runtime::Tensor DeepseekV2MLAAttention::forward(const infinilm::runtime::Tensor &positions,
                                                          const infinilm::runtime::Tensor &hidden_states,
                                                          infinilm::global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    runtime.assertOwnerThread();
    if (::infinilm::backends::AttentionBackend::STATIC_ATTN == attention_backend_) {
        return forward_static_(positions, hidden_states, forward_context);
    }
    return forward_paged_(positions, hidden_states, forward_context);
}

infinilm::runtime::Tensor DeepseekV2MLAAttention::forward_static_(const infinilm::runtime::Tensor &position_ids,
                                                                  const infinilm::runtime::Tensor &hidden_states,
                                                                  infinilm::global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    runtime.assertOwnerThread();
    auto shape = hidden_states->shape();
    const size_t batch_size = shape[0];
    const size_t seq_len = shape[1];
    const size_t ntokens = batch_size * seq_len;
    auto hidden_states_mutable = hidden_states;

    infinilm::runtime::Tensor q;
    infinilm::runtime::Tensor q_nope;
    infinilm::runtime::Tensor q_pe;
    infinilm::runtime::Tensor compressed_kv;
    infinilm::runtime::Tensor k_pe;
    if (fused_qkv_a_) {
        auto qkv = forward_qkv_a_(runtime, hidden_states_mutable);
        auto q_lora = qkv->narrow({{1, 0, q_lora_rank_}})->contiguous(runtime);
        q = project_q_from_lora_(runtime, q_lora)->view({ntokens, num_attention_heads_, q_head_dim_});
        q_nope = q->narrow({{2, 0, qk_nope_head_dim_}})->contiguous(runtime);
        q_pe = q->narrow({{2, qk_nope_head_dim_, qk_rope_head_dim_}})->contiguous(runtime);
        compressed_kv = qkv->narrow({{1, q_lora_rank_, kv_lora_rank_}})->contiguous(runtime);
        k_pe = qkv->narrow({{1, q_lora_rank_ + kv_lora_rank_, qk_rope_head_dim_}})->contiguous(runtime);
    } else {
        q = project_q_(runtime, hidden_states_mutable)->view({ntokens, num_attention_heads_, q_head_dim_});
        q_nope = q->narrow({{2, 0, qk_nope_head_dim_}})->contiguous(runtime);
        q_pe = q->narrow({{2, qk_nope_head_dim_, qk_rope_head_dim_}})->contiguous(runtime);
        auto compressed = kv_a_proj_with_mqa_->forward(runtime, hidden_states_mutable)->view({ntokens, kv_lora_rank_ + qk_rope_head_dim_});
        compressed_kv = compressed->narrow({{1, 0, kv_lora_rank_}})->contiguous(runtime);
        k_pe = compressed->narrow({{1, kv_lora_rank_, qk_rope_head_dim_}})->contiguous(runtime);
    }

    auto kv_norm = kv_a_layernorm_->forward(runtime, compressed_kv);
    auto pos_shape = position_ids->shape();
    auto pos_ids = pos_shape.size() == 2 ? position_ids->contiguous(runtime)->view({ntokens}) : position_ids_for_rope_(runtime, position_ids);
    q_pe = rotary_emb_->forward(runtime, q_pe, pos_ids, true);
    auto k_pe_rope = rotary_emb_->forward(runtime, k_pe->view({ntokens, 1, qk_rope_head_dim_}), pos_ids, true);

    auto q_latent = project_q_nope_to_latent_(runtime, q_nope);
    const std::vector<infinilm::runtime::Tensor> query_parts{q_latent, q_pe};
    auto query_shape = query_parts[0]->shape();
    query_shape[2] = query_parts[0]->size(2) + query_parts[1]->size(2);
    auto packed_query_states = infinilm::execution::cat_alloc(runtime, query_parts, 2, query_shape);
    auto query_states = packed_query_states->view({batch_size, seq_len, num_attention_heads_, mla_head_dim_});
    const std::vector<infinilm::runtime::Tensor> key_parts{kv_norm->view({ntokens, 1, kv_lora_rank_}), k_pe_rope};
    auto key_shape = key_parts[0]->shape();
    key_shape[2] = key_parts[0]->size(2) + key_parts[1]->size(2);
    auto packed_key_states = infinilm::execution::cat_alloc(runtime, key_parts, 2, key_shape);
    auto key_states = packed_key_states
                          ->view({batch_size, seq_len, 1, mla_head_dim_});
    const std::vector<int> value_padding{0, static_cast<int>(qk_rope_head_dim_)};
    auto value_states = infinilm::execution::pad_constant_alloc(runtime, kv_norm->view({batch_size, seq_len, 1, kv_lora_rank_}), value_padding, 0.0);
    INFINILM_TRACE_OP(Pad, value_states);

    auto attn_output = latent_attn_->forward(query_states, key_states, value_states, forward_context);
    return project_latent_to_value_(runtime, attn_output, batch_size, seq_len);
}

infinilm::runtime::Tensor DeepseekV2MLAAttention::forward_paged_(const infinilm::runtime::Tensor &position_ids,
                                                                 const infinilm::runtime::Tensor &hidden_states,
                                                                 infinilm::global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    runtime.assertOwnerThread();
    auto shape = hidden_states->shape();
    const size_t batch_size = shape[0];
    const size_t seq_len = shape[1];
    ASSERT_EQ(batch_size, 1);
    auto hidden_states_mutable = hidden_states;

    const auto &pre_meta = forward_context.attn_metadata;
    const bool paged_decode_mode =
        pre_meta.total_sequence_lengths.has_value() &&
        seq_len == pre_meta.total_sequence_lengths.value()->shape()[0] &&
        pre_meta.slot_mapping.has_value();
    auto cos_sin_cache = rotary_emb_ ? rotary_emb_->packed_cos_sin_cache()
                                     : infinilm::runtime::Tensor{};
    const auto kv_weight_t = kv_a_layernorm_ ? kv_a_layernorm_->weight()
                                             : infinilm::runtime::Tensor{};
    const auto &paged_kv_cache = forward_context.kv_cache_vec[layer_idx_];
    bool use_mla_prep = paged_decode_mode && fused_qkv_a_ &&
                        runtime.device().type() == infinilm::runtime::Device::Type::kMetax &&
                        hidden_states->dtype() == infinilm::runtime::DataType::kBFloat16 &&
                        kv_weight_t && kv_weight_t->dtype() == infinilm::runtime::DataType::kBFloat16 &&
                        cos_sin_cache && cos_sin_cache->dtype() == infinilm::runtime::DataType::kBFloat16 &&
                        cos_sin_cache->size(1) == static_cast<size_t>(qk_rope_head_dim_) &&
                        pre_meta.slot_mapping.value()->dtype() == infinilm::runtime::DataType::kInt64 &&
                        pre_meta.slot_mapping.value()->device().type() == infinilm::runtime::Device::Type::kMetax &&
                        position_ids->dtype() == infinilm::runtime::DataType::kInt64 &&
                        position_ids->device().type() == infinilm::runtime::Device::Type::kMetax &&
                        paged_kv_cache &&
                        paged_kv_cache->dtype() == infinilm::runtime::DataType::kBFloat16 &&
                        paged_kv_cache->size(3) == static_cast<size_t>(mla_head_dim_);
    const bool rotary_neox = rotary_emb_ && rotary_emb_->algo() == infinilm::layers::RoPE::Algo::GPT_NEOX;

    infinilm::runtime::Tensor q;
    infinilm::runtime::Tensor q_nope;
    infinilm::runtime::Tensor q_pe;
    infinilm::runtime::Tensor k_pe;
    infinilm::runtime::Tensor kv_norm;
    infinilm::runtime::Tensor k_pe_rope;
    infinilm::runtime::Tensor q_latent;
    infinilm::runtime::Tensor query_states;
    infinilm::runtime::Tensor key_states;
    infinilm::runtime::Tensor value_states;
    if (use_mla_prep) {
        auto qkv = forward_qkv_a_(runtime, hidden_states_mutable);
        auto q_lora = qkv->narrow({{1, 0, q_lora_rank_}})->contiguous(runtime);
        q = project_q_from_lora_(runtime, q_lora)->view({seq_len, num_attention_heads_, q_head_dim_});
        q_nope = q->narrow({{2, 0, qk_nope_head_dim_}});
        auto q_latent_tmp = project_q_nope_to_latent_(runtime, q_nope);
        auto pos_ids = position_ids_for_rope_(runtime, position_ids);
        query_states = infinilm::runtime::Tensor::empty(
            runtime, {seq_len, num_attention_heads_, mla_head_dim_}, hidden_states->dtype());
        const auto slot_tensor = pre_meta.slot_mapping.value();
        const long long cache_block_stride =
            static_cast<long long>(paged_kv_cache->stride(0));
        const long long cache_slot_stride =
            static_cast<long long>(paged_kv_cache->stride(2));
        const long long cache_block_size =
            static_cast<long long>(paged_kv_cache->size(2));
        const int qkv_row_stride = static_cast<int>(qkv->size(1));
        const float eps = static_cast<float>(kv_a_layernorm_->eps());
        const int prep_tokens = static_cast<int>(seq_len);
        const int prep_heads = static_cast<int>(num_attention_heads_);
        const int prep_q_lora = static_cast<int>(q_lora_rank_);
        const int prep_kv_lora = static_cast<int>(kv_lora_rank_);
        const int prep_rope_dim = static_cast<int>(qk_rope_head_dim_);
        const int prep_q_head_dim = static_cast<int>(q_head_dim_);
        const int prep_neox = rotary_neox ? 1 : 0;
        auto invoke = [cache_block_stride, cache_slot_stride, cache_block_size,
                       prep_tokens, prep_heads, prep_q_lora, prep_kv_lora,
                       prep_rope_dim, prep_q_head_dim, qkv_row_stride, eps,
                       prep_neox](void *out_ptr, void *cache_ptr,
                                  const void *qlat_ptr, const void *qraw_ptr,
                                  const void *qkv_ptr, const void *w_ptr,
                                  const void *cos_ptr, const void *pos_ptr,
                                  const void *slot_ptr, void *stream_ptr) {
            infiniops_metax_mla_decode_prep_bf16(
                out_ptr, cache_ptr, qlat_ptr, qraw_ptr, qkv_ptr, w_ptr, cos_ptr,
                pos_ptr, slot_ptr, cache_block_stride, cache_slot_stride,
                cache_block_size, prep_tokens, prep_heads, prep_q_lora,
                prep_kv_lora, prep_rope_dim, prep_q_head_dim, qkv_row_stride,
                eps, prep_neox, stream_ptr);
        };
        if (runtime.isGraphRecording()) {
            infinilm::execution::graph::GraphTensor g_out{runtime, query_states};
            infinilm::execution::graph::GraphTensor g_cache{runtime, paged_kv_cache};
            infinilm::execution::graph::GraphTensor g_qlat{runtime, q_latent_tmp};
            infinilm::execution::graph::GraphTensor g_qraw{runtime, q};
            infinilm::execution::graph::GraphTensor g_qkv{runtime, qkv};
            infinilm::execution::graph::GraphTensor g_w{runtime, kv_weight_t};
            infinilm::execution::graph::GraphTensor g_cos{runtime, cos_sin_cache};
            infinilm::execution::graph::GraphTensor g_pos{runtime, pos_ids};
            infinilm::execution::graph::GraphTensor g_slot{runtime, slot_tensor};
            runtime.addGraphOperator(std::make_shared<infinilm::execution::graph::RecordedCall>(
                [owner = runtime.shared_from_this(), g_out, g_cache, g_qlat,
                 g_qraw, g_qkv, g_w, g_cos, g_pos, g_slot, invoke]() {
                    invoke(const_cast<void *>(static_cast<const void *>(g_out->data())),
                           const_cast<void *>(static_cast<const void *>(g_cache->data())),
                           g_qlat->data(), g_qraw->data(), g_qkv->data(),
                           g_w->data(), g_cos->data(), g_pos->data(),
                           g_slot->data(),
                           reinterpret_cast<void *>(owner->stream()));
                },
                true));
        } else {
            invoke(const_cast<void *>(static_cast<const void *>(query_states->data())),
                   const_cast<void *>(static_cast<const void *>(paged_kv_cache->data())),
                   q_latent_tmp->data(), q->data(), qkv->data(),
                   kv_weight_t->data(), cos_sin_cache->data(), pos_ids->data(),
                   slot_tensor->data(), reinterpret_cast<void *>(runtime.stream()));
        }
    } else {
        auto compressed_kv = [&]() {
            if (fused_qkv_a_) {
                auto qkv = forward_qkv_a_(runtime, hidden_states_mutable);
                auto q_lora = qkv->narrow({{1, 0, q_lora_rank_}})->contiguous(runtime);
                q = project_q_from_lora_(runtime, q_lora)->view({seq_len, num_attention_heads_, q_head_dim_});
                k_pe = qkv->narrow({{1, q_lora_rank_ + kv_lora_rank_, qk_rope_head_dim_}})->contiguous(runtime);
                return qkv->narrow({{1, q_lora_rank_, kv_lora_rank_}})->contiguous(runtime);
            }
            q = project_q_(runtime, hidden_states_mutable)->view({seq_len, num_attention_heads_, q_head_dim_});
            auto compressed = kv_a_proj_with_mqa_->forward(runtime, hidden_states_mutable)
                                  ->view({seq_len, kv_lora_rank_ + qk_rope_head_dim_});
            k_pe = compressed->narrow({{1, kv_lora_rank_, qk_rope_head_dim_}})->contiguous(runtime);
            return compressed->narrow({{1, 0, kv_lora_rank_}})->contiguous(runtime);
        }();
        q_nope = q->narrow({{2, 0, qk_nope_head_dim_}});
        q_pe = q->narrow({{2, qk_nope_head_dim_, qk_rope_head_dim_}})->contiguous(runtime);
        {
            kv_norm = kv_a_layernorm_->forward(runtime, compressed_kv);
            auto pos_ids = position_ids_for_rope_(runtime, position_ids);
            q_pe = rotary_emb_->forward(runtime, q_pe, pos_ids, true);
            k_pe_rope = rotary_emb_->forward(runtime, k_pe->view({seq_len, 1, qk_rope_head_dim_}), pos_ids, true);
        }
    }

    if (!use_mla_prep) {
        q_latent = project_q_nope_to_latent_(runtime, q_nope);
        const std::vector<infinilm::runtime::Tensor> query_parts{q_latent, q_pe};
        auto query_shape = query_parts[0]->shape();
        query_shape[2] = query_parts[0]->size(2) + query_parts[1]->size(2);
        query_states = infinilm::execution::cat_alloc(runtime, query_parts, 2, query_shape);
        const std::vector<infinilm::runtime::Tensor> key_parts{kv_norm->view({seq_len, 1, kv_lora_rank_}), k_pe_rope};
        auto key_shape = key_parts[0]->shape();
        key_shape[2] = key_parts[0]->size(2) + key_parts[1]->size(2);
        key_states = infinilm::execution::cat_alloc(runtime, key_parts, 2, key_shape);
        value_states = kv_norm->view({seq_len, 1, kv_lora_rank_});
    }

    auto &attn_metadata = forward_context.attn_metadata;
    auto &kv_cache = forward_context.kv_cache_vec[layer_idx_];

    auto block_tables = attn_metadata.block_tables;
    auto slot_mapping = attn_metadata.slot_mapping;
    auto total_sequence_lengths = attn_metadata.total_sequence_lengths;
    auto input_offsets = attn_metadata.input_offsets;
    auto cu_seqlens = attn_metadata.cu_seqlens;
    ASSERT(block_tables.has_value());
    ASSERT(slot_mapping.has_value());
    ASSERT(total_sequence_lengths.has_value());

    // Cache layout: MetaX can use the shared latent layout where V aliases the
    // first kv_lora_rank dims of K (cache dim = mla_head_dim); other backends
    // keep the original layout with separate K and V (cache dim = mla_head_dim +
    // kv_lora_rank). Detect from the underlying cache tensor width.
    const bool shared_latent_cache = (kv_cache->size(3) == mla_head_dim_);
    auto k_cache_layer = kv_cache->narrow({{3, 0, mla_head_dim_}});
    auto v_cache_layer = shared_latent_cache
                             ? kv_cache->narrow({{3, 0, kv_lora_rank_}})
                             : kv_cache->narrow({{3, mla_head_dim_, kv_lora_rank_}});
    // The fused MLA cache is [blocks, 1, block_size, dim] (k|v packed in the
    // last dim), while `ReshapeAndCacheFlash` expects
    // [blocks, block_size, heads, dim]. Permute to that view for the cache
    // write; the attention operators below keep the fused layout.
    auto k_cache_write = k_cache_layer->permute({0, 2, 1, 3});
    auto v_cache_write = v_cache_layer->permute({0, 2, 1, 3});
    const auto &paged_mapping = slot_mapping.value();
    if (!use_mla_prep) {
        const auto paged_config = infinilm::execution::paged_cache_checks::validate(
            runtime, k_cache_write, v_cache_write, key_states, value_states, paged_mapping);
        if (paged_config) {
            const auto paged_tokens = paged_mapping->size(0);
            const infini::ops::Tensor paged_scale{nullptr, {1}, infinilm::runtime::DataType::kFloat32, runtime.device()};
            const std::string paged_mode{"auto"};
            for (infinilm::runtime::Size paged_start = 0; paged_start < paged_tokens;) {
                const auto paged_count = std::min<infinilm::runtime::Size>(32768, paged_tokens - paged_start);
                auto paged_key = key_states->narrow({{0, paged_start, paged_count}});
                auto paged_value = value_states->narrow({{0, paged_start, paged_count}});
                auto paged_slots = paged_mapping->narrow({{0, paged_start, paged_count}});
                infinilm::execution::submit<infini::ops::ReshapeAndCacheFlash>(
                    runtime, infinilm::execution::RecordingPolicy::AllowHostReplay, *paged_config,
                    paged_key, paged_value, paged_slots, paged_scale, paged_scale, paged_mode, k_cache_write, v_cache_write);
                INFINILM_TRACE_OP(PagedCaching, k_cache_layer);
                paged_start += paged_count;
            }
        }
    }

    auto attn_output = infinilm::runtime::Tensor::empty(runtime, {seq_len, num_attention_heads_, kv_lora_rank_}, query_states->dtype());
    const bool is_prefill = (seq_len != total_sequence_lengths.value()->shape()[0]);
    {
    if (is_prefill) {
        ASSERT(input_offsets.has_value());
        ASSERT(cu_seqlens.has_value());
        if (attention_backend_ == ::infinilm::backends::AttentionBackend::FLASH_ATTN && mla_head_dim_ <= 256) {
            // Flash-attn varlen supports head dims up to 256 for dense K/V.
            // The packed MLA query/kv head dim is kv_lora_rank +
            // qk_rope_head_dim (576 for 021), so this branch only serves
            // small-latent MLA configs; larger latents use the paged latent
            // cache below, where the varlen provider dispatch covers MLA.
            const size_t num_reqs = total_sequence_lengths.value()->shape()[0];
            ASSERT(num_reqs > 0);
            ASSERT_EQ(seq_len % num_reqs, 0);
            const auto max_seqlen = seq_len / num_reqs;
            if (max_seqlen > static_cast<size_t>(std::numeric_limits<int64_t>::max())) {
                throw std::invalid_argument("MLA prefill maximum length exceeds int64");
            }
            // K/V are dense prompt tensors. Passing block_tables here makes the
            // varlen backend interpret them as a paged KV cache.
            infinilm::execution::submit<infini::ops::FlashAttnVarlenFunc>(
                runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                infini::ops::Config::Automatic(),
                query_states, key_states, value_states, input_offsets.value(), cu_seqlens.value(),
                std::optional<infinilm::runtime::Tensor>{}, std::optional<infinilm::runtime::Tensor>{},
                static_cast<int64_t>(max_seqlen), static_cast<int64_t>(max_seqlen),
                0.0, std::optional<double>{softmax_scale_}, true, std::vector<int64_t>{-1, -1}, 0.0, false, false,
                attn_output, std::optional<infinilm::runtime::Tensor>{}, std::optional<infinilm::runtime::Tensor>{});
            INFINILM_TRACE_OP(MultiheadAttentionVarlen, attn_output);
        } else {
            // Packed MLA head dims beyond flash-attention's 256 range read
            // the paged latent cache through the same `FlashAttnVarlenFunc`
            // interface: automatic dispatch serves MLA q/k head dim 576 with
            // a separate 512 value latent from the fused cache. Both
            // backends share this path.
            // The paged K/V convention is [blocks, page, heads, dim] while
            // the fused MLA cache is [blocks, heads, page, dim] (k|v packed
            // in the last dim); permute the layer views to match, the same
            // as the cache write above.
            // cum_seq_lens_q describes the query token layout (offsets per
            // sequence, i.e. input_offsets); cu_seqlens carries the
            // cumulative per-sequence total KV lengths.
            const auto block_width = block_tables.value()->shape().at(1);
            const auto page_size = k_cache_layer->shape().at(2);
            const auto max_length = static_cast<size_t>(std::numeric_limits<int64_t>::max());
            if (seq_len > max_length || (page_size != 0 && block_width > max_length / page_size)) {
                throw std::invalid_argument("MLA prefill maximum length exceeds int64");
            }
            const auto max_seqlen_k = block_width * page_size;
            auto k_cache_paged = k_cache_layer->permute({0, 2, 1, 3});
            auto v_cache_paged = v_cache_layer->permute({0, 2, 1, 3});
            infinilm::execution::submit<infini::ops::FlashAttnVarlenFunc>(
                runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                infini::ops::Config::Automatic(),
                query_states, k_cache_paged, v_cache_paged,
                input_offsets.value(), cu_seqlens.value(),
                std::optional<infinilm::runtime::Tensor>{},
                std::optional<infinilm::runtime::Tensor>{block_tables.value()},
                static_cast<int64_t>(seq_len), static_cast<int64_t>(max_seqlen_k),
                0.0, std::optional<double>{softmax_scale_}, true, std::vector<int64_t>{-1, -1}, 0.0, false, false,
                attn_output, std::optional<infinilm::runtime::Tensor>{}, std::optional<infinilm::runtime::Tensor>{});
            INFINILM_TRACE_OP(MultiheadAttentionVarlen, attn_output);
        }
    } else {
        ASSERT(query_states->ndim() == 3);
        // MLA decode attention over the paged latent cache through the
        // `FlashAttnWithKvcache` interface: automatic dispatch serves MLA
        // q/k head dim 576 with a separate 512 value latent from the fused
        // cache. Both backends share this path. q is
        // [num_seqs, 1, num_heads, qk_head_dim] and out is
        // [num_seqs, 1, num_heads, kv_lora_rank]; in decode num_seqs=1.
        const auto kv_query = query_states->unsqueeze(1);
        const auto kv_output = attn_output->unsqueeze(1);
        // The paged K/V convention is [blocks, page, heads, dim]; permute
        // the fused-cache layer views to match, the same as prefill above.
        const auto k_cache_paged = k_cache_layer->permute({0, 2, 1, 3});
        const auto v_cache_paged = v_cache_layer->permute({0, 2, 1, 3});
        const std::optional<infinilm::runtime::Tensor> kv_none;
        const auto kv_window = std::vector<int64_t>{-1, -1};
        const auto kv_bound = infinilm::layers::attention::detail::check_kvcache(
            runtime, kv_output, kv_query, k_cache_paged, v_cache_paged,
            total_sequence_lengths.value(), block_tables.value(), std::nullopt,
            attn_metadata.logical_kv_upper_bound);
        infini::ops::FlashAttnWithKvcacheConfig kv_config(kv_bound);
        kv_config.set_implementation_index(infini::ops::Config::kAutomaticImplementation);
        infinilm::execution::submit<infini::ops::FlashAttnWithKvcache>(
            runtime, infinilm::execution::RecordingPolicy::AllowHostReplay,
            kv_config, kv_query, k_cache_paged, v_cache_paged, kv_none,
            kv_none, kv_none, kv_none,
            std::optional<infinilm::runtime::Tensor>{total_sequence_lengths.value()},
            kv_none, kv_none,
            std::optional<infinilm::runtime::Tensor>{block_tables.value()},
            kv_none, std::optional<double>{softmax_scale_}, true, kv_window,
            double{0.0}, true, int64_t{0}, false, kv_output, kv_none);
        INFINILM_TRACE_OP(MhaKVCache, kv_output);
    }
    }
    return project_latent_to_value_(runtime, attn_output, batch_size, seq_len);
}

} // namespace infinilm::models::deepseek_v2

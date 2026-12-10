#include "embedding.hpp"
#include "../../engine/distributed/communication_group.hpp"
#include "../../execution/submit.hpp"
#include "../../weights/weights.hpp"
#include "base/cast.h"
#include "base/clamp_max.h"
#include "base/clamp_min.h"
#include "base/embedding.h"
#include "base/greater_equal.h"
#include "base/less.h"
#include "base/logical_and.h"
#include "base/logical_not.h"
#include "base/masked_fill.h"
#include "base/sub.h"
#include "runtime/runtime.hpp"
#include <algorithm>
#include <exception>
#include <stdexcept>

namespace infinilm::layers {
using infinilm::runtime::DataType;
using infinilm::runtime::Device;
using infinilm::runtime::Runtime;
using infinilm::runtime::Shape;
using infinilm::runtime::Size;
using infinilm::runtime::Tensor;

Embedding::Embedding(Runtime &runtime, size_t num_embeddings, size_t embedding_dim,
                     std::optional<int64_t> padding_idx, const DataType &dtype)
    : num_embeddings_(num_embeddings), embedding_dim_(embedding_dim),
      padding_idx_(padding_idx), dtype_(dtype) {
    runtime.assertOwnerThread();
    if (runtime.isGraphRecording()) {
        throw std::logic_error("Embedding construction requires eager Runtime");
    }
    if (!num_embeddings || !embedding_dim
        || (padding_idx && (*padding_idx < 0 || static_cast<uint64_t>(*padding_idx) >= num_embeddings))) {
        throw std::invalid_argument("Invalid explicit Embedding construction geometry");
    }
    device_ = runtime.device();
    try {
        weight_ = infinilm::weights::Weight(runtime, {num_embeddings, embedding_dim}, dtype_);
        this->bind_weight("weight", weight_);
        // Same legacy semantics: padding row is not additionally zero-initialized.
    } catch (...) {
        const auto failure = std::current_exception();
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        std::rethrow_exception(failure);
    }
}

Embedding::Embedding(Runtime &runtime, size_t padded_vocab_size, size_t embedding_dim,
                     const DataType &dtype, size_t tp_rank, size_t tp_size,
                     size_t pad_vocab_size, infinicclComm_t communicator)
    : num_embeddings_(padded_vocab_size), embedding_dim_(embedding_dim),
      padding_idx_(std::nullopt), dtype_(dtype),
      tp_rank_(tp_rank), tp_size_(tp_size),
      org_num_embeddings_(padded_vocab_size), communicator_(communicator) {
    runtime.assertOwnerThread();
    if (runtime.isGraphRecording()) {
        throw std::logic_error("Embedding construction requires eager Runtime");
    }
    if (!padded_vocab_size || !embedding_dim || !tp_size || tp_rank >= tp_size || !pad_vocab_size) {
        throw std::invalid_argument("Invalid vocab-parallel Embedding construction geometry");
    }
    if (padded_vocab_size % (pad_vocab_size * tp_size) != 0) {
        throw std::invalid_argument("Vocab-parallel Embedding requires padded_vocab_size divisible by pad_vocab_size * tp_size");
    }
    device_ = runtime.device();
    try {
        // dim=0 TP weight: the loader slices rows [tp_rank*shard, ...) from
        // the padded checkpoint table (padded upstream in modeling_utils).
        weight_ = infinilm::weights::Weight(runtime, {padded_vocab_size, embedding_dim}, dtype_,
                                            0, static_cast<Size>(tp_rank), static_cast<Size>(tp_size), 0);
        this->bind_weight("weight", weight_);
        // Device-side shard offset for the int64 tensor-tensor Sub (aten
        // promotes double scalars to Float, so scalar Sub is unusable here).
        const int64_t vocab_start_value = static_cast<int64_t>(tp_rank) * static_cast<int64_t>(padded_vocab_size / tp_size);
        auto vocab_start_host = Tensor::from_blob(const_cast<int64_t *>(&vocab_start_value), {1},
                                                  DataType::kInt64, Device{Device::Type::kCpu});
        vocab_start_tensor_ = Tensor::empty(runtime, {1}, DataType::kInt64);
        vocab_start_tensor_->copy_from(runtime, vocab_start_host);
        const int32_t vocab_start_value32 = static_cast<int32_t>(vocab_start_value);
        auto vocab_start_host32 = Tensor::from_blob(const_cast<int32_t *>(&vocab_start_value32), {1},
                                                    DataType::kInt32, Device{Device::Type::kCpu});
        vocab_start_tensor_i32_ = Tensor::empty(runtime, {1}, DataType::kInt32);
        vocab_start_tensor_i32_->copy_from(runtime, vocab_start_host32);
    } catch (...) {
        const auto failure = std::current_exception();
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        std::rethrow_exception(failure);
    }
}

Tensor Embedding::forward(Runtime &runtime, const Tensor &indices) const {
    runtime.assertOwnerThread();
    const auto weights = weight_.tensor();
    if (runtime.device() != device_ || indices->device() != device_ || weights->device() != device_) {
        throw std::invalid_argument("Embedding Runtime, indices and weight devices must agree");
    }
    auto output_shape = indices->shape();
    output_shape.push_back(embedding_dim_);
    auto out = Tensor::empty(runtime, output_shape, weights->dtype());
    auto input = indices->contiguous(runtime);
    if (tp_size_ > 1) {
        // vLLM VocabParallelEmbedding forward: rows of the padded vocabulary
        // are sharded; each rank looks up only ids inside its shard and the
        // partial sums are all-reduced. Out-of-shard ids must not index
        // garbage, so clamp them to the first padding row (always present:
        // padded_vocab_size >= org vocab + pad_vocab_size) and zero their
        // outputs before the reduction.
        const size_t shard_rows = weights->shape()[0];
        const size_t vocab_start = tp_rank_ * shard_rows;
        const size_t vocab_end = std::min(vocab_start + org_num_embeddings_,
                                          vocab_start + shard_rows);
        auto ge_mask = Tensor::empty(runtime, input->shape(), DataType::kBool);
        infinilm::execution::submit<infini::ops::GreaterEqual>(
            runtime, infini::ops::GreaterEqual::DefaultConfig(runtime.device().type()), input,
            static_cast<double>(vocab_start), ge_mask);
        auto lt_mask = Tensor::empty(runtime, input->shape(), DataType::kBool);
        infinilm::execution::submit<infini::ops::Less>(
            runtime, infini::ops::Less::DefaultConfig(runtime.device().type()), input,
            static_cast<double>(vocab_end), lt_mask);
        auto in_shard = Tensor::empty(runtime, input->shape(), DataType::kBool);
        infinilm::execution::submit<infini::ops::LogicalAnd>(
            runtime, infini::ops::LogicalAnd::DefaultConfig(runtime.device().type()), ge_mask, lt_mask, in_shard);
        // MaskedFill zeroes where the mask is TRUE, so the fill mask must be
        // the complement: out-of-shard rows (vLLM input_mask semantics).
        auto out_shard = Tensor::empty(runtime, input->shape(), DataType::kBool);
        infinilm::execution::submit<infini::ops::LogicalNot>(
            runtime, infini::ops::LogicalNot::DefaultConfig(runtime.device().type()), in_shard, out_shard);
        // local = id - vocab_start via INT64 tensor-tensor Sub (aten promotes
        // double scalars to Float, so the scalar overload is unusable on int).
        if (input->dtype() != DataType::kInt64 && input->dtype() != DataType::kInt32) {
            throw std::invalid_argument("Vocab-parallel Embedding expects int32/int64 indices");
        }
        auto shifted = Tensor::empty(runtime, input->shape(), input->dtype());
        const Tensor &start = input->dtype() == DataType::kInt64 ? vocab_start_tensor_ : vocab_start_tensor_i32_;
        infinilm::execution::submit<infini::ops::Sub>(
            runtime, infini::ops::Sub::DefaultConfig(runtime.device().type()), input,
            start, 1.0, shifted);
        auto clamped = Tensor::empty(runtime, input->shape(), input->dtype());
        infinilm::execution::submit<infini::ops::ClampMax>(
            runtime, infini::ops::ClampMax::DefaultConfig(runtime.device().type()), shifted,
            static_cast<double>(shard_rows - 1), clamped);
        auto local_ids = Tensor::empty(runtime, input->shape(), input->dtype());
        infinilm::execution::submit<infini::ops::ClampMin>(
            runtime, infini::ops::ClampMin::DefaultConfig(runtime.device().type()), clamped, 0.0, local_ids);
        const auto config = infini::ops::Embedding::DefaultConfig(runtime.device().type());
        infinilm::execution::submit<infini::ops::Embedding>(runtime, config, local_ids, weights, out);
        // Zero every out-of-shard row, then sum partial embeddings. The mask
        // broadcasts along the embedding dim (vLLM: input_mask.unsqueeze(-1)).
        auto mask_shape = input->shape();
        mask_shape.push_back(1);
        auto mask_3d = out_shard->view(mask_shape);
        infinilm::execution::submit<infini::ops::MaskedFill>(
            runtime, infini::ops::MaskedFill::DefaultConfig(runtime.device().type()), out, mask_3d, 0.0, out);
        if (device_.type() != Device::Type::kCpu) {
            INFINILM_TRACE_OP(Embedding, out);
        }
        auto reduced = Tensor::empty(runtime, out->shape(), out->dtype());
        infinilm::engine::distributed::allreduce_(runtime, reduced, out, infinicclSum, communicator_);
        return reduced;
    }
    auto out_final = out;
    const auto config = infini::ops::Embedding::DefaultConfig(
        runtime.device().type());
    infinilm::execution::submit<infini::ops::Embedding>(runtime, config, input, weights, out_final);
    if (device_.type() != Device::Type::kCpu) {
        INFINILM_TRACE_OP(Embedding, out_final);
    }
    return out_final;
}

std::string Embedding::extra_repr() const {
    std::string repr = "Embedding(num_embeddings=" + std::to_string(num_embeddings_) + ", embedding_dim=" + std::to_string(embedding_dim_) + ", dtype=" + std::to_string(static_cast<int>(dtype_));
    if (padding_idx_.has_value()) {
        repr += ", padding_idx=" + std::to_string(padding_idx_.value());
    }
    repr += ")";
    return repr;
}

} // namespace infinilm::layers

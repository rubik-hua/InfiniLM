#pragma once

#include "base_linear.hpp"
#include "linear.hpp"
#include "../../engine/distributed/communication_group.hpp"
#include "../../weights/weights.hpp"
#include <infiniccl/infiniccl.h>
#include <memory>
#include <stdexcept>

namespace infinilm::layers::linear {

/**
 * @brief Vocabulary-sharded LM head (vLLM ParallelLMHead parity).
 *
 * When sharded, the weight [hidden, vocab_padded] is split column-parallel
 * across TP ranks; forward computes the local [*, vocab_padded/tp] logits
 * slice and all-gathers the shards into the full padded logits. Callers
 * narrow to the real vocabulary (logits_processor semantics in vLLM are
 * equivalent because padded rows are never selected by sampling when the
 * sampler sees only org vocab columns — here we narrow explicitly).
 *
 * With tp_size == 1 or a null communicator it degrades to a replicated
 * Linear, matching vLLM's disable_tp path.
 */
class ParallelLMHead : public BaseLinear {
public:
    ParallelLMHead(infinilm::runtime::Runtime &runtime, size_t hidden_size,
                   size_t padded_vocab_size, bool bias,
                   const infinilm::runtime::DataType &dtype,
                   std::optional<infinilm::runtime::DataType> output_dtype,
                   size_t tp_rank, size_t tp_size, infinicclComm_t communicator)
        : BaseLinear(runtime, hidden_size, padded_vocab_size,
                     std::make_shared<infinilm::quantization::NoneQuantization>(nullptr, output_dtype),
                     bias, dtype,
                     tp_size > 1 ? 0 : -1,
                     static_cast<int>(tp_rank), static_cast<int>(tp_size)),
          tp_rank_(tp_rank), tp_size_(tp_size), communicator_(communicator),
          hidden_size_(hidden_size), padded_vocab_size_(padded_vocab_size) {
        if (tp_size_ > 1 && communicator_ == nullptr) {
            throw std::invalid_argument("ParallelLMHead requires a TP communicator when sharded");
        }
    }

    infinilm::runtime::Tensor forward(infinilm::runtime::Runtime &runtime,
                                      infinilm::runtime::Tensor &input) const {
        auto local_logits = BaseLinear::forward(runtime, input);
        if (tp_size_ <= 1) {
            return local_logits;
        }
        // All-gather the per-rank vocab slices. infinicclAllGather concatenates
        // rank-major along dim0: gathered is [tp*rows, last] with rank r's rows
        // at [r*rows, (r+1)*rows). Interleave back to vocab order:
        // [tp, rows, last] -> [rows, tp, last] -> [rows, tp*last].
        const auto &local_shape = local_logits->shape();
        const size_t last = local_shape.back();
        const size_t rows = local_logits->numel() / last;
        auto flat_local = local_logits->view({rows, last})->contiguous(runtime);
        auto gathered = infinilm::runtime::Tensor::empty(
            runtime, {rows * tp_size_, last}, local_logits->dtype());
        infinilm::engine::distributed::allgather_(runtime, gathered, flat_local, communicator_);
        auto interleaved = gathered->view({tp_size_, rows, last})
                               ->permute({1, 0, 2})
                               ->contiguous(runtime)
                               ->view({rows, last * tp_size_});
        auto gathered_shape = local_shape;
        gathered_shape.back() = last * tp_size_;
        return interleaved->view(gathered_shape);
    }

    size_t padded_vocab_size() const { return padded_vocab_size_; }
    size_t tp_size() const { return tp_size_; }
    size_t tp_rank() const { return tp_rank_; }

private:
    size_t tp_rank_;
    size_t tp_size_;
    infinicclComm_t communicator_;
    size_t hidden_size_;
    size_t padded_vocab_size_;
};

} // namespace infinilm::layers::linear

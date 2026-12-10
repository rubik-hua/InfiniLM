#pragma once

#include "../../weights/weights.hpp"
#include <infiniccl/infiniccl.h>
#include <optional>

namespace infinilm::layers {
using infinilm::runtime::DataType;
using infinilm::runtime::Device;
using infinilm::runtime::Runtime;
using infinilm::runtime::Shape;
using infinilm::runtime::Size;
using infinilm::runtime::Tensor;

// Vocabulary padding for vocab-parallel sharding (vLLM parity:
// DEFAULT_VOCAB_PADDING_SIZE in vocab_parallel_embedding.py).
constexpr size_t kVocabPaddingSize = 64;

inline size_t pad_vocab_size(size_t vocab_size, size_t pad_to = kVocabPaddingSize) {
    return (vocab_size + pad_to - 1) / pad_to * pad_to;
}

// vLLM pads each rank shard (num_embeddings_per_partition) to `pad_to`, so the
// global padded size is shard * tp_size — NOT the global vocab padded to
// pad_to. Guarantees padded % (pad_to * tp_size) == 0 (e.g. 128256 @ tp=8 ->
// 16064 * 8 = 128512, while the global pad would leave 128256, % 512 = 256).
inline size_t padded_vocab_size_for_tp(size_t vocab_size, size_t tp_size,
                                       size_t pad_to = kVocabPaddingSize) {
    const size_t per_rank = (vocab_size + tp_size - 1) / tp_size;
    const size_t shard = (per_rank + pad_to - 1) / pad_to * pad_to;
    return shard * tp_size;
}

/**
 * @brief Embedding layer that maps indices to dense vectors
 *
 * A simple lookup table that stores embeddings of a fixed dictionary and size.
 * This module is often used to store word embeddings and retrieve them using indices.
 * The input to the module is a tensor of indices, and the output is the corresponding
 * embedding vectors.
 *
 * Similar to PyTorch's nn.Embedding:
 * https://pytorch.org/docs/stable/generated/torch.nn.Embedding.html
 *
 * Example:
 * @code
 *   // Create embedding: 10000 words, 300-dimensional embeddings
 *   auto embedding = Embedding(runtime, 10000, 300);
 *
 *   // Input: tensor of indices [batch_size, seq_len]
 *   auto indices = Tensor::from_data({2, 5}, {3, 5, 12, 8, 99, 0, 1, 45, 67, 23});
 *
 *   // Output: [batch_size, seq_len, embedding_dim] = [2, 5, 300]
 *   auto embeddings = embedding.forward(runtime, indices);
 * @endcode
 */
class Embedding : public infinilm::weights::ModelWeights {
public:
    // Runtime-first supply.
    Embedding(infinilm::runtime::Runtime &runtime, size_t num_embeddings,
              size_t embedding_dim,
              std::optional<int64_t> padding_idx = std::nullopt,
              const DataType &dtype = DataType::kFloat32);

    // Vocabulary-parallel variant (vLLM VocabParallelEmbedding semantics):
    // rows [tp_rank*shard, (tp_rank+1)*shard) of the padded vocabulary live on
    // this rank; forward masks out-of-shard indices to zero and all-reduces the
    // partial sums. vocab_size must already be padded to a multiple of
    // pad_vocab_size * tp_size. communicator is borrowed and must outlive the
    // layer (RankInfo::comm).
    Embedding(infinilm::runtime::Runtime &runtime, size_t padded_vocab_size,
              size_t embedding_dim, const DataType &dtype,
              size_t tp_rank, size_t tp_size, size_t pad_vocab_size,
              infinicclComm_t communicator);

    /**
     * @brief Forward pass: lookup embeddings for given indices
     *
     * @param indices Tensor containing indices into the embedding matrix.
     *                Can be any shape (*), typically [batch_size] or [batch_size, seq_len]
     * @return Tensor containing the embedding vectors.
     *         Shape: (*, embedding_dim) where * matches the input shape
     *
     * Example:
     *   Input shape: [2, 3] -> Output shape: [2, 3, embedding_dim]
     *   Input shape: [10] -> Output shape: [10, embedding_dim]
     */
    Tensor forward(Runtime &runtime, const Tensor &indices) const;

    // Module information
    size_t num_embeddings() const { return num_embeddings_; }
    size_t embedding_dim() const { return embedding_dim_; }
    std::optional<int64_t> padding_idx() const { return padding_idx_; }
    DataType dtype() const { return dtype_; }

    // String representation
    std::string extra_repr() const;

    // Accessors for parameters
    Tensor weight() const { return weight_; }

protected:
    // Parameters
    infinilm::weights::Weight weight_;

private:
    infinilm::runtime::Device device_;
    size_t num_embeddings_;              // Vocabulary size
    size_t embedding_dim_;               // Embedding dimension
    std::optional<int64_t> padding_idx_; // Optional padding index
    DataType dtype_;                     // Data type for embedding weights
    // Vocabulary-parallel state. tp_size_ == 1 means the replicated layout.
    size_t tp_rank_{0};
    size_t tp_size_{1};
    size_t org_num_embeddings_{0}; // Unpadded vocabulary size (mask bound)
    infinicclComm_t communicator_{nullptr};
    Tensor vocab_start_tensor_;     // Device int64 [1] shard offset (tp_rank_ * shard_rows)
    Tensor vocab_start_tensor_i32_; // Device int32 [1] twin for int32 indices
};

} // namespace infinilm::layers

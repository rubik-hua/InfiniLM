#pragma once

#include "../../../config/model_config.hpp"
#include "../../../weights/weights.hpp"
#include "../../linear/linear.hpp"

namespace infinilm::layers::moe::legacy {

class MoeMLP : public infinilm::weights::ModelWeights {
protected:
    infinilm::runtime::Device device_;

public:
    MoeMLP(infinilm::runtime::Runtime &runtime,
           std::shared_ptr<infinilm::config::ModelConfig> model_config,
           const engine::distributed::RankInfo &rank_info);

    infinilm::runtime::Tensor forward(infinilm::runtime::Runtime &runtime, const infinilm::runtime::Tensor &hidden_states) const;

    size_t hidden_size() const { return hidden_size_; }
    size_t moe_intermediate_size() const { return moe_intermediate_size_; }
    infinilm::runtime::Tensor gate_weight() const { return gate_proj_->weight(); }
    infinilm::runtime::Tensor up_weight() const { return up_proj_->weight(); }
    infinilm::runtime::Tensor down_weight() const { return down_proj_->weight(); }
    infinilm::runtime::Tensor gate_scale() const { return gate_proj_->parameter("weight_scale"); }
    infinilm::runtime::Tensor up_scale() const { return up_proj_->parameter("weight_scale"); }
    infinilm::runtime::Tensor down_scale() const { return down_proj_->parameter("weight_scale"); }
    void release_weights() {
        gate_proj_->release_weights();
        up_proj_->release_weights();
        down_proj_->release_weights();
    }
    void set_alpha(float alpha) { down_proj_->set_alpha(alpha); }

protected:
    std::shared_ptr<infinilm::layers::linear::ColumnParallelLinear> gate_proj_;
    std::shared_ptr<infinilm::layers::linear::ColumnParallelLinear> up_proj_;
    std::shared_ptr<infinilm::layers::linear::RowParallelLinear> down_proj_;

    size_t hidden_size_;
    size_t moe_intermediate_size_;
    bool use_bias_;
};

} // namespace infinilm::layers::moe::legacy

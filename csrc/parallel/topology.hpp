#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>

namespace infinilm::parallel {

// Topology axes: [pp][dp][tp], contiguous within each axis. No model,
// request, runtime or communicator ownership belongs in this value object.
// With dp_size == 1 this degenerates to the historical layout:
// world_rank == pp_stage * tp_size + local_rank.
class Topology {
public:
    Topology(size_t local_tp_size, int pp_size = 1, int pp_stage = 0,
             int dp_size = 1, int dp_rank = 0)
        : pp_size_(pp_size), pp_stage_(pp_stage),
          dp_size_(dp_size), dp_rank_(dp_rank) {
        if (pp_size < 1) {
            throw std::invalid_argument("pipeline parallel size must be at least 1");
        }
        if (pp_stage < 0 || pp_stage >= pp_size) {
            throw std::invalid_argument("pipeline parallel stage must be in [0, pp_size)");
        }
        if (dp_size < 1) {
            throw std::invalid_argument("data parallel size must be at least 1");
        }
        if (dp_rank < 0 || dp_rank >= dp_size) {
            throw std::invalid_argument("data parallel rank must be in [0, dp_size)");
        }
        const auto limit = static_cast<size_t>(std::numeric_limits<int>::max());
        if (local_tp_size == 0) {
            throw std::invalid_argument("tensor parallel device list must not be empty");
        }
        if (local_tp_size > limit) {
            throw std::invalid_argument("tensor parallel world size exceeds the InfiniCCL rank limit");
        }
        if (local_tp_size * static_cast<size_t>(pp_size) * static_cast<size_t>(dp_size) > limit) {
            throw std::invalid_argument("combined tensor, pipeline and data parallel world size exceeds the InfiniCCL rank limit");
        }
        tp_size_ = static_cast<int>(local_tp_size);
    }

    int tp_size() const noexcept { return tp_size_; }
    int pp_size() const noexcept { return pp_size_; }
    int pp_stage() const noexcept { return pp_stage_; }
    int dp_size() const noexcept { return dp_size_; }
    int dp_rank() const noexcept { return dp_rank_; }
    // EP world spans every attention replica group: wide-EP dispatches
    // tokens across DP groups, so EP size = dp_size * tp_size.
    int ep_size() const noexcept { return dp_size_ * tp_size_; }
    // Global EP rank of local rank `r`: [pp][dp][tp] layout.
    int ep_rank(int r) const {
        if (r < 0 || r >= tp_size_) {
            throw std::out_of_range("tensor parallel rank is out of range");
        }
        const int rank = (pp_stage_ * dp_size_ + dp_rank_) * tp_size_ + r;
        if (rank < 0 || rank >= ep_size()) {
            throw std::out_of_range("expert parallel rank is out of range");
        }
        return rank;
    }
    int world_size() const noexcept { return tp_size_ * pp_size_ * dp_size_; }

    int world_rank(int local_rank) const {
        if (local_rank < 0 || local_rank >= tp_size_) {
            throw std::out_of_range("tensor parallel rank is out of range");
        }
        return (pp_stage_ * dp_size_ + dp_rank_) * tp_size_ + local_rank;
    }

    // Preserve proportional contiguous PP ranges, including stages with zero
    // layers. Compute floor(total * stage / stages) without size_t overflow.
    std::pair<size_t, size_t> layer_range(size_t total_layers) const noexcept {
        const size_t stages = static_cast<size_t>(pp_size_);
        const auto boundary = [=](size_t stage) {
            return (total_layers / stages) * stage
                 + static_cast<size_t>((static_cast<uint64_t>(total_layers % stages) * stage) / stages);
        };
        return {boundary(static_cast<size_t>(pp_stage_)),
                boundary(static_cast<size_t>(pp_stage_) + 1)};
    }

private:
    int tp_size_{1};
    int pp_size_;
    int pp_stage_;
    int dp_size_{1};
    int dp_rank_{0};
};

} // namespace infinilm::parallel

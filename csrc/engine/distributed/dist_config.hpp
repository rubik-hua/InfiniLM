#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace infinilm::engine::distributed {

struct DistConfig {
    // Device IDs for each local rank in tensor parallelism
    std::vector<int> tp_device_ids;
    std::string moe_ep_backend{"disabled"};
    size_t moe_ep_size{1};

    // Inter-node pipeline parallelism size
    int pp_size{1};
    // Inter-node pipeline parallelism stage number of current node
    int pp_stage{0};

    // Data-parallel attention size: number of independent attention replica
    // groups inside the global EP world (wide-EP topology: EP = DP x TP).
    // Single-machine simulation: dp_size=2 with tp=4 means 8 GPUs play
    // "2 nodes of 4", each DP group holding its own attention/KV replica.
    int dp_size{1};
    // Index of the DP group this process belongs to, in [0, dp_size).
    int dp_rank{0};
    // Explicit opt-in: one process hosts the whole EP world (dp*tp local
    // GPUs play "dp_size nodes of tp"). Development/debug aid only; a
    // real multi-node deployment never sets this.
    bool dp_simulate{false};
    // Address used to bootstrap distributed communication.
    std::string master_addr{"127.0.0.1"};
    int master_port{29500};

    DistConfig();
    explicit DistConfig(int tp_size);
    explicit DistConfig(const std::vector<int> &tp_device_ids_);

    explicit operator std::string() const;
};

} // namespace infinilm::engine::distributed

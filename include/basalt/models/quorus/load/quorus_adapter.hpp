// basalt/models/quorus/load/quorus_adapter.hpp - loads the `.basalt` "quorus" section onto GPU 0.
#pragma once

#include "basalt/core/model_file.hpp"
#include "basalt/models/quorus/decode/quorus_loop.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace basalt::models::quorus {

// Owns GPU-resident Quorus adapter weights (WorkspaceEntry, CrossPassMixer, and per-layer PassGatedLoRA)
// plus host copies of the scalar pass_gates vectors.
struct QuorusAdapter {
    LoopConfig cfg;
    WorkspaceWeights workspace;
    // Keyed by "blk.<layer>.<proj_name>" (e.g. "blk.16.attn_q", "blk.16.mlp.gate", ...)
    std::unordered_map<std::string, PassLoraWeights> loras;

    void* d_arena = nullptr;
    uint64_t arena_bytes = 0;
    std::vector<std::vector<float>> host_gates;  // backing storage for PassLoraWeights::pass_gates_host

    QuorusAdapter() = default;
    ~QuorusAdapter() { free(); }
    QuorusAdapter(const QuorusAdapter&) = delete;
    QuorusAdapter& operator=(const QuorusAdapter&) = delete;

    void free() {
        if (d_arena) {
            cudaFree(d_arena);
            d_arena = nullptr;
        }
        arena_bytes = 0;
        workspace = {};
        loras.clear();
        host_gates.clear();
    }

    // Loads `quorus.*` tensors from `file` onto the current CUDA device.
    // Returns true if loaded (or if the pack has no `quorus` section, leaving cfg.enabled = false).
    bool load(const core::ModelFile& file, int override_passes, std::string& err);

    const PassLoraWeights* find_lora(int layer, const char* suffix) const {
        auto it = loras.find("blk." + std::to_string(layer) + "." + suffix);
        return it == loras.end() ? nullptr : &it->second;
    }
};

}  // namespace basalt::models::quorus

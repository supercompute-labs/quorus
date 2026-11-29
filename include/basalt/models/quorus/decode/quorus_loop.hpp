// basalt/models/quorus/decode/quorus_loop.hpp - visit-indexed schedule and adapter handles for Quorus looping.
#pragma once

#include <cuda_bf16.h>
#include <cstdint>
#include <vector>

namespace basalt::models::quorus {

struct LoopConfig {
    bool enabled = false;
    int loop_start = 16;   // inclusive first looped physical layer
    int loop_end = 32;     // exclusive end of looped physical layer slice
    int num_passes = 2;    // active test-time passes T in {1..max_passes}
    int max_passes = 3;
    int lora_rank = 16;
    float lora_alpha = 32.0f;

    int loop_len() const { return enabled ? (loop_end - loop_start) : 0; }
    int total_visits(int n_layers) const {
        if (!enabled || num_passes <= 1) return n_layers;
        return n_layers + (num_passes - 1) * loop_len();
    }
};

struct Visit {
    int visit_idx = 0;     // 0 .. total_visits - 1 (indexes GDN/QSA state slots)
    int layer = 0;         // physical layer index 0 .. n_layers - 1 (indexes weights)
    int pass_idx = 0;      // 0 for non-looped or first pass; 1..num_passes-1 for subsequent passes
    bool is_loop_entry = false;   // true on the first layer of a loop pass (l == loop_start)
    bool is_anchor_capture = false;  // true on pass_idx == 0, l == loop_start
};

inline std::vector<Visit> build_visit_schedule(int n_layers, const LoopConfig& cfg) {
    std::vector<Visit> visits;
    const int total = cfg.total_visits(n_layers);
    visits.reserve((size_t) total);

    auto push = [&](int layer, int pass_idx, bool loop_entry, bool anchor) {
        Visit v;
        v.visit_idx = (int) visits.size();
        v.layer = layer;
        v.pass_idx = pass_idx;
        v.is_loop_entry = loop_entry;
        v.is_anchor_capture = anchor;
        visits.push_back(v);
    };

    if (!cfg.enabled || cfg.num_passes <= 1) {
        for (int l = 0; l < n_layers; ++l) push(l, 0, false, false);
        return visits;
    }

    for (int l = 0; l < cfg.loop_start; ++l) push(l, 0, false, false);
    for (int t = 0; t < cfg.num_passes; ++t) {
        for (int l = cfg.loop_start; l < cfg.loop_end; ++l) {
            push(l, t, l == cfg.loop_start, t == 0 && l == cfg.loop_start);
        }
    }
    for (int l = cfg.loop_end; l < n_layers; ++l) push(l, 0, false, false);
    return visits;
}

// GPU-resident device pointers for a single PassGatedLoRA adapter (rank 16, BF16 A/B, F32 pass_gates).
struct PassLoraWeights {
    const __nv_bfloat16* lora_A = nullptr;   // [16, K]
    const __nv_bfloat16* lora_B = nullptr;   // [N, 16]
    const float* pass_gates_host = nullptr;  // [max_passes - 1] on host for scalar launch arg
    int K = 0;
    int N = 0;
    bool valid() const { return lora_A != nullptr && lora_B != nullptr && pass_gates_host != nullptr; }
};

// GPU-resident device pointers for WorkspaceEntry + CrossPassMixer.
struct WorkspaceWeights {
    // CrossPassMixer
    const float* branch_mix = nullptr;          // [4, 4] F32
    const __nv_bfloat16* mixer_norm = nullptr;  // [D] BF16
    const __nv_bfloat16* anchor_gate_w = nullptr; // [4, 2*D] BF16
    const float* anchor_gate_b = nullptr;       // [4] F32

    // WorkspaceEntry
    const __nv_bfloat16* pass_emb = nullptr;    // [max_passes, D] BF16
    const __nv_bfloat16* entry_norm = nullptr;  // [D] BF16
    const __nv_bfloat16* read_gate_w = nullptr; // [D, D] BF16
    const float* write_gate = nullptr;          // [4] F32

    bool valid() const {
        return branch_mix && mixer_norm && anchor_gate_w && anchor_gate_b &&
               pass_emb && entry_norm && read_gate_w && write_gate;
    }
};

}  // namespace basalt::models::quorus

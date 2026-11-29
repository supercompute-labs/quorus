#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace basalt::models::quorus {

// 1. CrossPassMixer: mixes previous pass output with pre-loop anchor across all 4 residual branches.
void launch_quorus_cross_pass_mixer(
    const __nv_bfloat16* h_prev,
    const __nv_bfloat16* h_anchor,
    const float* branch_mix,
    const __nv_bfloat16* norm_weight,
    const __nv_bfloat16* gate_w,
    const float* gate_b,
    __nv_bfloat16* h_out,
    int M, int D, float eps,
    cudaStream_t stream);

// 2. WorkspaceEntry: injects pass-specific conditioning vector into the 4-branch residual for t >= 1.
void launch_quorus_workspace_entry(
    __nv_bfloat16* h_4b,
    const __nv_bfloat16* norm_weight,
    const __nv_bfloat16* read_gate_w,
    const __nv_bfloat16* pass_emb_t,
    const float* write_gate,
    int M, int D, float eps,
    cudaStream_t stream);

// 3. Rank-16 PassGatedLoRA (no-op for pass_idx == 0).
void launch_quorus_pass_lora_r16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* lora_A,
    const __nv_bfloat16* lora_B,
    float* z_scratch,
    __nv_bfloat16* y,
    float pass_gate_val,
    float scale,
    int M, int K, int N,
    int pass_idx,
    cudaStream_t stream);

}  // namespace basalt::models::quorus

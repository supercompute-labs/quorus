#include "basalt/models/quorus/kernels/quorus_kernels.hpp"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace basalt::models::quorus {

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

template <int kWarps>
__device__ __forceinline__ float block_reduce_sum(float val, float* smem_reduce) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    val = warp_reduce_sum(val);
    if (lane == 0) smem_reduce[warp] = val;
    __syncthreads();
    val = (threadIdx.x < kWarps) ? smem_reduce[lane] : 0.0f;
    if (warp == 0) val = warp_reduce_sum(val);
    return val;
}

// 1. CrossPassMixer: Grid(M), Block(256), SMEM = 4 * D * sizeof(bf16)
__global__ void quorus_cross_pass_mixer_kernel(
    const __nv_bfloat16* __restrict__ h_prev,
    const __nv_bfloat16* __restrict__ h_anchor,
    const float* __restrict__ branch_mix,
    const __nv_bfloat16* __restrict__ norm_weight,
    const __nv_bfloat16* __restrict__ gate_w,
    const float* __restrict__ gate_b,
    __nv_bfloat16* __restrict__ h_out,
    int D,
    float eps) {

    constexpr int kWarps = 8;
    const int tok = blockIdx.x;
    const int tid = threadIdx.x;

    extern __shared__ __nv_bfloat16 smem_mixed[];
    __shared__ float smem_reduce[kWarps];
    __shared__ float s_inv_rms_mixed[4];
    __shared__ float s_inv_rms_anchor[4];
    __shared__ float s_alpha[4];

    const __nv_bfloat16* prev_tok = h_prev + (size_t)tok * 4 * D;
    const __nv_bfloat16* anch_tok = h_anchor + (size_t)tok * 4 * D;
    __nv_bfloat16* out_tok = h_out + (size_t)tok * 4 * D;

    float bm[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
            bm[i][j] = branch_mix[i * 4 + j];

    float sq_mixed[4] = {0.f, 0.f, 0.f, 0.f};
    float sq_anch[4]  = {0.f, 0.f, 0.f, 0.f};

    for (int d = tid; d < D; d += blockDim.x) {
        float p[4], a[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            p[j] = __bfloat162float(prev_tok[j * D + d]);
            a[j] = __bfloat162float(anch_tok[j * D + d]);
            sq_anch[j] += a[j] * a[j];
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float m = bm[i][0] * p[0] + bm[i][1] * p[1] + bm[i][2] * p[2] + bm[i][3] * p[3];
            smem_mixed[i * D + d] = __float2bfloat16(m);
            sq_mixed[i] += m * m;
        }
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float sm = block_reduce_sum<kWarps>(sq_mixed[i], smem_reduce);
        if (tid == 0) s_inv_rms_mixed[i] = rsqrtf(sm / float(D) + eps);
        __syncthreads();
        float sa = block_reduce_sum<kWarps>(sq_anch[i], smem_reduce);
        if (tid == 0) s_inv_rms_anchor[i] = rsqrtf(sa / float(D) + eps);
        __syncthreads();
    }

    float dot[4] = {0.f, 0.f, 0.f, 0.f};
    for (int d = tid; d < D; d += blockDim.x) {
        float nw = __bfloat162float(norm_weight[d]);
        float m_mean = 0.f, a_mean = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            m_mean += __bfloat162float(smem_mixed[i * D + d]) * s_inv_rms_mixed[i];
            a_mean += __bfloat162float(anch_tok[i * D + d]) * s_inv_rms_anchor[i];
        }
        m_mean *= 0.25f * nw;
        a_mean *= 0.25f * nw;

#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const __nv_bfloat16* gw = gate_w + (size_t)b * (2 * D);
            dot[b] += m_mean * __bfloat162float(gw[d]) + a_mean * __bfloat162float(gw[D + d]);
        }
    }

#pragma unroll
    for (int b = 0; b < 4; ++b) {
        float sum = block_reduce_sum<kWarps>(dot[b], smem_reduce);
        if (tid == 0) s_alpha[b] = 1.0f / (1.0f + expf(-(sum + gate_b[b])));
        __syncthreads();
    }

    for (int d = tid; d < D; d += blockDim.x) {
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            float alpha = s_alpha[b];
            float m = __bfloat162float(smem_mixed[b * D + d]);
            float a = __bfloat162float(anch_tok[b * D + d]);
            out_tok[b * D + d] = __float2bfloat16((1.0f - alpha) * m + alpha * a);
        }
    }
}

// 2. WorkspaceEntry: Grid(D / 8, M * 4), Block(256), SMEM = D * sizeof(bf16)
__global__ void quorus_workspace_entry_kernel(
    __nv_bfloat16* __restrict__ h_4b,
    const __nv_bfloat16* __restrict__ norm_weight,
    const __nv_bfloat16* __restrict__ read_gate_w,
    const __nv_bfloat16* __restrict__ pass_emb_t,
    const float* __restrict__ write_gate,
    int D,
    float eps) {

    constexpr int kWarps = 8;
    const int row_base = blockIdx.x * kWarps;
    const int tb_idx   = blockIdx.y;
    const int branch   = tb_idx & 3;
    const int tid      = threadIdx.x;
    const int warp     = tid >> 5;
    const int lane     = tid & 31;

    extern __shared__ __nv_bfloat16 smem_h_norm[];
    __shared__ float smem_reduce[kWarps];
    __shared__ float s_inv_rms;

    __nv_bfloat16* h_vec = h_4b + (size_t)tb_idx * D;

    float sq = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        float v = __bfloat162float(h_vec[d]);
        sq += v * v;
    }
    float total_sq = block_reduce_sum<kWarps>(sq, smem_reduce);
    if (tid == 0) s_inv_rms = rsqrtf(total_sq / float(D) + eps);
    __syncthreads();

    const float inv_rms = s_inv_rms;
    for (int d = tid; d < D; d += blockDim.x) {
        float v = __bfloat162float(h_vec[d]) * inv_rms * __bfloat162float(norm_weight[d]);
        smem_h_norm[d] = __float2bfloat16(v);
    }
    __syncthreads();

    const int d_out = row_base + warp;
    if (d_out >= D) return;

    const uint4* w_row = reinterpret_cast<const uint4*>(read_gate_w + (size_t)d_out * D);
    const uint4* x_vec = reinterpret_cast<const uint4*>(smem_h_norm);
    const int D_vec = D >> 3;

    float acc = 0.0f;
    for (int i = lane; i < D_vec; i += 32) {
        uint4 w8 = w_row[i];
        uint4 x8 = x_vec[i];
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&w8);
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&x8);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 wf = __bfloat1622float2(w2[k]);
            float2 xf = __bfloat1622float2(x2[k]);
            acc += wf.x * xf.x + wf.y * xf.y;
        }
    }
    acc = warp_reduce_sum(acc);

    if (lane == 0) {
        float g = 1.0f / (1.0f + expf(-acc));
        float p = __bfloat162float(pass_emb_t[d_out]);
        float updated = __bfloat162float(h_vec[d_out]) + write_gate[branch] * (g * p);
        h_vec[d_out] = __float2bfloat16(updated);
    }
}

// 3. Rank-16 PassGatedLoRA (Stage A + Stage B)
__global__ void quorus_lora_a_r16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ lora_A,
    float* __restrict__ z,
    int K) {

    const int tok  = blockIdx.x;
    const int r    = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const uint4* x_row = reinterpret_cast<const uint4*>(x + (size_t)tok * K);
    const uint4* a_row = reinterpret_cast<const uint4*>(lora_A + (size_t)r * K);
    const int K_vec = K >> 3;

    float acc = 0.0f;
    for (int i = lane; i < K_vec; i += 32) {
        uint4 x8 = x_row[i];
        uint4 a8 = a_row[i];
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&x8);
        const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&a8);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 xf = __bfloat1622float2(x2[k]);
            float2 af = __bfloat1622float2(a2[k]);
            acc += xf.x * af.x + xf.y * af.y;
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) z[tok * 16 + r] = acc;
}

__global__ void quorus_lora_b_r16_add_kernel(
    const float* __restrict__ z,
    const __nv_bfloat16* __restrict__ lora_B,
    __nv_bfloat16* __restrict__ y,
    float gate_times_scale,
    int N) {

    const int tok = blockIdx.y;
    const int n   = blockIdx.x * blockDim.x + threadIdx.x;

    __shared__ float sz[16];
    if (threadIdx.x < 16) sz[threadIdx.x] = z[tok * 16 + threadIdx.x] * gate_times_scale;
    __syncthreads();

    if (n >= N) return;

    const uint4* b_row = reinterpret_cast<const uint4*>(lora_B + (size_t)n * 16);
    uint4 b_lo = b_row[0];
    uint4 b_hi = b_row[1];

    const __nv_bfloat162* b2_lo = reinterpret_cast<const __nv_bfloat162*>(&b_lo);
    const __nv_bfloat162* b2_hi = reinterpret_cast<const __nv_bfloat162*>(&b_hi);

    float acc = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 f_lo = __bfloat1622float2(b2_lo[k]);
        float2 f_hi = __bfloat1622float2(b2_hi[k]);
        acc += f_lo.x * sz[2 * k]     + f_lo.y * sz[2 * k + 1];
        acc += f_hi.x * sz[8 + 2 * k] + f_hi.y * sz[8 + 2 * k + 1];
    }

    __nv_bfloat16* y_ptr = y + (size_t)tok * N + n;
    *y_ptr = __float2bfloat16(__bfloat162float(*y_ptr) + acc);
}

void launch_quorus_cross_pass_mixer(
    const __nv_bfloat16* h_prev,
    const __nv_bfloat16* h_anchor,
    const float* branch_mix,
    const __nv_bfloat16* norm_weight,
    const __nv_bfloat16* gate_w,
    const float* gate_b,
    __nv_bfloat16* h_out,
    int M, int D, float eps,
    cudaStream_t stream) {

    const size_t smem_bytes = (size_t)4 * D * sizeof(__nv_bfloat16);
    quorus_cross_pass_mixer_kernel<<<M, 256, smem_bytes, stream>>>(
        h_prev, h_anchor, branch_mix, norm_weight, gate_w, gate_b, h_out, D, eps);
}

void launch_quorus_workspace_entry(
    __nv_bfloat16* h_4b,
    const __nv_bfloat16* norm_weight,
    const __nv_bfloat16* read_gate_w,
    const __nv_bfloat16* pass_emb_t,
    const float* write_gate,
    int M, int D, float eps,
    cudaStream_t stream) {

    const size_t smem_bytes = (size_t)D * sizeof(__nv_bfloat16);
    const dim3 grid((D + 7) / 8, M * 4);
    quorus_workspace_entry_kernel<<<grid, 256, smem_bytes, stream>>>(
        h_4b, norm_weight, read_gate_w, pass_emb_t, write_gate, D, eps);
}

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
    cudaStream_t stream) {

    if (pass_idx == 0) return;

    const float gate_times_scale = tanhf(pass_gate_val) * scale;
    quorus_lora_a_r16_kernel<<<M, 512, 0, stream>>>(x, lora_A, z_scratch, K);
    quorus_lora_b_r16_add_kernel<<<dim3((N + 255) / 256, M), 256, 0, stream>>>(
        z_scratch, lora_B, y, gate_times_scale, N);
}

}  // namespace basalt::models::quorus

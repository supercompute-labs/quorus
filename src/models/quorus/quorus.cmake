# QFN (Qwen3.8-Flash-Next) targets. Per-file flags (--use_fast_math) are set in CMakeLists.txt by source path.

# The model's CUDA kernels: GDN, gated residual, QSA, heads, router, shared expert, verify, KV, control vectors.
add_library(model_quorus_kernels STATIC
  src/models/quorus/kernels/ngram.cpp
  src/models/quorus/kernels/dec_moe.cu
  src/models/quorus/kernels/dec_moe_peer_q0_m0.cu
  src/models/quorus/kernels/dec_moe_peer_q0_m1.cu
  src/models/quorus/kernels/dec_moe_peer_q1_m0.cu
  src/models/quorus/kernels/dec_moe_peer_q1_m1.cu
  src/models/quorus/kernels/s_gemv.cu
  src/models/quorus/kernels/router_top10.cu
  src/models/quorus/kernels/rope.cu
  src/models/quorus/kernels/s2_gemv_q8.cu
  src/models/quorus/kernels/s2_expert_grouped.cu
  src/models/quorus/kernels/shared_expert.cu
  src/models/quorus/kernels/gr.cu
  src/models/quorus/kernels/gdn.cu
  src/models/quorus/kernels/qsa.cu
  src/models/quorus/kernels/native_gr_norm.cu
  src/models/quorus/kernels/native_moe.cu
  src/models/quorus/kernels/native_gdn.cu
  src/models/quorus/kernels/native_gr_postops.cu
  src/models/quorus/kernels/native_router.cu
  src/models/quorus/kernels/native_gdn_preprocess.cu
  src/models/quorus/kernels/native_qsa.cu
  src/models/quorus/kernels/native_rope.cu
  src/models/quorus/kernels/native_ple_postops.cu
  src/models/quorus/kernels/native_qsa_indexer.cu
  src/models/quorus/kernels/ple.cu
  src/models/quorus/kernels/kv_q8.cu
  src/models/quorus/kernels/kv_stream.cu
  src/models/quorus/kernels/kv_q4.cu
  src/models/quorus/kernels/fused_gr.cu
  src/models/quorus/kernels/cvec.cu
  src/models/quorus/kernels/qsa_decode_attn.cu
  src/models/quorus/kernels/qsa_dec_attn.cu
  src/models/quorus/kernels/qsa_dec_fused.cu
  src/models/quorus/kernels/q5k_head.cu
  src/models/quorus/kernels/q6k_head.cu
  src/models/quorus/kernels/q80_proxy.cu
  src/models/quorus/kernels/q80_vhead.cu
  src/models/quorus/kernels/qsa_prompt_attn.cu
  src/models/quorus/kernels/fused_gdn.cu
  src/models/quorus/kernels/qsa_select.cu
  src/models/quorus/kernels/verify_kernels.cu
  src/models/quorus/kernels/dense_tc.cu
  src/models/quorus/kernels/mid_chain.cu
  src/models/quorus/kernels/qsa_mid.cu
  src/models/quorus/kernels/hc_fused.cu
  src/models/quorus/kernels/hc8_gr.cu
  src/models/quorus/kernels/quorus_kernels.cu)
target_link_libraries(model_quorus_kernels PUBLIC kernels)

# The composed layer: layer and session, the verify windows, the MTP drafter, the conversation state.
add_library(model_quorus_engine STATIC src/models/quorus/decode/layer.cpp src/models/quorus/decode/expert_dispatch.cpp
  src/models/quorus/decode/session.cpp
  src/models/quorus/decode/kv_arena.cpp
  src/models/quorus/decode/layout.cpp
  src/models/quorus/decode/native_head.cpp
  src/models/quorus/decode/native_dense.cpp
  src/models/quorus/decode/verify/batch_capture.cpp
  src/models/quorus/decode/verify/batch_execution.cpp
  src/models/quorus/decode/verify/batch_sessions.cpp
  src/models/quorus/decode/verify/capture.cpp
  src/models/quorus/decode/verify/commit.cpp
  src/models/quorus/decode/verify/cpu_warm.cpp
  src/models/quorus/decode/verify/diagnostics.cpp
  src/models/quorus/decode/verify/execution.cpp
  src/models/quorus/decode/verify/expert_execution.cpp
  src/models/quorus/decode/verify/expert_plan.cpp
  src/models/quorus/decode/verify/expert_resources.cpp
  src/models/quorus/decode/verify/gdn_split.cpp
  src/models/quorus/decode/verify/hc8.cpp
  src/models/quorus/decode/verify/head_split.cpp
  src/models/quorus/decode/verify/lifecycle.cpp
  src/models/quorus/decode/verify/pipeline.cpp
  src/models/quorus/decode/verify/profile.cpp
  src/models/quorus/decode/verify/projection.cpp
  src/models/quorus/decode/verify/record.cpp
  src/models/quorus/decode/verify/record_gdn.cpp
  src/models/quorus/decode/verify/record_head.cpp
  src/models/quorus/decode/verify/record_inputs.cpp
  src/models/quorus/decode/verify/record_layer.cpp
  src/models/quorus/decode/verify/record_moe.cpp
  src/models/quorus/decode/verify/record_qsa.cpp
  src/models/quorus/decode/verify/sampling.cpp
  src/models/quorus/decode/mtp/helpers.cpp
  src/models/quorus/decode/mtp/lifecycle.cpp
  src/models/quorus/decode/mtp/tensors.cpp
  src/models/quorus/decode/mtp/load.cpp
  src/models/quorus/decode/mtp/head.cpp
  src/models/quorus/decode/mtp/forward.cpp
  src/models/quorus/decode/mtp/graphs.cpp
  src/models/quorus/decode/mtp/branches.cpp
  src/models/quorus/decode/mtp/conditional.cpp
  src/models/quorus/decode/mtp/prefill.cpp
  src/models/quorus/decode/mtp/context.cpp
  src/models/quorus/decode/mtp/draft.cpp
  src/models/quorus/decode/mtp/stores.cpp
  src/models/quorus/decode/mtp/batching.cpp
  src/models/quorus/conversation/conversation_snapshot.cpp
  src/models/quorus/conversation/conversation_state.cpp)
target_include_directories(model_quorus_engine PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(model_quorus_engine PUBLIC core model tiers model_quorus_kernels kernels_cpu ${_gpu_runtime_target})

# The prompt path: batched prompt processing (tensor-core GEMMs through cuBLAS).
add_library(model_quorus_prefill STATIC src/models/quorus/prefill/gemm.cu src/models/quorus/prefill/kernels.cu
  src/models/quorus/prefill/lifecycle.cpp
  src/models/quorus/prefill/layout.cpp
  src/models/quorus/prefill/projection.cpp
  src/models/quorus/prefill/draft_kv.cpp
  src/models/quorus/prefill/peer.cpp
  src/models/quorus/prefill/pipeline.cpp
  src/models/quorus/prefill/statistics.cpp
  src/models/quorus/prefill/run.cpp
  src/models/quorus/prefill/inputs.cpp
  src/models/quorus/prefill/ple.cpp
  src/models/quorus/prefill/stream.cpp
  src/models/quorus/prefill/ahead.cpp
  src/models/quorus/prefill/layer.cpp
  src/models/quorus/prefill/gdn.cpp
  src/models/quorus/prefill/qsa.cpp
  src/models/quorus/prefill/shared_expert.cpp
  src/models/quorus/prefill/routing.cpp
  src/models/quorus/prefill/cpu_experts.cpp
  src/models/quorus/prefill/experts.cpp
  src/models/quorus/prefill/expert_fused.cpp
  src/models/quorus/prefill/expert_mmq.cpp
  src/models/quorus/prefill/expert_fp4.cpp
  src/models/quorus/prefill/expert_fp16.cpp
  src/models/quorus/prefill/peer_experts.cpp
  src/models/quorus/prefill/expert_stream.cpp
  src/models/quorus/prefill/combine.cpp
  src/models/quorus/prefill/handoff.cpp)
target_include_directories(model_quorus_prefill PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include ${_gpu_include_directories})
target_link_libraries(model_quorus_prefill PUBLIC model_quorus_engine ${_gpu_blas_target} CUDA::cublasLt ${_gpu_runtime_target})

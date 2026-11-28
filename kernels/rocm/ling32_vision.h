/* HIP kernels for Ling-3.2-air's ling3vl (qwen3_moe_vit) vision tower on
 * gfx1151. All launches go to `stream` and return 0 on success. */
#pragma once

#include <hip/hip_runtime_api.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Convert FP32 to clamped binary16. */
int ling32_vis_to_half(const float* x, uint16_t* y, uint64_t count,
                       hipStream_t stream);

/* Row-wise LayerNorm writing binary16 output. */
int ling32_vis_layer_norm_half(const float* x, const float* weight,
                               const float* bias, uint16_t* y, uint32_t rows,
                               uint32_t dim, float eps, hipStream_t stream);

/* Exact PyTorch gelu_pytorch_tanh writing binary16 output. */
int ling32_vis_gelu_tanh_half(const float* x, uint16_t* y, uint64_t count,
                              hipStream_t stream);

/* Add per-column bias [dim] to y [rows][dim] in place. */
int ling32_vis_bias_add(float* y, const float* bias, uint32_t rows,
                        uint32_t dim, hipStream_t stream);

/* Padded token length for FusedAttention scratch buffers (multiple of 64). */
uint32_t ling32_vis_attn_padded(uint32_t count);

/* Fused 2D Vision RoPE (GGML_ROPE_TYPE_VISION, base=10000, d_head=72) +
 * bidirectional WMMA FP16 attention for 16 heads x 72 head_dim:
 *   qkv:    [count][3 * 1152] FP32 (per token: [Q(1152), K(1152), V(1152)])
 *   pos_yx: [count][2] int32 (per token: [y, x] in 2x2 block-merged order)
 *   qh, kh, vt: [16 * padded * 80] binary16 scratch
 *   out:    [count][1152] binary16 output */
int ling32_vis_attention(const float* qkv, const int32_t* pos_yx, float scale,
                         uint16_t* qh, uint16_t* kh, uint16_t* vt,
                         uint16_t* out, uint32_t count, hipStream_t stream);

#ifdef __cplusplus
}
#endif

/* HIP kernels for inclusionAI/Ling-3.2-air (bailingmoe3) on gfx1151.
 *
 * Every entry mirrors one operation of mainline llama.cpp's bailingmoe3 graph
 * on FP32 device buffers (binary16 MLA KV cache). All launches go to `stream`
 * and return 0 on success. */
#pragma once

#include <hip/hip_runtime_api.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
  LING32_TYPE_F32 = 0,
  LING32_TYPE_F16 = 1,
  LING32_TYPE_Q4_0 = 2,
  LING32_TYPE_Q8_0 = 8,
  LING32_TYPE_Q4_K = 12,
  LING32_TYPE_Q5_K = 13,
  LING32_TYPE_Q6_K = 14,
  LING32_TYPE_BF16 = 30,
};

#define LING32_GEMV_MAX_TOKENS 16

/* out[t, 0:dim] = row tokens[t] of a Q8_0 table [rows][dim]. */
int ling32_embed_q8_0(const void* table, const int32_t* tokens, uint32_t n,
                      uint32_t dim, float* out, hipStream_t stream);

/* out[r] = x[r] / rms(x[r]) * weight (weight may be NULL). */
int ling32_rms_norm(const float* x, const float* weight, float* out,
                    uint32_t rows, uint32_t dim, uint32_t stride, float eps,
                    hipStream_t stream);

/* Fused MTP input prep: out[r, 0:dim] = RMSNorm(e[r], enorm),
 * out[r, dim:2*dim] = RMSNorm(h[r], hnorm). */
int ling32_rms_norm_concat2(const float* e, const float* enorm, const float* h,
                            const float* hnorm, float* out, uint32_t rows,
                            uint32_t dim, float eps, hipStream_t stream);

/* Row-wise argmax: out_ids[r] = argmax_{i < dim} logits[r, i]. */
int ling32_argmax(const float* logits, uint32_t rows, uint32_t dim,
                  int32_t* out_ids, hipStream_t stream);

/* Single-row argmax + exact softmax probability (1 / sum_i exp(x_i - max)):
 * writes out_id[0] and out_prob[0]. */
int ling32_top1_prob(const float* logits, uint32_t dim, int32_t* out_id,
                     float* out_prob, hipStream_t stream);

/* Gather quantized/raw rows into a packed table:
 * for each p < n_pairs, copies row_bytes from src[pairs[2*p+1]] to
 * dst[pairs[2*p]]. */
int ling32_gather_rows(const void* src, void* dst, const int32_t* pairs,
                       uint32_t n_pairs, uint64_t row_bytes,
                       hipStream_t stream);

/* out = a + b (count floats); out may alias either. */
int ling32_add(const float* a, const float* b, float* out, uint64_t count,
               hipStream_t stream);

/* out[t] = sum_{s=0..k-1} y[t, s] over k slots of dim floats. */
int ling32_sum_slots(const float* y, float* out, uint32_t n, uint32_t k,
                     uint32_t dim, hipStream_t stream);

/* dst[t] += sum_{s=0..k-1} y[t, s] over k slots of dim floats. */
int ling32_sum_slots_add(const float* y, float* dst, uint32_t n, uint32_t k,
                         uint32_t dim, hipStream_t stream);

/* Same as ling32_sum_slots_add, reading binary16 slot outputs y_half. */
int ling32_sum_slots_add_f16(const uint16_t* y_half, float* dst, uint32_t n,
                             uint32_t k, uint32_t dim, hipStream_t stream);

/* bailingmoe3 SwiGLU: gs = silu(gate); if (limit > 0) { gs = min(gs, limit);
 * u = clamp(up, -limit, limit); } y = gs * u (* route_w[row] if non-NULL). */
int ling32_swiglu_clamp(const float* gate, const float* up,
                        const float* route_w, float* y, uint32_t rows,
                        uint32_t dim, float limit, hipStream_t stream);

/* Same as ling32_swiglu_clamp, writing binary16 output directly for WMMA. */
int ling32_swiglu_clamp_f16(const float* gate, const float* up,
                            const float* route_w, uint16_t* y_half,
                            uint32_t rows, uint32_t dim, float limit,
                            hipStream_t stream);

/* Cast FP32 buffer to binary16 buffer (count elements). */
int ling32_cast_f32_to_f16(const float* src, uint16_t* dst, uint64_t count,
                           hipStream_t stream);

/* Batched F32 GEMM C[n][m] = A[n][k] * B[m][k]^T for prefill (any n >= 1). */
int ling32_sgemm_nt(const float* a, const float* b, float* c, uint32_t n,
                    uint32_t m, uint32_t k, hipStream_t stream);

/* Batched FP16 WMMA projections (Q8_0, Q4_K, Q5_K, Q6_K, Q4_0; k%256==0, m%16==0). */
#define LING32_F16_X_HALF 1u
#define LING32_F16_OUT_HALF 2u

int ling32_f16_dense(int type, const void* w, const void* x, void* out,
                     uint32_t m, uint32_t n, uint32_t k, uint32_t groups,
                     uint32_t io, hipStream_t stream);
int ling32_f16_dense_add(int type, const void* w, const void* x,
                         const float* add, void* out, uint32_t m, uint32_t n,
                         uint32_t k, uint32_t io, hipStream_t stream);
int ling32_f16_dense_pair(int type, const void* w1, void* out1, uint32_t m1,
                          const void* w2, void* out2, uint32_t m2,
                          const void* x, uint32_t n, uint32_t k, uint32_t io,
                          hipStream_t stream);
int ling32_f16_routed(int type, const void* w, const void* w_up,
                      uint64_t expert_bytes, const void* x_half, uint32_t x_div,
                      const int32_t* rows, const int32_t* bounds,
                      const int32_t* tiles, uint32_t n_tiles,
                      const float* route_w, float limit, void* y, uint32_t m,
                      uint32_t k, hipStream_t stream);
int ling32_f16_routed_f16(int type, const void* w, uint64_t expert_bytes,
                          const void* x_half, uint32_t x_div,
                          const int32_t* rows, const int32_t* bounds,
                          const int32_t* tiles, uint32_t n_tiles,
                          uint16_t* y_half, uint32_t m, uint32_t k,
                          hipStream_t stream);
uint32_t ling32_f16_routed_plan(const int32_t* ids, uint32_t slots,
                                uint32_t n_experts, int32_t* rows,
                                int32_t* bounds, int32_t* tiles);
int ling32_f16_routed_plan_gpu(const int32_t* ids, uint32_t slots,
                               uint32_t n_experts, int32_t* rows,
                               int32_t* bounds, int32_t* tiles,
                               uint32_t max_tiles, int32_t* cursors,
                               hipStream_t stream);

/* Head-wise sigmoid output gate for MLA:
 * x[t, h, d] *= sigmoid(gate[t, h]) for t < n, h < heads, d < head_dim. */
int ling32_head_gate_mul(float* x, const float* gate, uint32_t n,
                         uint32_t heads, uint32_t head_dim, hipStream_t stream);

/* Decode GEMVs (1..16 tokens) for Q8_0, Q4_K, Q5_K, Q6_K, Q4_0 with k%256==0.
 * FP32 activations; bit-exact across n. */
uint64_t ling32_gemv_scratch_bytes(void);
int ling32_gemv(int type, const void* w, const float* x, float* y, uint32_t m,
                uint32_t k, uint32_t n, void* scratch, hipStream_t stream);
int ling32_gemv_add(int type, const void* w, const float* x, const float* add,
                    float* y, uint32_t m, uint32_t k, uint32_t n, void* scratch,
                    hipStream_t stream);
int ling32_gemv_pair(int type, const void* w1, float* y1, uint32_t m1,
                     const void* w2, float* y2, uint32_t m2, const float* x,
                     uint32_t k, uint32_t n, void* scratch, hipStream_t stream);
int ling32_gemv_swiglu(int type, const void* gate, const void* up,
                       const float* x, float* y, uint32_t m, uint32_t k,
                       float limit, uint32_t n, void* scratch,
                       hipStream_t stream);
int ling32_gemv_experts(int type, const void* w, const void* w_up,
                        uint64_t expert_bytes, const float* x,
                        uint32_t slots_per_x, const int32_t* ids,
                        const float* route_w, float limit, float* y, uint32_t m,
                        uint32_t k, uint32_t n_slots, uint32_t max_cols,
                        hipStream_t stream);

/* F32/F16/BF16 dense matvec y[n][m] = x[n][k] W^T (row-major W[m][k]). */
int ling32_gemv_float(int type, const void* w, const float* x, float* y,
                      uint32_t m, uint32_t k, uint32_t n, hipStream_t stream);

/* Grouped Q8_0 matvec for any k%32==0 (wk_b [32][512][128], wv_b [32][128][512]).
 * For group g < groups: y[t, g, 0:m] = W_g . x[t, g, 0:k]. */
int ling32_gemv_q8_0_grouped(const void* w, const float* x, float* y,
                             uint32_t m, uint32_t k, uint32_t groups,
                             uint32_t n, uint64_t x_tok, uint64_t x_grp,
                             uint64_t y_tok, uint64_t y_grp,
                             hipStream_t stream);

/* Grouped Q4_0 matvec for MTP layer wk_b / wv_b (any k%32==0). */
int ling32_gemv_q4_0_grouped(const void* w, const float* x, float* y,
                             uint32_t m, uint32_t k, uint32_t groups,
                             uint32_t n, uint64_t x_tok, uint64_t x_grp,
                             uint64_t y_tok, uint64_t y_grp,
                             hipStream_t stream);

/* ---------------------------------------------------------------------- KDA */

/* Causal depthwise 1D convolution (d_conv = 4) + SiLU for one stream (Q, K or
 * V): conv_state holds [d_inner][3] (oldest -> newest) and is updated in place
 * across the n sequential tokens in x_in [n][d_inner]; out [n][d_inner].
 * conv_w is [d_inner][4] (GGUF shape [4, 1, d_inner]). */
int ling32_kda_conv1d_silu(const float* x_in, const float* conv_w,
                           float* conv_state, float* out, uint32_t n,
                           uint32_t d_inner, hipStream_t stream);

/* Fused 3-stream causal conv1d + SiLU for Q, K, V in a single launch. */
int ling32_kda_conv1d_silu_qkv(const float* q_in, const float* k_in,
                               const float* v_in, const float* wq,
                               const float* wk, const float* wv, float* sq,
                               float* sk, float* sv, float* q_out, float* k_out,
                               float* v_out, uint32_t n, uint32_t d_inner,
                               hipStream_t stream);

/* Same as ling32_kda_conv1d_silu_qkv, saving post-token conv states for
 * t = 0..n-2 into sq_snap/sk_snap/sv_snap (stride = d_inner * 3 floats). */
int ling32_kda_conv1d_silu_qkv_snap(
    const float* q_in, const float* k_in, const float* v_in, const float* wq,
    const float* wk, const float* wv, float* sq, float* sk, float* sv,
    float* sq_snap, float* sk_snap, float* sv_snap, float* q_out, float* k_out,
    float* v_out, uint32_t n, uint32_t d_inner, hipStream_t stream);

/* Fused Kimi Delta Attention (KDA) recurrence for head_dim == 128, n_heads:
 *   q, k, v:     [n][n_heads][128] (post conv1d+silu)
 *   f_a:         [n][n_heads][128] (post ssm_f_a matvec)
 *   dt_bias:     [n_heads][128]
 *   ssm_a:       [n_heads]
 *   beta_in:     [n][n_heads]      (pre-sigmoid)
 *   g_a:         [n][n_heads][128] (pre-sigmoid output gate)
 *   ssm_norm:    [128]             (RMSNorm weight)
 *   state:       [n_heads][128][128] FP32 (state[h][val_col][key_row], updated
 *                                    in place across n tokens)
 *   out:         [n][n_heads][128] (post RMSNorm * sigmoid(g_a))
 * lower_bound = -5.0f, eps = 1e-6f. */
int ling32_kda_recurrence(const float* q, const float* k, const float* v,
                          const float* f_a, const float* dt_bias,
                          const float* ssm_a, const float* beta_in,
                          const float* g_a, const float* ssm_norm,
                          float* state, float* out, uint32_t n,
                          uint32_t n_heads, float lower_bound, float eps,
                          hipStream_t stream);

/* Same as ling32_kda_recurrence, saving post-token state[n_heads][128][128]
 * for t = 0..n-2 into state_snaps + t * (n_heads * 128 * 128). */
int ling32_kda_recurrence_snap(const float* q, const float* k, const float* v,
                               const float* f_a, const float* dt_bias,
                               const float* ssm_a, const float* beta_in,
                               const float* g_a, const float* ssm_norm,
                               float* state, float* state_snaps, float* out,
                               uint32_t n, uint32_t n_heads, float lower_bound,
                               float eps, hipStream_t stream);

/* ---------------------------------------------------------------------- MLA */

/* Interleaved (adjacent-pair) M-RoPE matching BailingMoeV3VL
 * apply_rotary_pos_emb_interleave + apply_video_rope (mrope_section [8,12,12],
 * n_rot = 64): rotates (row[2i], row[2i+1]) by p * base^(-2i / n_rot).
 * When pos_hw is NULL, all pairs use pos[t]. When non-NULL, pairs 0..23
 * alternate H (even i: pos_hw[2*t]) and W (odd i: pos_hw[2*t + 1]), and
 * pairs 24..31 use T (pos[t]).
 * Optional dst receives a copy of the rotated n_rot slice. */
int ling32_mrope_neox(float* x, const int32_t* pos, const int32_t* pos_hw,
                      uint32_t n, uint32_t heads, uint64_t tok_stride,
                      uint64_t head_stride, uint32_t offset, uint32_t n_rot,
                      float base, float* dst, uint64_t dst_tok,
                      uint64_t dst_head, hipStream_t stream);

/* MLA KV prep: RMSNorm(kva[0:kv_lora], kv_norm, eps), interleaved M-RoPE on
 * kva[kv_lora:kv_lora+n_rot] using rope_t (or kv_pos if NULL) and pos_hw,
 * and store rounded binary16 row into cache at row kv_pos[t] % ring. */
int ling32_mla_kv_prep_store(float* kva, const float* kv_norm, uint16_t* cache,
                             uint32_t ring, const int32_t* kv_pos,
                             const int32_t* rope_t, const int32_t* pos_hw,
                             uint32_t n, uint32_t kv_lora, uint32_t n_rot,
                             float base, float eps, hipStream_t stream);

/* Split-K FP32 MLA attention over binary16 latent cache (no sinks, causal):
 * q [n][heads][576], cache [ring][576], out [n][heads][512].
 * Token t attends to keys 0 .. pos[t].
 * work holds ling32_mla_attention_work(n, heads) floats. */
uint64_t ling32_mla_attention_work(uint32_t n, uint32_t heads);
int ling32_mla_attention(const float* q, const uint16_t* cache, uint32_t ring,
                         const int32_t* pos, float scale, float* out,
                         uint32_t n, uint32_t heads, uint32_t dk, uint32_t dv,
                         float* work, uint64_t work_floats, hipStream_t stream);

/* Split-K FP16 WMMA absorbed MLA attention over binary16 latent cache
 * (heads=32, dk=576, dv=512, causal, no sinks):
 *   q16 [n][32][576] binary16, cache [ring][576] binary16, out [n][32][512] FP32.
 * Token t attends to keys 0 .. pos[t]. max_keys >= max_t(pos[t]) + 1 bounds
 * the KV scan and selects the split-K grid.
 * work holds at least ling32_mla_attention_wmma_work(n, max_keys) floats. */
uint64_t ling32_mla_attention_wmma_work(uint32_t n, uint32_t max_keys);
int ling32_mla_attention_wmma(const uint16_t* q16, const uint16_t* cache,
                              uint32_t ring, const int32_t* pos,
                              uint32_t max_keys, float scale, float* out,
                              uint32_t n, uint32_t heads, uint32_t dk,
                              uint32_t dv, float* work, uint64_t work_floats,
                              hipStream_t stream);

/* Non-absorbed WMMA Flash-MLA prefill helpers (heads=32, qk_nope=128,
 * qk_rope=64, qk_head=192, v_head=128, kv_lora=512):
 * 1. Build FP16 wk_b_f16 [32*128][512] (transposed per head from Q8_0
 *    [32][512][128]) and wv_b_f16 [32*128][512] (from Q8_0 [32][128][512]).
 * 2. Pack K_nope [rows][32][128] F16 + cache[kv_start..][512..575] F16 ->
 *    K16 [rows][32][192] F16.
 * 3. Causal FP16 WMMA Flash-MLA over KV strip [kv_start, kv_start + kv_rows):
 *    q16 [n][32][192], k16 [kv_rows][32][192], v16 [kv_rows][32][128],
 *    out [n][32][128] FP32. When merge_state != 0, online-merges with
 *    m_state/l_state [n][32] FP32 across multiple KV strips; normalize=1
 *    divides by l_state on the final strip. */
int ling32_mla_build_kvb_f16(const void* wk_b_q8, const void* wv_b_q8,
                             uint16_t* wk_b_f16, uint16_t* wv_b_f16,
                             hipStream_t stream);
int ling32_mla_build_kvb_f16_typed(int wk_type, const void* wk_b, int wv_type,
                                   const void* wv_b, uint16_t* wk_b_f16,
                                   uint16_t* wv_b_f16, hipStream_t stream);
int ling32_mla_pack_k16(const uint16_t* kn16, const uint16_t* cache,
                        uint32_t kv_start, uint32_t kv_rows, uint16_t* k16,
                        hipStream_t stream);
int ling32_mla_prefill_wmma(const uint16_t* q16, const uint16_t* k16,
                            const uint16_t* v16, float* out, float* m_state,
                            float* l_state, uint32_t n, uint32_t pos0,
                            uint32_t kv_start, uint32_t kv_rows, float scale,
                            int merge_in, int normalize_out,
                            hipStream_t stream);

/* ---------------------------------------------------------------------- MoE */

/* Grouped top-k sigmoid router (DeepSeek-V3 / BailingMoE3):
 *   probs = sigmoid(logits)
 *   sel = probs + bias (if bias != NULL)
 *   group_score[g] = sum of top-2 of sel in group g (size n_experts / n_groups)
 *   keep topk_groups groups; pick top_k experts across kept groups
 *   weights = probs[id] / max(sum, 6.103515625e-5f) * scale (if norm != 0)
 * ids/weights [n][top_k]. */
int ling32_route_grouped(const float* logits, const float* bias, int32_t* ids,
                         float* weights, uint32_t n, uint32_t n_experts,
                         uint32_t n_groups, uint32_t topk_groups,
                         uint32_t top_k, int norm, float scale,
                         hipStream_t stream);

#ifdef __cplusplus
}
#endif

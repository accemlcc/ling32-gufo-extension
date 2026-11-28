// Kimi Delta Attention (KDA) HIP kernels for Ling-3.2-air (gfx1151):
// 1. Causal 4-tap depthwise conv1d + SiLU (register-resident state per channel).
// 2. Fused 128x128 resident-register diagonal-decay DeltaNet recurrence +
//    per-head RMSNorm + sigmoid output gate (one block per head, 128 threads =
//    4 wave32s, each thread owns one 128-element value column in 32 float4 regs).

#include "ling32_kernels.h"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

namespace {

int Status() { return hipGetLastError() == hipSuccess ? 0 : 1; }

__device__ __forceinline__ float Sigmoid(float x) {
  return 1.0f / (1.0f + expf(-x));
}

// Each thread owns channel c and walks all n tokens sequentially, keeping
// the 3-tap history [t-3, t-2, t-1] in registers. Matches llama.cpp
// ggml_ssm_conv + ggml_silu bit-for-bit across any chunk split.
__global__ void KdaConv1dSiluKernel(const float* __restrict__ x_in,
                                    const float* __restrict__ conv_w,
                                    float* __restrict__ conv_state,
                                    float* __restrict__ out, uint32_t n,
                                    uint32_t d_inner) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= d_inner) return;

  const float* w = conv_w + (uint64_t)c * 4;
  const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];

  float* st = conv_state + (uint64_t)c * 3;
  float h0 = st[0], h1 = st[1], h2 = st[2];

  for (uint32_t t = 0; t < n; ++t) {
    const float cur = x_in[(uint64_t)t * d_inner + c];
    const float dot = h0 * w0 + h1 * w1 + h2 * w2 + cur * w3;
    out[(uint64_t)t * d_inner + c] = dot * Sigmoid(dot);
    h0 = h1;
    h1 = h2;
    h2 = cur;
  }

  st[0] = h0;
  st[1] = h1;
  st[2] = h2;
}

__global__ void KdaConv1dSiluQkvKernel(
    const float* __restrict__ q_in, const float* __restrict__ k_in,
    const float* __restrict__ v_in, const float* __restrict__ wq,
    const float* __restrict__ wk, const float* __restrict__ wv,
    float* __restrict__ sq, float* __restrict__ sk, float* __restrict__ sv,
    float* __restrict__ sq_snap, float* __restrict__ sk_snap,
    float* __restrict__ sv_snap, float* __restrict__ q_out,
    float* __restrict__ k_out, float* __restrict__ v_out, uint32_t n,
    uint32_t d_inner) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= d_inner) return;
  const uint32_t which = blockIdx.y;
  const float* x_in = which == 0 ? q_in : (which == 1 ? k_in : v_in);
  const float* conv_w = which == 0 ? wq : (which == 1 ? wk : wv);
  float* conv_state = which == 0 ? sq : (which == 1 ? sk : sv);
  float* snap_base = which == 0 ? sq_snap : (which == 1 ? sk_snap : sv_snap);
  float* out = which == 0 ? q_out : (which == 1 ? k_out : v_out);

  const float4 w4 = *reinterpret_cast<const float4*>(conv_w + (uint64_t)c * 4);
  float* st = conv_state + (uint64_t)c * 3;
  float h0 = st[0], h1 = st[1], h2 = st[2];
  const uint64_t snap_stride = (uint64_t)d_inner * 3u;

  for (uint32_t t = 0; t < n; ++t) {
    const float cur = x_in[(uint64_t)t * d_inner + c];
    const float dot = h0 * w4.x + h1 * w4.y + h2 * w4.z + cur * w4.w;
    out[(uint64_t)t * d_inner + c] = dot * Sigmoid(dot);
    h0 = h1;
    h1 = h2;
    h2 = cur;
    if (snap_base != nullptr && t + 1 < n) {
      float* dst = snap_base + (uint64_t)t * snap_stride + (uint64_t)c * 3;
      dst[0] = h0;
      dst[1] = h1;
      dst[2] = h2;
    }
  }

  st[0] = h0;
  st[1] = h1;
  st[2] = h2;
}

__device__ __forceinline__ void WriteStateCoalesced(float* s_matrix,
                                                    uint32_t tid,
                                                    const float4 (&resident)[32]) {
  const uint32_t peer = tid & 3u;
  const uint64_t group_row = (uint64_t)(tid & ~3u) * 128u;
  auto* dst4 = reinterpret_cast<float4*>(s_matrix + group_row);
#pragma unroll
  for (int vi = 0; vi < 32; vi += 4) {
    float ax = resident[vi].x, ay = resident[vi].y, az = resident[vi].z,
          aw = resident[vi].w;
    float bx = resident[vi + 1].x, by = resident[vi + 1].y,
          bz = resident[vi + 1].z, bw = resident[vi + 1].w;
    float cx = resident[vi + 2].x, cy = resident[vi + 2].y,
          cz = resident[vi + 2].z, cw = resident[vi + 2].w;
    float dx = resident[vi + 3].x, dy = resident[vi + 3].y,
          dz = resident[vi + 3].z, dw = resident[vi + 3].w;
    asm volatile(""
                 : "+v"(ax), "+v"(ay), "+v"(az), "+v"(aw), "+v"(bx), "+v"(by),
                   "+v"(bz), "+v"(bw), "+v"(cx), "+v"(cy), "+v"(cz), "+v"(cw),
                   "+v"(dx), "+v"(dy), "+v"(dz), "+v"(dw)
                 :
                 : "memory");
    const auto xchg = [&](float& l, float& r, unsigned bit) {
      const bool other = (tid & bit) != 0;
      const float got = __shfl_xor(other ? l : r, bit);
      l = other ? got : l;
      r = other ? r : got;
    };
    xchg(ax, bx, 1);
    xchg(ay, by, 1);
    xchg(az, bz, 1);
    xchg(aw, bw, 1);
    xchg(cx, dx, 1);
    xchg(cy, dy, 1);
    xchg(cz, dz, 1);
    xchg(cw, dw, 1);
    xchg(ax, cx, 2);
    xchg(ay, cy, 2);
    xchg(az, cz, 2);
    xchg(aw, cw, 2);
    xchg(bx, dx, 2);
    xchg(by, dy, 2);
    xchg(bz, dz, 2);
    xchg(bw, dw, 2);
    dst4[vi + peer] = float4{ax, ay, az, aw};
    dst4[32 + vi + peer] = float4{bx, by, bz, bw};
    dst4[64 + vi + peer] = float4{cx, cy, cz, cw};
    dst4[96 + vi + peer] = float4{dx, dy, dz, dw};
    asm volatile("" ::: "memory");
  }
}

// Fused KDA recurrence for head_dim == 128.
// Grid: (n_heads), Block: (128).
// Thread `col = threadIdx.x` owns value column `col` of state[h][col][0..127]
// in 32 float4 registers across all `n` tokens, matching llama.cpp's
// gated_delta_net_cuda<128, /*KDA=*/true> arithmetic:
//   g[i]     = expf(lower_bound * sigmoid(a[h] * (f_a[t, h, i] + dt_b[h, i])))
//   beta     = sigmoid(beta_in[t, h])
//   q, k     = L2Norm(q, eps), L2Norm(k, eps); q *= 1 / sqrt(128)
//   kv[col]  = sum_i g[i] * S[col, i] * k[i]
//   delta    = (v[col] - kv[col]) * beta
//   S[col,i] = g[i] * S[col, i] + k[i] * delta
//   o[col]   = sum_i S[col, i] * q[i]
//   out[col] = rms_norm(o, ssm_norm, eps)[col] * sigmoid(g_a[t, h, col])
__launch_bounds__(128, 1) __global__
    void KdaRecurrence128Kernel(const float* __restrict__ q,
                                const float* __restrict__ k,
                                const float* __restrict__ v,
                                const float* __restrict__ f_a,
                                const float* __restrict__ dt_bias,
                                const float* __restrict__ ssm_a,
                                const float* __restrict__ beta_in,
                                const float* __restrict__ g_a,
                                const float* __restrict__ ssm_norm,
                                float* __restrict__ state,
                                float* __restrict__ state_snaps,
                                float* __restrict__ out, uint32_t n,
                                uint32_t n_heads, float lower_bound,
                                float eps) {
  const uint32_t h = blockIdx.x;
  const uint32_t tid = threadIdx.x;  // 0..127
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5u;

  __shared__ float s_q[128];
  __shared__ float s_k[128];
  __shared__ float s_alpha[128];
  __shared__ float s_o[128];
  __shared__ float s_warp_q[4];
  __shared__ float s_warp_k[4];
  __shared__ float s_warp_o[4];

  const uint64_t head_state_off = (uint64_t)h * 128u * 128u;
  float* s_matrix = state + head_state_off;
  const float4* s_row_in = reinterpret_cast<const float4*>(s_matrix + tid * 128u);

  float4 resident[32];
#pragma unroll
  for (int vi = 0; vi < 32; ++vi) {
    resident[vi] = s_row_in[vi];
  }

  const float a_h = ssm_a[h];
  const float dt_b = dt_bias[h * 128u + tid];
  const float norm_w = ssm_norm[tid];
  const uint64_t d_inner = (uint64_t)n_heads * 128u;
  constexpr float kQScale = 0.08838834764831845f;  // 1 / sqrt(128)

  for (uint32_t t = 0; t < n; ++t) {
    const uint64_t tok_h = (uint64_t)t * d_inner + (uint64_t)h * 128u;

    // 1. Diagonal decay alpha[i] = expf(lower_bound * sigmoid(a_h * (f_a + dt_b)))
    const float gate_pre = (f_a[tok_h + tid] + dt_b) * a_h;
    const float gate_val = lower_bound * Sigmoid(gate_pre);
    s_alpha[tid] = expf(gate_val);

    // 2. L2 norm of q and k
    const float qv = q[tok_h + tid];
    const float kv = k[tok_h + tid];
    float q_sq = qv * qv;
    float k_sq = kv * kv;
    for (int off = 16; off > 0; off >>= 1) {
      q_sq += __shfl_xor(q_sq, off);
      k_sq += __shfl_xor(k_sq, off);
    }
    if (lane == 0) {
      s_warp_q[warp] = q_sq;
      s_warp_k[warp] = k_sq;
    }
    __syncthreads();

    const float tot_q =
        s_warp_q[0] + s_warp_q[1] + s_warp_q[2] + s_warp_q[3];
    const float tot_k =
        s_warp_k[0] + s_warp_k[1] + s_warp_k[2] + s_warp_k[3];
    const float inv_q = rsqrtf(tot_q + eps) * kQScale;
    const float inv_k = rsqrtf(tot_k + eps);
    s_q[tid] = qv * inv_q;
    s_k[tid] = kv * inv_k;
    __syncthreads();

    // 3. KDA associative retrieval & state update (column `tid`)
    const float4* a4 = reinterpret_cast<const float4*>(s_alpha);
    const float4* k4 = reinterpret_cast<const float4*>(s_k);
    const float4* q4 = reinterpret_cast<const float4*>(s_q);

    float kv_col = 0.0f;
#pragma unroll
    for (int vi = 0; vi < 32; ++vi) {
      const float4 st = resident[vi];
      const float4 av = a4[vi];
      const float4 kk = k4[vi];
      kv_col += (av.x * st.x) * kk.x + (av.y * st.y) * kk.y +
                (av.z * st.z) * kk.z + (av.w * st.w) * kk.w;
      if ((vi & 3) == 3) asm volatile("" ::: "memory");
    }

    const float beta = Sigmoid(beta_in[(uint64_t)t * n_heads + h]);
    const float delta = (v[tok_h + tid] - kv_col) * beta;

    float o_col = 0.0f;
#pragma unroll
    for (int vi = 0; vi < 32; ++vi) {
      float4 st = resident[vi];
      const float4 av = a4[vi];
      const float4 kk = k4[vi];
      const float4 qq = q4[vi];
      st.x = fmaf(av.x, st.x, kk.x * delta);
      st.y = fmaf(av.y, st.y, kk.y * delta);
      st.z = fmaf(av.z, st.z, kk.z * delta);
      st.w = fmaf(av.w, st.w, kk.w * delta);
      resident[vi] = st;
      o_col += st.x * qq.x + st.y * qq.y + st.z * qq.z + st.w * qq.w;
      if ((vi & 3) == 3) asm volatile("" ::: "memory");
    }
    s_o[tid] = o_col;

    // 4. Per-head RMSNorm + sigmoid(g_a)
    float o_sq = o_col * o_col;
    for (int off = 16; off > 0; off >>= 1) {
      o_sq += __shfl_xor(o_sq, off);
    }
    if (lane == 0) s_warp_o[warp] = o_sq;
    __syncthreads();

    const float tot_o =
        s_warp_o[0] + s_warp_o[1] + s_warp_o[2] + s_warp_o[3];
    const float rms = rsqrtf(tot_o / 128.0f + eps);
    const float og = Sigmoid(g_a[tok_h + tid]);
    out[tok_h + tid] = (o_col * rms * norm_w) * og;
    if (state_snaps != nullptr && t + 1 < n) {
      const uint64_t snap_stride = (uint64_t)n_heads * 128u * 128u;
      WriteStateCoalesced(state_snaps + (uint64_t)t * snap_stride +
                              head_state_off,
                          tid, resident);
    }
    __syncthreads();
  }

  WriteStateCoalesced(s_matrix, tid, resident);
}

// Fused 1-block-per-head, 16-token-tiled KDA prefill kernel (n > 16):
//   Grid: n_heads (32), Block: 1024 (32 wave32s x 4 value rows = 128 rows).
//   Every DRAM tensor (q, k, v, f_a, g_a) is read EXACTLY ONCE and out is
//   written ONCE via coalesced float4 stores; pre-norm, decay expf, beta
//   sigmoid, recurrence, and output RMSNorm+gate all fuse in LDS.
__device__ __forceinline__ float XorLane(float v, int offset) {
#if defined(__gfx1151__)
  const int b = __builtin_bit_cast(int, v);
  int r = b;
  switch (offset) {
    case 1:
      r = __builtin_amdgcn_update_dpp(0, b, 0x161, 0xF, 0xF, false);
      return __builtin_bit_cast(float, r);
    case 2:
      r = __builtin_amdgcn_update_dpp(0, b, 0x162, 0xF, 0xF, false);
      return __builtin_bit_cast(float, r);
    case 4:
      r = __builtin_amdgcn_update_dpp(0, b, 0x164, 0xF, 0xF, false);
      return __builtin_bit_cast(float, r);
    case 8:
      r = __builtin_amdgcn_update_dpp(0, b, 0x168, 0xF, 0xF, false);
      return __builtin_bit_cast(float, r);
    case 16:
      r = __builtin_amdgcn_permlanex16(b, b, 0x76543210, 0xfedcba98, false,
                                       false);
      return __builtin_bit_cast(float, r);
  }
#endif
  return __shfl_xor(v, offset, 32);
}

__device__ __forceinline__ float WaveSum32(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += XorLane(v, off);
  return v;
}

__launch_bounds__(1024, 1) __global__
    void KdaFusedBlockKernel(const float* __restrict__ q,
                             const float* __restrict__ k,
                             const float* __restrict__ v,
                             const float* __restrict__ f_a,
                             const float* __restrict__ dt_bias,
                             const float* __restrict__ ssm_a,
                             const float* __restrict__ beta_in,
                             const float* __restrict__ g_a,
                             const float* __restrict__ ssm_norm,
                             float* __restrict__ state, float* __restrict__ out,
                             uint32_t n, uint32_t n_heads, float lower_bound,
                             float eps) {
  constexpr uint32_t kTileT = 16;
  constexpr int kRowsPerWave = 4;
  __shared__ float s_q[kTileT][128];
  __shared__ float s_k[kTileT][128];
  __shared__ float s_d[kTileT][128];
  __shared__ float s_v[kTileT][128];
  __shared__ float s_o[kTileT][128];
  __shared__ float s_beta[kTileT];

  const uint32_t h = blockIdx.x;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t wave = threadIdx.x >> 5u;
  const uint64_t d_inner = static_cast<uint64_t>(n_heads) * 128u;
  const uint64_t hoff = static_cast<uint64_t>(h) * 128u;
  const uint32_t row0 = wave * kRowsPerWave;

  const float a_h = ssm_a[h];
  const float4 dt4 =
      *(reinterpret_cast<const float4*>(dt_bias + hoff) + lane);
  const float4 nw4 = *(reinterpret_cast<const float4*>(ssm_norm) + lane);

  float4 s[kRowsPerWave];
#pragma unroll
  for (int r = 0; r < kRowsPerWave; ++r) {
    s[r] = *(reinterpret_cast<const float4*>(
                 state + (hoff + static_cast<uint64_t>(row0 + r)) * 128u) +
             lane);
  }
  constexpr float kQScale = 0.08838834764831845f;  // 1 / sqrt(128)

  for (uint32_t t0 = 0; t0 < n; t0 += kTileT) {
    const uint32_t cnt = (t0 + kTileT <= n) ? kTileT : (n - t0);

    // Phase A: parallel load + pre-norm (waves 0..cnt-1) & decay/beta
    // (waves 16..16+cnt-1) into LDS.
    if (wave < cnt) {
      const uint32_t dt = wave;
      const uint64_t base = static_cast<uint64_t>(t0 + dt) * d_inner + hoff;
      const float4 q4 = *(reinterpret_cast<const float4*>(q + base) + lane);
      const float4 k4 = *(reinterpret_cast<const float4*>(k + base) + lane);
      const float4 v4 = *(reinterpret_cast<const float4*>(v + base) + lane);
      const float qq = q4.x * q4.x + q4.y * q4.y + q4.z * q4.z + q4.w * q4.w;
      const float kk = k4.x * k4.x + k4.y * k4.y + k4.z * k4.z + k4.w * k4.w;
      const float inv_q = rsqrtf(WaveSum32(qq) + eps) * kQScale;
      const float inv_k = rsqrtf(WaveSum32(kk) + eps);
      *(reinterpret_cast<float4*>(s_q[dt]) + lane) =
          make_float4(q4.x * inv_q, q4.y * inv_q, q4.z * inv_q, q4.w * inv_q);
      *(reinterpret_cast<float4*>(s_k[dt]) + lane) =
          make_float4(k4.x * inv_k, k4.y * inv_k, k4.z * inv_k, k4.w * inv_k);
      *(reinterpret_cast<float4*>(s_v[dt]) + lane) = v4;
    } else if (wave >= 16u && (wave - 16u) < cnt) {
      const uint32_t dt = wave - 16u;
      const uint64_t base = static_cast<uint64_t>(t0 + dt) * d_inner + hoff;
      const float4 f4 = *(reinterpret_cast<const float4*>(f_a + base) + lane);
      *(reinterpret_cast<float4*>(s_d[dt]) + lane) =
          make_float4(expf(lower_bound * Sigmoid((f4.x + dt4.x) * a_h)),
                      expf(lower_bound * Sigmoid((f4.y + dt4.y) * a_h)),
                      expf(lower_bound * Sigmoid((f4.z + dt4.z) * a_h)),
                      expf(lower_bound * Sigmoid((f4.w + dt4.w) * a_h)));
      if (lane == 0) {
        s_beta[dt] =
            Sigmoid(beta_in[static_cast<uint64_t>(t0 + dt) * n_heads + h]);
      }
    }
    __syncthreads();

    // Phase B: recurrence across the 16-token tile from LDS only.
    for (uint32_t dt = 0; dt < cnt; ++dt) {
      const float4 q4 = *(reinterpret_cast<const float4*>(s_q[dt]) + lane);
      const float4 k4 = *(reinterpret_cast<const float4*>(s_k[dt]) + lane);
      const float4 d4 = *(reinterpret_cast<const float4*>(s_d[dt]) + lane);
      const float beta = s_beta[dt];

      float kv_part[kRowsPerWave];
      float v_val[kRowsPerWave];
#pragma unroll
      for (int r = 0; r < kRowsPerWave; ++r) {
        s[r].x *= d4.x;
        s[r].y *= d4.y;
        s[r].z *= d4.z;
        s[r].w *= d4.w;
        kv_part[r] =
            s[r].x * k4.x + s[r].y * k4.y + s[r].z * k4.z + s[r].w * k4.w;
        v_val[r] = s_v[dt][row0 + r];
      }
      float o_part[kRowsPerWave];
#pragma unroll
      for (int r = 0; r < kRowsPerWave; ++r) {
        const float kv_col = WaveSum32(kv_part[r]);
        const float delta = (v_val[r] - kv_col) * beta;
        s[r].x = fmaf(k4.x, delta, s[r].x);
        s[r].y = fmaf(k4.y, delta, s[r].y);
        s[r].z = fmaf(k4.z, delta, s[r].z);
        s[r].w = fmaf(k4.w, delta, s[r].w);
        o_part[r] =
            s[r].x * q4.x + s[r].y * q4.y + s[r].z * q4.z + s[r].w * q4.w;
      }
#pragma unroll
      for (int r = 0; r < kRowsPerWave; ++r) {
        const float o_col = WaveSum32(o_part[r]);
        if (lane == 0) s_o[dt][row0 + r] = o_col;
      }
    }
    __syncthreads();

    // Phase C: parallel RMSNorm + output gate + coalesced float4 global store.
    if (wave < cnt) {
      const uint32_t dt = wave;
      const uint64_t base = static_cast<uint64_t>(t0 + dt) * d_inner + hoff;
      const float4 o4 = *(reinterpret_cast<const float4*>(s_o[dt]) + lane);
      const float4 g4 = *(reinterpret_cast<const float4*>(g_a + base) + lane);
      const float sq = o4.x * o4.x + o4.y * o4.y + o4.z * o4.z + o4.w * o4.w;
      const float rms = rsqrtf(WaveSum32(sq) * (1.0f / 128.0f) + eps);
      *(reinterpret_cast<float4*>(out + base) + lane) =
          make_float4((o4.x * rms * nw4.x) * Sigmoid(g4.x),
                      (o4.y * rms * nw4.y) * Sigmoid(g4.y),
                      (o4.z * rms * nw4.z) * Sigmoid(g4.z),
                      (o4.w * rms * nw4.w) * Sigmoid(g4.w));
    }
    __syncthreads();
  }

#pragma unroll
  for (int r = 0; r < kRowsPerWave; ++r) {
    *(reinterpret_cast<float4*>(
          state + (hoff + static_cast<uint64_t>(row0 + r)) * 128u) +
      lane) = s[r];
  }
}

}  // namespace

extern "C" int ling32_kda_conv1d_silu(const float* x_in, const float* conv_w,
                                      float* conv_state, float* out, uint32_t n,
                                      uint32_t d_inner, hipStream_t stream) {
  if (n == 0 || d_inner == 0) return 0;
  constexpr uint32_t kThreads = 256;
  const uint32_t blocks = (d_inner + kThreads - 1) / kThreads;
  KdaConv1dSiluKernel<<<blocks, kThreads, 0, stream>>>(
      x_in, conv_w, conv_state, out, n, d_inner);
  return Status();
}

extern "C" int ling32_kda_conv1d_silu_qkv(
    const float* q_in, const float* k_in, const float* v_in, const float* wq,
    const float* wk, const float* wv, float* sq, float* sk, float* sv,
    float* q_out, float* k_out, float* v_out, uint32_t n, uint32_t d_inner,
    hipStream_t stream) {
  if (n == 0 || d_inner == 0) return 0;
  constexpr uint32_t kThreads = 256;
  const dim3 grid((d_inner + kThreads - 1) / kThreads, 3);
  KdaConv1dSiluQkvKernel<<<grid, kThreads, 0, stream>>>(
      q_in, k_in, v_in, wq, wk, wv, sq, sk, sv, nullptr, nullptr, nullptr,
      q_out, k_out, v_out, n, d_inner);
  return Status();
}

extern "C" int ling32_kda_conv1d_silu_qkv_snap(
    const float* q_in, const float* k_in, const float* v_in, const float* wq,
    const float* wk, const float* wv, float* sq, float* sk, float* sv,
    float* sq_snap, float* sk_snap, float* sv_snap, float* q_out, float* k_out,
    float* v_out, uint32_t n, uint32_t d_inner, hipStream_t stream) {
  if (n == 0 || d_inner == 0) return 0;
  constexpr uint32_t kThreads = 256;
  const dim3 grid((d_inner + kThreads - 1) / kThreads, 3);
  KdaConv1dSiluQkvKernel<<<grid, kThreads, 0, stream>>>(
      q_in, k_in, v_in, wq, wk, wv, sq, sk, sv, sq_snap, sk_snap, sv_snap,
      q_out, k_out, v_out, n, d_inner);
  return Status();
}

extern "C" int ling32_kda_recurrence(
    const float* q, const float* k, const float* v, const float* f_a,
    const float* dt_bias, const float* ssm_a, const float* beta_in,
    const float* g_a, const float* ssm_norm, float* state, float* out,
    uint32_t n, uint32_t n_heads, float lower_bound, float eps,
    hipStream_t stream) {
  if (n == 0 || n_heads == 0) return 0;
  if (n > LING32_GEMV_MAX_TOKENS) {
    KdaFusedBlockKernel<<<n_heads, 1024, 0, stream>>>(
        q, k, v, f_a, dt_bias, ssm_a, beta_in, g_a, ssm_norm, state, out, n,
        n_heads, lower_bound, eps);
    return Status();
  }
  KdaRecurrence128Kernel<<<n_heads, 128, 0, stream>>>(
      q, k, v, f_a, dt_bias, ssm_a, beta_in, g_a, ssm_norm, state, nullptr, out,
      n, n_heads, lower_bound, eps);
  return Status();
}

extern "C" int ling32_kda_recurrence_snap(
    const float* q, const float* k, const float* v, const float* f_a,
    const float* dt_bias, const float* ssm_a, const float* beta_in,
    const float* g_a, const float* ssm_norm, float* state, float* state_snaps,
    float* out, uint32_t n, uint32_t n_heads, float lower_bound, float eps,
    hipStream_t stream) {
  if (n == 0 || n_heads == 0) return 0;
  KdaRecurrence128Kernel<<<n_heads, 128, 0, stream>>>(
      q, k, v, f_a, dt_bias, ssm_a, beta_in, g_a, ssm_norm, state, state_snaps,
      out, n, n_heads, lower_bound, eps);
  return Status();
}

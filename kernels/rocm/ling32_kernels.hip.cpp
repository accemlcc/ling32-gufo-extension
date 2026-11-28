// Ling-3.2-air (bailingmoe3) core HIP kernels on gfx1151:
// Embedding, RMSNorm, SwiGLU clamp, NEOX M-RoPE, MLA KV prep & split-K
// attention, head-wise gate, F32/grouped Q8_0/Q4_0 GEMVs, and grouped top-k
// sigmoid MoE routing.

#include "ling32_kernels.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>

namespace {

constexpr uint32_t kBlock = 256;
constexpr uint32_t kMaxTok = LING32_GEMV_MAX_TOKENS;

struct BlockQ8_0 {
  __half d;
  int8_t qs[32];
};
static_assert(sizeof(BlockQ8_0) == 34, "Q8_0 block layout");

struct BlockQ4_0 {
  __half d;
  uint8_t qs[16];
};
static_assert(sizeof(BlockQ4_0) == 18, "Q4_0 block layout");

__device__ __forceinline__ float WarpSum(float v) {
  for (int o = warpSize / 2; o > 0; o >>= 1) v += __shfl_xor(v, o);
  return v;
}

__device__ __forceinline__ float BlockSum(float v, float* scratch) {
  const int lane = threadIdx.x % warpSize;
  const int warp = threadIdx.x / warpSize;
  const int warps = (blockDim.x + warpSize - 1) / warpSize;
  v = WarpSum(v);
  __syncthreads();
  if (lane == 0) scratch[warp] = v;
  __syncthreads();
  float total = 0.0f;
  for (int i = 0; i < warps; ++i) total += scratch[i];
  return total;
}

__device__ __forceinline__ float Sigmoid(float x) {
  return 1.0f / (1.0f + expf(-x));
}

int Status() { return hipGetLastError() == hipSuccess ? 0 : 1; }

// ---------------------------------------------------------------- embedding

__global__ void EmbedQ8_0Kernel(const BlockQ8_0* table, const int32_t* tokens,
                                uint32_t dim, float* out) {
  const uint32_t t = blockIdx.x;
  const BlockQ8_0* row = table + (uint64_t)tokens[t] * (dim / 32);
  for (uint32_t i = threadIdx.x; i < dim; i += blockDim.x) {
    const BlockQ8_0& b = row[i / 32];
    out[(uint64_t)t * dim + i] = __half2float(b.d) * (float)b.qs[i % 32];
  }
}

// --------------------------------------------------------------------- norm

__device__ void RmsNormRow(const float* xr, const float* weight, float* yr,
                           uint32_t dim, float eps, float* scratch) {
  float ss = 0.0f;
  for (uint32_t i = threadIdx.x; i < dim; i += blockDim.x) ss += xr[i] * xr[i];
  ss = BlockSum(ss, scratch);
  const float scale = rsqrtf(ss / (float)dim + eps);
  for (uint32_t i = threadIdx.x; i < dim; i += blockDim.x) {
    const float v = xr[i] * scale;
    yr[i] = weight ? v * weight[i] : v;
  }
}

__global__ void RmsNormKernel(const float* x, const float* weight, float* out,
                              uint32_t dim, uint32_t stride, float eps) {
  __shared__ float scratch[32];
  const float* xr = x + (uint64_t)blockIdx.x * stride;
  float* yr = out + (uint64_t)blockIdx.x * stride;
  RmsNormRow(xr, weight, yr, dim, eps, scratch);
}

// --------------------------------------------------------------- elementwise

__global__ void AddKernel(const float* a, const float* b, float* out,
                          uint64_t count) {
  for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; i < count;
       i += (uint64_t)gridDim.x * blockDim.x) {
    out[i] = a[i] + b[i];
  }
}

__global__ void SumSlotsKernel(const float* y, float* out, uint32_t k,
                               uint32_t dim) {
  const uint32_t t = blockIdx.y;
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= dim) return;
  float s = 0.0f;
  const float* base = y + (uint64_t)t * k * dim + i;
  for (uint32_t j = 0; j < k; ++j) s += base[(uint64_t)j * dim];
  out[(uint64_t)t * dim + i] = s;
}

__global__ void SwigluClampKernel(const float* gate, const float* up,
                                  const float* route_w, float* y, uint32_t dim,
                                  float limit) {
  const uint32_t r = blockIdx.y;
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= dim) return;
  const uint64_t at = (uint64_t)r * dim + i;
  const float g = gate[at];
  float u = up[at];
  float gs = g / (1.0f + expf(-g));
  if (limit > 0.0f) {
    u = fminf(fmaxf(u, -limit), limit);
    gs = fminf(gs, limit);
  }
  float v = gs * u;
  if (route_w) v *= route_w[r];
  y[at] = v;
}

__global__ void HeadGateMulKernel(float* x, const float* gate, uint32_t heads,
                                  uint32_t head_dim) {
  const uint32_t t = blockIdx.y;
  const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t total = heads * head_dim;
  if (idx >= total) return;
  const uint32_t h = idx / head_dim;
  const float g = Sigmoid(gate[(uint64_t)t * heads + h]);
  x[(uint64_t)t * total + idx] *= g;
}

// ----------------------------------------------------------------- F32 GEMV

template <uint32_t R>
__global__ void GemvFloatKernel(int type, const void* w, const float* x,
                                float* y, uint32_t m, uint32_t k, uint32_t n) {
  const uint32_t lane = threadIdx.x % warpSize;
  const uint32_t r0 =
      (blockIdx.x * (blockDim.x / warpSize) + threadIdx.x / warpSize) * R;
  if (r0 >= m) return;
  float acc[R][kMaxTok] = {};
  for (uint32_t i = lane; i < k; i += warpSize) {
    float wv[R];
#pragma unroll
    for (uint32_t j = 0; j < R; ++j) {
      const uint32_t r = min(r0 + j, m - 1);
      if (type == LING32_TYPE_F32) {
        wv[j] = static_cast<const float*>(w)[(uint64_t)r * k + i];
      } else if (type == LING32_TYPE_F16) {
        wv[j] = __half2float(static_cast<const __half*>(w)[(uint64_t)r * k + i]);
      } else {
        const uint16_t b = static_cast<const uint16_t*>(w)[(uint64_t)r * k + i];
        wv[j] = __uint_as_float((uint32_t)b << 16);
      }
    }
#pragma unroll
    for (uint32_t t = 0; t < kMaxTok; ++t) {
      if (t >= n) break;
      const float xv = x[(uint64_t)t * k + i];
#pragma unroll
      for (uint32_t j = 0; j < R; ++j) acc[j][t] += wv[j] * xv;
    }
  }
#pragma unroll
  for (uint32_t j = 0; j < R; ++j) {
    for (uint32_t t = 0; t < kMaxTok; ++t) {
      if (t >= n) break;
      const float s = WarpSum(acc[j][t]);
      if (lane == 0 && r0 + j < m) y[(uint64_t)t * m + r0 + j] = s;
    }
  }
}

// -------------------------------------------------------- Grouped Q8_0 / Q4_0

__device__ __forceinline__ void LoadQ8_0Words(const uint8_t* block, bool odd,
                                              uint32_t (&v)[9]) {
  const auto* words = reinterpret_cast<const uint32_t*>(block - (odd ? 2 : 0));
#pragma unroll
  for (int i = 0; i < 9; ++i) v[i] = words[i];
}

constexpr uint32_t kRowsXStride = 36;

__global__ void __launch_bounds__(kBlock)
    GemvQ8_0RowsKernel(const uint8_t* w, const float* x, float* y, uint32_t m,
                       uint32_t k, uint32_t nt, uint64_t x_tok, uint64_t x_grp,
                       uint64_t y_tok, uint64_t y_grp) {
  extern __shared__ float xs[];
  const uint32_t g = blockIdx.y;
  const uint32_t sub = threadIdx.x % 8;
  const uint32_t row = blockIdx.x * (kBlock / 8) + threadIdx.x / 8;
  const uint32_t nb = k / 32;
  const uint8_t* base = w + ((uint64_t)g * m + min(row, m - 1)) * nb * 34;
  uint32_t v[9] = {};
  if (sub < nb) LoadQ8_0Words(base + 34 * sub, sub & 1, v);
  for (uint32_t i = threadIdx.x; i < nt * k; i += blockDim.x) {
    const uint32_t t = i / k, c = i - t * k;
    xs[(t * nb + c / 32) * kRowsXStride + c % 32] =
        x[t * x_tok + g * x_grp + c];
  }
  __syncthreads();
  float acc[kMaxTok] = {};
  for (uint32_t b = sub; b < nb; b += 8) {
    const bool odd = b & 1;
    if (b != sub) LoadQ8_0Words(base + 34 * b, odd, v);
    const uint16_t dh = odd ? (uint16_t)(v[0] >> 16) : (uint16_t)v[0];
    const float d = __half2float(__ushort_as_half(dh));
    float q[32];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const uint32_t word =
          odd ? v[i + 1] : __builtin_amdgcn_alignbit(v[i + 1], v[i], 16);
#pragma unroll
      for (int j = 0; j < 4; ++j) q[4 * i + j] = (float)(int8_t)(word >> (8 * j));
    }
#pragma unroll
    for (uint32_t t = 0; t < kMaxTok; ++t) {
      if (t >= nt) break;
      const float4* xv =
          reinterpret_cast<const float4*>(xs + (t * nb + b) * kRowsXStride);
      float sum = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float4 xx = xv[i];
        sum += q[4 * i] * xx.x + q[4 * i + 1] * xx.y + q[4 * i + 2] * xx.z +
               q[4 * i + 3] * xx.w;
      }
      acc[t] += d * sum;
    }
  }
#pragma unroll
  for (uint32_t t = 0; t < kMaxTok; ++t) {
    if (t >= nt) break;
    float s = acc[t];
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) s += __shfl_xor(s, off, 8);
    if (sub == 0 && row < m) y[t * y_tok + g * y_grp + row] = s;
  }
}

__global__ void GemvQ4_0GroupedKernel(const BlockQ4_0* w, const float* x,
                                      float* y, uint32_t m, uint32_t k,
                                      uint32_t n, uint64_t x_tok,
                                      uint64_t x_grp, uint64_t y_tok,
                                      uint64_t y_grp) {
  const uint32_t lane = threadIdx.x % warpSize;
  const uint32_t row = blockIdx.x * (blockDim.x / warpSize) + threadIdx.x / warpSize;
  const uint32_t g = blockIdx.y;
  if (row >= m) return;
  const uint32_t nb = k / 32;
  const BlockQ4_0* wr = w + ((uint64_t)g * m + row) * nb;
  float acc[kMaxTok] = {};
  for (uint32_t b = lane; b < nb; b += warpSize) {
    const BlockQ4_0& blk = wr[b];
    const float d = __half2float(blk.d);
    for (uint32_t t = 0; t < kMaxTok; ++t) {
      if (t >= n) break;
      const float* xt = x + t * x_tok + g * x_grp + b * 32;
      float sum = 0.0f;
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const uint8_t byte = blk.qs[i];
        const float lo = (float)((int)(byte & 0x0F) - 8);
        const float hi = (float)((int)(byte >> 4) - 8);
        sum += lo * xt[i] + hi * xt[i + 16];
      }
      acc[t] += d * sum;
    }
  }
#pragma unroll
  for (uint32_t t = 0; t < kMaxTok; ++t) {
    if (t >= n) break;
    const float s = WarpSum(acc[t]);
    if (lane == 0) y[t * y_tok + g * y_grp + row] = s;
  }
}

// --------------------------------------------------------------- NEOX M-RoPE

// LLAMA_ROPE_TYPE_MROPE: NEOX half-split pairs (i, i + n_rot/2),
// sections [8, 12, 12] for n_rot = 64 (pairs 0..7 -> T, 8..19 -> H, 20..31 -> W).
__device__ __forceinline__ void MropeNeoxPair(float* row, float* dst,
                                              const int32_t* pos,
                                              const int32_t* pos_hw, uint32_t t,
                                              uint32_t i, uint32_t n_rot,
                                              float base) {
  const uint32_t half = n_rot / 2;
  int32_t p = pos[t];
  if (pos_hw != nullptr) {
    if (i >= 8 && i < 20)
      p = pos_hw[2 * t];
    else if (i >= 20 && i < 32)
      p = pos_hw[2 * t + 1];
  }
  const double theta =
      static_cast<double>(p) *
      pow(static_cast<double>(base),
          -2.0 * static_cast<double>(i) / static_cast<double>(n_rot));
  const float s = static_cast<float>(sin(theta));
  const float c = static_cast<float>(cos(theta));
  const float x0 = row[i];
  const float x1 = row[i + half];
  const float y0 = x0 * c - x1 * s;
  const float y1 = x0 * s + x1 * c;
  row[i] = y0;
  row[i + half] = y1;
  if (dst) {
    dst[i] = y0;
    dst[i + half] = y1;
  }
}

__global__ void MropeNeoxKernel(float* x, const int32_t* pos,
                                const int32_t* pos_hw, uint32_t heads,
                                uint64_t tok_stride, uint64_t head_stride,
                                uint32_t offset, uint32_t n_rot, float base,
                                float* dst, uint64_t dst_tok,
                                uint64_t dst_head) {
  const uint32_t t = blockIdx.y;
  const uint32_t pairs = n_rot / 2;
  const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= heads * pairs) return;
  const uint32_t h = idx / pairs;
  const uint32_t i = idx % pairs;
  float* row = x + t * tok_stride + h * head_stride + offset;
  float* d = dst ? dst + t * dst_tok + h * dst_head : nullptr;
  MropeNeoxPair(row, d, pos, pos_hw, t, i, n_rot, base);
}

__global__ void __launch_bounds__(kBlock)
    MlaKvPrepStoreKernel(float* kva, const float* kv_norm, uint16_t* cache,
                         uint32_t ring, const int32_t* pos,
                         const int32_t* pos_hw, uint32_t kv_lora,
                         uint32_t n_rot, float base, float eps) {
  __shared__ float scratch[32];
  const uint32_t t = blockIdx.x;
  const uint32_t dk = kv_lora + n_rot;
  float* row = kva + (uint64_t)t * dk;
  RmsNormRow(row, kv_norm, row, kv_lora, eps, scratch);
  for (uint32_t i = threadIdx.x; i < n_rot / 2; i += blockDim.x) {
    MropeNeoxPair(row + kv_lora, nullptr, pos, pos_hw, t, i, n_rot, base);
  }
  __syncthreads();
  const uint32_t slot = (uint32_t)pos[t] % ring;
  _Float16* dst = reinterpret_cast<_Float16*>(cache) + (uint64_t)slot * dk;
  for (uint32_t i = threadIdx.x; i < dk; i += blockDim.x) {
    dst[i] = static_cast<_Float16>(row[i]);
  }
}

// ------------------------------------------------------------ MLA attention

// Split-K causal FP32 MLA attention over binary16 latent cache [ring][576],
// dk = 576, dv = 512, heads = 32, no sinks.
constexpr uint32_t kAttnDk = 576, kAttnDv = 512;
constexpr uint32_t kAttnHpw = 4, kAttnWarps = 4,
                   kAttnHeadsPerBlock = kAttnHpw * kAttnWarps;
constexpr uint32_t kAttnChunk = 32, kAttnSplits = 32;

using Half4 = __attribute__((__vector_size__(4 * sizeof(_Float16)))) _Float16;

__device__ __forceinline__ float4 LoadHalf4(const _Float16* p) {
  const Half4 h = *reinterpret_cast<const Half4*>(p);
  return float4{(float)h[0], (float)h[1], (float)h[2], (float)h[3]};
}

__global__ void __launch_bounds__(32 * kAttnWarps)
    MlaSplitKernel(const float* __restrict__ q,
                   const _Float16* __restrict__ cache, uint32_t ring,
                   const int32_t* __restrict__ pos, float scale,
                   float* __restrict__ work, uint32_t heads, uint32_t n) {
  const uint32_t split = blockIdx.x;
  const uint32_t h_blk = blockIdx.y;
  const uint32_t t = blockIdx.z;
  if (t >= n) return;
  const uint32_t n_keys = (uint32_t)pos[t] + 1;
  const uint32_t chunks = (n_keys + kAttnChunk - 1) / kAttnChunk;
  const uint32_t splits = min(kAttnSplits, chunks);
  if (split >= splits) return;
  const uint32_t c_per = (chunks + splits - 1) / splits;
  const uint32_t k_lo = split * c_per * kAttnChunk;
  const uint32_t k_hi = min(n_keys, (split + 1) * c_per * kAttnChunk);

  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t warp = threadIdx.x >> 5u;
  const uint32_t h0 = h_blk * kAttnHeadsPerBlock + warp * kAttnHpw;

  float4 qv[kAttnHpw][4];
  float2 qr[kAttnHpw];
#pragma unroll
  for (uint32_t hi = 0; hi < kAttnHpw; ++hi) {
    const float* qh = q + ((uint64_t)t * heads + (h0 + hi)) * kAttnDk;
#pragma unroll
    for (uint32_t s = 0; s < 4; ++s) {
      qv[hi][s] = *reinterpret_cast<const float4*>(qh + s * 128 + lane * 4);
    }
    qr[hi] = *reinterpret_cast<const float2*>(qh + kAttnDv + lane * 2);
  }

  float m[kAttnHpw];
  float d[kAttnHpw];
  float4 acc[kAttnHpw][4];
#pragma unroll
  for (uint32_t hi = 0; hi < kAttnHpw; ++hi) {
    m[hi] = -INFINITY;
    d[hi] = 0.0f;
#pragma unroll
    for (uint32_t s = 0; s < 4; ++s) acc[hi][s] = float4{0, 0, 0, 0};
  }

  for (uint32_t kp = k_lo; kp < k_hi; ++kp) {
    const _Float16* kr = cache + (uint64_t)(kp % ring) * kAttnDk;
    float4 kv[4];
#pragma unroll
    for (uint32_t s = 0; s < 4; ++s) {
      kv[s] = LoadHalf4(kr + s * 128 + lane * 4);
    }
    const float k0 = (float)kr[kAttnDv + lane * 2];
    const float k1 = (float)kr[kAttnDv + lane * 2 + 1];
#pragma unroll
    for (uint32_t hi = 0; hi < kAttnHpw; ++hi) {
      float dot = qr[hi].x * k0 + qr[hi].y * k1;
#pragma unroll
      for (uint32_t s = 0; s < 4; ++s) {
        dot += qv[hi][s].x * kv[s].x + qv[hi][s].y * kv[s].y +
               qv[hi][s].z * kv[s].z + qv[hi][s].w * kv[s].w;
      }
      dot = WarpSum(dot) * scale;
      const float m_new = fmaxf(m[hi], dot);
      const float alpha = m[hi] == -INFINITY ? 0.0f : expf(m[hi] - m_new);
      const float p = expf(dot - m_new);
      d[hi] = d[hi] * alpha + p;
      m[hi] = m_new;
#pragma unroll
      for (uint32_t s = 0; s < 4; ++s) {
        acc[hi][s].x = fmaf(acc[hi][s].x, alpha, p * kv[s].x);
        acc[hi][s].y = fmaf(acc[hi][s].y, alpha, p * kv[s].y);
        acc[hi][s].z = fmaf(acc[hi][s].z, alpha, p * kv[s].z);
        acc[hi][s].w = fmaf(acc[hi][s].w, alpha, p * kv[s].w);
      }
    }
  }

  const uint64_t row_stride = kAttnDv + 2;
#pragma unroll
  for (uint32_t hi = 0; hi < kAttnHpw; ++hi) {
    float* dst =
        work + (((uint64_t)t * heads + (h0 + hi)) * kAttnSplits + split) *
                   row_stride;
#pragma unroll
    for (uint32_t s = 0; s < 4; ++s) {
      *reinterpret_cast<float4*>(dst + s * 128 + lane * 4) = acc[hi][s];
    }
    if (lane == 0) {
      dst[kAttnDv] = m[hi];
      dst[kAttnDv + 1] = d[hi];
    }
  }
}

__global__ void MlaCombineKernel(const float* __restrict__ work,
                                 const int32_t* __restrict__ pos,
                                 float* __restrict__ out, uint32_t heads) {
  const uint32_t h = blockIdx.x;
  const uint32_t t = blockIdx.y;
  const uint32_t n_keys = (uint32_t)pos[t] + 1;
  const uint32_t chunks = (n_keys + kAttnChunk - 1) / kAttnChunk;
  const uint32_t splits = min(kAttnSplits, chunks);
  const uint64_t row_stride = kAttnDv + 2;
  const float* base =
      work + ((uint64_t)t * heads + h) * kAttnSplits * row_stride;

  float m_all = -INFINITY;
  for (uint32_t s = 0; s < splits; ++s) {
    m_all = fmaxf(m_all, base[s * row_stride + kAttnDv]);
  }
  float d_all = 0.0f;
  float w_s[kAttnSplits];
  for (uint32_t s = 0; s < splits; ++s) {
    const float ms = base[s * row_stride + kAttnDv];
    const float ds = base[s * row_stride + kAttnDv + 1];
    const float sc = (ms == -INFINITY || ds == 0.0f) ? 0.0f : expf(ms - m_all);
    w_s[s] = sc;
    d_all += ds * sc;
  }
  const float inv_d = d_all > 0.0f ? 1.0f / d_all : 0.0f;
  float* dst = out + ((uint64_t)t * heads + h) * kAttnDv;
  for (uint32_t i = threadIdx.x; i < kAttnDv; i += blockDim.x) {
    float v = 0.0f;
    for (uint32_t s = 0; s < splits; ++s) {
      if (w_s[s] != 0.0f) v += base[s * row_stride + i] * w_s[s];
    }
    dst[i] = v * inv_d;
  }
}

// ------------------------------------------------------ Grouped Top-K Router

// One block (256 threads) per token. Supports up to 1024 experts and 32 groups.
__global__ void RouteGroupedKernel(const float* __restrict__ logits,
                                   const float* __restrict__ bias,
                                   int32_t* __restrict__ ids,
                                   float* __restrict__ weights,
                                   uint32_t n_experts, uint32_t n_groups,
                                   uint32_t topk_groups, uint32_t top_k,
                                   int norm, float scale) {
  __shared__ float s_prob[1024];
  __shared__ float s_sel[1024];
  __shared__ float s_grp[32];
  __shared__ int s_grp_keep[32];

  const uint32_t t = blockIdx.x;
  const float* row = logits + (uint64_t)t * n_experts;
  for (uint32_t e = threadIdx.x; e < n_experts; e += blockDim.x) {
    const float p = Sigmoid(row[e]);
    s_prob[e] = p;
    s_sel[e] = bias ? p + bias[e] : p;
  }
  __syncthreads();

  if (n_groups > 1 && topk_groups < n_groups) {
    const uint32_t per_grp = n_experts / n_groups;
    if (threadIdx.x < n_groups) {
      const uint32_t g = threadIdx.x;
      float b0 = -INFINITY, b1 = -INFINITY;
      const uint32_t base = g * per_grp;
      for (uint32_t i = 0; i < per_grp; ++i) {
        const float v = s_sel[base + i];
        if (v > b0) {
          b1 = b0;
          b0 = v;
        } else if (v > b1) {
          b1 = v;
        }
      }
      s_grp[g] = b0 + b1;
      s_grp_keep[g] = 0;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
      for (uint32_t pick = 0; pick < topk_groups; ++pick) {
        int best = -1;
        float best_v = -INFINITY;
        for (uint32_t g = 0; g < n_groups; ++g) {
          if (!s_grp_keep[g] && s_grp[g] > best_v) {
            best_v = s_grp[g];
            best = (int)g;
          }
        }
        if (best >= 0) s_grp_keep[best] = 1;
      }
    }
    __syncthreads();

    for (uint32_t e = threadIdx.x; e < n_experts; e += blockDim.x) {
      if (!s_grp_keep[e / per_grp]) s_sel[e] = -INFINITY;
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    int32_t* out_id = ids + (uint64_t)t * top_k;
    float* out_w = weights + (uint64_t)t * top_k;
    float sum = 0.0f;
    for (uint32_t k = 0; k < top_k; ++k) {
      int best = 0;
      float best_v = -INFINITY;
      for (uint32_t e = 0; e < n_experts; ++e) {
        if (s_sel[e] > best_v) {
          best_v = s_sel[e];
          best = (int)e;
        }
      }
      s_sel[best] = -INFINITY;
      out_id[k] = best;
      const float p = s_prob[best];
      out_w[k] = p;
      sum += p;
    }
    const float denom = norm ? fmaxf(sum, 6.103515625e-5f) : 1.0f;
    const float mul = scale / denom;
    for (uint32_t k = 0; k < top_k; ++k) out_w[k] *= mul;
  }
}

}  // namespace

extern "C" int ling32_embed_q8_0(const void* table, const int32_t* tokens,
                                 uint32_t n, uint32_t dim, float* out,
                                 hipStream_t stream) {
  if (n == 0) return 0;
  EmbedQ8_0Kernel<<<n, kBlock, 0, stream>>>(
      static_cast<const BlockQ8_0*>(table), tokens, dim, out);
  return Status();
}

extern "C" int ling32_rms_norm(const float* x, const float* weight, float* out,
                               uint32_t rows, uint32_t dim, uint32_t stride,
                               float eps, hipStream_t stream) {
  if (rows == 0) return 0;
  RmsNormKernel<<<rows, kBlock, 0, stream>>>(x, weight, out, dim, stride, eps);
  return Status();
}

extern "C" int ling32_add(const float* a, const float* b, float* out,
                          uint64_t count, hipStream_t stream) {
  if (count == 0) return 0;
  const uint32_t blocks =
      static_cast<uint32_t>(std::min<uint64_t>((count + kBlock - 1) / kBlock, 65535));
  AddKernel<<<blocks, kBlock, 0, stream>>>(a, b, out, count);
  return Status();
}

extern "C" int ling32_sum_slots(const float* y, float* out, uint32_t n,
                                uint32_t k, uint32_t dim, hipStream_t stream) {
  if (n == 0) return 0;
  const dim3 grid((dim + kBlock - 1) / kBlock, n);
  SumSlotsKernel<<<grid, kBlock, 0, stream>>>(y, out, k, dim);
  return Status();
}

extern "C" int ling32_swiglu_clamp(const float* gate, const float* up,
                                   const float* route_w, float* y,
                                   uint32_t rows, uint32_t dim, float limit,
                                   hipStream_t stream) {
  if (rows == 0) return 0;
  const dim3 grid((dim + kBlock - 1) / kBlock, rows);
  SwigluClampKernel<<<grid, kBlock, 0, stream>>>(gate, up, route_w, y, dim,
                                                 limit);
  return Status();
}

extern "C" int ling32_head_gate_mul(float* x, const float* gate, uint32_t n,
                                    uint32_t heads, uint32_t head_dim,
                                    hipStream_t stream) {
  if (n == 0) return 0;
  const uint32_t total = heads * head_dim;
  const dim3 grid((total + kBlock - 1) / kBlock, n);
  HeadGateMulKernel<<<grid, kBlock, 0, stream>>>(x, gate, heads, head_dim);
  return Status();
}

extern "C" int ling32_gemv_float(int type, const void* w, const float* x,
                                 float* y, uint32_t m, uint32_t k, uint32_t n,
                                 hipStream_t stream) {
  if (n == 0 || n > kMaxTok) return 1;
  constexpr uint32_t kWarps = kBlock / 32;
  constexpr uint32_t kR = 4;
  const uint32_t blocks = (m + kWarps * kR - 1) / (kWarps * kR);
  GemvFloatKernel<kR><<<blocks, kBlock, 0, stream>>>(type, w, x, y, m, k, n);
  return Status();
}

extern "C" int ling32_gemv_q8_0_grouped(const void* w, const float* x, float* y,
                                        uint32_t m, uint32_t k, uint32_t groups,
                                        uint32_t n, uint64_t x_tok,
                                        uint64_t x_grp, uint64_t y_tok,
                                        uint64_t y_grp, hipStream_t stream) {
  if (n == 0 || n > kMaxTok || k % 64 != 0) return 1;
  const uint32_t nb = k / 32;
  const size_t shmem = (size_t)n * nb * kRowsXStride * sizeof(float);
  const dim3 grid((m + (kBlock / 8) - 1) / (kBlock / 8), groups);
  GemvQ8_0RowsKernel<<<grid, kBlock, shmem, stream>>>(
      static_cast<const uint8_t*>(w), x, y, m, k, n, x_tok, x_grp, y_tok,
      y_grp);
  return Status();
}

extern "C" int ling32_gemv_q4_0_grouped(const void* w, const float* x, float* y,
                                        uint32_t m, uint32_t k, uint32_t groups,
                                        uint32_t n, uint64_t x_tok,
                                        uint64_t x_grp, uint64_t y_tok,
                                        uint64_t y_grp, hipStream_t stream) {
  if (n == 0 || n > kMaxTok || k % 32 != 0) return 1;
  constexpr uint32_t kWarps = kBlock / 32;
  const dim3 grid((m + kWarps - 1) / kWarps, groups);
  GemvQ4_0GroupedKernel<<<grid, kBlock, 0, stream>>>(
      static_cast<const BlockQ4_0*>(w), x, y, m, k, n, x_tok, x_grp, y_tok,
      y_grp);
  return Status();
}

extern "C" int ling32_mrope_neox(float* x, const int32_t* pos,
                                 const int32_t* pos_hw, uint32_t n,
                                 uint32_t heads, uint64_t tok_stride,
                                 uint64_t head_stride, uint32_t offset,
                                 uint32_t n_rot, float base, float* dst,
                                 uint64_t dst_tok, uint64_t dst_head,
                                 hipStream_t stream) {
  if (n == 0) return 0;
  const uint32_t total = heads * (n_rot / 2);
  const dim3 grid((total + kBlock - 1) / kBlock, n);
  MropeNeoxKernel<<<grid, kBlock, 0, stream>>>(
      x, pos, pos_hw, heads, tok_stride, head_stride, offset, n_rot, base, dst,
      dst_tok, dst_head);
  return Status();
}

extern "C" int ling32_mla_kv_prep_store(float* kva, const float* kv_norm,
                                        uint16_t* cache, uint32_t ring,
                                        const int32_t* pos,
                                        const int32_t* pos_hw, uint32_t n,
                                        uint32_t kv_lora, uint32_t n_rot,
                                        float base, float eps,
                                        hipStream_t stream) {
  if (n == 0) return 0;
  MlaKvPrepStoreKernel<<<n, kBlock, 0, stream>>>(
      kva, kv_norm, cache, ring, pos, pos_hw, kv_lora, n_rot, base, eps);
  return Status();
}

extern "C" uint64_t ling32_mla_attention_work(uint32_t n, uint32_t heads) {
  return (uint64_t)n * heads * kAttnSplits * (kAttnDv + 2);
}

extern "C" int ling32_mla_attention(const float* q, const uint16_t* cache,
                                    uint32_t ring, const int32_t* pos,
                                    float scale, float* out, uint32_t n,
                                    uint32_t heads, uint32_t dk, uint32_t dv,
                                    float* work, uint64_t work_floats,
                                    hipStream_t stream) {
  if (n == 0) return 0;
  if (dk != kAttnDk || dv != kAttnDv || heads % kAttnHeadsPerBlock != 0 ||
      work_floats < ling32_mla_attention_work(n, heads)) {
    return 1;
  }
  const dim3 grid_split(kAttnSplits, heads / kAttnHeadsPerBlock, n);
  MlaSplitKernel<<<grid_split, 32 * kAttnWarps, 0, stream>>>(
      q, reinterpret_cast<const _Float16*>(cache), ring, pos, scale, work,
      heads, n);
  if (Status() != 0) return 1;
  const dim3 grid_comb(heads, n);
  MlaCombineKernel<<<grid_comb, kBlock, 0, stream>>>(work, pos, out, heads);
  return Status();
}

extern "C" int ling32_route_grouped(const float* logits, const float* bias,
                                    int32_t* ids, float* weights, uint32_t n,
                                    uint32_t n_experts, uint32_t n_groups,
                                    uint32_t topk_groups, uint32_t top_k,
                                    int norm, float scale, hipStream_t stream) {
  if (n == 0 || n_experts > 1024 || n_groups > 32) return 1;
  RouteGroupedKernel<<<n, kBlock, 0, stream>>>(
      logits, bias, ids, weights, n_experts, n_groups, topk_groups, top_k, norm,
      scale);
  return Status();
}

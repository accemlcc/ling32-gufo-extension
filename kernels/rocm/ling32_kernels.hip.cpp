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
#if defined(__gfx1151__)
  auto xor_lane = [](float x, int offset) -> float {
    const int b = __builtin_bit_cast(int, x);
    int r = b;
    switch (offset) {
      case 1:
        r = __builtin_amdgcn_update_dpp(0, b, 0x161, 0xF, 0xF, false);
        break;
      case 2:
        r = __builtin_amdgcn_update_dpp(0, b, 0x162, 0xF, 0xF, false);
        break;
      case 4:
        r = __builtin_amdgcn_update_dpp(0, b, 0x164, 0xF, 0xF, false);
        break;
      case 8:
        r = __builtin_amdgcn_update_dpp(0, b, 0x168, 0xF, 0xF, false);
        break;
      case 16:
        r = __builtin_amdgcn_permlanex16(b, b, 0x76543210, 0xfedcba98, false,
                                         false);
        break;
    }
    return __builtin_bit_cast(float, r);
  };
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += xor_lane(v, o);
  return v;
#else
  for (int o = warpSize / 2; o > 0; o >>= 1) v += __shfl_xor(v, o);
  return v;
#endif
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

__global__ void RmsNormConcat2Kernel(const float* e, const float* enorm,
                                     const float* h, const float* hnorm,
                                     float* out, uint32_t dim, float eps) {
  __shared__ float scratch[32];
  const uint32_t r = blockIdx.x;
  float* dst = out + (uint64_t)r * (2u * dim);
  RmsNormRow(e + (uint64_t)r * dim, enorm, dst, dim, eps, scratch);
  RmsNormRow(h + (uint64_t)r * dim, hnorm, dst + dim, dim, eps, scratch);
}

__global__ void ArgmaxKernel(const float* __restrict__ logits, uint32_t dim,
                             int32_t* __restrict__ out_ids) {
  __shared__ float s_val[8];
  __shared__ int32_t s_idx[8];
  const uint32_t r = blockIdx.x;
  const float* row = logits + (uint64_t)r * dim;
  float best_v = -INFINITY;
  int32_t best_i = 0;
  for (uint32_t i = threadIdx.x; i < dim; i += blockDim.x) {
    const float v = row[i];
    if (v > best_v || (v == best_v && (int32_t)i < best_i)) {
      best_v = v;
      best_i = (int32_t)i;
    }
  }
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor(best_v, off);
    const int32_t oi = __shfl_xor(best_i, off);
    if (ov > best_v || (ov == best_v && oi < best_i)) {
      best_v = ov;
      best_i = oi;
    }
  }
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t warp = threadIdx.x >> 5u;
  if (lane == 0) {
    s_val[warp] = best_v;
    s_idx[warp] = best_i;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float bv = s_val[0];
    int32_t bi = s_idx[0];
    for (uint32_t w = 1; w < 8; ++w) {
      if (s_val[w] > bv || (s_val[w] == bv && s_idx[w] < bi)) {
        bv = s_val[w];
        bi = s_idx[w];
      }
    }
    out_ids[r] = bi;
  }
}

__global__ void Top1ProbKernel(const float* __restrict__ logits, uint32_t dim,
                               int32_t* __restrict__ out_id,
                               float* __restrict__ out_prob) {
  __shared__ float s_val[8];
  __shared__ int32_t s_idx[8];
  __shared__ float s_max;
  __shared__ int32_t s_best;

  float best_v = -INFINITY;
  int32_t best_i = 0;
  for (uint32_t i = threadIdx.x; i < dim; i += kBlock) {
    const float v = logits[i];
    if (v > best_v || (v == best_v && (int32_t)i < best_i)) {
      best_v = v;
      best_i = (int32_t)i;
    }
  }
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor(best_v, off);
    const int32_t oi = __shfl_xor(best_i, off);
    if (ov > best_v || (ov == best_v && oi < best_i)) {
      best_v = ov;
      best_i = oi;
    }
  }
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t warp = threadIdx.x >> 5u;
  if (lane == 0) {
    s_val[warp] = best_v;
    s_idx[warp] = best_i;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float bv = s_val[0];
    int32_t bi = s_idx[0];
    for (uint32_t w = 1; w < 8; ++w) {
      if (s_val[w] > bv || (s_val[w] == bv && s_idx[w] < bi)) {
        bv = s_val[w];
        bi = s_idx[w];
      }
    }
    s_max = bv;
    s_best = bi;
  }
  __syncthreads();

  const float max_v = s_max;
  float sum_exp = 0.0f;
  for (uint32_t i = threadIdx.x; i < dim; i += kBlock) {
    sum_exp += expf(logits[i] - max_v);
  }
  for (int off = 16; off > 0; off >>= 1) {
    sum_exp += __shfl_xor(sum_exp, off);
  }
  if (lane == 0) {
    s_val[warp] = sum_exp;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float total = 0.0f;
    for (uint32_t w = 0; w < 8; ++w) total += s_val[w];
    out_id[0] = s_best;
    out_prob[0] = (total > 0.0f && isfinite(total)) ? (1.0f / total) : 0.0f;
  }
}

__global__ void GatherRowsKernel(const uint8_t* __restrict__ src,
                                 uint8_t* __restrict__ dst,
                                 const int32_t* __restrict__ pairs,
                                 uint64_t row_bytes) {
  const uint64_t dst_slot = static_cast<uint64_t>(pairs[2u * blockIdx.x]);
  const uint64_t src_row = static_cast<uint64_t>(pairs[2u * blockIdx.x + 1u]);
  const uint8_t* s = src + src_row * row_bytes;
  uint8_t* d = dst + dst_slot * row_bytes;
  if (((reinterpret_cast<uintptr_t>(s) | reinterpret_cast<uintptr_t>(d) |
        row_bytes) &
       3u) == 0u) {
    const uint32_t* s32 = reinterpret_cast<const uint32_t*>(s);
    uint32_t* d32 = reinterpret_cast<uint32_t*>(d);
    const uint64_t words = row_bytes >> 2;
    for (uint64_t i = threadIdx.x; i < words; i += kBlock) {
      d32[i] = s32[i];
    }
  } else {
    for (uint64_t i = threadIdx.x; i < row_bytes; i += kBlock) {
      d[i] = s[i];
    }
  }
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
                               uint32_t dim, bool add_to_dst) {
  const uint32_t t = blockIdx.y;
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= dim) return;
  float s = add_to_dst ? out[(uint64_t)t * dim + i] : 0.0f;
  const float* base = y + (uint64_t)t * k * dim + i;
  for (uint32_t j = 0; j < k; ++j) s += base[(uint64_t)j * dim];
  out[(uint64_t)t * dim + i] = s;
}

__global__ void SumSlotsAddF16Kernel(const _Float16* __restrict__ y_half,
                                     float* __restrict__ dst, uint32_t k,
                                     uint32_t dim) {
  const uint32_t t = blockIdx.y;
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= dim) return;
  float s = dst[(uint64_t)t * dim + i];
  const _Float16* base = y_half + (uint64_t)t * k * dim + i;
  for (uint32_t j = 0; j < k; ++j) s += static_cast<float>(base[(uint64_t)j * dim]);
  dst[(uint64_t)t * dim + i] = s;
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

__global__ void SwigluClampF16Kernel(const float* gate, const float* up,
                                     const float* route_w, _Float16* y,
                                     uint32_t dim, float limit) {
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
  y[at] = static_cast<_Float16>(v);
}

__global__ void CastF32ToF16Kernel(const float* __restrict__ src,
                                   _Float16* __restrict__ dst, uint64_t count) {
  for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; i < count;
       i += (uint64_t)gridDim.x * blockDim.x) {
    dst[i] = static_cast<_Float16>(src[i]);
  }
}

// Tiled FP32 GEMM C[n][m] = A[n][k] * B[m][k]^T (16x16x16 tiles).
__global__ void SgemmNtKernel(const float* __restrict__ a,
                              const float* __restrict__ b,
                              float* __restrict__ c, uint32_t n, uint32_t m,
                              uint32_t k) {
  constexpr uint32_t kT = 16;
  __shared__ float sa[kT][kT + 1];
  __shared__ float sb[kT][kT + 1];
  const uint32_t tx = threadIdx.x;
  const uint32_t ty = threadIdx.y;
  const uint32_t row = blockIdx.y * kT + ty;  // token [0..n)
  const uint32_t col = blockIdx.x * kT + tx;  // out dim [0..m)
  float acc = 0.0f;
  for (uint32_t kk = 0; kk < k; kk += kT) {
    sa[ty][tx] =
        (row < n && kk + tx < k) ? a[(uint64_t)row * k + kk + tx] : 0.0f;
    // Load B[blockIdx.x*kT + ty, kk + tx] coalesced into sb[ty][tx].
    const uint32_t brow = blockIdx.x * kT + ty;
    sb[ty][tx] =
        (brow < m && kk + tx < k) ? b[(uint64_t)brow * k + kk + tx] : 0.0f;
    __syncthreads();
#pragma unroll
    for (uint32_t p = 0; p < kT; ++p) {
      acc = fmaf(sa[ty][p], sb[tx][p], acc);
    }
    __syncthreads();
  }
  if (row < n && col < m) c[(uint64_t)row * m + col] = acc;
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

// High-occupancy vectorized float4 GEMV for F32 weights (k % 4 == 0).
// One block of 256 threads computes `RowsPerBlock` rows:
//   - RowsPerBlock = 1 (all 256 threads/row): optimal for small m (ssm_beta,
//     attn_gate, m = 32 -> 32 blocks across 32 CUs).
//   - RowsPerBlock = 4 (2 warps = 64 threads/row): optimal for medium/large m
//     (ffn_gate_inp, m = 512 -> 128 blocks across 40 CUs, ~210 GB/s).
template <uint32_t kRowsPerBlock, uint32_t kMaxCols>
__global__ void __launch_bounds__(kBlock)
    GemvF32Vec4Kernel(const float* __restrict__ w, const float* __restrict__ x,
                      float* __restrict__ y, uint32_t m, uint32_t k,
                      uint32_t n) {
  constexpr uint32_t kWarpsPerRow = (kBlock / 32) / kRowsPerBlock;
  constexpr uint32_t kThreadsPerRow = kWarpsPerRow * 32;
  const uint32_t local_row = threadIdx.x / kThreadsPerRow;
  const uint32_t tid_in_row = threadIdx.x % kThreadsPerRow;
  const uint32_t row = blockIdx.x * kRowsPerBlock + local_row;
  const uint32_t k4 = k / 4;

  float acc[kMaxCols] = {};
  if (row < m) {
    const float4* wr =
        reinterpret_cast<const float4*>(w + (uint64_t)row * k);
    for (uint32_t i = tid_in_row; i < k4; i += kThreadsPerRow) {
      const float4 wv = wr[i];
#pragma unroll
      for (uint32_t t = 0; t < kMaxCols; ++t) {
        if (kMaxCols == 1 || t < n) {
          const float4 xv =
              reinterpret_cast<const float4*>(x + (uint64_t)t * k)[i];
          acc[t] = fmaf(wv.x, xv.x, acc[t]);
          acc[t] = fmaf(wv.y, xv.y, acc[t]);
          acc[t] = fmaf(wv.z, xv.z, acc[t]);
          acc[t] = fmaf(wv.w, xv.w, acc[t]);
        }
      }
    }
  }

  __shared__ float smem[kRowsPerBlock][kWarpsPerRow][kMaxCols];
  const uint32_t lane = tid_in_row & 31u;
  const uint32_t sub_warp = tid_in_row >> 5u;
#pragma unroll
  for (uint32_t t = 0; t < kMaxCols; ++t) {
    if (kMaxCols == 1 || t < n) {
      const float s = WarpSum(acc[t]);
      if (lane == 0) smem[local_row][sub_warp][t] = s;
    }
  }
  __syncthreads();
  if (tid_in_row == 0 && row < m) {
#pragma unroll
    for (uint32_t t = 0; t < kMaxCols; ++t) {
      if (kMaxCols == 1 || t < n) {
        float sum = 0.0f;
#pragma unroll
        for (uint32_t sw = 0; sw < kWarpsPerRow; ++sw) {
          sum += smem[local_row][sw][t];
        }
        y[(uint64_t)t * m + row] = sum;
      }
    }
  }
}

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

// --------------------------------------------------------- Interleaved M-RoPE

// Ling-3.2 (BailingMoeV3VL, rope_interleave=True / SGLang is_neox_style=False):
// rotates adjacent channel pairs (2i, 2i+1) at inv_freq[i] = base^(-2i/n_rot).
// For 3D video_rope with mrope_section = [T=8, H=12, W=12] (n_rot = 64):
//   pairs 0..23 (H+W): even i -> H (pos_hw[2*t]), odd i -> W (pos_hw[2*t+1])
//   pairs 24..31 (T):  T (pos[t])
// For text tokens (pos_hw == nullptr), all pairs 0..31 use pos[t].
__device__ __forceinline__ void MropeInterleavePair(float* row, float* dst,
                                                    const int32_t* pos,
                                                    const int32_t* pos_hw,
                                                    uint32_t t, uint32_t i,
                                                    uint32_t n_rot,
                                                    float base) {
  int32_t p = pos[t];
  if (pos_hw != nullptr && i < 24) {
    p = pos_hw[2 * t + (i & 1u)];
  }
  const double theta =
      static_cast<double>(p) *
      pow(static_cast<double>(base),
          -2.0 * static_cast<double>(i) / static_cast<double>(n_rot));
  const float s = static_cast<float>(sin(theta));
  const float c = static_cast<float>(cos(theta));
  const uint32_t idx0 = 2u * i;
  const uint32_t idx1 = idx0 + 1u;
  const float x0 = row[idx0];
  const float x1 = row[idx1];
  const float y0 = x0 * c - x1 * s;
  const float y1 = x0 * s + x1 * c;
  row[idx0] = y0;
  row[idx1] = y1;
  if (dst) {
    dst[idx0] = y0;
    dst[idx1] = y1;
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
  MropeInterleavePair(row, d, pos, pos_hw, t, i, n_rot, base);
}

__global__ void __launch_bounds__(kBlock)
    MlaKvPrepStoreKernel(float* kva, const float* kv_norm, uint16_t* cache,
                         uint32_t ring, const int32_t* kv_pos,
                         const int32_t* rope_t, const int32_t* pos_hw,
                         uint32_t kv_lora, uint32_t n_rot, float base,
                         float eps) {
  __shared__ float scratch[32];
  const uint32_t t = blockIdx.x;
  const uint32_t dk = kv_lora + n_rot;
  float* row = kva + (uint64_t)t * dk;
  RmsNormRow(row, kv_norm, row, kv_lora, eps, scratch);
  const int32_t* t_pos = rope_t != nullptr ? rope_t : kv_pos;
  for (uint32_t i = threadIdx.x; i < n_rot / 2; i += blockDim.x) {
    MropeInterleavePair(row + kv_lora, nullptr, t_pos, pos_hw, t, i, n_rot,
                        base);
  }
  __syncthreads();
  const uint32_t slot = (uint32_t)kv_pos[t] % ring;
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
constexpr uint32_t kAttnChunk = 32, kAttnSplits = 40;
constexpr uint32_t kAttnBatchHeads = 32, kAttnBatchTile = 8;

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

// Batched split-K MLA attention for all 32 heads x N decode/verify tokens
// (N = 1..4) in a single 1024-thread block (1 warp per head). Loads each
// 8-row KV tile cooperatively into LDS once so all 32 heads x N tokens share
// a single DRAM pass over the latent KV cache (6x KV traffic reduction for
// MTP K=2 N=3 verify, 2x for N=1 decode).
template <uint32_t N>
__global__ void __launch_bounds__(32 * kAttnBatchHeads, 1)
    MlaSplitBatchedKernel(const float* __restrict__ q,
                          const _Float16* __restrict__ cache, uint32_t ring,
                          const int32_t* __restrict__ pos, float scale,
                          float* __restrict__ work) {
  __shared__ __attribute__((aligned(16)))
      _Float16 s_kv[kAttnBatchTile][kAttnDk];

  const uint32_t split = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t h = tid >> 5u;

  uint32_t p_tok[N];
  uint32_t max_keys = 0;
#pragma unroll
  for (uint32_t t = 0; t < N; ++t) {
    p_tok[t] = (uint32_t)pos[t];
    max_keys = max(max_keys, p_tok[t] + 1u);
  }
  const uint32_t chunks = (max_keys + kAttnChunk - 1u) / kAttnChunk;
  const uint32_t splits = min(kAttnSplits, chunks);
  if (split >= splits) return;
  const uint32_t c_per = (chunks + splits - 1u) / splits;
  const uint32_t k_lo = split * c_per * kAttnChunk;
  const uint32_t k_hi = min(max_keys, (split + 1u) * c_per * kAttnChunk);

  float4 qv[N][4];
  float2 qr[N];
#pragma unroll
  for (uint32_t t = 0; t < N; ++t) {
    const float* qh = q + ((uint64_t)t * kAttnBatchHeads + h) * kAttnDk;
#pragma unroll
    for (uint32_t s = 0; s < 4; ++s) {
      qv[t][s] = *reinterpret_cast<const float4*>(qh + s * 128u + lane * 4u);
    }
    qr[t] = *reinterpret_cast<const float2*>(qh + kAttnDv + lane * 2u);
  }

  float m[N];
  float d[N];
  float4 acc[N][4];
#pragma unroll
  for (uint32_t t = 0; t < N; ++t) {
    m[t] = -INFINITY;
    d[t] = 0.0f;
#pragma unroll
    for (uint32_t s = 0; s < 4; ++s) acc[t][s] = float4{0, 0, 0, 0};
  }

  constexpr uint32_t kRowU4 = kAttnDk / 8u;  // 72 uint4s per 576-half row
  for (uint32_t kp0 = k_lo; kp0 < k_hi; kp0 += kAttnBatchTile) {
    __syncthreads();
    if (tid < kAttnBatchTile * kRowU4) {
      const uint32_t r = tid / kRowU4;
      const uint32_t c = tid - r * kRowU4;
      const uint32_t kp = kp0 + r;
      if (kp < k_hi) {
        *reinterpret_cast<uint4*>(&s_kv[r][c * 8u]) =
            *reinterpret_cast<const uint4*>(
                cache + (uint64_t)(kp % ring) * kAttnDk + c * 8u);
      }
    }
    __syncthreads();
    const uint32_t rows = min(kAttnBatchTile, k_hi - kp0);
    for (uint32_t r = 0; r < rows; ++r) {
      const uint32_t kp = kp0 + r;
      const _Float16* kr = s_kv[r];
      float4 kv[4];
#pragma unroll
      for (uint32_t s = 0; s < 4; ++s) {
        kv[s] = LoadHalf4(kr + s * 128u + lane * 4u);
      }
      const float k0 = (float)kr[kAttnDv + lane * 2u];
      const float k1 = (float)kr[kAttnDv + lane * 2u + 1u];
#pragma unroll
      for (uint32_t t = 0; t < N; ++t) {
        if (kp > p_tok[t]) continue;
        float dot = qr[t].x * k0 + qr[t].y * k1;
#pragma unroll
        for (uint32_t s = 0; s < 4; ++s) {
          dot += qv[t][s].x * kv[s].x + qv[t][s].y * kv[s].y +
                 qv[t][s].z * kv[s].z + qv[t][s].w * kv[s].w;
        }
        dot = WarpSum(dot) * scale;
        const float m_new = fmaxf(m[t], dot);
        const float alpha = m[t] == -INFINITY ? 0.0f : __expf(m[t] - m_new);
        const float p = __expf(dot - m_new);
        d[t] = d[t] * alpha + p;
        m[t] = m_new;
#pragma unroll
        for (uint32_t s = 0; s < 4; ++s) {
          acc[t][s].x = fmaf(acc[t][s].x, alpha, p * kv[s].x);
          acc[t][s].y = fmaf(acc[t][s].y, alpha, p * kv[s].y);
          acc[t][s].z = fmaf(acc[t][s].z, alpha, p * kv[s].z);
          acc[t][s].w = fmaf(acc[t][s].w, alpha, p * kv[s].w);
        }
      }
    }
  }

  const uint64_t row_stride = kAttnDv + 2;
#pragma unroll
  for (uint32_t t = 0; t < N; ++t) {
    float* dst =
        work + (((uint64_t)t * kAttnBatchHeads + h) * kAttnSplits + split) *
                   row_stride;
#pragma unroll
    for (uint32_t s = 0; s < 4; ++s) {
      *reinterpret_cast<float4*>(dst + s * 128u + lane * 4u) = acc[t][s];
    }
    if (lane == 0) {
      dst[kAttnDv] = m[t];
      dst[kAttnDv + 1] = d[t];
    }
  }
}

__global__ void MlaCombineKernel(const float* __restrict__ work,
                                 const int32_t* __restrict__ pos,
                                 float* __restrict__ out, uint32_t heads,
                                 uint32_t batch_n) {
  const uint32_t h = blockIdx.x;
  const uint32_t t = blockIdx.y;
  uint32_t n_keys = (uint32_t)pos[t] + 1;
  if (batch_n > 0) {
    n_keys = 0;
    for (uint32_t j = 0; j < batch_n; ++j) {
      n_keys = max(n_keys, (uint32_t)pos[j] + 1u);
    }
  }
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

  // Parallel top_k selection across all 256 threads (warp + block argmax).
  __shared__ float s_wval[8];
  __shared__ int32_t s_widx[8];
  __shared__ int32_t s_chosen_id[32];
  __shared__ float s_chosen_p[32];

  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t warp = threadIdx.x >> 5u;

  for (uint32_t k = 0; k < top_k; ++k) {
    float best_v = -INFINITY;
    int32_t best_i = (int32_t)n_experts;
    for (uint32_t e = threadIdx.x; e < n_experts; e += blockDim.x) {
      const float v = s_sel[e];
      if (v > best_v || (v == best_v && (int32_t)e < best_i)) {
        best_v = v;
        best_i = (int32_t)e;
      }
    }
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor(best_v, off);
      const int32_t oi = __shfl_xor(best_i, off);
      if (ov > best_v || (ov == best_v && oi < best_i)) {
        best_v = ov;
        best_i = oi;
      }
    }
    if (lane == 0) {
      s_wval[warp] = best_v;
      s_widx[warp] = best_i;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      float bv = s_wval[0];
      int32_t bi = s_widx[0];
      for (uint32_t w = 1; w < 8; ++w) {
        if (s_wval[w] > bv || (s_wval[w] == bv && s_widx[w] < bi)) {
          bv = s_wval[w];
          bi = s_widx[w];
        }
      }
      if (bi >= (int32_t)n_experts) bi = 0;
      s_sel[bi] = -INFINITY;
      s_chosen_id[k] = bi;
      s_chosen_p[k] = s_prob[bi];
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    int32_t* out_id = ids + (uint64_t)t * top_k;
    float* out_w = weights + (uint64_t)t * top_k;
    float sum = 0.0f;
    for (uint32_t k = 0; k < top_k; ++k) sum += s_chosen_p[k];
    const float denom = norm ? fmaxf(sum, 6.103515625e-5f) : 1.0f;
    const float mul = scale / denom;
    for (uint32_t k = 0; k < top_k; ++k) {
      out_id[k] = s_chosen_id[k];
      out_w[k] = s_chosen_p[k] * mul;
    }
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

extern "C" int ling32_rms_norm_concat2(const float* e, const float* enorm,
                                       const float* h, const float* hnorm,
                                       float* out, uint32_t rows, uint32_t dim,
                                       float eps, hipStream_t stream) {
  if (rows == 0) return 0;
  RmsNormConcat2Kernel<<<rows, kBlock, 0, stream>>>(e, enorm, h, hnorm, out,
                                                    dim, eps);
  return Status();
}

extern "C" int ling32_argmax(const float* logits, uint32_t rows, uint32_t dim,
                             int32_t* out_ids, hipStream_t stream) {
  if (rows == 0 || dim == 0) return 0;
  ArgmaxKernel<<<rows, kBlock, 0, stream>>>(logits, dim, out_ids);
  return Status();
}

extern "C" int ling32_top1_prob(const float* logits, uint32_t dim,
                                int32_t* out_id, float* out_prob,
                                hipStream_t stream) {
  if (dim == 0) return 0;
  Top1ProbKernel<<<1, kBlock, 0, stream>>>(logits, dim, out_id, out_prob);
  return Status();
}

extern "C" int ling32_gather_rows(const void* src, void* dst,
                                  const int32_t* pairs, uint32_t n_pairs,
                                  uint64_t row_bytes, hipStream_t stream) {
  if (n_pairs == 0 || row_bytes == 0) return 0;
  GatherRowsKernel<<<n_pairs, kBlock, 0, stream>>>(
      static_cast<const uint8_t*>(src), static_cast<uint8_t*>(dst), pairs,
      row_bytes);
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
  SumSlotsKernel<<<grid, kBlock, 0, stream>>>(y, out, k, dim, false);
  return Status();
}

extern "C" int ling32_sum_slots_add(const float* y, float* dst, uint32_t n,
                                    uint32_t k, uint32_t dim,
                                    hipStream_t stream) {
  if (n == 0) return 0;
  const dim3 grid((dim + kBlock - 1) / kBlock, n);
  SumSlotsKernel<<<grid, kBlock, 0, stream>>>(y, dst, k, dim, true);
  return Status();
}

extern "C" int ling32_sum_slots_add_f16(const uint16_t* y_half, float* dst,
                                        uint32_t n, uint32_t k, uint32_t dim,
                                        hipStream_t stream) {
  if (n == 0) return 0;
  const dim3 grid((dim + kBlock - 1) / kBlock, n);
  SumSlotsAddF16Kernel<<<grid, kBlock, 0, stream>>>(
      reinterpret_cast<const _Float16*>(y_half), dst, k, dim);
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

extern "C" int ling32_swiglu_clamp_f16(const float* gate, const float* up,
                                       const float* route_w, uint16_t* y_half,
                                       uint32_t rows, uint32_t dim, float limit,
                                       hipStream_t stream) {
  if (rows == 0) return 0;
  const dim3 grid((dim + kBlock - 1) / kBlock, rows);
  SwigluClampF16Kernel<<<grid, kBlock, 0, stream>>>(
      gate, up, route_w, reinterpret_cast<_Float16*>(y_half), dim, limit);
  return Status();
}

extern "C" int ling32_cast_f32_to_f16(const float* src, uint16_t* dst,
                                      uint64_t count, hipStream_t stream) {
  if (count == 0) return 0;
  const uint32_t blocks = static_cast<uint32_t>(
      std::min<uint64_t>((count + kBlock - 1) / kBlock, 65535));
  CastF32ToF16Kernel<<<blocks, kBlock, 0, stream>>>(
      src, reinterpret_cast<_Float16*>(dst), count);
  return Status();
}

extern "C" int ling32_sgemm_nt(const float* a, const float* b, float* c,
                               uint32_t n, uint32_t m, uint32_t k,
                               hipStream_t stream) {
  if (n == 0 || m == 0 || k == 0) return 0;
  const dim3 block(16, 16);
  const dim3 grid((m + 15) / 16, (n + 15) / 16);
  SgemmNtKernel<<<grid, block, 0, stream>>>(a, b, c, n, m, k);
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
  if (n == 0 || m == 0 || k == 0 || n > kMaxTok) return 1;
  if (type == LING32_TYPE_F32 && (k & 3u) == 0) {
    const float* wf = static_cast<const float*>(w);
    if (m <= 64) {
      if (n == 1) {
        GemvF32Vec4Kernel<1, 1><<<m, kBlock, 0, stream>>>(wf, x, y, m, k, n);
      } else if (n <= 4) {
        GemvF32Vec4Kernel<1, 4><<<m, kBlock, 0, stream>>>(wf, x, y, m, k, n);
      } else {
        GemvF32Vec4Kernel<1, kMaxTok><<<m, kBlock, 0, stream>>>(wf, x, y, m, k, n);
      }
    } else {
      const uint32_t blocks = (m + 3) / 4;
      if (n == 1) {
        GemvF32Vec4Kernel<4, 1><<<blocks, kBlock, 0, stream>>>(wf, x, y, m, k, n);
      } else if (n <= 4) {
        GemvF32Vec4Kernel<4, 4><<<blocks, kBlock, 0, stream>>>(wf, x, y, m, k, n);
      } else {
        GemvF32Vec4Kernel<4, kMaxTok><<<blocks, kBlock, 0, stream>>>(wf, x, y, m, k, n);
      }
    }
    return Status();
  }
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
                                        const int32_t* kv_pos,
                                        const int32_t* rope_t,
                                        const int32_t* pos_hw, uint32_t n,
                                        uint32_t kv_lora, uint32_t n_rot,
                                        float base, float eps,
                                        hipStream_t stream) {
  if (n == 0) return 0;
  MlaKvPrepStoreKernel<<<n, kBlock, 0, stream>>>(
      kva, kv_norm, cache, ring, kv_pos, rope_t, pos_hw, kv_lora, n_rot, base,
      eps);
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
  const auto* cache16 = reinterpret_cast<const _Float16*>(cache);
  uint32_t combine_batch_n = 0;
  if (heads == kAttnBatchHeads && n >= 1 && n <= 4) {
    combine_batch_n = n;
    const dim3 grid_b(kAttnSplits, 1, 1);
    const uint32_t threads_b = 32 * kAttnBatchHeads;
    switch (n) {
      case 1:
        MlaSplitBatchedKernel<1>
            <<<grid_b, threads_b, 0, stream>>>(q, cache16, ring, pos, scale,
                                               work);
        break;
      case 2:
        MlaSplitBatchedKernel<2>
            <<<grid_b, threads_b, 0, stream>>>(q, cache16, ring, pos, scale,
                                               work);
        break;
      case 3:
        MlaSplitBatchedKernel<3>
            <<<grid_b, threads_b, 0, stream>>>(q, cache16, ring, pos, scale,
                                               work);
        break;
      case 4:
        MlaSplitBatchedKernel<4>
            <<<grid_b, threads_b, 0, stream>>>(q, cache16, ring, pos, scale,
                                               work);
        break;
    }
  } else {
    const dim3 grid_split(kAttnSplits, heads / kAttnHeadsPerBlock, n);
    MlaSplitKernel<<<grid_split, 32 * kAttnWarps, 0, stream>>>(
        q, cache16, ring, pos, scale, work, heads, n);
  }
  if (Status() != 0) return 1;
  const dim3 grid_comb(heads, n);
  MlaCombineKernel<<<grid_comb, kBlock, 0, stream>>>(work, pos, out, heads,
                                                     combine_batch_n);
  return Status();
}

namespace {

__device__ __forceinline__ float ReadKvbElem(int type, const void* base,
                                             uint64_t row_idx, uint32_t col_idx,
                                             uint32_t row_len) {
  if (type == LING32_TYPE_Q8_0) {
    const BlockQ8_0& blk =
        static_cast<const BlockQ8_0*>(base)[row_idx * (row_len >> 5u) +
                                            (col_idx >> 5u)];
    return __half2float(blk.d) * static_cast<float>(blk.qs[col_idx & 31u]);
  }
  if (type == LING32_TYPE_Q4_0) {
    const BlockQ4_0& blk =
        static_cast<const BlockQ4_0*>(base)[row_idx * (row_len >> 5u) +
                                            (col_idx >> 5u)];
    const uint32_t sub = col_idx & 31u;
    const uint8_t byte = blk.qs[sub & 15u];
    const int q =
        (sub < 16u) ? static_cast<int>(byte & 0x0Fu) : static_cast<int>(byte >> 4u);
    return __half2float(blk.d) * static_cast<float>(q - 8);
  }
  if (type == LING32_TYPE_F16) {
    return __half2float(
        static_cast<const __half*>(base)[row_idx * row_len + col_idx]);
  }
  if (type == LING32_TYPE_BF16) {
    const uint32_t u = static_cast<uint32_t>(
                           static_cast<const uint16_t*>(base)[row_idx * row_len +
                                                              col_idx])
                       << 16u;
    return __builtin_bit_cast(float, u);
  }
  return static_cast<const float*>(base)[row_idx * row_len + col_idx];
}

// Dequantize wk_b [32][512][128] transposed per head -> wk_b_f16 [4096][512]
// and wv_b [32][128][512] -> wv_b_f16 [4096][512] for Q8_0/Q4_0/F16/BF16/F32.
__global__ void MlaBuildKvbF16Kernel(int wk_type,
                                     const void* __restrict__ wk_b,
                                     int wv_type,
                                     const void* __restrict__ wv_b,
                                     _Float16* __restrict__ wk_f16,
                                     _Float16* __restrict__ wv_f16) {
  const uint64_t total = 32ull * 128ull * 512ull;
  for (uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
       idx < total; idx += (uint64_t)gridDim.x * blockDim.x) {
    const uint32_t r = static_cast<uint32_t>(idx & 511u);  // kv_lora 0..511
    const uint32_t hd = static_cast<uint32_t>(idx >> 9u);  // 0..4095
    const uint32_t h = hd >> 7u;                           // 0..31
    const uint32_t d = hd & 127u;                          // 0..127
    // wk_b[h][r][d] (row_len = 128)
    wk_f16[idx] = static_cast<_Float16>(
        ReadKvbElem(wk_type, wk_b, (uint64_t)h * 512u + r, d, 128u));
    // wv_b[h][d][r] (row_len = 512)
    wv_f16[idx] =
        static_cast<_Float16>(ReadKvbElem(wv_type, wv_b, hd, r, 512u));
  }
}

// Pack K_nope [kv_rows][32][128] F16 + cache[kv_start + r][512..575] F16 ->
// K16 [kv_rows][32][192] F16 (each group is 8 halves = uint4).
__global__ void MlaPackK16Kernel(const _Float16* __restrict__ kn16,
                                 const _Float16* __restrict__ cache,
                                 uint32_t kv_start, uint32_t kv_rows,
                                 _Float16* __restrict__ k16) {
  const uint64_t total_g = (uint64_t)kv_rows * 32u * 24u;  // 192 / 8 = 24
  for (uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
       idx < total_g; idx += (uint64_t)gridDim.x * blockDim.x) {
    const uint32_t g = static_cast<uint32_t>(idx % 24u);
    const uint64_t rh = idx / 24u;
    const uint32_t h = static_cast<uint32_t>(rh & 31u);
    const uint32_t r = static_cast<uint32_t>(rh >> 5u);
    uint4 v;
    if (g < 16u) {
      v = *reinterpret_cast<const uint4*>(
          kn16 + ((uint64_t)r * 32u + h) * 128u + g * 8u);
    } else {
      v = *reinterpret_cast<const uint4*>(
          cache + (uint64_t)(kv_start + r) * 576u + 512u + (g - 16u) * 8u);
    }
    *reinterpret_cast<uint4*>(k16 + ((uint64_t)r * 32u + h) * 192u + g * 8u) =
        v;
  }
}

using MlaHalf16 =
    __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using MlaFloat8 = __attribute__((__vector_size__(8 * sizeof(float)))) float;

// Causal FP16 WMMA Flash-MLA prefill kernel (heads=32, d_qk=192, d_v=128).
// Uses 8 waves (256 threads = 4 wave_q x 2 wave_d) in <32 KB LDS: each wave_d
// holds half of Q (96 dims = 6 MlaHalf16) and half of O (64 dims = 4 MlaFloat8)
// completely in VGPRs with zero register spills.
__launch_bounds__(256) __global__
    void MlaPrefillWmmaKernel(const _Float16* __restrict__ q16,
                              const _Float16* __restrict__ k16,
                              const _Float16* __restrict__ v16,
                              float* __restrict__ out,
                              float* __restrict__ m_state,
                              float* __restrict__ l_state, uint32_t n,
                              uint32_t pos0, uint32_t kv_start,
                              uint32_t kv_rows, float scale, int merge_in,
                              int normalize_out) {
  constexpr int kWQ = 64;
  constexpr int kWK = 32;
  constexpr int kKS = 200;
  constexpr int kVS = 40;
  constexpr int kPS = 40;
  __shared__ union {
    alignas(16) _Float16 Ks[kWK][kKS];
    alignas(16) float S_red[4][2][16][32];
  } sh;
  __shared__ __attribute__((aligned(16))) _Float16 Vt[128][kVS];
  __shared__ __attribute__((aligned(16))) _Float16 Ps[4][16][kPS];

  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int col = lane & 15;
  const int half_id = lane >> 4;
  const int wave_q = wave >> 1;
  const int wave_d = wave & 1;
  const uint32_t h = blockIdx.y;
  const uint32_t q0 = blockIdx.x * kWQ;
  const uint32_t wq0 = q0 + static_cast<uint32_t>(wave_q * 16);

  MlaHalf16 qa[6];
  {
    const uint32_t t = wq0 + static_cast<uint32_t>(col);
    const int d_off = wave_d * 96;
#pragma unroll
    for (int ks = 0; ks < 6; ++ks) {
      if (t < n) {
        qa[ks] = *reinterpret_cast<const MlaHalf16*>(
            q16 + ((uint64_t)t * 32u + h) * 192u + d_off + ks * 16);
      } else {
        qa[ks] = MlaHalf16{};
      }
    }
  }

  MlaFloat8 o[4];
  float m[8];
  float lsum[8];
  const int d_base_v = wave_d * 64;
  if (merge_in) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const uint32_t t = wq0 + static_cast<uint32_t>(2 * i + half_id);
      if (t < n) {
        m[i] = m_state[(uint64_t)t * 32u + h];
        lsum[i] = (col == 0) ? l_state[(uint64_t)t * 32u + h] : 0.0f;
      } else {
        m[i] = -INFINITY;
        lsum[i] = 0.0f;
      }
    }
#pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const uint32_t t = wq0 + static_cast<uint32_t>(2 * i + half_id);
        o[dt][i] =
            (t < n) ? out[((uint64_t)t * 32u + h) * 128u + d_base_v + dt * 16 +
                          col]
                    : 0.0f;
      }
    }
  } else {
#pragma unroll
    for (int dt = 0; dt < 4; ++dt) o[dt] = MlaFloat8{};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      m[i] = -INFINITY;
      lsum[i] = 0.0f;
    }
  }

  const uint32_t last_q = (q0 + kWQ < n ? q0 + kWQ : n) - 1;
  const uint32_t max_gk = pos0 + last_q + 1;
  const uint32_t key_end =
      max_gk > kv_start
          ? (max_gk - kv_start < kv_rows ? max_gk - kv_start : kv_rows)
          : 0u;

  for (uint32_t k0 = 0; k0 < key_end; k0 += kWK) {
    __syncthreads();
    for (int idx = tid; idx < kWK * 24; idx += 256) {
      const int r = idx / 24;
      const int c8 = idx % 24;
      const uint32_t s = k0 + static_cast<uint32_t>(r);
      uint4 val = make_uint4(0, 0, 0, 0);
      if (s < key_end) {
        val = *reinterpret_cast<const uint4*>(
            k16 + ((uint64_t)s * 32u + h) * 192u + c8 * 8u);
      }
      *reinterpret_cast<uint4*>(&sh.Ks[r][c8 * 8]) = val;
    }
    for (int idx = tid; idx < kWK * 16; idx += 256) {
      const int r = idx >> 4;
      const int c8 = idx & 15;
      const uint32_t s = k0 + static_cast<uint32_t>(r);
      uint4 val = make_uint4(0, 0, 0, 0);
      if (s < key_end) {
        val = *reinterpret_cast<const uint4*>(
            v16 + ((uint64_t)s * 32u + h) * 128u + c8 * 8u);
      }
      const _Float16* hv = reinterpret_cast<const _Float16*>(&val);
#pragma unroll
      for (int j = 0; j < 8; ++j) Vt[c8 * 8 + j][r] = hv[j];
    }
    __syncthreads();

    MlaFloat8 sc0 = MlaFloat8{};
    MlaFloat8 sc1 = MlaFloat8{};
    const int d_off = wave_d * 96;
#pragma unroll
    for (int ks = 0; ks < 6; ++ks) {
      const MlaHalf16 b0 =
          *reinterpret_cast<const MlaHalf16*>(&sh.Ks[col][d_off + ks * 16]);
      const MlaHalf16 b1 =
          *reinterpret_cast<const MlaHalf16*>(&sh.Ks[16 + col][d_off + ks * 16]);
      sc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qa[ks], b0, sc0);
      sc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qa[ks], b1, sc1);
    }

    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int r = 2 * i + half_id;
      sh.S_red[wave_q][wave_d][r][col] = sc0[i];
      sh.S_red[wave_q][wave_d][r][16 + col] = sc1[i];
    }
    __syncthreads();

    float corr[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int r = 2 * i + half_id;
      const uint32_t t = wq0 + static_cast<uint32_t>(r);
      float v0 =
          (sh.S_red[wave_q][0][r][col] + sh.S_red[wave_q][1][r][col]) * scale;
      float v1 = (sh.S_red[wave_q][0][r][16 + col] +
                  sh.S_red[wave_q][1][r][16 + col]) *
                 scale;
      const uint32_t s0 = k0 + static_cast<uint32_t>(col);
      const uint32_t s1 = k0 + 16u + static_cast<uint32_t>(col);
      const bool ok_row = t < n;
      if (!(ok_row && s0 < key_end && (kv_start + s0) <= pos0 + t))
        v0 = -INFINITY;
      if (!(ok_row && s1 < key_end && (kv_start + s1) <= pos0 + t))
        v1 = -INFINITY;
      float mx = fmaxf(v0, v1);
#pragma unroll
      for (int off = 8; off > 0; off >>= 1)
        mx = fmaxf(mx, __shfl_xor(mx, off, 16));
      const float mn = fmaxf(m[i], mx);
      corr[i] = (mn == -INFINITY)
                    ? 1.0f
                    : (m[i] == -INFINITY ? 0.0f : __expf(m[i] - mn));
      const float p0 = (v0 == -INFINITY) ? 0.0f : __expf(v0 - mn);
      const float p1 = (v1 == -INFINITY) ? 0.0f : __expf(v1 - mn);
      lsum[i] = lsum[i] * corr[i] + p0 + p1;
      m[i] = mn;
      if (wave_d == 0) {
        Ps[wave_q][r][col] = static_cast<_Float16>(p0);
        Ps[wave_q][r][16 + col] = static_cast<_Float16>(p1);
      }
    }
#pragma unroll
    for (int dt = 0; dt < 4; ++dt)
#pragma unroll
      for (int i = 0; i < 8; ++i) o[dt][i] *= corr[i];
    __syncthreads();

    MlaHalf16 pa[2];
#pragma unroll
    for (int ks = 0; ks < 2; ++ks)
      pa[ks] = *reinterpret_cast<const MlaHalf16*>(&Ps[wave_q][col][ks * 16]);
#pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const MlaHalf16 b = *reinterpret_cast<const MlaHalf16*>(
            &Vt[d_base_v + dt * 16 + col][ks * 16]);
        o[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa[ks], b, o[dt]);
      }
    }
  }

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float l = lsum[i];
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) l += __shfl_xor(l, off, 16);
    const uint32_t t = wq0 + static_cast<uint32_t>(2 * i + half_id);
    if (t >= n) continue;
    if (normalize_out) {
      const float inv = l > 0.0f ? 1.0f / l : 0.0f;
#pragma unroll
      for (int dt = 0; dt < 4; ++dt) {
        out[((uint64_t)t * 32u + h) * 128u + d_base_v + dt * 16 + col] =
            o[dt][i] * inv;
      }
    } else {
      if (wave_d == 0 && col == 0) {
        m_state[(uint64_t)t * 32u + h] = m[i];
        l_state[(uint64_t)t * 32u + h] = l;
      }
#pragma unroll
      for (int dt = 0; dt < 4; ++dt) {
        out[((uint64_t)t * 32u + h) * 128u + d_base_v + dt * 16 + col] =
            o[dt][i];
      }
    }
  }
}

// ------------------------------------------------ Absorbed WMMA MLA Attention

constexpr uint32_t kAbsWmmaKvTile = 16;
constexpr uint32_t kAbsWmmaMinKeysPerSplit = 64;

template <int kQTiles, bool kUnionSRed>
struct MlaAbsShmem;

template <int kQTiles>
struct MlaAbsShmem<kQTiles, false> {
  alignas(16) _Float16 Ks[kAbsWmmaKvTile][584];
  alignas(16) float S_red[kQTiles][4][16][16];
};

template <int kQTiles>
struct MlaAbsShmem<kQTiles, true> {
  union {
    alignas(16) _Float16 Ks[kAbsWmmaKvTile][584];
    alignas(16) float S_red[kQTiles][4][16][16];
  };
};

// Split-K FP16 WMMA absorbed MLA attention over binary16 latent cache
// (heads = 32, dk = 576, dv = 512, causal, no sinks).
// Block handles kWaveQ * kQPerWave * 16 queries using kWaveQ * 4 waves:
//   wave_q in [0, kWaveQ), wave_d in [0, 4).
// Each wave_d handles 144 dims (9 WMMA steps) of Q@K^T and 128 dims (8 WMMA
// tiles) of P@V, so all 32 heads x tokens share one DRAM pass over cache.
// For n=3 MTP verify, kWaveQ=3, kQPerWave=2 uses 12 waves (384 threads) so
// 2 workgroups fit per WGP (all 40 CUs active) while handling all 96 queries
// in a single DRAM pass!
template <int kWaveQ, int kQPerWave, bool kCacheQInRegs, bool kUnionSRed>
__launch_bounds__(kWaveQ * 4 * 32, 1) __global__
    void MlaAbsorbedWmmaSplitKernel(const _Float16* __restrict__ q16,
                                    const _Float16* __restrict__ cache,
                                    uint32_t ring,
                                    const int32_t* __restrict__ pos,
                                    float scale, float* __restrict__ out,
                                    float* __restrict__ work, uint32_t n,
                                    uint32_t splits) {
  constexpr int kQTiles = kWaveQ * kQPerWave;
  static_assert((kQTiles & 1) == 0, "kQTiles must be even (32 heads/token)");
  constexpr int kThreads = kWaveQ * 4 * 32;
  constexpr int kWK = kAbsWmmaKvTile;
  constexpr int kVS = 24;
  constexpr int kPS = 24;

  __shared__ MlaAbsShmem<kQTiles, kUnionSRed> sh;
  __shared__ __attribute__((aligned(16))) _Float16 Vt[512][kVS];
  __shared__ __attribute__((aligned(16))) _Float16 Ps[kQTiles][16][kPS];

  const uint32_t split = blockIdx.x;
  const uint32_t q_blk = blockIdx.y;
  const uint32_t q_base = q_blk * (kQTiles * 16u);
  const uint32_t total_q = n * 32u;

  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int col = lane & 15;
  const int half_id = lane >> 4;
  const int wave_q = wave >> 2;
  const int wave_d = wave & 3;

  // Bound this block's KV scan by the max position of its tokens.
  const uint32_t t_lo = q_base >> 5u;
  const uint32_t t_hi = min(n, t_lo + static_cast<uint32_t>(kQTiles >> 1));
  uint32_t block_max_keys = 0;
  for (uint32_t t = t_lo; t < t_hi; ++t) {
    block_max_keys = max(block_max_keys, static_cast<uint32_t>(pos[t]) + 1u);
  }
  const uint32_t tiles = (block_max_keys + kWK - 1u) / kWK;
  const uint32_t t_per = (tiles + splits - 1u) / splits;
  const uint32_t k_lo = split * t_per * kWK;
  const uint32_t k_hi = min(block_max_keys, (split + 1u) * t_per * kWK);
  const bool wraps = (k_hi > ring);

  // Per-qt token metadata and query row pointers.
  bool tok_ok[kQPerWave];
  uint32_t p_tok[kQPerWave];
  const _Float16* q_row_ptr[kQPerWave];
#pragma unroll
  for (int qp = 0; qp < kQPerWave; ++qp) {
    const int qt = wave_q * kQPerWave + qp;
    const uint32_t tok = (q_base >> 5u) + static_cast<uint32_t>(qt >> 1);
    tok_ok[qp] = (tok < n);
    p_tok[qp] = tok_ok[qp] ? static_cast<uint32_t>(pos[tok]) : 0u;
    const uint32_t q_load_row = q_base + static_cast<uint32_t>(qt * 16 + col);
    q_row_ptr[qp] =
        (q_load_row < total_q)
            ? (q16 + static_cast<uint64_t>(q_load_row) * kAttnDk +
               static_cast<uint32_t>(wave_d * 144))
            : nullptr;
  }

  MlaHalf16 qa_reg[kCacheQInRegs ? 9 : 1];
  if constexpr (kCacheQInRegs) {
    static_assert(kQPerWave == 1, "kCacheQInRegs requires kQPerWave == 1");
#pragma unroll
    for (int ks = 0; ks < 9; ++ks) {
      if (q_row_ptr[0] != nullptr) {
        qa_reg[ks] =
            *reinterpret_cast<const MlaHalf16*>(q_row_ptr[0] + ks * 16);
      } else {
        qa_reg[ks] = MlaHalf16{};
      }
    }
  }

  MlaFloat8 o[kQPerWave][8];
  float m[kQPerWave][8];
  float lsum[kQPerWave][8];
#pragma unroll
  for (int qp = 0; qp < kQPerWave; ++qp) {
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) o[qp][dt] = MlaFloat8{};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      m[qp][i] = -INFINITY;
      lsum[qp][i] = 0.0f;
    }
  }

  constexpr int kRowU4 = kAttnDk / 8;  // 72 uint4s per 576-half row
  constexpr int kTotalU4 = kWK * kRowU4;

  for (uint32_t k0 = k_lo; k0 < k_hi; k0 += kWK) {
    __syncthreads();
    for (int idx = tid; idx < kTotalU4; idx += kThreads) {
      const int r = idx / kRowU4;
      const int c8 = idx - r * kRowU4;
      const uint32_t kp = k0 + static_cast<uint32_t>(r);
      uint4 val = make_uint4(0, 0, 0, 0);
      if (kp < k_hi) {
        const uint32_t slot = wraps ? (kp % ring) : kp;
        val = *reinterpret_cast<const uint4*>(
            cache + static_cast<uint64_t>(slot) * kAttnDk + c8 * 8u);
      }
      *reinterpret_cast<uint4*>(&sh.Ks[r][c8 * 8]) = val;
      if (c8 < 64) {
        const _Float16* hv = reinterpret_cast<const _Float16*>(&val);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          Vt[c8 * 8 + j][r] = hv[j];
        }
      }
    }
    __syncthreads();

    // Phase A: S_part = Q @ K^T over wave_d's 144-dim slice (9 WMMAs per qp).
    MlaFloat8 s_part[kQPerWave];
#pragma unroll
    for (int qp = 0; qp < kQPerWave; ++qp) s_part[qp] = MlaFloat8{};
    const int d_off_k = wave_d * 144;
#pragma unroll
    for (int ks = 0; ks < 9; ++ks) {
      const MlaHalf16 kb =
          *reinterpret_cast<const MlaHalf16*>(&sh.Ks[col][d_off_k + ks * 16]);
#pragma unroll
      for (int qp = 0; qp < kQPerWave; ++qp) {
        MlaHalf16 qa;
        if constexpr (kCacheQInRegs) {
          qa = qa_reg[ks];
        } else {
          qa = (q_row_ptr[qp] != nullptr)
                   ? *reinterpret_cast<const MlaHalf16*>(q_row_ptr[qp] +
                                                         ks * 16)
                   : MlaHalf16{};
        }
        s_part[qp] =
            __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qa, kb, s_part[qp]);
      }
    }

    if constexpr (kUnionSRed) {
      __syncthreads();
    }
#pragma unroll
    for (int qp = 0; qp < kQPerWave; ++qp) {
      const int qt = wave_q * kQPerWave + qp;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        sh.S_red[qt][wave_d][2 * i + half_id][col] = s_part[qp][i];
      }
    }
    __syncthreads();

    // Phase B: Sum 4 wave_d partials + online softmax + rescale o[qp][0..7].
    const uint32_t kp = k0 + static_cast<uint32_t>(col);
#pragma unroll
    for (int qp = 0; qp < kQPerWave; ++qp) {
      const int qt = wave_q * kQPerWave + qp;
      const bool valid_key = tok_ok[qp] && (kp < k_hi) && (kp <= p_tok[qp]);
      float corr[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int r = 2 * i + half_id;
        float s = sh.S_red[qt][0][r][col] + sh.S_red[qt][1][r][col] +
                  sh.S_red[qt][2][r][col] + sh.S_red[qt][3][r][col];
        s = valid_key ? (s * scale) : -INFINITY;
        float mx = s;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
          mx = fmaxf(mx, __shfl_xor(mx, off, 16));
        }
        const float mn = fmaxf(m[qp][i], mx);
        corr[i] = (mn == -INFINITY)
                      ? 1.0f
                      : (m[qp][i] == -INFINITY ? 0.0f : __expf(m[qp][i] - mn));
        const float p = (s == -INFINITY) ? 0.0f : __expf(s - mn);
        lsum[qp][i] = lsum[qp][i] * corr[i] + p;
        m[qp][i] = mn;
        if (wave_d == 0) {
          Ps[qt][r][col] = static_cast<_Float16>(p);
        }
      }
#pragma unroll
      for (int dt = 0; dt < 8; ++dt) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          o[qp][dt][i] *= corr[i];
        }
      }
    }
    __syncthreads();

    // Phase C: O += P @ V over wave_d's 128-dim slice (reuses vb across qp).
    MlaHalf16 pa[kQPerWave];
#pragma unroll
    for (int qp = 0; qp < kQPerWave; ++qp) {
      const int qt = wave_q * kQPerWave + qp;
      pa[qp] = *reinterpret_cast<const MlaHalf16*>(&Ps[qt][col][0]);
    }
    const int d_base_v = wave_d * 128;
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
      const MlaHalf16 vb =
          *reinterpret_cast<const MlaHalf16*>(&Vt[d_base_v + dt * 16 + col][0]);
#pragma unroll
      for (int qp = 0; qp < kQPerWave; ++qp) {
        o[qp][dt] =
            __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa[qp], vb, o[qp][dt]);
      }
    }
  }

  // Epilogue: normalize directly to out (splits == 1) or write split partial.
  const uint32_t d_base_v = static_cast<uint32_t>(wave_d * 128);
  const uint64_t row_stride = kAttnDv + 2u;
#pragma unroll
  for (int qp = 0; qp < kQPerWave; ++qp) {
    const int qt = wave_q * kQPerWave + qp;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float l = lsum[qp][i];
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) l += __shfl_xor(l, off, 16);
      const uint32_t q_idx =
          q_base + static_cast<uint32_t>(qt * 16 + 2 * i + half_id);
      if (q_idx >= total_q) continue;
      if (splits == 1u) {
        const float inv = l > 0.0f ? 1.0f / l : 0.0f;
        float* dst = out + static_cast<uint64_t>(q_idx) * kAttnDv + d_base_v;
#pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
          dst[dt * 16 + col] = o[qp][dt][i] * inv;
        }
      } else {
        float* dst = work + (static_cast<uint64_t>(q_idx) * splits + split) *
                                row_stride;
#pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
          dst[d_base_v + dt * 16 + col] = o[qp][dt][i];
        }
        if (wave_d == 0 && col == 0) {
          dst[kAttnDv] = m[qp][i];
          dst[kAttnDv + 1] = l;
        }
      }
    }
  }
}

__global__ void MlaAbsorbedCombineKernel(const float* __restrict__ work,
                                         float* __restrict__ out,
                                         uint32_t splits) {
  const uint32_t q_idx = blockIdx.x;
  const uint64_t row_stride = kAttnDv + 2u;
  const float* base =
      work + static_cast<uint64_t>(q_idx) * splits * row_stride;

  float m_all = -INFINITY;
  for (uint32_t s = 0; s < splits; ++s) {
    m_all = fmaxf(m_all, base[s * row_stride + kAttnDv]);
  }
  float d_all = 0.0f;
  float w_s[kAttnSplits];
  for (uint32_t s = 0; s < splits; ++s) {
    const float ms = base[s * row_stride + kAttnDv];
    const float ds = base[s * row_stride + kAttnDv + 1u];
    const float sc = (ms == -INFINITY || ds == 0.0f) ? 0.0f : expf(ms - m_all);
    w_s[s] = sc;
    d_all += ds * sc;
  }
  const float inv_d = d_all > 0.0f ? 1.0f / d_all : 0.0f;
  float* dst = out + static_cast<uint64_t>(q_idx) * kAttnDv;
  for (uint32_t i = threadIdx.x; i < kAttnDv; i += blockDim.x) {
    float v = 0.0f;
    for (uint32_t s = 0; s < splits; ++s) {
      if (w_s[s] != 0.0f) v += base[s * row_stride + i] * w_s[s];
    }
    dst[i] = v * inv_d;
  }
}

uint32_t AbsorbedWmmaQBlocks(uint32_t n) {
  if (n == 0) return 0;
  if (n <= 3) return 1;
  return (n + 1u) / 2u;
}

uint32_t AbsorbedWmmaSplits(uint32_t n, uint32_t max_keys) {
  if (n == 0 || max_keys == 0) return 1;
  const uint32_t qblocks = AbsorbedWmmaQBlocks(n);
  if (qblocks >= kAttnSplits) return 1;
  const uint32_t max_for_cu = std::max<uint32_t>(1u, kAttnSplits / qblocks);
  const uint32_t max_for_keys =
      std::max<uint32_t>(1u, (max_keys + kAbsWmmaMinKeysPerSplit - 1u) /
                                 kAbsWmmaMinKeysPerSplit);
  return std::min(kAttnSplits, std::min(max_for_cu, max_for_keys));
}

}  // namespace

extern "C" uint64_t ling32_mla_attention_wmma_work(uint32_t n,
                                                   uint32_t max_keys) {
  const uint32_t splits = AbsorbedWmmaSplits(n, max_keys);
  if (splits <= 1u) return 0;
  return static_cast<uint64_t>(n) * 32ull * splits * (kAttnDv + 2u);
}

extern "C" int ling32_mla_attention_wmma(const uint16_t* q16,
                                         const uint16_t* cache, uint32_t ring,
                                         const int32_t* pos, uint32_t max_keys,
                                         float scale, float* out, uint32_t n,
                                         uint32_t heads, uint32_t dk,
                                         uint32_t dv, float* work,
                                         uint64_t work_floats,
                                         hipStream_t stream) {
  if (n == 0) return 0;
  if (heads != 32u || dk != kAttnDk || dv != kAttnDv || ring == 0u) return 1;
  const uint32_t splits = AbsorbedWmmaSplits(n, max_keys);
  const uint64_t need = ling32_mla_attention_wmma_work(n, max_keys);
  if (splits > 1u && (work == nullptr || work_floats < need)) return 1;

  const auto* qh = reinterpret_cast<const _Float16*>(q16);
  const auto* ch = reinterpret_cast<const _Float16*>(cache);
  const uint32_t qblocks = AbsorbedWmmaQBlocks(n);
  const dim3 grid(splits, qblocks, 1);

  if (n == 1u) {
    MlaAbsorbedWmmaSplitKernel<2, 1, true, false>
        <<<grid, 2 * 4 * 32, 0, stream>>>(qh, ch, ring, pos, scale, out, work,
                                          n, splits);
  } else if (n == 3u) {
    MlaAbsorbedWmmaSplitKernel<6, 1, false, true>
        <<<grid, 6 * 4 * 32, 0, stream>>>(qh, ch, ring, pos, scale, out, work,
                                          n, splits);
  } else {
    MlaAbsorbedWmmaSplitKernel<4, 1, false, false>
        <<<grid, 4 * 4 * 32, 0, stream>>>(qh, ch, ring, pos, scale, out, work,
                                          n, splits);
  }
  if (Status() != 0) return 1;
  if (splits > 1u) {
    MlaAbsorbedCombineKernel<<<n * 32u, kBlock, 0, stream>>>(work, out, splits);
  }
  return Status();
}

extern "C" int ling32_mla_build_kvb_f16_typed(int wk_type, const void* wk_b,
                                              int wv_type, const void* wv_b,
                                              uint16_t* wk_b_f16,
                                              uint16_t* wv_b_f16,
                                              hipStream_t stream) {
  auto supported = [](int t) {
    return t == LING32_TYPE_Q8_0 || t == LING32_TYPE_Q4_0 ||
           t == LING32_TYPE_F16 || t == LING32_TYPE_BF16 ||
           t == LING32_TYPE_F32;
  };
  if (!supported(wk_type) || !supported(wv_type)) return 1;
  constexpr uint64_t kTotal = 32ull * 128ull * 512ull;
  const uint32_t blocks = static_cast<uint32_t>(
      std::min<uint64_t>((kTotal + kBlock - 1) / kBlock, 65535));
  MlaBuildKvbF16Kernel<<<blocks, kBlock, 0, stream>>>(
      wk_type, wk_b, wv_type, wv_b, reinterpret_cast<_Float16*>(wk_b_f16),
      reinterpret_cast<_Float16*>(wv_b_f16));
  return Status();
}

extern "C" int ling32_mla_build_kvb_f16(const void* wk_b_q8,
                                        const void* wv_b_q8,
                                        uint16_t* wk_b_f16,
                                        uint16_t* wv_b_f16,
                                        hipStream_t stream) {
  return ling32_mla_build_kvb_f16_typed(LING32_TYPE_Q8_0, wk_b_q8,
                                        LING32_TYPE_Q8_0, wv_b_q8, wk_b_f16,
                                        wv_b_f16, stream);
}

extern "C" int ling32_mla_pack_k16(const uint16_t* kn16, const uint16_t* cache,
                                   uint32_t kv_start, uint32_t kv_rows,
                                   uint16_t* k16, hipStream_t stream) {
  if (kv_rows == 0) return 0;
  const uint64_t total_g = (uint64_t)kv_rows * 32u * 24u;
  const uint32_t blocks = static_cast<uint32_t>(
      std::min<uint64_t>((total_g + kBlock - 1) / kBlock, 65535));
  MlaPackK16Kernel<<<blocks, kBlock, 0, stream>>>(
      reinterpret_cast<const _Float16*>(kn16),
      reinterpret_cast<const _Float16*>(cache), kv_start, kv_rows,
      reinterpret_cast<_Float16*>(k16));
  return Status();
}

extern "C" int ling32_mla_prefill_wmma(const uint16_t* q16, const uint16_t* k16,
                                       const uint16_t* v16, float* out,
                                       float* m_state, float* l_state,
                                       uint32_t n, uint32_t pos0,
                                       uint32_t kv_start, uint32_t kv_rows,
                                       float scale, int merge_in,
                                       int normalize_out, hipStream_t stream) {
  if (n == 0) return 0;
  const dim3 grid((n + 63u) / 64u, 32u);
  MlaPrefillWmmaKernel<<<grid, 256, 0, stream>>>(
      reinterpret_cast<const _Float16*>(q16),
      reinterpret_cast<const _Float16*>(k16),
      reinterpret_cast<const _Float16*>(v16), out, m_state, l_state, n, pos0,
      kv_start, kv_rows, scale, merge_in, normalize_out);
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

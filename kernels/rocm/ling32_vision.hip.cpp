// Vision tower kernels for Ling-3.2-air (ling3vl / qwen3_moe_vit) on gfx1151.
// Fused WMMA bidirectional attention adapted from hy4-gufo-extension's
// kernels/rocm/hy4_vision.hip.cpp (see UPSTREAM.md), extended with fused
// QKV unpacking and 2D Vision RoPE (GGML_ROPE_TYPE_VISION).
#include "kernels/rocm/ling32_vision.h"

#include <hip/hip_runtime.h>
#include <math.h>

namespace {

constexpr uint32_t kThreads = 256;

int Status() { return hipGetLastError() == hipSuccess ? 0 : 1; }

uint32_t Blocks(uint64_t count) {
  const uint64_t blocks = (count + kThreads - 1) / kThreads;
  return blocks > 65535u * 16u ? 65535u * 16u : static_cast<uint32_t>(blocks);
}

__device__ float BlockSum(float v, float* scratch) {
  for (int o = warpSize / 2; o > 0; o /= 2) {
    v += __shfl_xor(v, o);
  }
  const uint32_t warp = threadIdx.x / warpSize;
  const uint32_t lane = threadIdx.x % warpSize;
  const uint32_t warps = (blockDim.x + warpSize - 1) / warpSize;
  __syncthreads();
  if (lane == 0) scratch[warp] = v;
  __syncthreads();
  if (warp == 0) {
    v = lane < warps ? scratch[lane] : 0.0f;
    for (int o = warpSize / 2; o > 0; o /= 2) {
      v += __shfl_xor(v, o);
    }
    if (lane == 0) scratch[0] = v;
  }
  __syncthreads();
  return scratch[0];
}

__device__ __forceinline__ _Float16 ToHalf(float v) {
  return static_cast<_Float16>(fminf(fmaxf(v, -65504.0f), 65504.0f));
}

__global__ void ToHalfKernel(const float* __restrict__ x,
                             _Float16* __restrict__ y, uint64_t count) {
  for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; i < count;
       i += (uint64_t)gridDim.x * blockDim.x) {
    y[i] = ToHalf(x[i]);
  }
}

__global__ void LayerNormHalfKernel(const float* __restrict__ x,
                                    const float* __restrict__ weight,
                                    const float* __restrict__ bias,
                                    _Float16* __restrict__ y, uint32_t dim,
                                    float eps) {
  __shared__ float scratch[32];
  const float* xr = x + (uint64_t)blockIdx.x * dim;
  _Float16* yr = y + (uint64_t)blockIdx.x * dim;
  float sum = 0.0f;
  for (uint32_t i = threadIdx.x; i < dim; i += blockDim.x) sum += xr[i];
  const float mean = BlockSum(sum, scratch) / static_cast<float>(dim);
  float var = 0.0f;
  for (uint32_t i = threadIdx.x; i < dim; i += blockDim.x) {
    const float d = xr[i] - mean;
    var += d * d;
  }
  const float scale =
      rsqrtf(BlockSum(var, scratch) / static_cast<float>(dim) + eps);
  for (uint32_t i = threadIdx.x; i < dim; i += blockDim.x) {
    yr[i] = ToHalf((xr[i] - mean) * scale * weight[i] + bias[i]);
  }
}

__global__ void GeluTanhHalfKernel(const float* __restrict__ x,
                                   _Float16* __restrict__ y, uint64_t count) {
  constexpr float kSqrt2OverPi = 0.7978845608028654f;
  constexpr float kCoeff = 0.044715f;
  for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; i < count;
       i += (uint64_t)gridDim.x * blockDim.x) {
    const float v = x[i];
    const float inner = kSqrt2OverPi * v * (1.0f + kCoeff * v * v);
    y[i] = ToHalf(0.5f * v * (1.0f + tanhf(inner)));
  }
}

__global__ void BiasAddKernel(float* __restrict__ y,
                              const float* __restrict__ bias, uint64_t count,
                              uint32_t dim) {
  for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; i < count;
       i += (uint64_t)gridDim.x * blockDim.x) {
    y[i] += bias[i % dim];
  }
}

// ------------------------------------------------------------- 2D RoPE + Attn

constexpr uint32_t kHeads = 16;
constexpr uint32_t kHeadDim = 72;
constexpr uint32_t kHalfDim = kHeadDim / 2;  // 36 pairs (18 for Y, 18 for X)
constexpr uint32_t kQuarterDim = kHeadDim / 4;  // 18
constexpr uint32_t kHidden = kHeads * kHeadDim;  // 1152
constexpr uint32_t kPaddedDim = 80;
constexpr uint32_t kDimSteps = kPaddedDim / 16;  // 5
constexpr uint32_t kAttentionWaves = 4;
constexpr uint32_t kKeyTile = 64;

using Half16 = __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using Float8 = __attribute__((__vector_size__(8 * sizeof(float)))) float;

// Unpack fused QKV [count][3 * 1152], apply 2D Vision RoPE (base 10000,
// sections {18, 18} paired with (i, i + 36)), and pack into:
//   qh, kh: [head][padded][80]
//   vt:     [head][80][padded]
// Padding elements are pre-zeroed by caller.
__global__ void AttnPackQkvRope(const float* __restrict__ qkv,
                                const int32_t* __restrict__ pos_yx, float scale,
                                _Float16* __restrict__ qh,
                                _Float16* __restrict__ kh,
                                _Float16* __restrict__ vt, uint32_t count,
                                uint32_t padded) {
  const uint64_t total_pairs = (uint64_t)count * kHeads * kHalfDim;
  for (uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
       idx < total_pairs; idx += (uint64_t)gridDim.x * blockDim.x) {
    const uint32_t d = static_cast<uint32_t>(idx % kHalfDim);
    const uint64_t th = idx / kHalfDim;
    const uint32_t head = static_cast<uint32_t>(th % kHeads);
    const uint32_t token = static_cast<uint32_t>(th / kHeads);

    const int32_t p =
        (d < kQuarterDim) ? pos_yx[2 * token] : pos_yx[2 * token + 1];
    const uint32_t freq_idx = (d < kQuarterDim) ? d : (d - kQuarterDim);
    const double theta =
        static_cast<double>(p) *
        pow(10000.0,
            -2.0 * static_cast<double>(freq_idx) / static_cast<double>(kHalfDim));
    const float c = static_cast<float>(cos(theta));
    const float s = static_cast<float>(sin(theta));

    const uint64_t tok_base = (uint64_t)token * (3u * kHidden);
    const uint32_t h_off = head * kHeadDim + d;
    const float q0 = qkv[tok_base + h_off];
    const float q1 = qkv[tok_base + h_off + kHalfDim];
    const float k0 = qkv[tok_base + kHidden + h_off];
    const float k1 = qkv[tok_base + kHidden + h_off + kHalfDim];
    const float v0 = qkv[tok_base + 2u * kHidden + h_off];
    const float v1 = qkv[tok_base + 2u * kHidden + h_off + kHalfDim];

    const uint64_t qk_row = ((uint64_t)head * padded + token) * kPaddedDim + d;
    qh[qk_row] = ToHalf((q0 * c - q1 * s) * scale);
    qh[qk_row + kHalfDim] = ToHalf((q0 * s + q1 * c) * scale);
    kh[qk_row] = ToHalf(k0 * c - k1 * s);
    kh[qk_row + kHalfDim] = ToHalf(k0 * s + k1 * c);

    vt[((uint64_t)head * kPaddedDim + d) * padded + token] = ToHalf(v0);
    vt[((uint64_t)head * kPaddedDim + d + kHalfDim) * padded + token] =
        ToHalf(v1);
  }
}

__device__ __forceinline__ Float8 Wmma(Half16 a, Half16 b, Float8 c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}

__device__ __forceinline__ Half16 LoadHalf16(const _Float16* p) {
  union {
    Half16 h;
    uint4 u[2];
  } value;
  value.u[0] = *reinterpret_cast<const uint4*>(p);
  value.u[1] = *reinterpret_cast<const uint4*>(p + 8);
  return value.h;
}

__global__ void __launch_bounds__(32 * kAttentionWaves)
    FusedAttention(const _Float16* q, const _Float16* k, const _Float16* vt,
                   _Float16* out, uint32_t count, uint32_t padded) {
  __shared__ __align__(16) _Float16 p_lds[kAttentionWaves][16][kKeyTile + 8];
  const uint32_t lane = threadIdx.x % 32;
  const uint32_t wave = threadIdx.x / 32;
  const uint32_t head = blockIdx.y;
  const uint32_t q0 = (blockIdx.x * kAttentionWaves + wave) * 16;
  if (q0 >= count) return;
  const uint32_t row = lane % 16;
  const uint32_t half = lane / 16;
  const _Float16* qh = q + (uint64_t)head * padded * kPaddedDim;
  const _Float16* kh = k + (uint64_t)head * padded * kPaddedDim;
  const _Float16* vh = vt + (uint64_t)head * kPaddedDim * padded;
  Half16 query[kDimSteps];
#pragma unroll
  for (uint32_t s = 0; s < kDimSteps; ++s) {
    query[s] = LoadHalf16(qh + (uint64_t)(q0 + row) * kPaddedDim + s * 16);
  }
  Float8 acc[kDimSteps] = {};
  float m[8], l[8];
#pragma unroll
  for (uint32_t i = 0; i < 8; ++i) {
    m[i] = -INFINITY;
    l[i] = 0.0f;
  }
  constexpr uint32_t kBlocks = kKeyTile / 16;
  for (uint32_t key0 = 0; key0 < count; key0 += kKeyTile) {
    Float8 score[kBlocks] = {};
#pragma unroll
    for (uint32_t b = 0; b < kBlocks; ++b) {
#pragma unroll
      for (uint32_t s = 0; s < kDimSteps; ++s) {
        score[b] =
            Wmma(query[s],
                 LoadHalf16(kh + (uint64_t)(key0 + b * 16 + row) * kPaddedDim +
                            s * 16),
                 score[b]);
      }
    }
#pragma unroll
    for (uint32_t i = 0; i < 8; ++i) {
      float x[kBlocks];
      float maximum = -INFINITY;
#pragma unroll
      for (uint32_t b = 0; b < kBlocks; ++b) {
        x[b] = key0 + b * 16 + row < count ? score[b][i] : -INFINITY;
        maximum = fmaxf(maximum, x[b]);
      }
#pragma unroll
      for (uint32_t offset = 8; offset > 0; offset /= 2) {
        maximum = fmaxf(maximum, __shfl_xor(maximum, offset, 32));
      }
      const float next = fmaxf(m[i], maximum);
      const float alpha = __expf(m[i] - next);
      float sum = 0.0f;
#pragma unroll
      for (uint32_t b = 0; b < kBlocks; ++b) {
        const float p = __expf(x[b] - next);
        sum += p;
        p_lds[wave][2 * i + half][b * 16 + row] = static_cast<_Float16>(p);
      }
#pragma unroll
      for (uint32_t offset = 8; offset > 0; offset /= 2) {
        sum += __shfl_xor(sum, offset, 32);
      }
      l[i] = l[i] * alpha + sum;
      m[i] = next;
#pragma unroll
      for (uint32_t c = 0; c < kDimSteps; ++c) acc[c][i] *= alpha;
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
#pragma unroll
    for (uint32_t b = 0; b < kBlocks; ++b) {
      const Half16 probabilities = LoadHalf16(&p_lds[wave][row][b * 16]);
#pragma unroll
      for (uint32_t c = 0; c < kDimSteps; ++c) {
        acc[c] = Wmma(
            probabilities,
            LoadHalf16(vh + (uint64_t)(c * 16 + row) * padded + key0 + b * 16),
            acc[c]);
      }
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
  }
#pragma unroll
  for (uint32_t c = 0; c < kDimSteps; ++c) {
    const uint32_t d = c * 16 + row;
#pragma unroll
    for (uint32_t i = 0; i < 8; ++i) {
      const uint32_t token = q0 + 2 * i + half;
      if (token < count && d < kHeadDim) {
        out[(uint64_t)token * kHidden + head * kHeadDim + d] =
            ToHalf(acc[c][i] / l[i]);
      }
    }
  }
}

}  // namespace

uint32_t ling32_vis_attn_padded(uint32_t count) {
  return (count + kKeyTile - 1) / kKeyTile * kKeyTile;
}

int ling32_vis_to_half(const float* x, uint16_t* y, uint64_t count,
                       hipStream_t stream) {
  if (count == 0) return 0;
  ToHalfKernel<<<Blocks(count), kThreads, 0, stream>>>(
      x, reinterpret_cast<_Float16*>(y), count);
  return Status();
}

int ling32_vis_layer_norm_half(const float* x, const float* weight,
                               const float* bias, uint16_t* y, uint32_t rows,
                               uint32_t dim, float eps, hipStream_t stream) {
  if (rows == 0) return 0;
  LayerNormHalfKernel<<<rows, kThreads, 0, stream>>>(
      x, weight, bias, reinterpret_cast<_Float16*>(y), dim, eps);
  return Status();
}

int ling32_vis_gelu_tanh_half(const float* x, uint16_t* y, uint64_t count,
                              hipStream_t stream) {
  if (count == 0) return 0;
  GeluTanhHalfKernel<<<Blocks(count), kThreads, 0, stream>>>(
      x, reinterpret_cast<_Float16*>(y), count);
  return Status();
}

int ling32_vis_bias_add(float* y, const float* bias, uint32_t rows,
                        uint32_t dim, hipStream_t stream) {
  const uint64_t count = (uint64_t)rows * dim;
  if (count == 0) return 0;
  BiasAddKernel<<<Blocks(count), kThreads, 0, stream>>>(y, bias, count, dim);
  return Status();
}

int ling32_vis_attention(const float* qkv, const int32_t* pos_yx, float scale,
                         uint16_t* qh, uint16_t* kh, uint16_t* vt,
                         uint16_t* out, uint32_t count, hipStream_t stream) {
  if (count == 0) return 0;
  const uint32_t padded = ling32_vis_attn_padded(count);
  const uint64_t halves = (uint64_t)kHeads * padded * kPaddedDim;
  if (hipMemsetAsync(qh, 0, halves * 2, stream) != hipSuccess ||
      hipMemsetAsync(kh, 0, halves * 2, stream) != hipSuccess ||
      hipMemsetAsync(vt, 0, halves * 2, stream) != hipSuccess) {
    return 1;
  }
  auto* q16 = reinterpret_cast<_Float16*>(qh);
  auto* k16 = reinterpret_cast<_Float16*>(kh);
  auto* v16 = reinterpret_cast<_Float16*>(vt);
  AttnPackQkvRope<<<Blocks((uint64_t)count * kHeads * kHalfDim), kThreads, 0,
                    stream>>>(qkv, pos_yx, scale, q16, k16, v16, count, padded);
  const uint32_t per_block = 16 * kAttentionWaves;
  FusedAttention<<<dim3((count + per_block - 1) / per_block, kHeads),
                   32 * kAttentionWaves, 0, stream>>>(
      q16, k16, v16, reinterpret_cast<_Float16*>(out), count, padded);
  return Status();
}

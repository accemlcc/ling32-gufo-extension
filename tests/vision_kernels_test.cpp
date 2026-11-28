// Double-precision CPU reference checks for Ling-3.2-air ling3vl vision
// kernels on gfx1151.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "kernels/rocm/ling32_vision.h"

namespace {

int g_failures = 0;

void Expect(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++g_failures;
  }
}

float HalfToFloat(std::uint16_t h) {
  const std::uint32_t sign = (std::uint32_t{h} & 0x8000u) << 16;
  const std::uint32_t exp = (h >> 10) & 0x1fu;
  const std::uint32_t mant = h & 0x03ffu;
  std::uint32_t f = 0;
  if (exp == 0) {
    if (mant == 0) {
      f = sign;
    } else {
      std::uint32_t m = mant;
      std::int32_t e = -14;
      while ((m & 0x0400u) == 0) {
        m <<= 1;
        --e;
      }
      m &= 0x03ffu;
      f = sign | (static_cast<std::uint32_t>(e + 127) << 23) | (m << 13);
    }
  } else if (exp == 31) {
    f = sign | 0x7f800000u | (mant << 13);
  } else {
    f = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &f, sizeof out);
  return out;
}

template <typename T>
T* ToDevice(const std::vector<T>& v) {
  T* p = nullptr;
  if (hipMalloc(&p, v.size() * sizeof(T)) != hipSuccess ||
      hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice) !=
          hipSuccess) {
    std::fprintf(stderr, "FAIL: hipMalloc/Memcpy\n");
    std::exit(1);
  }
  return p;
}

template <typename T>
std::vector<T> ToHost(const T* d, std::size_t n) {
  std::vector<T> v(n);
  if (hipMemcpy(v.data(), d, n * sizeof(T), hipMemcpyDeviceToHost) !=
      hipSuccess) {
    std::fprintf(stderr, "FAIL: hipMemcpy D2H\n");
    std::exit(1);
  }
  return v;
}

void TestLayerNormAndGeluTanh() {
  std::mt19937 rng(42);
  std::normal_distribution<float> dist(0.0f, 1.5f);
  constexpr std::uint32_t rows = 12, dim = 1152;
  constexpr float eps = 1e-6f;
  std::vector<float> x(rows * dim), w(dim), b(dim);
  for (auto& v : x) v = dist(rng);
  for (auto& v : w) v = 0.5f + 0.5f * dist(rng);
  for (auto& v : b) v = 0.2f * dist(rng);

  auto* dx = ToDevice(x);
  auto* dw = ToDevice(w);
  auto* db = ToDevice(b);
  std::vector<std::uint16_t> y_h(rows * dim, 0);
  auto* dy = ToDevice(y_h);

  Expect(ling32_vis_layer_norm_half(dx, dw, db, dy, rows, dim, eps, nullptr) ==
             0,
         "vis_layer_norm_half");
  Expect(hipDeviceSynchronize() == hipSuccess, "sync ln");
  y_h = ToHost(dy, rows * dim);

  double max_err = 0.0;
  for (std::uint32_t r = 0; r < rows; ++r) {
    double sum = 0.0;
    for (std::uint32_t i = 0; i < dim; ++i) sum += x[r * dim + i];
    const double mean = sum / dim;
    double var = 0.0;
    for (std::uint32_t i = 0; i < dim; ++i) {
      const double d = x[r * dim + i] - mean;
      var += d * d;
    }
    const double inv = 1.0 / std::sqrt(var / dim + eps);
    for (std::uint32_t i = 0; i < dim; ++i) {
      const double ref = (x[r * dim + i] - mean) * inv * w[i] + b[i];
      max_err = std::max(max_err, std::abs(HalfToFloat(y_h[r * dim + i]) - ref));
    }
  }
  std::printf("vis_layer_norm_half: max_err=%.5f\n", max_err);
  Expect(max_err < 1e-2, "vis_layer_norm_half accuracy");

  Expect(ling32_vis_gelu_tanh_half(dx, dy, rows * dim, nullptr) == 0,
         "vis_gelu_tanh_half");
  Expect(hipDeviceSynchronize() == hipSuccess, "sync gelu");
  y_h = ToHost(dy, rows * dim);

  max_err = 0.0;
  constexpr double kS2P = 0.7978845608028654;
  for (std::size_t i = 0; i < x.size(); ++i) {
    const double v = x[i];
    const double ref =
        0.5 * v * (1.0 + std::tanh(kS2P * v * (1.0 + 0.044715 * v * v)));
    max_err = std::max(max_err, std::abs(HalfToFloat(y_h[i]) - ref));
  }
  std::printf("vis_gelu_tanh_half: max_err=%.5f\n", max_err);
  Expect(max_err < 1e-2, "vis_gelu_tanh_half accuracy");

  (void)hipFree(dx);
  (void)hipFree(dw);
  (void)hipFree(db);
  (void)hipFree(dy);
}

void TestVisionRopeAttention() {
  std::mt19937 rng(1337);
  std::normal_distribution<float> dist(0.0f, 0.4f);
  constexpr std::uint32_t kHeads = 16;
  constexpr std::uint32_t kHeadDim = 72;
  constexpr std::uint32_t kHalf = 36;
  constexpr std::uint32_t kQuarter = 18;
  constexpr std::uint32_t kHidden = kHeads * kHeadDim;
  // Non-square 2x2 merged grid: oh=4, ow=5 -> gh=8, gw=10 -> count=80 tokens.
  constexpr std::uint32_t oh = 4, ow = 5;
  constexpr std::uint32_t count = oh * ow * 4;
  const float scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));

  std::vector<float> qkv(std::size_t{count} * 3 * kHidden);
  for (auto& v : qkv) v = dist(rng);

  std::vector<std::int32_t> pos_yx(std::size_t{count} * 2);
  std::size_t idx = 0;
  for (std::uint32_t ty = 0; ty < oh; ++ty) {
    for (std::uint32_t tx = 0; tx < ow; ++tx) {
      for (std::uint32_t dy = 0; dy < 2; ++dy) {
        for (std::uint32_t dx = 0; dx < 2; ++dx) {
          pos_yx[2 * idx] = static_cast<std::int32_t>(ty * 2 + dy);
          pos_yx[2 * idx + 1] = static_cast<std::int32_t>(tx * 2 + dx);
          ++idx;
        }
      }
    }
  }

  const std::uint32_t padded = ling32_vis_attn_padded(count);
  const std::size_t halves = std::size_t{kHeads} * padded * 80;
  auto* d_qkv = ToDevice(qkv);
  auto* d_pos = ToDevice(pos_yx);
  std::vector<std::uint16_t> zeros(halves, 0);
  std::vector<std::uint16_t> out_h(std::size_t{count} * kHidden, 0);
  auto* d_qh = ToDevice(zeros);
  auto* d_kh = ToDevice(zeros);
  auto* d_vt = ToDevice(zeros);
  auto* d_out = ToDevice(out_h);

  Expect(ling32_vis_attention(d_qkv, d_pos, scale, d_qh, d_kh, d_vt, d_out,
                              count, nullptr) == 0,
         "vis_attention");
  Expect(hipDeviceSynchronize() == hipSuccess, "sync vis_attention");
  out_h = ToHost(d_out, out_h.size());

  // Exact FP64 CPU reference: 2D Vision RoPE + bidirectional attention.
  std::vector<double> q_rot(std::size_t{count} * kHidden);
  std::vector<double> k_rot(std::size_t{count} * kHidden);
  for (std::uint32_t t = 0; t < count; ++t) {
    for (std::uint32_t h = 0; h < kHeads; ++h) {
      for (std::uint32_t d = 0; d < kHalf; ++d) {
        const double p =
            (d < kQuarter) ? pos_yx[2 * t] : pos_yx[2 * t + 1];
        const std::uint32_t fidx = (d < kQuarter) ? d : (d - kQuarter);
        const double theta =
            p * std::pow(10000.0, -2.0 * static_cast<double>(fidx) / kHalf);
        const double c = std::cos(theta);
        const double s = std::sin(theta);
        const std::size_t base = std::size_t{t} * 3 * kHidden + h * kHeadDim;
        const std::size_t out_b = std::size_t{t} * kHidden + h * kHeadDim;
        const double q0 = qkv[base + d], q1 = qkv[base + d + kHalf];
        const double k0 = qkv[base + kHidden + d],
                     k1 = qkv[base + kHidden + d + kHalf];
        q_rot[out_b + d] = q0 * c - q1 * s;
        q_rot[out_b + d + kHalf] = q0 * s + q1 * c;
        k_rot[out_b + d] = k0 * c - k1 * s;
        k_rot[out_b + d + kHalf] = k0 * s + k1 * c;
      }
    }
  }

  double max_err = 0.0;
  std::vector<double> scores(count);
  for (std::uint32_t h = 0; h < kHeads; ++h) {
    for (std::uint32_t qi = 0; qi < count; ++qi) {
      double m = -1e30;
      for (std::uint32_t ki = 0; ki < count; ++ki) {
        double dot = 0.0;
        for (std::uint32_t d = 0; d < kHeadDim; ++d) {
          dot += q_rot[std::size_t{qi} * kHidden + h * kHeadDim + d] *
                 k_rot[std::size_t{ki} * kHidden + h * kHeadDim + d];
        }
        scores[ki] = dot * scale;
        m = std::max(m, scores[ki]);
      }
      double sum = 0.0;
      for (std::uint32_t ki = 0; ki < count; ++ki) {
        scores[ki] = std::exp(scores[ki] - m);
        sum += scores[ki];
      }
      for (std::uint32_t d = 0; d < kHeadDim; ++d) {
        double acc = 0.0;
        for (std::uint32_t ki = 0; ki < count; ++ki) {
          const double v =
              qkv[std::size_t{ki} * 3 * kHidden + 2 * kHidden + h * kHeadDim + d];
          acc += (scores[ki] / sum) * v;
        }
        const float got = HalfToFloat(out_h[std::size_t{qi} * kHidden + h * kHeadDim + d]);
        max_err = std::max(max_err, std::abs(got - acc));
      }
    }
  }
  std::printf("vis_attention (2D RoPE + WMMA, n=%u): max_err=%.5f\n", count,
              max_err);
  Expect(max_err < 5e-3, "vis_attention accuracy");

  (void)hipFree(d_qkv);
  (void)hipFree(d_pos);
  (void)hipFree(d_qh);
  (void)hipFree(d_kh);
  (void)hipFree(d_vt);
  (void)hipFree(d_out);
}

}  // namespace

int main() {
  int count = 0;
  if (hipGetDeviceCount(&count) != hipSuccess || count <= 0) {
    std::printf("SKIP: no HIP device\n");
    return 77;
  }
  TestLayerNormAndGeluTanh();
  TestVisionRopeAttention();
  if (g_failures == 0) {
    std::printf("ALL VISION KERNEL TESTS PASSED\n");
    return 0;
  }
  std::fprintf(stderr, "%d vision kernel test failures\n", g_failures);
  return 1;
}

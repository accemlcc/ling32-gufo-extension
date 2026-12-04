// Double-precision host reference verification for every entry in
// kernels/rocm/ling32_kernels.h on gfx1151, with no model file required.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "kernels/rocm/ling32_kernels.h"

namespace {

int g_failures = 0;
std::mt19937 g_rng(20261128);

std::vector<float> Random(std::size_t count, float lo = -1.0f,
                          float hi = 1.0f) {
  std::uniform_real_distribution<float> dist(lo, hi);
  std::vector<float> v(count);
  for (float& x : v)
    x = dist(g_rng);
  return v;
}

template<typename T>
T* Device(const std::vector<T>& host) {
  void* p = nullptr;
  const std::size_t bytes =
      std::max<std::size_t>(host.size(), 1) * sizeof(T);
  if (hipMalloc(&p, bytes) != hipSuccess) {
    std::fprintf(stderr, "hipMalloc(%zu) failed\n", bytes);
    std::exit(1);
  }
  if (!host.empty()) {
    (void)hipMemcpy(p, host.data(), host.size() * sizeof(T),
                    hipMemcpyHostToDevice);
  }
  return static_cast<T*>(p);
}

template<typename T>
T* DeviceZeros(std::size_t count) {
  void* p = nullptr;
  const std::size_t bytes = std::max<std::size_t>(count, 1) * sizeof(T);
  if (hipMalloc(&p, bytes) != hipSuccess) {
    std::fprintf(stderr, "hipMalloc(%zu) failed\n", bytes);
    std::exit(1);
  }
  (void)hipMemset(p, 0, bytes);
  return static_cast<T*>(p);
}

template<typename T>
std::vector<T> Host(const T* device, std::size_t count) {
  std::vector<T> host(count);
  (void)hipDeviceSynchronize();
  (void)hipMemcpy(host.data(), device, count * sizeof(T),
                  hipMemcpyDeviceToHost);
  return host;
}

void Expect(bool ok, const std::string& what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL %s\n", what.c_str());
    ++g_failures;
  }
}

void Near(const std::vector<float>& got, const std::vector<double>& want,
          double tol, const std::string& what) {
  if (got.size() != want.size()) {
    Expect(false, what + ": size mismatch");
    return;
  }
  double scale = 1e-3;
  for (double w : want) {
    if (std::isfinite(w))
      scale = std::max(scale, std::fabs(w));
  }
  double worst = 0.0;
  std::size_t at = 0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    if (!std::isfinite(got[i]) || !std::isfinite(want[i])) {
      Expect(false, what + ": non-finite at " + std::to_string(i));
      return;
    }
    const double d = std::fabs(static_cast<double>(got[i]) - want[i]);
    if (d > worst) {
      worst = d;
      at = i;
    }
  }
  const double rel = worst / scale;
  if (!(rel <= tol)) {
    std::fprintf(stderr, "FAIL %s: rel err %.3g at %zu (got %.7g, want %.7g)\n",
                 what.c_str(), rel, at, got[at], want[at]);
    ++g_failures;
  }
}

double Sigmoid(double x) {
  return 1.0 / (1.0 + std::exp(-x));
}

double Silu(double x) {
  return x / (1.0 + std::exp(-x));
}

uint16_t HalfBits(float v) {
  uint32_t x = 0;
  std::memcpy(&x, &v, 4);
  const uint32_t sign = (x >> 16) & 0x8000u;
  const int32_t exp = static_cast<int32_t>((x >> 23) & 0xff) - 127 + 15;
  const uint32_t mant = x & 0x7fffffu;
  if (exp <= 0) {
    return static_cast<uint16_t>(
        sign |
        static_cast<uint32_t>(std::nearbyint(std::fabs(v) * 16777216.0f)));
  }
  uint32_t half = (static_cast<uint32_t>(exp) << 10) | (mant >> 13);
  const uint32_t rest = mant & 0x1fffu;
  if (rest > 0x1000u || (rest == 0x1000u && (half & 1u)))
    ++half;
  return static_cast<uint16_t>(sign | half);
}

double HalfValue(uint16_t h) {
  const int exp = (h >> 10) & 0x1f;
  const int mant = h & 0x3ff;
  const double v =
      exp == 0 ? std::ldexp(mant, -24) : std::ldexp(1024 + mant, exp - 25);
  return (h & 0x8000u) ? -v : v;
}

uint16_t Bf16Bits(float v) {
  uint32_t x = 0;
  std::memcpy(&x, &v, 4);
  return static_cast<uint16_t>(x >> 16);
}

double Bf16Value(uint16_t b) {
  uint32_t x = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &x, 4);
  return static_cast<double>(f);
}

#pragma pack(push, 1)
struct BlockQ4_0 {
  uint16_t d;
  uint8_t qs[16];
};
struct BlockQ8_0 {
  uint16_t d;
  int8_t qs[32];
};
struct BlockQ4_K {
  uint16_t d;
  uint16_t dmin;
  uint8_t scales[12];
  uint8_t qs[128];
};
struct BlockQ5_K {
  uint16_t d;
  uint16_t dmin;
  uint8_t scales[12];
  uint8_t qh[32];
  uint8_t qs[128];
};
struct BlockQ6_K {
  uint8_t ql[128];
  uint8_t qh[64];
  int8_t scales[16];
  uint16_t d;
};
#pragma pack(pop)

static_assert(sizeof(BlockQ4_0) == 18);
static_assert(sizeof(BlockQ8_0) == 34);
static_assert(sizeof(BlockQ4_K) == 144);
static_assert(sizeof(BlockQ5_K) == 176);
static_assert(sizeof(BlockQ6_K) == 210);

void UnpackScaleMinK4(int is, const uint8_t* scales, uint8_t* sc, uint8_t* m) {
  if (is < 4) {
    *sc = scales[is] & 63;
    *m = scales[is + 4] & 63;
  } else {
    *sc = static_cast<uint8_t>((scales[is + 4] & 0x0f) |
                               ((scales[is - 4] >> 6) << 4));
    *m = static_cast<uint8_t>((scales[is + 4] >> 4) |
                              ((scales[is] >> 6) << 4));
  }
}

std::vector<BlockQ4_0> RandomQ4_0(std::size_t blocks) {
  std::uniform_int_distribution<int> byte_d(0, 255), s(1, 50);
  std::vector<BlockQ4_0> v(blocks);
  for (auto& b : v) {
    b.d = HalfBits(static_cast<float>(s(g_rng)) / 512.0f);
    for (auto& x : b.qs)
      x = static_cast<uint8_t>(byte_d(g_rng));
  }
  return v;
}

double Q4_0Value(const std::vector<BlockQ4_0>& v, std::size_t i) {
  const auto& b = v[i / 32];
  const std::size_t in = i % 32;
  const int q = (in < 16) ? (b.qs[in] & 0x0f) : (b.qs[in - 16] >> 4);
  return HalfValue(b.d) * static_cast<double>(q - 8);
}

std::vector<BlockQ8_0> RandomQ8_0(std::size_t blocks) {
  std::uniform_int_distribution<int> q(-127, 127), s(1, 60);
  std::vector<BlockQ8_0> v(blocks);
  for (auto& b : v) {
    b.d = HalfBits(static_cast<float>(s(g_rng)) / 1024.0f);
    for (auto& x : b.qs)
      x = static_cast<int8_t>(q(g_rng));
  }
  return v;
}

double Q8_0Value(const std::vector<BlockQ8_0>& v, std::size_t i) {
  return HalfValue(v[i / 32].d) * static_cast<double>(v[i / 32].qs[i % 32]);
}

std::vector<BlockQ4_K> RandomQ4_K(std::size_t blocks) {
  std::uniform_int_distribution<int> byte_d(0, 255), s(1, 40);
  std::vector<BlockQ4_K> v(blocks);
  for (auto& b : v) {
    b.d = HalfBits(static_cast<float>(s(g_rng)) / 2048.0f);
    b.dmin = HalfBits(static_cast<float>(s(g_rng)) / 2048.0f);
    for (auto& x : b.scales)
      x = static_cast<uint8_t>(byte_d(g_rng));
    for (auto& x : b.qs)
      x = static_cast<uint8_t>(byte_d(g_rng));
  }
  return v;
}

double Q4_KValue(const std::vector<BlockQ4_K>& v, std::size_t i) {
  const auto& b = v[i / 256];
  const std::size_t in = i % 256;
  const int is = static_cast<int>(in / 32);
  const std::size_t l = in % 32;
  uint8_t sc = 0, m = 0;
  UnpackScaleMinK4(is, b.scales, &sc, &m);
  const uint8_t packed = b.qs[32 * (is / 2) + l];
  const int q = (is & 1) ? (packed >> 4) : (packed & 0x0f);
  return HalfValue(b.d) * sc * q - HalfValue(b.dmin) * m;
}

std::vector<BlockQ5_K> RandomQ5_K(std::size_t blocks) {
  std::uniform_int_distribution<int> byte_d(0, 255), s(1, 40);
  std::vector<BlockQ5_K> v(blocks);
  for (auto& b : v) {
    b.d = HalfBits(static_cast<float>(s(g_rng)) / 2048.0f);
    b.dmin = HalfBits(static_cast<float>(s(g_rng)) / 2048.0f);
    for (auto& x : b.scales)
      x = static_cast<uint8_t>(byte_d(g_rng));
    for (auto& x : b.qh)
      x = static_cast<uint8_t>(byte_d(g_rng));
    for (auto& x : b.qs)
      x = static_cast<uint8_t>(byte_d(g_rng));
  }
  return v;
}

double Q5_KValue(const std::vector<BlockQ5_K>& v, std::size_t i) {
  const auto& b = v[i / 256];
  const std::size_t in = i % 256;
  const int is = static_cast<int>(in / 32);
  const std::size_t l = in % 32;
  uint8_t sc = 0, m = 0;
  UnpackScaleMinK4(is, b.scales, &sc, &m);
  const uint8_t packed = b.qs[32 * (is / 2) + l];
  const int lo = (is & 1) ? (packed >> 4) : (packed & 0x0f);
  const int hi = ((b.qh[l] >> is) & 1) << 4;
  return HalfValue(b.d) * sc * (lo | hi) - HalfValue(b.dmin) * m;
}

std::vector<BlockQ6_K> RandomQ6_K(std::size_t blocks) {
  std::uniform_int_distribution<int> byte_d(0, 255), sc_d(-60, 60), s(1, 40);
  std::vector<BlockQ6_K> v(blocks);
  for (auto& b : v) {
    b.d = HalfBits(static_cast<float>(s(g_rng)) / 4096.0f);
    for (auto& x : b.ql)
      x = static_cast<uint8_t>(byte_d(g_rng));
    for (auto& x : b.qh)
      x = static_cast<uint8_t>(byte_d(g_rng));
    for (auto& x : b.scales)
      x = static_cast<int8_t>(sc_d(g_rng));
  }
  return v;
}

double Q6_KValue(const std::vector<BlockQ6_K>& v, std::size_t i) {
  const auto& b = v[i / 256];
  const std::size_t in = i % 256;
  const std::size_t half = in / 128;
  const std::size_t rem = in % 128;
  const std::size_t q_idx = rem / 32;  // 0, 1, 2, 3
  const std::size_t l = rem % 32;
  const uint8_t* ql = b.ql + half * 64;
  const uint8_t* qh = b.qh + half * 32;
  const int8_t* sc = b.scales + half * 8;
  const int is = static_cast<int>(l / 16);
  int lo = 0;
  if (q_idx == 0)
    lo = ql[l] & 0x0f;
  else if (q_idx == 1)
    lo = ql[l + 32] & 0x0f;
  else if (q_idx == 2)
    lo = ql[l] >> 4;
  else
    lo = ql[l + 32] >> 4;
  const int hi = ((qh[l] >> (2 * q_idx)) & 3) << 4;
  const int q = (lo | hi) - 32;
  return HalfValue(b.d) * static_cast<double>(sc[is + 2 * q_idx]) *
         static_cast<double>(q);
}

// ----------------------------------------------------------------- Basic ops

void TestBasicOps() {
  // 1. Embed Q8_0
  const uint32_t vocab = 17, dim = 256, n = 5;
  auto tbl = RandomQ8_0(static_cast<std::size_t>(vocab) * (dim / 32));
  std::vector<int32_t> toks = {0, 16, 3, 16, 7};
  auto* d_tbl = Device(tbl);
  auto* d_tok = Device(toks);
  auto* d_out = DeviceZeros<float>(n * dim);
  Expect(ling32_embed_q8_0(d_tbl, d_tok, n, dim, d_out, nullptr) == 0,
         "embed_q8_0 launch");
  std::vector<double> want(n * dim);
  for (uint32_t t = 0; t < n; ++t) {
    for (uint32_t i = 0; i < dim; ++i)
      want[t * dim + i] = Q8_0Value(tbl, static_cast<std::size_t>(toks[t]) * dim + i);
  }
  Near(Host(d_out, n * dim), want, 1e-6, "embed_q8_0");
  (void)hipFree(d_tbl);
  (void)hipFree(d_tok);
  (void)hipFree(d_out);

  // 2. RMSNorm (strided, weighted & unweighted)
  const uint32_t rows = 6, rdim = 512, stride = 576;
  const float eps = 1e-6f;
  auto x = Random(rows * stride);
  auto w = Random(rdim, 0.5f, 1.5f);
  auto* d_x = Device(x);
  auto* d_w = Device(w);
  auto* d_y = DeviceZeros<float>(rows * stride);
  Expect(ling32_rms_norm(d_x, d_w, d_y, rows, rdim, stride, eps, nullptr) == 0,
         "rms_norm weighted");
  std::vector<double> wy(rows * stride, 0.0);
  for (uint32_t r = 0; r < rows; ++r) {
    double ss = 0.0;
    for (uint32_t i = 0; i < rdim; ++i)
      ss += static_cast<double>(x[r * stride + i]) * x[r * stride + i];
    const double inv = 1.0 / std::sqrt(ss / rdim + eps);
    for (uint32_t i = 0; i < rdim; ++i)
      wy[r * stride + i] = static_cast<double>(x[r * stride + i]) * inv * w[i];
  }
  Near(Host(d_y, rows * stride), wy, 1e-5, "rms_norm weighted");

  Expect(ling32_rms_norm(d_x, nullptr, d_y, rows, rdim, stride, eps, nullptr) ==
             0,
         "rms_norm unweighted");
  for (uint32_t r = 0; r < rows; ++r) {
    double ss = 0.0;
    for (uint32_t i = 0; i < rdim; ++i)
      ss += static_cast<double>(x[r * stride + i]) * x[r * stride + i];
    const double inv = 1.0 / std::sqrt(ss / rdim + eps);
    for (uint32_t i = 0; i < rdim; ++i)
      wy[r * stride + i] = static_cast<double>(x[r * stride + i]) * inv;
  }
  Near(Host(d_y, rows * stride), wy, 1e-5, "rms_norm unweighted");
  (void)hipFree(d_x);
  (void)hipFree(d_w);
  (void)hipFree(d_y);

  // 3. Add, SumSlots, SwiGLU clamp, HeadGateMul
  const uint32_t cnt = 1029;
  auto a = Random(cnt), b = Random(cnt);
  auto* d_a = Device(a);
  auto* d_b = Device(b);
  Expect(ling32_add(d_a, d_b, d_a, cnt, nullptr) == 0, "add");
  std::vector<double> wa(cnt);
  for (uint32_t i = 0; i < cnt; ++i)
    wa[i] = static_cast<double>(a[i]) + b[i];
  Near(Host(d_a, cnt), wa, 1e-6, "add inplace");
  (void)hipFree(d_a);
  (void)hipFree(d_b);

  const uint32_t sn = 4, sk = 8, sdim = 256;
  auto sy = Random(sn * sk * sdim);
  auto* d_sy = Device(sy);
  auto* d_so = DeviceZeros<float>(sn * sdim);
  Expect(ling32_sum_slots(d_sy, d_so, sn, sk, sdim, nullptr) == 0, "sum_slots");
  std::vector<double> wso(sn * sdim, 0.0);
  for (uint32_t t = 0; t < sn; ++t) {
    for (uint32_t s = 0; s < sk; ++s) {
      for (uint32_t i = 0; i < sdim; ++i)
        wso[t * sdim + i] += sy[(t * sk + s) * sdim + i];
    }
  }
  Near(Host(d_so, sn * sdim), wso, 1e-5, "sum_slots");
  (void)hipFree(d_sy);
  (void)hipFree(d_so);

  const uint32_t g_rows = 7, g_dim = 128;
  auto gate = Random(g_rows * g_dim, -8.0f, 8.0f);
  auto up = Random(g_rows * g_dim, -8.0f, 8.0f);
  auto rw = Random(g_rows, 0.1f, 2.5f);
  auto* d_gate = Device(gate);
  auto* d_up = Device(up);
  auto* d_rw = Device(rw);
  auto* d_gy = DeviceZeros<float>(g_rows * g_dim);
  Expect(ling32_swiglu_clamp(d_gate, d_up, d_rw, d_gy, g_rows, g_dim, 4.0f,
                             nullptr) == 0,
         "swiglu_clamp");
  std::vector<double> wgy(g_rows * g_dim);
  for (uint32_t r = 0; r < g_rows; ++r) {
    for (uint32_t i = 0; i < g_dim; ++i) {
      double gs = Silu(gate[r * g_dim + i]);
      gs = std::min(gs, 4.0);
      double u = std::clamp(static_cast<double>(up[r * g_dim + i]), -4.0, 4.0);
      wgy[r * g_dim + i] = gs * u * rw[r];
    }
  }
  Near(Host(d_gy, g_rows * g_dim), wgy, 1e-5, "swiglu_clamp");
  (void)hipFree(d_gate);
  (void)hipFree(d_up);
  (void)hipFree(d_rw);
  (void)hipFree(d_gy);

  const uint32_t hn = 3, hheads = 32, hdim = 128;
  auto hx = Random(hn * hheads * hdim);
  auto hg = Random(hn * hheads, -4.0f, 4.0f);
  auto* d_hx = Device(hx);
  auto* d_hg = Device(hg);
  Expect(ling32_head_gate_mul(d_hx, d_hg, hn, hheads, hdim, nullptr) == 0,
         "head_gate_mul");
  std::vector<double> whx(hx.size());
  for (uint32_t t = 0; t < hn; ++t) {
    for (uint32_t h = 0; h < hheads; ++h) {
      const double g = Sigmoid(hg[t * hheads + h]);
      for (uint32_t d = 0; d < hdim; ++d)
        whx[(t * hheads + h) * hdim + d] = hx[(t * hheads + h) * hdim + d] * g;
    }
  }
  Near(Host(d_hx, hx.size()), whx, 1e-6, "head_gate_mul");
  (void)hipFree(d_hx);
  (void)hipFree(d_hg);
}

// ----------------------------------------------------------------- GEMV ops

template<typename Block, typename ValFn>
void TestGemvType(int type, const char* name, std::size_t qk, ValFn val_fn,
                  std::vector<Block> (*gen_fn)(std::size_t)) {
  const uint32_t m = 131, k = 512, n = 5;
  auto w = gen_fn(static_cast<std::size_t>(m) * (k / qk));
  auto x = Random(n * k);
  auto add = Random(n * m);
  auto* d_w = Device(w);
  auto* d_x = Device(x);
  auto* d_add = Device(add);
  auto* d_y = DeviceZeros<float>(n * m);
  auto* d_y1 = DeviceZeros<float>(m);
  void* scratch = DeviceZeros<uint8_t>(ling32_gemv_scratch_bytes());

  Expect(ling32_gemv(type, d_w, d_x, d_y, m, k, n, scratch, nullptr) == 0,
         std::string("gemv ") + name);
  std::vector<double> want(n * m, 0.0);
  for (uint32_t t = 0; t < n; ++t) {
    for (uint32_t r = 0; r < m; ++r) {
      double acc = 0.0;
      for (uint32_t c = 0; c < k; ++c)
        acc += val_fn(w, static_cast<std::size_t>(r) * k + c) * x[t * k + c];
      want[t * m + r] = acc;
    }
  }
  auto got_n = Host(d_y, n * m);
  Near(got_n, want, 2e-4, std::string("gemv ") + name);

  // Batch invariance: n=1 must be bit-identical to row 0 of n=5!
  Expect(ling32_gemv(type, d_w, d_x, d_y1, m, k, 1, scratch, nullptr) == 0,
         std::string("gemv1 ") + name);
  auto got_1 = Host(d_y1, m);
  bool exact = true;
  for (uint32_t r = 0; r < m; ++r) {
    if (got_1[r] != got_n[r]) {
      exact = false;
      break;
    }
  }
  Expect(exact, std::string("gemv batch-invariance ") + name);

  // gemv_add
  Expect(ling32_gemv_add(type, d_w, d_x, d_add, d_y, m, k, n, scratch,
                         nullptr) == 0,
         std::string("gemv_add ") + name);
  for (std::size_t i = 0; i < want.size(); ++i)
    want[i] += add[i];
  Near(Host(d_y, n * m), want, 2e-4, std::string("gemv_add ") + name);

  (void)hipFree(d_w);
  (void)hipFree(d_x);
  (void)hipFree(d_add);
  (void)hipFree(d_y);
  (void)hipFree(d_y1);
  (void)hipFree(scratch);
}

void TestGemvSuite() {
  TestGemvType(LING32_TYPE_Q8_0, "Q8_0", 32, Q8_0Value, RandomQ8_0);
  TestGemvType(LING32_TYPE_Q4_0, "Q4_0", 32, Q4_0Value, RandomQ4_0);
  TestGemvType(LING32_TYPE_Q4_K, "Q4_K", 256, Q4_KValue, RandomQ4_K);
  TestGemvType(LING32_TYPE_Q5_K, "Q5_K", 256, Q5_KValue, RandomQ5_K);
  TestGemvType(LING32_TYPE_Q6_K, "Q6_K", 256, Q6_KValue, RandomQ6_K);

  // gemv_pair + gemv_swiglu (clamped) + gemv_experts (fused & separate)
  const uint32_t m1 = 128, m2 = 96, k = 512, n = 4;
  auto w1 = RandomQ4_K(static_cast<std::size_t>(m1) * (k / 256));
  auto w2 = RandomQ4_K(static_cast<std::size_t>(m2) * (k / 256));
  auto w1b = RandomQ4_K(static_cast<std::size_t>(m1) * (k / 256));
  auto x = Random(n * k, -1.5f, 1.5f);
  auto* d_w1 = Device(w1);
  auto* d_w2 = Device(w2);
  auto* d_w1b = Device(w1b);
  auto* d_x = Device(x);
  auto* d_y1 = DeviceZeros<float>(n * m1);
  auto* d_y2 = DeviceZeros<float>(n * m2);
  void* scratch = DeviceZeros<uint8_t>(ling32_gemv_scratch_bytes());

  Expect(ling32_gemv_pair(LING32_TYPE_Q4_K, d_w1, d_y1, m1, d_w2, d_y2, m2, d_x,
                          k, n, scratch, nullptr) == 0,
         "gemv_pair");
  std::vector<double> wy1(n * m1), wy2(n * m2);
  for (uint32_t t = 0; t < n; ++t) {
    for (uint32_t r = 0; r < m1; ++r) {
      double acc = 0.0;
      for (uint32_t c = 0; c < k; ++c)
        acc += Q4_KValue(w1, static_cast<std::size_t>(r) * k + c) * x[t * k + c];
      wy1[t * m1 + r] = acc;
    }
    for (uint32_t r = 0; r < m2; ++r) {
      double acc = 0.0;
      for (uint32_t c = 0; c < k; ++c)
        acc += Q4_KValue(w2, static_cast<std::size_t>(r) * k + c) * x[t * k + c];
      wy2[t * m2 + r] = acc;
    }
  }
  Near(Host(d_y1, n * m1), wy1, 2e-4, "gemv_pair y1");
  Near(Host(d_y2, n * m2), wy2, 2e-4, "gemv_pair y2");

  // gemv_swiglu with clamp = 2.0f
  Expect(ling32_gemv_swiglu(LING32_TYPE_Q4_K, d_w1, d_w1b, d_x, d_y1, m1, k,
                            2.0f, n, scratch, nullptr) == 0,
         "gemv_swiglu");
  std::vector<double> wsg(n * m1);
  for (uint32_t t = 0; t < n; ++t) {
    for (uint32_t r = 0; r < m1; ++r) {
      double g = 0.0, u = 0.0;
      for (uint32_t c = 0; c < k; ++c) {
        g += Q4_KValue(w1, static_cast<std::size_t>(r) * k + c) * x[t * k + c];
        u += Q4_KValue(w1b, static_cast<std::size_t>(r) * k + c) * x[t * k + c];
      }
      wsg[t * m1 + r] = std::min(Silu(g), 2.0) * std::clamp(u, -2.0, 2.0);
    }
  }
  Near(Host(d_y1, n * m1), wsg, 5e-4, "gemv_swiglu clamped");

  // gemv_experts (12 experts, 3 tokens, top_k=4, fused Q6_K gate+up with clamp + Q5_K down with route_w)
  const uint32_t n_exp = 12, top_k = 4, en = 3, em = 64, ek = 256;
  const uint32_t n_slots = en * top_k;
  auto eg = RandomQ6_K(static_cast<std::size_t>(n_exp) * em * (ek / 256));
  auto eu = RandomQ6_K(static_cast<std::size_t>(n_exp) * em * (ek / 256));
  auto ex = Random(en * ek, -1.5f, 1.5f);
  std::vector<int32_t> ids = {0, 3, 7, 11, 2, 0, 5, 9, 11, 4, 1, 6};
  auto erw = Random(n_slots, 0.2f, 1.2f);
  auto* d_eg = Device(eg);
  auto* d_eu = Device(eu);
  auto* d_ex = Device(ex);
  auto* d_ids = Device(ids);
  auto* d_erw = Device(erw);
  auto* d_ey = DeviceZeros<float>(n_slots * em);
  const uint64_t exp_bytes_q6 = static_cast<uint64_t>(em) * (ek / 256) * sizeof(BlockQ6_K);
  Expect(ling32_gemv_experts(LING32_TYPE_Q6_K, d_eg, d_eu, exp_bytes_q6, d_ex,
                             top_k, d_ids, d_erw, 1.5f, d_ey, em, ek, n_slots,
                             top_k, nullptr) == 0,
         "gemv_experts fused Q6_K");
  std::vector<double> wey(n_slots * em);
  for (uint32_t s = 0; s < n_slots; ++s) {
    const uint32_t t = s / top_k;
    const std::size_t e = static_cast<std::size_t>(ids[s]);
    for (uint32_t r = 0; r < em; ++r) {
      double g = 0.0, u = 0.0;
      for (uint32_t c = 0; c < ek; ++c) {
        const std::size_t idx = (e * em + r) * ek + c;
        g += Q6_KValue(eg, idx) * ex[t * ek + c];
        u += Q6_KValue(eu, idx) * ex[t * ek + c];
      }
      wey[s * em + r] =
          std::min(Silu(g), 1.5) * std::clamp(u, -1.5, 1.5) * erw[s];
    }
  }
  Near(Host(d_ey, n_slots * em), wey, 5e-4, "gemv_experts fused Q6_K");

  (void)hipFree(d_w1);
  (void)hipFree(d_w2);
  (void)hipFree(d_w1b);
  (void)hipFree(d_x);
  (void)hipFree(d_y1);
  (void)hipFree(d_y2);
  (void)hipFree(scratch);
  (void)hipFree(d_eg);
  (void)hipFree(d_eu);
  (void)hipFree(d_ex);
  (void)hipFree(d_ids);
  (void)hipFree(d_erw);
  (void)hipFree(d_ey);

  // gemv_float (F32, F16, BF16)
  const uint32_t fm = 37, fk = 260, fn = 3;
  auto fx = Random(fn * fk);
  auto fw32 = Random(fm * fk);
  std::vector<uint16_t> fw16(fm * fk), fwb16(fm * fk);
  for (std::size_t i = 0; i < fw32.size(); ++i) {
    fw16[i] = HalfBits(fw32[i]);
    fwb16[i] = Bf16Bits(fw32[i]);
  }
  auto* d_fx = Device(fx);
  auto* d_fw32 = Device(fw32);
  auto* d_fw16 = Device(fw16);
  auto* d_fwb16 = Device(fwb16);
  auto* d_fy = DeviceZeros<float>(fn * fm);

  auto check_float_gemv = [&](int type, const void* dw, const char* label,
                              auto get_w) {
    Expect(ling32_gemv_float(type, dw, d_fx, d_fy, fm, fk, fn, nullptr) == 0,
           label);
    std::vector<double> want(fn * fm, 0.0);
    for (uint32_t t = 0; t < fn; ++t) {
      for (uint32_t r = 0; r < fm; ++r) {
        double acc = 0.0;
        for (uint32_t c = 0; c < fk; ++c)
          acc += get_w(r * fk + c) * fx[t * fk + c];
        want[t * fm + r] = acc;
      }
    }
    Near(Host(d_fy, fn * fm), want, 1e-4, label);
  };
  check_float_gemv(LING32_TYPE_F32, d_fw32, "gemv_float F32",
                   [&](std::size_t i) { return static_cast<double>(fw32[i]); });
  check_float_gemv(LING32_TYPE_F16, d_fw16, "gemv_float F16",
                   [&](std::size_t i) { return HalfValue(fw16[i]); });
  check_float_gemv(LING32_TYPE_BF16, d_fwb16, "gemv_float BF16",
                   [&](std::size_t i) { return Bf16Value(fwb16[i]); });
  (void)hipFree(d_fx);
  (void)hipFree(d_fw32);
  (void)hipFree(d_fw16);
  (void)hipFree(d_fwb16);
  (void)hipFree(d_fy);

  // Grouped Q8_0 and Q4_0 matvec with MLA strides (wk_b: groups=32, k=128, m=512,
  // x_grp=192, y_grp=576)
  const uint32_t groups = 8, gm = 128, gk = 128, gn = 3;
  const uint64_t x_grp = 192, x_tok = groups * x_grp;
  const uint64_t y_grp = 192, y_tok = groups * y_grp;
  auto gw8 = RandomQ8_0(static_cast<std::size_t>(groups) * gm * (gk / 32));
  auto gw4 = RandomQ4_0(static_cast<std::size_t>(groups) * gm * (gk / 32));
  auto gx = Random(gn * x_tok);
  auto* d_gw8 = Device(gw8);
  auto* d_gw4 = Device(gw4);
  auto* d_gx = Device(gx);
  auto* d_gy = DeviceZeros<float>(gn * y_tok);

  Expect(ling32_gemv_q8_0_grouped(d_gw8, d_gx, d_gy, gm, gk, groups, gn, x_tok,
                                  x_grp, y_tok, y_grp, nullptr) == 0,
         "gemv_q8_0_grouped");
  std::vector<double> wgy8(gn * y_tok, 0.0);
  for (uint32_t t = 0; t < gn; ++t) {
    for (uint32_t g = 0; g < groups; ++g) {
      for (uint32_t r = 0; r < gm; ++r) {
        double acc = 0.0;
        for (uint32_t c = 0; c < gk; ++c)
          acc += Q8_0Value(gw8, (static_cast<std::size_t>(g) * gm + r) * gk + c) *
                 gx[t * x_tok + g * x_grp + c];
        wgy8[t * y_tok + g * y_grp + r] = acc;
      }
    }
  }
  Near(Host(d_gy, gn * y_tok), wgy8, 2e-4, "gemv_q8_0_grouped");

  (void)hipMemset(d_gy, 0, gn * y_tok * sizeof(float));
  Expect(ling32_gemv_q4_0_grouped(d_gw4, d_gx, d_gy, gm, gk, groups, gn, x_tok,
                                  x_grp, y_tok, y_grp, nullptr) == 0,
         "gemv_q4_0_grouped");
  std::vector<double> wgy4(gn * y_tok, 0.0);
  for (uint32_t t = 0; t < gn; ++t) {
    for (uint32_t g = 0; g < groups; ++g) {
      for (uint32_t r = 0; r < gm; ++r) {
        double acc = 0.0;
        for (uint32_t c = 0; c < gk; ++c)
          acc += Q4_0Value(gw4, (static_cast<std::size_t>(g) * gm + r) * gk + c) *
                 gx[t * x_tok + g * x_grp + c];
        wgy4[t * y_tok + g * y_grp + r] = acc;
      }
    }
  }
  Near(Host(d_gy, gn * y_tok), wgy4, 2e-4, "gemv_q4_0_grouped");
  (void)hipFree(d_gw8);
  (void)hipFree(d_gw4);
  (void)hipFree(d_gx);
  (void)hipFree(d_gy);
}

// ----------------------------------------------------------------- KDA ops

void TestKdaSuite() {
  // 1. Conv1d + SiLU: verify n=7 chunked AND 7x n=1 single-step against float64
  const uint32_t d_inner = 512, n = 7;
  auto x_in = Random(n * d_inner);
  auto conv_w = Random(d_inner * 4, -0.5f, 0.5f);
  auto init_state = Random(d_inner * 3, -0.5f, 0.5f);

  std::vector<double> ref_state(init_state.begin(), init_state.end());
  std::vector<double> ref_out(n * d_inner);
  for (uint32_t t = 0; t < n; ++t) {
    for (uint32_t c = 0; c < d_inner; ++c) {
      double s0 = ref_state[c * 3 + 0];
      double s1 = ref_state[c * 3 + 1];
      double s2 = ref_state[c * 3 + 2];
      double xt = x_in[t * d_inner + c];
      double acc = s0 * conv_w[c * 4 + 0] + s1 * conv_w[c * 4 + 1] +
                   s2 * conv_w[c * 4 + 2] + xt * conv_w[c * 4 + 3];
      ref_out[t * d_inner + c] = Silu(acc);
      ref_state[c * 3 + 0] = s1;
      ref_state[c * 3 + 1] = s2;
      ref_state[c * 3 + 2] = xt;
    }
  }

  auto* d_x = Device(x_in);
  auto* d_w = Device(conv_w);
  auto* d_s_chunk = Device(init_state);
  auto* d_o_chunk = DeviceZeros<float>(n * d_inner);
  Expect(ling32_kda_conv1d_silu(d_x, d_w, d_s_chunk, d_o_chunk, n, d_inner,
                                nullptr) == 0,
         "kda_conv1d chunked");
  Near(Host(d_o_chunk, n * d_inner), ref_out, 1e-5, "kda_conv1d chunked out");
  Near(Host(d_s_chunk, d_inner * 3), ref_state, 1e-6, "kda_conv1d chunked state");

  auto* d_s_step = Device(init_state);
  auto* d_o_step = DeviceZeros<float>(n * d_inner);
  for (uint32_t t = 0; t < n; ++t) {
    Expect(ling32_kda_conv1d_silu(d_x + t * d_inner, d_w, d_s_step,
                                  d_o_step + t * d_inner, 1, d_inner,
                                  nullptr) == 0,
           "kda_conv1d step");
  }
  Near(Host(d_o_step, n * d_inner), ref_out, 1e-5, "kda_conv1d step out");
  Near(Host(d_s_step, d_inner * 3), ref_state, 1e-6, "kda_conv1d step state");
  (void)hipFree(d_x);
  (void)hipFree(d_w);
  (void)hipFree(d_s_chunk);
  (void)hipFree(d_o_chunk);
  (void)hipFree(d_s_step);
  (void)hipFree(d_o_step);

  // 2. KDA recurrence (head_dim=128, n_heads=8, n=5)
  const uint32_t heads = 8, hd = 128, kn = 5;
  const float lower_bound = -5.0f, eps = 1e-6f;
  auto q = Random(kn * heads * hd);
  auto k = Random(kn * heads * hd);
  auto v = Random(kn * heads * hd);
  auto f_a = Random(kn * heads * hd, -2.0f, 2.0f);
  auto dt_b = Random(heads * hd, -1.0f, 1.0f);
  auto ssm_a = Random(heads, 0.7f, 1.5f);
  auto beta_in = Random(kn * heads, -2.0f, 2.0f);
  auto g_a = Random(kn * heads * hd, -2.0f, 2.0f);
  auto ssm_norm = Random(hd, 0.5f, 1.5f);
  auto state0 = Random(static_cast<std::size_t>(heads) * hd * hd, -0.2f, 0.2f);

  // Double-precision host reference matching llama.cpp ggml_gdn.cu:211-245
  std::vector<double> S(state0.begin(), state0.end());
  std::vector<double> ref_ko(kn * heads * hd, 0.0);
  const double q_scale = 1.0 / std::sqrt(static_cast<double>(hd));
  for (uint32_t t = 0; t < kn; ++t) {
    for (uint32_t h = 0; h < heads; ++h) {
      const std::size_t off = (t * heads + h) * hd;
      double q2 = 0.0, k2 = 0.0;
      for (uint32_t i = 0; i < hd; ++i) {
        q2 += static_cast<double>(q[off + i]) * q[off + i];
        k2 += static_cast<double>(k[off + i]) * k[off + i];
      }
      const double inv_q = q_scale / std::sqrt(q2 + eps);
      const double inv_k = 1.0 / std::sqrt(k2 + eps);
      std::vector<double> qn(hd), knorm(hd), gvec(hd);
      for (uint32_t i = 0; i < hd; ++i) {
        qn[i] = q[off + i] * inv_q;
        knorm[i] = k[off + i] * inv_k;
        const double x_gate =
            static_cast<double>(ssm_a[h]) *
            (static_cast<double>(f_a[off + i]) + dt_b[h * hd + i]);
        gvec[i] = std::exp(static_cast<double>(lower_bound) * Sigmoid(x_gate));
      }
      const double beta = Sigmoid(beta_in[t * heads + h]);

      std::vector<double> raw_o(hd, 0.0);
      for (uint32_t col = 0; col < hd; ++col) {
        const std::size_t s_off = (static_cast<std::size_t>(h) * hd + col) * hd;
        double kv = 0.0;
        for (uint32_t i = 0; i < hd; ++i) {
          S[s_off + i] *= gvec[i];
          kv += S[s_off + i] * knorm[i];
        }
        const double delta = (v[off + col] - kv) * beta;
        double o = 0.0;
        for (uint32_t i = 0; i < hd; ++i) {
          S[s_off + i] += knorm[i] * delta;
          o += S[s_off + i] * qn[i];
        }
        raw_o[col] = o;
      }
      double o2 = 0.0;
      for (uint32_t col = 0; col < hd; ++col)
        o2 += raw_o[col] * raw_o[col];
      const double inv_o = 1.0 / std::sqrt(o2 / hd + eps);
      for (uint32_t col = 0; col < hd; ++col) {
        ref_ko[off + col] =
            raw_o[col] * inv_o * ssm_norm[col] * Sigmoid(g_a[off + col]);
      }
    }
  }

  auto* d_q = Device(q);
  auto* d_k = Device(k);
  auto* d_v = Device(v);
  auto* d_fa = Device(f_a);
  auto* d_dtb = Device(dt_b);
  auto* d_a = Device(ssm_a);
  auto* d_beta = Device(beta_in);
  auto* d_ga = Device(g_a);
  auto* d_norm = Device(ssm_norm);
  auto* d_S = Device(state0);
  auto* d_ko = DeviceZeros<float>(kn * heads * hd);

  Expect(ling32_kda_recurrence(d_q, d_k, d_v, d_fa, d_dtb, d_a, d_beta, d_ga,
                               d_norm, d_S, d_ko, kn, heads, lower_bound, eps,
                               nullptr) == 0,
         "kda_recurrence chunked");
  Near(Host(d_ko, kn * heads * hd), ref_ko, 5e-5, "kda_recurrence chunked out");
  Near(Host(d_S, state0.size()), S, 5e-5, "kda_recurrence chunked state");

  // Also test 5 x n=1 sequential steps produce the same output & state
  auto* d_S1 = Device(state0);
  auto* d_ko1 = DeviceZeros<float>(kn * heads * hd);
  for (uint32_t t = 0; t < kn; ++t) {
    const std::size_t off = static_cast<std::size_t>(t) * heads * hd;
    Expect(ling32_kda_recurrence(d_q + off, d_k + off, d_v + off, d_fa + off,
                                 d_dtb, d_a, d_beta + t * heads, d_ga + off,
                                 d_norm, d_S1, d_ko1 + off, 1, heads,
                                 lower_bound, eps, nullptr) == 0,
           "kda_recurrence step");
  }
  Near(Host(d_ko1, kn * heads * hd), ref_ko, 5e-5, "kda_recurrence step out");
  Near(Host(d_S1, state0.size()), S, 5e-5, "kda_recurrence step state");

  (void)hipFree(d_q);
  (void)hipFree(d_k);
  (void)hipFree(d_v);
  (void)hipFree(d_fa);
  (void)hipFree(d_dtb);
  (void)hipFree(d_a);
  (void)hipFree(d_beta);
  (void)hipFree(d_ga);
  (void)hipFree(d_norm);
  (void)hipFree(d_S);
  (void)hipFree(d_ko);
  (void)hipFree(d_S1);
  (void)hipFree(d_ko1);
}

// ----------------------------------------------------------------- MLA ops

void TestMlaSuite() {
  // 1. NEOX half-split M-RoPE [8, 12, 12] + dst copy
  const uint32_t n = 4, heads = 4, n_rot = 64, offset = 128;
  const uint64_t head_stride = 192, tok_stride = heads * head_stride;
  const uint64_t dst_head = 576, dst_tok = heads * dst_head;
  const float base = 6000000.0f;

  auto x = Random(n * tok_stride);
  std::vector<int32_t> pos = {0, 17, 1025, 42};
  std::vector<int32_t> pos_hw = {0, 0, 5, 11, 23, 7, 1, 9};
  auto* d_x = Device(x);
  auto* d_pos = Device(pos);
  auto* d_pos_hw = Device(pos_hw);
  auto* d_dst = DeviceZeros<float>(n * dst_tok);

  Expect(ling32_mrope_neox(d_x, d_pos, d_pos_hw, n, heads, tok_stride,
                           head_stride, offset, n_rot, base, d_dst + 512,
                           dst_tok, dst_head, nullptr) == 0,
         "mrope_neox 3d");

  std::vector<double> wx(x.begin(), x.end());
  std::vector<double> wdst(n * dst_tok, 0.0);
  const uint32_t half = n_rot / 2;
  for (uint32_t t = 0; t < n; ++t) {
    for (uint32_t h = 0; h < heads; ++h) {
      const std::size_t base_x = t * tok_stride + h * head_stride + offset;
      const std::size_t base_d = t * dst_tok + h * dst_head + 512;
      for (uint32_t i = 0; i < half; ++i) {
        const double p = (i < 24) ? pos_hw[2 * t + (i & 1u)] : pos[t];
        const double theta =
            p * std::pow(static_cast<double>(base),
                         -2.0 * static_cast<double>(i) / n_rot);
        const double c = std::cos(theta), s = std::sin(theta);
        const double x0 = wx[base_x + 2 * i];
        const double x1 = wx[base_x + 2 * i + 1];
        const double y0 = x0 * c - x1 * s;
        const double y1 = x0 * s + x1 * c;
        wx[base_x + 2 * i] = y0;
        wx[base_x + 2 * i + 1] = y1;
        wdst[base_d + 2 * i] = y0;
        wdst[base_d + 2 * i + 1] = y1;
      }
    }
  }
  Near(Host(d_x, x.size()), wx, 1e-5, "mrope_neox 3d inplace");
  Near(Host(d_dst, n * dst_tok), wdst, 1e-5, "mrope_neox 3d dst");
  (void)hipFree(d_x);
  (void)hipFree(d_pos);
  (void)hipFree(d_pos_hw);
  (void)hipFree(d_dst);

  // 2. MLA KV prep + store + split-K attention (with > 1024 keys to exercise
  // multi-split reduction AND ring wrap-around!)
  const uint32_t kv_lora = 512, dk = 576, dv = 512, ring = 1280;
  const uint32_t m_heads = 32, m_n = 4;
  const float eps = 1e-6f;
  const float scale = 1.0f / std::sqrt(192.0f);

  // Fill a binary16 cache of 1150 valid rows, then prep+store 4 more rows at
  // positions 1150..1153.
  const uint32_t prefill_len = 1150;
  auto cache_f = Random(static_cast<std::size_t>(ring) * dk, -0.5f, 0.5f);
  std::vector<uint16_t> cache_h(cache_f.size());
  for (std::size_t i = 0; i < cache_f.size(); ++i)
    cache_h[i] = HalfBits(cache_f[i]);

  auto kva = Random(m_n * dk);
  auto kv_norm = Random(kv_lora, 0.5f, 1.5f);
  std::vector<int32_t> m_pos = {static_cast<int32_t>(prefill_len),
                                static_cast<int32_t>(prefill_len + 1),
                                static_cast<int32_t>(prefill_len + 2),
                                static_cast<int32_t>(prefill_len + 3)};

  auto* d_kva = Device(kva);
  auto* d_kvn = Device(kv_norm);
  auto* d_cache = Device(cache_h);
  auto* d_mpos = Device(m_pos);
  Expect(ling32_mla_kv_prep_store(d_kva, d_kvn, d_cache, ring, d_mpos, nullptr,
                                  nullptr, m_n, kv_lora, n_rot, base, eps,
                                  nullptr) == 0,
         "mla_kv_prep_store");

  // Mirror prep+store in host cache_h
  for (uint32_t t = 0; t < m_n; ++t) {
    double ss = 0.0;
    for (uint32_t i = 0; i < kv_lora; ++i)
      ss += static_cast<double>(kva[t * dk + i]) * kva[t * dk + i];
    const double inv = 1.0 / std::sqrt(ss / kv_lora + eps);
    const std::size_t slot = static_cast<uint32_t>(m_pos[t]) % ring;
    for (uint32_t i = 0; i < kv_lora; ++i) {
      const float v = static_cast<float>(kva[t * dk + i] * inv * kv_norm[i]);
      cache_h[slot * dk + i] = HalfBits(v);
    }
    for (uint32_t i = 0; i < n_rot / 2; ++i) {
      const double theta =
          static_cast<double>(m_pos[t]) *
          std::pow(static_cast<double>(base), -2.0 * i / n_rot);
      const double c = std::cos(theta), s = std::sin(theta);
      const double x0 = kva[t * dk + kv_lora + 2 * i];
      const double x1 = kva[t * dk + kv_lora + 2 * i + 1];
      cache_h[slot * dk + kv_lora + 2 * i] =
          HalfBits(static_cast<float>(x0 * c - x1 * s));
      cache_h[slot * dk + kv_lora + 2 * i + 1] =
          HalfBits(static_cast<float>(x0 * s + x1 * c));
    }
  }

  // Check stored cache rows against host
  auto got_cache = Host(d_cache, cache_h.size());
  for (uint32_t t = 0; t < m_n; ++t) {
    const std::size_t slot = static_cast<uint32_t>(m_pos[t]) % ring;
    std::vector<float> got_row(dk);
    std::vector<double> want_row(dk);
    for (uint32_t i = 0; i < dk; ++i) {
      got_row[i] = static_cast<float>(HalfValue(got_cache[slot * dk + i]));
      want_row[i] = HalfValue(cache_h[slot * dk + i]);
    }
    Near(got_row, want_row, 2e-3, "mla_kv_prep_store row " + std::to_string(t));
  }

  // MLA attention (split-K over 1151..1154 keys)
  auto mq = Random(m_n * m_heads * dk, -0.5f, 0.5f);
  auto* d_mq = Device(mq);
  auto* d_mo = DeviceZeros<float>(m_n * m_heads * dv);
  const uint64_t wf = ling32_mla_attention_work(m_n, m_heads);
  auto* d_work = DeviceZeros<float>(wf);

  Expect(ling32_mla_attention(d_mq, d_cache, ring, d_mpos, scale, d_mo, m_n,
                              m_heads, dk, dv, d_work, wf, nullptr) == 0,
         "mla_attention split-K");

  // Host reference using the exact GPU cache values
  std::vector<double> wmo(m_n * m_heads * dv, 0.0);
  for (uint32_t t = 0; t < m_n; ++t) {
    const uint32_t kv_len = static_cast<uint32_t>(m_pos[t]) + 1;
    for (uint32_t h = 0; h < m_heads; ++h) {
      const std::size_t q_off = (t * m_heads + h) * dk;
      std::vector<double> scores(kv_len);
      double smax = -1e300;
      for (uint32_t j = 0; j < kv_len; ++j) {
        const std::size_t c_off = static_cast<std::size_t>(j % ring) * dk;
        double dot = 0.0;
        for (uint32_t d = 0; d < dk; ++d)
          dot += static_cast<double>(mq[q_off + d]) *
                 HalfValue(got_cache[c_off + d]);
        scores[j] = dot * scale;
        smax = std::max(smax, scores[j]);
      }
      double sum = 0.0;
      for (uint32_t j = 0; j < kv_len; ++j) {
        scores[j] = std::exp(scores[j] - smax);
        sum += scores[j];
      }
      const std::size_t o_off = (t * m_heads + h) * dv;
      for (uint32_t d = 0; d < dv; ++d) {
        double acc = 0.0;
        for (uint32_t j = 0; j < kv_len; ++j) {
          const std::size_t c_off = static_cast<std::size_t>(j % ring) * dk;
          acc += scores[j] * HalfValue(got_cache[c_off + d]);
        }
        wmo[o_off + d] = acc / sum;
      }
    }
  }
  Near(Host(d_mo, m_n * m_heads * dv), wmo, 5e-4, "mla_attention split-K n=4");

  // Also test batched n=1 (plain decode) and n=3 (MTP K=2 verify crossing a
  // 32-token split boundary: pos = 31, 32, 33).
  for (const std::vector<int32_t>& sub_pos :
       std::vector<std::vector<int32_t>>{{1153}, {31, 32, 33}}) {
    const uint32_t sn = static_cast<uint32_t>(sub_pos.size());
    auto sq = Random(sn * m_heads * dk, -0.5f, 0.5f);
    auto* d_sq = Device(sq);
    auto* d_sp = Device(sub_pos);
    auto* d_so = DeviceZeros<float>(sn * m_heads * dv);
    Expect(ling32_mla_attention(d_sq, d_cache, ring, d_sp, scale, d_so, sn,
                                m_heads, dk, dv, d_work, wf, nullptr) == 0,
           "mla_attention batched n=" + std::to_string(sn));
    std::vector<double> wso(sn * m_heads * dv, 0.0);
    for (uint32_t t = 0; t < sn; ++t) {
      const uint32_t kv_len = static_cast<uint32_t>(sub_pos[t]) + 1;
      for (uint32_t h = 0; h < m_heads; ++h) {
        const std::size_t q_off = (t * m_heads + h) * dk;
        std::vector<double> scores(kv_len);
        double smax = -1e300;
        for (uint32_t j = 0; j < kv_len; ++j) {
          const std::size_t c_off = static_cast<std::size_t>(j % ring) * dk;
          double dot = 0.0;
          for (uint32_t d = 0; d < dk; ++d)
            dot += static_cast<double>(sq[q_off + d]) *
                   HalfValue(got_cache[c_off + d]);
          scores[j] = dot * scale;
          smax = std::max(smax, scores[j]);
        }
        double sum = 0.0;
        for (uint32_t j = 0; j < kv_len; ++j) {
          scores[j] = std::exp(scores[j] - smax);
          sum += scores[j];
        }
        const std::size_t o_off = (t * m_heads + h) * dv;
        for (uint32_t d = 0; d < dv; ++d) {
          double acc = 0.0;
          for (uint32_t j = 0; j < kv_len; ++j) {
            const std::size_t c_off = static_cast<std::size_t>(j % ring) * dk;
            acc += scores[j] * HalfValue(got_cache[c_off + d]);
          }
          wso[o_off + d] = acc / sum;
        }
      }
    }
    Near(Host(d_so, sn * m_heads * dv), wso, 5e-4,
         "mla_attention batched n=" + std::to_string(sn));
    (void)hipFree(d_sq);
    (void)hipFree(d_sp);
    (void)hipFree(d_so);
  }

  // Verify typed Flash-MLA kv_b FP16 packing for Q4_0 (MTP blk.42 layout).
  {
    constexpr std::size_t kTotal = 32ull * 128ull * 512ull;
    constexpr std::size_t kBlocks = kTotal / 32ull;
    auto wk_q4 = RandomQ4_0(kBlocks);
    auto wv_q4 = RandomQ4_0(kBlocks);
    auto* d_wk_q4 = Device(wk_q4);
    auto* d_wv_q4 = Device(wv_q4);
    auto* d_wk_f16 = DeviceZeros<uint16_t>(kTotal);
    auto* d_wv_f16 = DeviceZeros<uint16_t>(kTotal);
    Expect(ling32_mla_build_kvb_f16_typed(LING32_TYPE_Q4_0, d_wk_q4,
                                          LING32_TYPE_Q4_0, d_wv_q4, d_wk_f16,
                                          d_wv_f16, nullptr) == 0,
           "mla_build_kvb_f16_typed Q4_0");
    auto got_wk = Host(d_wk_f16, kTotal);
    auto got_wv = Host(d_wv_f16, kTotal);
    auto q4_at = [](const std::vector<BlockQ4_0>& blocks, uint64_t row_idx,
                    uint32_t col_idx, uint32_t row_len) -> double {
      const BlockQ4_0& blk = blocks[row_idx * (row_len / 32u) + (col_idx / 32u)];
      const uint32_t sub = col_idx & 31u;
      const uint8_t byte = blk.qs[sub & 15u];
      const int q = (sub < 16u) ? (byte & 0x0F) : (byte >> 4);
      return HalfValue(blk.d) * static_cast<double>(q - 8);
    };
    double max_k_err = 0.0;
    double max_v_err = 0.0;
    for (uint32_t h = 0; h < 32; ++h) {
      for (uint32_t d = 0; d < 128; ++d) {
        for (uint32_t r = 0; r < 512; r += 17) {
          const uint64_t idx = (static_cast<uint64_t>(h) * 128u + d) * 512u + r;
          const double wk_ref = q4_at(wk_q4, static_cast<uint64_t>(h) * 512u + r,
                                      d, 128u);
          const double wv_ref =
              q4_at(wv_q4, static_cast<uint64_t>(h) * 128u + d, r, 512u);
          max_k_err = std::max(max_k_err, std::abs(HalfValue(got_wk[idx]) - wk_ref));
          max_v_err = std::max(max_v_err, std::abs(HalfValue(got_wv[idx]) - wv_ref));
        }
      }
    }
    Expect(max_k_err < 1e-2 && max_v_err < 1e-2,
           "mla_build_kvb_f16_typed Q4_0 mismatch");
    (void)hipFree(d_wk_q4);
    (void)hipFree(d_wv_q4);
    (void)hipFree(d_wk_f16);
    (void)hipFree(d_wv_f16);
  }

  (void)hipFree(d_kva);
  (void)hipFree(d_kvn);
  (void)hipFree(d_cache);
  (void)hipFree(d_mpos);
  (void)hipFree(d_mq);
  (void)hipFree(d_mo);
  (void)hipFree(d_work);
}

// ----------------------------------------------------------------- MoE router

void TestRouteGrouped() {
  const uint32_t n = 6, n_exp = 512, n_groups = 8, topk_groups = 4, top_k = 8;
  const float scale = 2.5f;
  auto logits = Random(n * n_exp, -3.0f, 3.0f);
  auto bias = Random(n_exp, -0.5f, 0.5f);

  auto* d_logits = Device(logits);
  auto* d_bias = Device(bias);
  auto* d_ids = DeviceZeros<int32_t>(n * top_k);
  auto* d_weights = DeviceZeros<float>(n * top_k);

  Expect(ling32_route_grouped(d_logits, d_bias, d_ids, d_weights, n, n_exp,
                              n_groups, topk_groups, top_k, 1, scale,
                              nullptr) == 0,
         "route_grouped");

  auto got_ids = Host(d_ids, n * top_k);
  auto got_w = Host(d_weights, n * top_k);

  const uint32_t gsize = n_exp / n_groups;
  for (uint32_t t = 0; t < n; ++t) {
    std::vector<double> probs(n_exp), sel(n_exp);
    for (uint32_t e = 0; e < n_exp; ++e) {
      probs[e] = Sigmoid(logits[t * n_exp + e]);
      sel[e] = probs[e] + bias[e];
    }
    std::vector<std::pair<double, uint32_t>> gscores(n_groups);
    for (uint32_t g = 0; g < n_groups; ++g) {
      std::vector<double> vals(sel.begin() + g * gsize,
                               sel.begin() + (g + 1) * gsize);
      std::sort(vals.begin(), vals.end(), std::greater<double>());
      gscores[g] = {vals[0] + vals[1], g};
    }
    std::sort(gscores.begin(), gscores.end(),
              [](const auto& a, const auto& b) {
                return a.first != b.first ? a.first > b.first
                                          : a.second < b.second;
              });
    std::vector<bool> keep_g(n_groups, false);
    for (uint32_t i = 0; i < topk_groups; ++i)
      keep_g[gscores[i].second] = true;

    std::vector<std::pair<double, int32_t>> cand;
    for (uint32_t e = 0; e < n_exp; ++e) {
      if (keep_g[e / gsize])
        cand.push_back({sel[e], static_cast<int32_t>(e)});
    }
    std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) {
      return a.first != b.first ? a.first > b.first : a.second < b.second;
    });

    double sum = 0.0;
    for (uint32_t k = 0; k < top_k; ++k)
      sum += probs[static_cast<std::size_t>(cand[k].second)];
    const double denom = std::max(sum, 6.103515625e-5);

    std::vector<float> gw(top_k);
    std::vector<double> ww(top_k);
    for (uint32_t k = 0; k < top_k; ++k) {
      Expect(got_ids[t * top_k + k] == cand[k].second,
             "route_grouped id t=" + std::to_string(t) + " k=" +
                 std::to_string(k));
      gw[k] = got_w[t * top_k + k];
      ww[k] = probs[static_cast<std::size_t>(cand[k].second)] / denom * scale;
    }
    Near(gw, ww, 1e-5, "route_grouped weights t=" + std::to_string(t));
  }

  (void)hipFree(d_logits);
  (void)hipFree(d_bias);
  (void)hipFree(d_ids);
  (void)hipFree(d_weights);
}

// --------------------------------------------------------- FP16 WMMA Prefill

template<typename Block, typename ValFn>
void TestF16DenseType(int type, const char* name, std::size_t qk, ValFn val_fn,
                      std::vector<Block> (*gen_fn)(std::size_t)) {
  const uint32_t m = 272, k = 512, n = 145;  // > 128 to hit full + tail tiles
  auto w = gen_fn(static_cast<std::size_t>(m) * (k / qk));
  auto x = Random(n * k, -1.0f, 1.0f);
  auto add = Random(n * m, -1.0f, 1.0f);
  auto* d_w = Device(w);
  auto* d_x = Device(x);
  auto* d_add = Device(add);
  auto* d_y = DeviceZeros<float>(n * m);

  Expect(ling32_f16_dense(type, d_w, d_x, d_y, m, n, k, 1, 0, nullptr) == 0,
         std::string("f16_dense ") + name);
  std::vector<double> want(n * m, 0.0);
  for (uint32_t t = 0; t < n; ++t) {
    for (uint32_t r = 0; r < m; ++r) {
      double acc = 0.0;
      for (uint32_t c = 0; c < k; ++c)
        acc += val_fn(w, static_cast<std::size_t>(r) * k + c) * x[t * k + c];
      want[t * m + r] = acc;
    }
  }
  Near(Host(d_y, n * m), want, 5e-3, std::string("f16_dense ") + name);

  Expect(ling32_f16_dense_add(type, d_w, d_x, d_add, d_y, m, n, k, 0,
                              nullptr) == 0,
         std::string("f16_dense_add ") + name);
  for (std::size_t i = 0; i < want.size(); ++i) want[i] += add[i];
  Near(Host(d_y, n * m), want, 5e-3, std::string("f16_dense_add ") + name);

  (void)hipFree(d_w);
  (void)hipFree(d_x);
  (void)hipFree(d_add);
  (void)hipFree(d_y);
}

void TestF16WmmaSuite() {
  TestF16DenseType(LING32_TYPE_Q8_0, "Q8_0", 32, Q8_0Value, RandomQ8_0);
  TestF16DenseType(LING32_TYPE_Q4_0, "Q4_0", 32, Q4_0Value, RandomQ4_0);
  TestF16DenseType(LING32_TYPE_Q4_K, "Q4_K", 256, Q4_KValue, RandomQ4_K);
  TestF16DenseType(LING32_TYPE_Q5_K, "Q5_K", 256, Q5_KValue, RandomQ5_K);
  TestF16DenseType(LING32_TYPE_Q6_K, "Q6_K", 256, Q6_KValue, RandomQ6_K);

  // Test routed FP16 WMMA: fused Q4_K gate+up with bailingmoe3 clamp + Q5_K down
  const uint32_t n_exp = 16, top_k = 4, n = 40, m_mid = 128, k_in = 256,
                 m_out = 256;
  const uint32_t n_slots = n * top_k;
  auto eg = RandomQ4_K(static_cast<std::size_t>(n_exp) * m_mid * (k_in / 256));
  auto eu = RandomQ4_K(static_cast<std::size_t>(n_exp) * m_mid * (k_in / 256));
  auto ed = RandomQ5_K(static_cast<std::size_t>(n_exp) * m_out * (m_mid / 256));
  // Wait: down needs k % 256 == 0; use m_mid = 256!
  (void)ed;
  const uint32_t mid = 256;
  eg = RandomQ4_K(static_cast<std::size_t>(n_exp) * mid * (k_in / 256));
  eu = RandomQ4_K(static_cast<std::size_t>(n_exp) * mid * (k_in / 256));
  ed = RandomQ5_K(static_cast<std::size_t>(n_exp) * m_out * (mid / 256));
  auto x = Random(n * k_in, -1.0f, 1.0f);
  std::vector<int32_t> ids(n_slots);
  std::uniform_int_distribution<int32_t> edist(0, n_exp - 1);
  for (auto& id : ids) id = edist(g_rng);
  auto rw = Random(n_slots, 0.2f, 1.2f);

  std::vector<int32_t> rows(n_slots), bounds(n_exp + 1), tiles(n_slots + n_exp);
  const uint32_t n_tiles =
      ling32_f16_routed_plan(ids.data(), n_slots, n_exp, rows.data(),
                             bounds.data(), tiles.data());
  tiles.resize(n_tiles);

  auto* d_eg = Device(eg);
  auto* d_eu = Device(eu);
  auto* d_ed = Device(ed);
  auto* d_x = Device(x);
  auto* d_xh = DeviceZeros<uint16_t>(n * k_in);
  auto* d_rows = Device(rows);
  auto* d_bounds = Device(bounds);
  auto* d_tiles = Device(tiles);
  auto* d_rw = Device(rw);
  auto* d_mid_h = DeviceZeros<uint16_t>(n_slots * mid);
  auto* d_out = DeviceZeros<float>(n_slots * m_out);

  Expect(ling32_cast_f32_to_f16(d_x, d_xh, n * k_in, nullptr) == 0,
         "cast_f32_to_f16");
  const uint64_t eb_q4 = static_cast<uint64_t>(mid) * (k_in / 256) * sizeof(BlockQ4_K);
  const uint64_t eb_q5 = static_cast<uint64_t>(m_out) * (mid / 256) * sizeof(BlockQ5_K);
  Expect(ling32_f16_routed(LING32_TYPE_Q4_K, d_eg, d_eu, eb_q4, d_xh, top_k,
                           d_rows, d_bounds, d_tiles, n_tiles, d_rw, 2.0f,
                           d_mid_h, mid, k_in, nullptr) == 0,
         "f16_routed fused Q4_K");
  Expect(ling32_f16_routed(LING32_TYPE_Q5_K, d_ed, nullptr, eb_q5, d_mid_h, 1,
                           d_rows, d_bounds, d_tiles, n_tiles, nullptr, 0.0f,
                           d_out, m_out, mid, nullptr) == 0,
         "f16_routed Q5_K down");

  std::vector<double> wmid(n_slots * mid);
  for (uint32_t s = 0; s < n_slots; ++s) {
    const uint32_t t = s / top_k;
    const std::size_t e = static_cast<std::size_t>(ids[s]);
    for (uint32_t r = 0; r < mid; ++r) {
      double g = 0.0, u = 0.0;
      for (uint32_t c = 0; c < k_in; ++c) {
        const std::size_t idx = (e * mid + r) * k_in + c;
        g += Q4_KValue(eg, idx) * x[t * k_in + c];
        u += Q4_KValue(eu, idx) * x[t * k_in + c];
      }
      wmid[s * mid + r] =
          std::min(Silu(g), 2.0) * std::clamp(u, -2.0, 2.0) * rw[s];
    }
  }
  std::vector<double> wout(n_slots * m_out, 0.0);
  for (uint32_t s = 0; s < n_slots; ++s) {
    const std::size_t e = static_cast<std::size_t>(ids[s]);
    for (uint32_t r = 0; r < m_out; ++r) {
      double acc = 0.0;
      for (uint32_t c = 0; c < mid; ++c) {
        acc += Q5_KValue(ed, (e * m_out + r) * mid + c) * wmid[s * mid + c];
      }
      wout[s * m_out + r] = acc;
    }
  }
  Near(Host(d_out, n_slots * m_out), wout, 1e-2, "f16_routed Q4_K+Q5_K");

  // Test sgemm_nt
  const uint32_t sn = 37, sm = 65, sk = 130;
  auto sa = Random(sn * sk), sb = Random(sm * sk);
  auto* d_sa = Device(sa);
  auto* d_sb = Device(sb);
  auto* d_sc = DeviceZeros<float>(sn * sm);
  Expect(ling32_sgemm_nt(d_sa, d_sb, d_sc, sn, sm, sk, nullptr) == 0,
         "sgemm_nt");
  std::vector<double> wsc(sn * sm, 0.0);
  for (uint32_t i = 0; i < sn; ++i) {
    for (uint32_t j = 0; j < sm; ++j) {
      double acc = 0.0;
      for (uint32_t c = 0; c < sk; ++c) acc += sa[i * sk + c] * sb[j * sk + c];
      wsc[i * sm + j] = acc;
    }
  }
  Near(Host(d_sc, sn * sm), wsc, 1e-4, "sgemm_nt");

  (void)hipFree(d_eg);
  (void)hipFree(d_eu);
  (void)hipFree(d_ed);
  (void)hipFree(d_x);
  (void)hipFree(d_xh);
  (void)hipFree(d_rows);
  (void)hipFree(d_bounds);
  (void)hipFree(d_tiles);
  (void)hipFree(d_rw);
  (void)hipFree(d_mid_h);
  (void)hipFree(d_out);
  (void)hipFree(d_sa);
  (void)hipFree(d_sb);
  (void)hipFree(d_sc);
}

void TestFlashMlaAndFastKda() {
  std::mt19937 rng(2026);
  std::normal_distribution<float> dist(0.0f, 0.35f);

  // 1. Verify wave-per-row KdaRecurrenceBatchKernel (n=32 > 16) matches
  //    token-by-token KdaRecurrence128Kernel (n=1) bit-close.
  {
    constexpr uint32_t n = 32, nh = 4, d = 128, di = nh * d;
    std::vector<float> q(n * di), k(n * di), v(n * di), fa(n * di), ga(n * di);
    std::vector<float> beta(n * nh), dt(di), sa(nh), norm(d);
    std::vector<float> st_init(nh * d * d);
    for (auto& x : q) x = dist(rng);
    for (auto& x : k) x = dist(rng);
    for (auto& x : v) x = dist(rng);
    for (auto& x : fa) x = dist(rng);
    for (auto& x : ga) x = dist(rng);
    for (auto& x : beta) x = dist(rng);
    for (auto& x : dt) x = dist(rng);
    for (auto& x : sa) x = 0.5f + 0.5f * std::abs(dist(rng));
    for (auto& x : norm) x = 0.8f + 0.2f * dist(rng);
    for (auto& x : st_init) x = 0.1f * dist(rng);

    auto* dq = Device(q);
    auto* dk = Device(k);
    auto* dv = Device(v);
    auto* dfa = Device(fa);
    auto* dga = Device(ga);
    auto* db = Device(beta);
    auto* ddt = Device(dt);
    auto* dsa = Device(sa);
    auto* dnorm = Device(norm);
    auto* dst1 = Device(st_init);
    auto* dst2 = Device(st_init);
    std::vector<float> out_seq(n * di, 0.0f), out_bat(n * di, 0.0f);
    auto* do1 = Device(out_seq);
    auto* do2 = Device(out_bat);

    for (uint32_t t = 0; t < n; ++t) {
      Expect(ling32_kda_recurrence(dq + t * di, dk + t * di, dv + t * di,
                                   dfa + t * di, ddt, dsa, db + t * nh,
                                   dga + t * di, dnorm, dst1, do1 + t * di, 1,
                                   nh, -5.0f, 1e-6f, nullptr) == 0,
             "kda seq step");
    }
    Expect(ling32_kda_recurrence(dq, dk, dv, dfa, ddt, dsa, db, dga, dnorm,
                                 dst2, do2, n, nh, -5.0f, 1e-6f, nullptr) == 0,
           "kda batch");
    Expect(hipDeviceSynchronize() == hipSuccess, "sync kda batch");
    const auto to_dbl = [](const std::vector<float>& v) {
      return std::vector<double>(v.begin(), v.end());
    };
    Near(Host(do2, n * di), to_dbl(Host(do1, n * di)), 2e-5, "kda_batch_out");
    Near(Host(dst2, nh * d * d), to_dbl(Host(dst1, nh * d * d)), 2e-5,
         "kda_batch_state");
    (void)hipFree(dq);
    (void)hipFree(dk);
    (void)hipFree(dv);
    (void)hipFree(dfa);
    (void)hipFree(dga);
    (void)hipFree(db);
    (void)hipFree(ddt);
    (void)hipFree(dsa);
    (void)hipFree(dnorm);
    (void)hipFree(dst1);
    (void)hipFree(dst2);
    (void)hipFree(do1);
    (void)hipFree(do2);
  }

  // 2. Verify causal WMMA Flash-MLA (single strip AND 2-strip online merge)
  //    against FP64 CPU reference for heads=32, d_qk=192, d_v=128.
  {
    constexpr uint32_t n = 80, pos0 = 40, total_kv = pos0 + n;
    constexpr uint32_t nh = 32, dqk = 192, dv = 128;
    const float scale = 1.0f / std::sqrt(static_cast<float>(dqk));
    std::vector<float> qf(n * nh * dqk), kf(total_kv * nh * dqk),
        vf(total_kv * nh * dv);
    for (auto& x : qf) x = dist(rng);
    for (auto& x : kf) x = dist(rng);
    for (auto& x : vf) x = dist(rng);

    std::vector<uint16_t> qh(qf.size()), kh(kf.size()), vh(vf.size());
    auto* dqf = Device(qf);
    auto* dkf = Device(kf);
    auto* dvf = Device(vf);
    auto* dqh = Device(qh);
    auto* dkh = Device(kh);
    auto* dvh = Device(vh);
    Expect(ling32_cast_f32_to_f16(dqf, dqh, qf.size(), nullptr) == 0 &&
               ling32_cast_f32_to_f16(dkf, dkh, kf.size(), nullptr) == 0 &&
               ling32_cast_f32_to_f16(dvf, dvh, vf.size(), nullptr) == 0,
           "cast flash mla inputs");

    std::vector<float> zeros_o(n * nh * dv, 0.0f);
    std::vector<float> zeros_s(n * nh, 0.0f);
    auto* do_single = Device(zeros_o);
    auto* do_split = Device(zeros_o);
    auto* dm = Device(zeros_s);
    auto* dl = Device(zeros_s);

    // Single-strip launch
    Expect(ling32_mla_prefill_wmma(dqh, dkh, dvh, do_single, dm, dl, n, pos0, 0,
                                   total_kv, scale, 0, 1, nullptr) == 0,
           "flash mla single");
    // Two-strip launch (strip 0: 0..64, strip 1: 64..120)
    constexpr uint32_t split = 64;
    Expect(ling32_mla_prefill_wmma(dqh, dkh, dvh, do_split, dm, dl, n, pos0, 0,
                                   split, scale, 0, 0, nullptr) == 0 &&
               ling32_mla_prefill_wmma(dqh, dkh + split * nh * dqk,
                                       dvh + split * nh * dv, do_split, dm, dl,
                                       n, pos0, split, total_kv - split, scale,
                                       1, 1, nullptr) == 0,
           "flash mla 2-strip");
    Expect(hipDeviceSynchronize() == hipSuccess, "sync flash mla");

    const auto got_single = Host(do_single, zeros_o.size());
    const auto got_split = Host(do_split, zeros_o.size());
    Near(got_split, std::vector<double>(got_single.begin(), got_single.end()),
         2e-4, "flash_mla_2strip_vs_1strip");

    // FP64 CPU reference on head 0, head 15 and head 31
    double max_err = 0.0;
    for (uint32_t h : {0u, 15u, 31u}) {
      for (uint32_t t = 0; t < n; ++t) {
        const uint32_t k_lim = pos0 + t + 1;
        std::vector<double> sc(k_lim);
        double mx = -1e30;
        for (uint32_t s = 0; s < k_lim; ++s) {
          double dot = 0.0;
          for (uint32_t i = 0; i < dqk; ++i) {
            dot += static_cast<double>(qf[(t * nh + h) * dqk + i]) *
                   static_cast<double>(kf[(s * nh + h) * dqk + i]);
          }
          sc[s] = dot * scale;
          mx = std::max(mx, sc[s]);
        }
        double sum = 0.0;
        for (uint32_t s = 0; s < k_lim; ++s) {
          sc[s] = std::exp(sc[s] - mx);
          sum += sc[s];
        }
        for (uint32_t i = 0; i < dv; ++i) {
          double acc = 0.0;
          for (uint32_t s = 0; s < k_lim; ++s) {
            acc += (sc[s] / sum) * vf[(s * nh + h) * dv + i];
          }
          max_err = std::max(
              max_err, std::abs(got_single[(t * nh + h) * dv + i] - acc));
        }
      }
    }
    Expect(max_err < 3e-3, "flash_mla_fp64_ref");
    (void)hipFree(dqf);
    (void)hipFree(dkf);
    (void)hipFree(dvf);
    (void)hipFree(dqh);
    (void)hipFree(dkh);
    (void)hipFree(dvh);
    (void)hipFree(do_single);
    (void)hipFree(do_split);
    (void)hipFree(dm);
    (void)hipFree(dl);
  }
}

void TestAbsorbedMlaWmma() {
  constexpr uint32_t nh = 32, dk = 576, dv = 512;
  const float scale = 1.0f / std::sqrt(192.0f);

  auto run_case = [&](uint32_t n, uint32_t ring,
                      const std::vector<int32_t>& pos,
                      const std::string& label) {
    uint32_t max_keys = 0;
    for (int32_t p : pos) max_keys = std::max<uint32_t>(max_keys, p + 1);

    const auto qf = Random(static_cast<std::size_t>(n) * nh * dk, -0.5f, 0.5f);
    const auto cf = Random(static_cast<std::size_t>(ring) * dk, -0.5f, 0.5f);
    std::vector<uint16_t> qh(qf.size()), ch(cf.size());
    for (std::size_t i = 0; i < qf.size(); ++i) qh[i] = HalfBits(qf[i]);
    for (std::size_t i = 0; i < cf.size(); ++i) ch[i] = HalfBits(cf[i]);

    auto* d_qh = Device(qh);
    auto* d_ch = Device(ch);
    auto* d_pos = Device(pos);
    auto* d_out = DeviceZeros<float>(static_cast<std::size_t>(n) * nh * dv);
    const uint64_t work_n = ling32_mla_attention_wmma_work(n, max_keys);
    auto* d_work = work_n > 0 ? DeviceZeros<float>(work_n) : nullptr;
    // Poison work buffer with NaN/garbage to prove unused splits are cleared.
    if (d_work != nullptr) {
      std::vector<float> poison(work_n, 12345.0f);
      (void)hipMemcpy(d_work, poison.data(), work_n * sizeof(float),
                      hipMemcpyHostToDevice);
    }

    Expect(ling32_mla_attention_wmma(d_qh, d_ch, ring, d_pos, max_keys, scale,
                                     d_out, n, nh, dk, dv, d_work, work_n,
                                     nullptr) == 0,
           "abs_mla_wmma launch " + label);
    Expect(hipDeviceSynchronize() == hipSuccess, "abs_mla_wmma sync " + label);

    const auto got = Host(d_out, static_cast<std::size_t>(n) * nh * dv);

    // FP64 CPU reference on sampled tokens and heads (full check for n <= 8).
    std::vector<uint32_t> check_t;
    if (n <= 8) {
      for (uint32_t t = 0; t < n; ++t) check_t.push_back(t);
    } else {
      check_t = {0u, 1u, 31u, n / 2u, n - 2u, n - 1u};
    }
    const std::vector<uint32_t> check_h = {0u, 1u, 15u, 16u, 31u};
    double worst = 0.0;
    for (uint32_t t : check_t) {
      const uint32_t k_lim = static_cast<uint32_t>(pos[t]) + 1u;
      for (uint32_t h : check_h) {
        std::vector<double> sc(k_lim);
        double mx = -1e30;
        for (uint32_t s = 0; s < k_lim; ++s) {
          const uint32_t slot = s % ring;
          double dot = 0.0;
          for (uint32_t i = 0; i < dk; ++i) {
            dot += HalfValue(qh[(static_cast<std::size_t>(t) * nh + h) * dk +
                                i]) *
                   HalfValue(ch[static_cast<std::size_t>(slot) * dk + i]);
          }
          sc[s] = dot * scale;
          mx = std::max(mx, sc[s]);
        }
        double sum = 0.0;
        for (uint32_t s = 0; s < k_lim; ++s) {
          sc[s] = std::exp(sc[s] - mx);
          sum += sc[s];
        }
        for (uint32_t i = 0; i < dv; ++i) {
          double acc = 0.0;
          for (uint32_t s = 0; s < k_lim; ++s) {
            const uint32_t slot = s % ring;
            acc += (sc[s] / sum) *
                   HalfValue(ch[static_cast<std::size_t>(slot) * dk + i]);
          }
          const float g =
              got[(static_cast<std::size_t>(t) * nh + h) * dv + i];
          if (!std::isfinite(g)) {
            Expect(false, "abs_mla_wmma non-finite " + label);
            break;
          }
          worst = std::max(worst, std::fabs(static_cast<double>(g) - acc));
        }
      }
    }
    if (!(worst < 2e-3)) {
      std::fprintf(stderr, "FAIL abs_mla_wmma %s: max abs err %.4g\n",
                   label.c_str(), worst);
      ++g_failures;
    }

    (void)hipFree(d_qh);
    (void)hipFree(d_ch);
    (void)hipFree(d_pos);
    (void)hipFree(d_out);
    if (d_work != nullptr) (void)hipFree(d_work);
  };

  // n=1 single-split (short context) and multi-split (long + ring wrap).
  run_case(1, 64, {27}, "n1_short");
  run_case(1, 256, {543}, "n1_split_ring");
  // n=2 (kQTiles=4) with staggered causal positions.
  run_case(2, 512, {210, 415}, "n2_split");
  // n=3 (MTP verify, kQTiles=6, union shmem) with causal staircase.
  run_case(3, 512, {413, 414, 415}, "n3_mtp_verify");
  run_case(3, 512, {12, 13, 14}, "n3_short");
  // n=5 (odd tail token padding).
  run_case(5, 512, {199, 200, 201, 202, 203}, "n5_odd_tail");
  // n=96 (splits==1 direct-out prefill path).
  {
    std::vector<int32_t> pos(96);
    for (uint32_t t = 0; t < 96; ++t) pos[t] = static_cast<int32_t>(300 + t);
    run_case(96, 512, pos, "n96_direct_prefill");
  }
}

void TestGpuRoutedPlan() {
  // Verify GPU routed MoE plan against CPU routed plan (bounds, tiles, multiset)
  const uint32_t n_exp = 512, slots = 4096;
  const uint32_t max_tiles = slots / 128u + n_exp;
  std::vector<int32_t> ids(slots);
  for (uint32_t s = 0; s < slots; ++s) {
    ids[s] = static_cast<int32_t>((s * 37u + (s >> 3) * 13u) % n_exp);
  }
  std::vector<int32_t> c_rows(slots), c_bounds(n_exp + 1), c_tiles(max_tiles);
  const uint32_t c_nt = ling32_f16_routed_plan(
      ids.data(), slots, n_exp, c_rows.data(), c_bounds.data(), c_tiles.data());

  auto* d_ids = Device(ids);
  auto* d_rows = DeviceZeros<int32_t>(slots);
  auto* d_bounds = DeviceZeros<int32_t>(n_exp + 1);
  auto* d_cursors = DeviceZeros<int32_t>(n_exp);
  auto* d_tiles = DeviceZeros<int32_t>(max_tiles);
  Expect(ling32_f16_routed_plan_gpu(d_ids, slots, n_exp, d_rows, d_bounds,
                                    d_tiles, max_tiles, d_cursors,
                                    nullptr) == 0,
         "routed_plan_gpu");
  Expect(hipDeviceSynchronize() == hipSuccess, "routed_plan_gpu sync");
  const auto g_bounds = Host(d_bounds, n_exp + 1);
  const auto g_tiles = Host(d_tiles, max_tiles);
  const auto g_rows = Host(d_rows, slots);
  Expect(g_bounds == c_bounds, "routed_plan_gpu bounds");
  for (uint32_t t = 0; t < max_tiles; ++t) {
    const int32_t want = t < c_nt ? c_tiles[t] : -1;
    if (g_tiles[t] != want) {
      Expect(false, "routed_plan_gpu tiles");
      break;
    }
  }
  for (uint32_t e = 0; e < n_exp; ++e) {
    std::vector<int32_t> a(c_rows.begin() + c_bounds[e],
                           c_rows.begin() + c_bounds[e + 1]);
    std::vector<int32_t> b(g_rows.begin() + g_bounds[e],
                           g_rows.begin() + g_bounds[e + 1]);
    std::sort(a.begin(), a.end());
    std::sort(b.begin(), b.end());
    if (a != b) {
      Expect(false, "routed_plan_gpu rows");
      break;
    }
  }
  (void)hipFree(d_ids);
  (void)hipFree(d_rows);
  (void)hipFree(d_bounds);
  (void)hipFree(d_cursors);
  (void)hipFree(d_tiles);
}

void TestTop1ProbAndGatherRows() {
  for (uint32_t dim : {17u, 256u, 16384u, 157184u}) {
    std::vector<float> logits = Random(dim, -4.0f, 4.0f);
    const uint32_t peak = (dim * 7u) / 11u;
    logits[peak] = 11.5f;
    if (dim > 500) {
      logits[(peak + 137u) % dim] = 10.7f;
    }
    double max_v = -1e30;
    int32_t want_id = 0;
    for (uint32_t i = 0; i < dim; ++i) {
      if (logits[i] > max_v) {
        max_v = logits[i];
        want_id = static_cast<int32_t>(i);
      }
    }
    double sum_exp = 0.0;
    for (uint32_t i = 0; i < dim; ++i) {
      sum_exp += std::exp(static_cast<double>(logits[i]) - max_v);
    }
    const double want_prob = 1.0 / sum_exp;

    auto* d_logits = Device(logits);
    auto* d_id = DeviceZeros<int32_t>(1);
    auto* d_prob = DeviceZeros<float>(1);
    Expect(ling32_top1_prob(d_logits, dim, d_id, d_prob, nullptr) == 0,
           "top1_prob launch");
    const auto h_id = Host(d_id, 1);
    const auto h_prob = Host(d_prob, 1);
    Expect(h_id[0] == want_id, "top1_prob id dim=" + std::to_string(dim));
    Expect(std::fabs(static_cast<double>(h_prob[0]) - want_prob) < 1e-5,
           "top1_prob prob dim=" + std::to_string(dim));
    (void)hipFree(d_logits);
    (void)hipFree(d_id);
    (void)hipFree(d_prob);
  }

  for (uint64_t row_bytes : {2100ull, 103ull}) {
    constexpr uint32_t kSrcRows = 64;
    constexpr uint32_t kDstRows = 24;
    std::vector<uint8_t> src(kSrcRows * row_bytes);
    for (std::size_t i = 0; i < src.size(); ++i) {
      src[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);
    }
    std::vector<uint8_t> dst(kDstRows * row_bytes, 0xA5u);
    std::vector<int32_t> pairs;
    const uint32_t n_pairs = 16;
    for (uint32_t p = 0; p < n_pairs; ++p) {
      const int32_t dst_slot = static_cast<int32_t>((p * 5u + 3u) % kDstRows);
      const int32_t src_row = static_cast<int32_t>((p * 11u + 7u) % kSrcRows);
      pairs.push_back(dst_slot);
      pairs.push_back(src_row);
      std::memcpy(dst.data() + static_cast<std::size_t>(dst_slot) * row_bytes,
                  src.data() + static_cast<std::size_t>(src_row) * row_bytes,
                  row_bytes);
    }
    auto* d_src = Device(src);
    std::vector<uint8_t> dst_init(kDstRows * row_bytes, 0xA5u);
    auto* d_dst = Device(dst_init);
    auto* d_pairs = Device(pairs);
    Expect(ling32_gather_rows(d_src, d_dst, d_pairs, n_pairs, row_bytes,
                              nullptr) == 0,
           "gather_rows launch");
    const auto got = Host(d_dst, dst.size());
    Expect(got == dst,
           "gather_rows bytes row_bytes=" + std::to_string(row_bytes));
    (void)hipFree(d_src);
    (void)hipFree(d_dst);
    (void)hipFree(d_pairs);
  }
  std::printf("TestTop1ProbAndGatherRows: OK\n");
}

void BenchMla217k() {
  constexpr uint32_t nh = 32, dk = 576, dv = 512;
  constexpr uint32_t kCtx = 217000;
  const float scale = 1.0f / std::sqrt(192.0f);

  std::printf("\n=== MLA Benchmark at S=%u (gfx1151, 1 layer -> x8 for 7+1 MLA layers) ===\n",
              kCtx);

  auto* d_cache = DeviceZeros<uint16_t>(static_cast<std::size_t>(kCtx) * dk);
  auto* d_qf = DeviceZeros<float>(512ull * nh * dk);
  auto* d_qh = DeviceZeros<uint16_t>(512ull * nh * dk);
  auto* d_out = DeviceZeros<float>(512ull * nh * dv);
  const uint64_t work_max =
      std::max(ling32_mla_attention_work(32, nh),
               ling32_mla_attention_wmma_work(3, kCtx));
  auto* d_work = DeviceZeros<float>(work_max);

  hipEvent_t ev0, ev1;
  (void)hipEventCreate(&ev0);
  (void)hipEventCreate(&ev1);

  auto time_ms = [&](auto fn, int warmup, int iters) -> double {
    for (int i = 0; i < warmup; ++i) fn();
    (void)hipDeviceSynchronize();
    (void)hipEventRecord(ev0, nullptr);
    for (int i = 0; i < iters; ++i) fn();
    (void)hipEventRecord(ev1, nullptr);
    (void)hipEventSynchronize(ev1);
    float ms = 0.0f;
    (void)hipEventElapsedTime(&ms, ev0, ev1);
    return static_cast<double>(ms) / iters;
  };

  for (uint32_t n : {1u, 2u, 3u, 4u}) {
    std::vector<int32_t> pos(n);
    for (uint32_t t = 0; t < n; ++t) pos[t] = static_cast<int32_t>(kCtx - n + t);
    auto* d_pos = Device(pos);

    const double old_ms = time_ms(
        [&]() {
          (void)ling32_mla_attention(d_qf, d_cache, kCtx, d_pos, scale, d_out,
                                     n, nh, dk, dv, d_work, work_max, nullptr);
        },
        2, 5);
    const double new_ms = time_ms(
        [&]() {
          (void)ling32_cast_f32_to_f16(d_qf, d_qh,
                                       static_cast<uint64_t>(n) * nh * dk,
                                       nullptr);
          (void)ling32_mla_attention_wmma(d_qh, d_cache, kCtx, d_pos, kCtx,
                                          scale, d_out, n, nh, dk, dv, d_work,
                                          work_max, nullptr);
        },
        2, 10);
    std::printf("Decode n=%u: OLD FP32 = %6.2f ms/layer (x7=%5.1f ms) | "
                "NEW WMMA = %6.2f ms/layer (x7=%5.1f ms) | speedup = %.2fx\n",
                n, old_ms, old_ms * 7.0, new_ms, new_ms * 7.0,
                old_ms / new_ms);
    (void)hipFree(d_pos);
  }

  for (uint32_t n : {16u, 32u, 64u, 128u, 256u}) {
    std::vector<int32_t> pos(n);
    for (uint32_t t = 0; t < n; ++t) pos[t] = static_cast<int32_t>(kCtx - n + t);
    auto* d_pos = Device(pos);
    const double new_ms = time_ms(
        [&]() {
          (void)ling32_mla_attention_wmma(d_qh, d_cache, kCtx, d_pos, kCtx,
                                          scale, d_out, n, nh, dk, dv, d_work,
                                          work_max, nullptr);
        },
        1, 3);
    std::printf("Prefill absorbed WMMA n=%3u @ S=%u: %6.2f ms/layer (x8=%6.1f ms -> %.0f tok/s attn-only)\n",
                n, kCtx, new_ms, new_ms * 8.0,
                static_cast<double>(n) / (new_ms * 8.0 / 1000.0));
    (void)hipFree(d_pos);
  }

  // Also benchmark Non-Absorbed Flash-MLA prefill kernel (attention-only,
  // excluding wk_b/wv_b GEMM) over 4096-row KV strips across S=217000.
  {
    constexpr uint32_t kStrip = 4096;
    auto* d_q16_p = DeviceZeros<uint16_t>(4096ull * nh * 192);
    auto* d_k16_p = DeviceZeros<uint16_t>(static_cast<std::size_t>(kStrip) * nh * 192);
    auto* d_v16_p = DeviceZeros<uint16_t>(static_cast<std::size_t>(kStrip) * nh * 128);
    auto* d_o_p = DeviceZeros<float>(4096ull * nh * 128);
    auto* d_m_p = DeviceZeros<float>(4096ull * nh);
    auto* d_l_p = DeviceZeros<float>(4096ull * nh);
    for (uint32_t n : {64u, 256u, 1024u, 2048u, 4096u}) {
      const uint32_t pos0 = kCtx - n;
      const double pf_ms = time_ms(
          [&]() {
            for (uint32_t kv0 = 0; kv0 < kCtx; kv0 += kStrip) {
              const uint32_t rows = std::min(kStrip, kCtx - kv0);
              (void)ling32_mla_prefill_wmma(
                  d_q16_p, d_k16_p, d_v16_p, d_o_p, d_m_p, d_l_p, n, pos0, kv0,
                  rows, scale, kv0 > 0 ? 1 : 0, kv0 + rows >= kCtx ? 1 : 0,
                  nullptr);
            }
          },
          1, 2);
      std::printf("Prefill non-abs WMMA  n=%4u @ S=%u: %6.2f ms/layer (x8=%6.1f ms -> %.0f tok/s attn-only)\n",
                  n, kCtx, pf_ms, pf_ms * 8.0,
                  static_cast<double>(n) / (pf_ms * 8.0 / 1000.0));
    }
    (void)hipFree(d_q16_p);
    (void)hipFree(d_k16_p);
    (void)hipFree(d_v16_p);
    (void)hipFree(d_o_p);
    (void)hipFree(d_m_p);
    (void)hipFree(d_l_p);
  }

  (void)hipEventDestroy(ev0);
  (void)hipEventDestroy(ev1);
  (void)hipFree(d_cache);
  (void)hipFree(d_qf);
  (void)hipFree(d_qh);
  (void)hipFree(d_out);
  (void)hipFree(d_work);
}

}  // namespace

int main(int argc, char** argv) {
  int count = 0;
  if (hipGetDeviceCount(&count) != hipSuccess || count <= 0) {
    std::fprintf(stderr, "No HIP device; skipping.\n");
    return 77;
  }

  if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
    BenchMla217k();
    return 0;
  }

  TestBasicOps();
  TestGemvSuite();
  TestKdaSuite();
  TestMlaSuite();
  TestRouteGrouped();
  TestF16WmmaSuite();
  TestFlashMlaAndFastKda();
  TestAbsorbedMlaWmma();
  TestGpuRoutedPlan();
  TestTop1ProbAndGatherRows();

  if (g_failures != 0) {
    std::fprintf(stderr, "ling32air_kernels_test: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("ling32air_kernels_test: all checks passed\n");
  return 0;
}

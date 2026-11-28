// Ling-3.2-air ling3vl (qwen3_moe_vit) vision tower and spatial merger on
// gfx1151, matching llama.cpp tools/mtmd/models/ling3vl.cpp.
#include "runtime/ling32_vision.hpp"

#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/sha256.hpp>
#include <string_view>
#include <type_traits>
#include <variant>

#include "kernels/rocm/ling32_vision.h"

namespace gufo::models::ling32_air {
namespace {

constexpr std::uint32_t kHidden = 1152;
constexpr std::uint32_t kHeads = 16;
constexpr std::uint32_t kHeadDim = kHidden / kHeads;  // 72
constexpr std::uint32_t kFfn = 4304;
constexpr std::uint32_t kLayers = 27;
constexpr std::uint32_t kPatchValues =
    3 * VisionEncoder::kPatch * VisionEncoder::kPatch;  // 768

float HalfBitsToFloat(std::uint16_t h) {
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

std::uint16_t FloatToHalfBits(float v) {
  std::uint32_t x = 0;
  std::memcpy(&x, &v, sizeof x);
  const std::uint32_t sign = (x >> 16) & 0x8000u;
  const std::int32_t exp =
      static_cast<std::int32_t>((x >> 23) & 0xffu) - 127 + 15;
  std::uint32_t mant = x & 0x7fffffu;
  if (exp >= 31) return static_cast<std::uint16_t>(sign | 0x7bffu);
  if (exp <= 0) {
    if (exp < -10) return static_cast<std::uint16_t>(sign);
    mant |= 0x800000u;
    const std::uint32_t shift = static_cast<std::uint32_t>(14 - exp);
    std::uint32_t half = mant >> shift;
    const std::uint32_t rest = mant & ((1u << shift) - 1);
    const std::uint32_t mid = 1u << (shift - 1);
    if (rest > mid || (rest == mid && (half & 1u))) ++half;
    return static_cast<std::uint16_t>(sign | half);
  }
  std::uint32_t half = (static_cast<std::uint32_t>(exp) << 10) | (mant >> 13);
  const std::uint32_t rest = mant & 0x1fffu;
  if (rest > 0x1000u || (rest == 0x1000u && (half & 1u))) ++half;
  if (half >= 0x7c00u) half = 0x7bffu;
  return static_cast<std::uint16_t>(sign | half);
}

bool Fail(std::string* error, std::string message) {
  if (error) *error = std::move(message);
  return false;
}

std::string HipError(std::string_view what, hipError_t status) {
  return "ling32 vision: " + std::string(what) + ": " +
         hipGetErrorString(status);
}

#define L32V_CHECK(expr)                                         \
  do {                                                           \
    if ((expr) != 0)                                             \
      return Fail(error, "ling32 vision: kernel failed: " #expr); \
  } while (0)

template <typename T>
struct DevBuf {
  T* data = nullptr;
  ~DevBuf() {
    if (data) (void)hipFree(data);
  }
  bool Allocate(std::uint64_t count, std::string* error) {
    const hipError_t status =
        hipMalloc(&data, std::max<std::uint64_t>(count, 1) * sizeof(T));
    if (status != hipSuccess) {
      data = nullptr;
      return Fail(error, HipError("scratch allocation", status));
    }
    return true;
  }
};

bool TensorToF32(const core::GgufTensorInfo& t, std::vector<float>* out,
                 std::string* error) {
  const std::uint64_t count = t.ElementCount();
  out->resize(count);
  if (t.type == core::GgmlType::kF32) {
    std::memcpy(out->data(), t.data, count * sizeof(float));
    return true;
  }
  if (t.type == core::GgmlType::kF16) {
    const auto* src = static_cast<const std::uint16_t*>(t.data);
    for (std::uint64_t i = 0; i < count; ++i) (*out)[i] = HalfBitsToFloat(src[i]);
    return true;
  }
  if (t.type == core::GgmlType::kBF16) {
    const auto* src = static_cast<const std::uint16_t*>(t.data);
    for (std::uint64_t i = 0; i < count; ++i) {
      const std::uint32_t bits = std::uint32_t{src[i]} << 16;
      std::memcpy(&(*out)[i], &bits, sizeof bits);
    }
    return true;
  }
  return Fail(error, "ling32 vision: unsupported tensor type for " +
                         std::string(t.name));
}

}  // namespace

struct VisionEncoder::Layer {
  const float* ln1_w = nullptr;
  const float* ln1_b = nullptr;
  const std::uint16_t* qkv_w = nullptr;  // [3 * kHidden][kHidden] F16
  const float* qkv_b = nullptr;          // [3 * kHidden] F32
  const std::uint16_t* o_w = nullptr;    // [kHidden][kHidden] F16
  const float* o_b = nullptr;            // [kHidden] F32
  const float* ln2_w = nullptr;
  const float* ln2_b = nullptr;
  const std::uint16_t* up_w = nullptr;    // [kFfn][kHidden] F16
  const float* up_b = nullptr;            // [kFfn] F32
  const std::uint16_t* down_w = nullptr;  // [kHidden][kFfn] F16
  const float* down_b = nullptr;          // [kHidden] F32
};

DeviceRows::~DeviceRows() {
  if (data_) (void)hipFree(data_);
}

VisionEncoder::~VisionEncoder() {
  if (blas_) (void)hipblasDestroy(static_cast<hipblasHandle_t>(blas_));
  if (stream_) {
    (void)hipStreamSynchronize(stream_);
    (void)hipStreamDestroy(stream_);
  }
  for (void* p : allocations_) (void)hipFree(p);
}

bool VisionEncoder::GemmF16(const std::uint16_t* w, const std::uint16_t* x,
                            float* y, const float* bias, const float* residual,
                            std::uint32_t rows, std::uint32_t out,
                            std::uint32_t in, std::string* error) {
  if (residual && residual != y) {
    if (hipMemcpyAsync(y, residual, std::size_t{rows} * out * sizeof(float),
                       hipMemcpyDeviceToDevice, stream_) != hipSuccess) {
      return Fail(error, "ling32 vision: residual copy failed");
    }
  }
  const float alpha = 1.0f;
  const float beta = residual ? 1.0f : 0.0f;
  if (hipblasGemmEx(static_cast<hipblasHandle_t>(blas_), HIPBLAS_OP_T,
                    HIPBLAS_OP_N, static_cast<int>(out), static_cast<int>(rows),
                    static_cast<int>(in), &alpha, w, HIP_R_16F,
                    static_cast<int>(in), x, HIP_R_16F, static_cast<int>(in),
                    &beta, y, HIP_R_32F, static_cast<int>(out),
                    HIPBLAS_COMPUTE_32F,
                    HIPBLAS_GEMM_DEFAULT) != HIPBLAS_STATUS_SUCCESS) {
    return Fail(error, "ling32 vision: hipblasGemmEx failed");
  }
  if (bias && ling32_vis_bias_add(y, bias, rows, out, stream_) != 0) {
    return Fail(error, "ling32 vision: bias add failed");
  }
  return true;
}

std::unique_ptr<VisionEncoder> VisionEncoder::Load(const std::string& path,
                                                   std::uint32_t out_width,
                                                   hipStream_t /*unused*/,
                                                   std::string* error) {
  auto reader = core::GgufReader::OpenFile(path, error);
  if (!reader) return nullptr;
  const core::GgufReader& r = *reader;

  const auto proj_type = r.GetMetadataString("clip.projector_type");
  if (!proj_type || *proj_type != "ling3vl") {
    Fail(error,
         "ling32 vision: " + path +
             " is not a Ling-3.2-air mmproj (clip.projector_type ling3vl)");
    return nullptr;
  }
  if (r.GetMetadataUint32("clip.vision.embedding_length").value_or(0) !=
          kHidden ||
      r.GetMetadataUint32("clip.vision.block_count").value_or(0) != kLayers ||
      r.GetMetadataUint32("clip.vision.attention.head_count").value_or(0) !=
          kHeads ||
      r.GetMetadataUint32("clip.vision.feed_forward_length").value_or(0) !=
          kFfn ||
      r.GetMetadataUint32("clip.vision.patch_size").value_or(0) != kPatch ||
      r.GetMetadataUint32("clip.vision.spatial_merge_size").value_or(kMerge) !=
          kMerge ||
      r.GetMetadataUint32("clip.vision.projection_dim").value_or(0) !=
          out_width) {
    Fail(error, "ling32 vision: unexpected mmproj shape");
    return nullptr;
  }

  std::unique_ptr<VisionEncoder> e(new VisionEncoder());
  e->path_ = path;
  e->out_width_ = out_width;
  e->norm_eps_ =
      r.GetMetadataFloat32("clip.vision.attention.layer_norm_epsilon")
          .value_or(1e-6f);

  const auto read_rgb3 = [&](std::string_view key, std::array<float, 3>* dst) {
    if (const auto* meta = r.FindMetadata(key)) {
      if (const auto* arr = std::get_if<std::vector<double>>(&meta->value);
          arr && arr->size() == 3) {
        for (int c = 0; c < 3; ++c) (*dst)[c] = static_cast<float>((*arr)[c]);
      }
    }
  };
  read_rgb3("clip.vision.image_mean", &e->image_mean_);
  read_rgb3("clip.vision.image_std", &e->image_std_);

  if (hipStreamCreateWithFlags(&e->stream_, hipStreamNonBlocking) !=
      hipSuccess) {
    Fail(error, "ling32 vision: hipStreamCreateWithFlags failed");
    return nullptr;
  }
  hipblasHandle_t blas = nullptr;
  if (hipblasCreate(&blas) != HIPBLAS_STATUS_SUCCESS ||
      hipblasSetStream(blas, e->stream_) != HIPBLAS_STATUS_SUCCESS) {
    if (blas) (void)hipblasDestroy(blas);
    Fail(error, "ling32 vision: hipblasCreate failed");
    return nullptr;
  }
  e->blas_ = blas;

  const auto upload_bytes = [&](const void* src, std::uint64_t bytes,
                                void** out_dev) -> bool {
    void* dev = nullptr;
    const hipError_t status = hipMalloc(&dev, bytes);
    if (status != hipSuccess) {
      return Fail(error, HipError("weight allocation", status));
    }
    e->allocations_.push_back(dev);
    if (hipMemcpy(dev, src, bytes, hipMemcpyHostToDevice) != hipSuccess) {
      return Fail(error, "ling32 vision: weight upload failed");
    }
    e->resident_bytes_ += bytes;
    *out_dev = dev;
    return true;
  };

  std::vector<float> host;
  std::vector<std::uint16_t> halves;
  const auto get = [&](const std::string& name, std::uint64_t count,
                       auto** out) -> bool {
    using T = std::remove_const_t<
        std::remove_pointer_t<std::remove_pointer_t<decltype(out)>>>;
    constexpr bool kHalf = std::is_same_v<T, std::uint16_t>;
    const auto* t = r.FindTensor(name);
    if (!t) return Fail(error, "ling32 vision: missing tensor " + name);
    if (t->ElementCount() != count) {
      return Fail(error, "ling32 vision: unexpected size of " + name);
    }
    void* dev = nullptr;
    if constexpr (kHalf) {
      if (t->type == core::GgmlType::kF16) {
        if (!upload_bytes(t->data, count * sizeof(std::uint16_t), &dev)) {
          return false;
        }
      } else {
        if (!TensorToF32(*t, &host, error)) return false;
        halves.resize(count);
        for (std::uint64_t i = 0; i < count; ++i) {
          halves[i] = FloatToHalfBits(host[i]);
        }
        if (!upload_bytes(halves.data(), count * sizeof(std::uint16_t), &dev)) {
          return false;
        }
      }
    } else {
      if (t->type == core::GgmlType::kF32) {
        if (!upload_bytes(t->data, count * sizeof(float), &dev)) return false;
      } else {
        if (!TensorToF32(*t, &host, error)) return false;
        if (!upload_bytes(host.data(), count * sizeof(float), &dev)) {
          return false;
        }
      }
    }
    *out = static_cast<const T*>(dev);
    return true;
  };

  // Pre-sum temporal_patch_size=2 patch embeddings (w0 + w1) for still images.
  const std::uint64_t patch_elems = std::uint64_t{kHidden} * kPatchValues;
  const auto* pw0 = r.FindTensor("v.patch_embd.weight");
  const auto* pw1 = r.FindTensor("v.patch_embd.weight.1");
  if (!pw0 || pw0->ElementCount() != patch_elems) {
    Fail(error, "ling32 vision: missing or invalid v.patch_embd.weight");
    return nullptr;
  }
  std::vector<float> p0, p1;
  if (!TensorToF32(*pw0, &p0, error)) return nullptr;
  if (pw1) {
    if (pw1->ElementCount() != patch_elems || !TensorToF32(*pw1, &p1, error)) {
      Fail(error, "ling32 vision: invalid v.patch_embd.weight.1");
      return nullptr;
    }
    for (std::uint64_t i = 0; i < patch_elems; ++i) p0[i] += p1[i];
  }
  halves.resize(patch_elems);
  for (std::uint64_t i = 0; i < patch_elems; ++i) {
    halves[i] = FloatToHalfBits(p0[i]);
  }
  void* patch_dev = nullptr;
  if (!upload_bytes(halves.data(), patch_elems * sizeof(std::uint16_t),
                    &patch_dev)) {
    return nullptr;
  }
  e->patch_w_ = static_cast<const std::uint16_t*>(patch_dev);

  bool ok =
      get("v.patch_embd.bias", kHidden, &e->patch_b_) &&
      get("mm.input_norm.weight", kHidden, &e->mm_norm_w_) &&
      get("mm.input_norm.bias", kHidden, &e->mm_norm_b_) &&
      get("mm.0.weight", std::uint64_t{out_width} * (4 * kHidden),
          &e->mm0_w_) &&
      get("mm.0.bias", out_width, &e->mm0_b_) &&
      get("mm.2.weight", std::uint64_t{out_width} * out_width, &e->mm2_w_) &&
      get("mm.2.bias", out_width, &e->mm2_b_);

  e->layers_.resize(kLayers);
  for (std::uint32_t i = 0; ok && i < kLayers; ++i) {
    Layer& l = e->layers_[i];
    const std::string p = "v.blk." + std::to_string(i) + ".";
    const std::uint64_t sq = std::uint64_t{kHidden} * kHidden;
    const std::uint64_t ff = std::uint64_t{kHidden} * kFfn;
    ok = get(p + "ln1.weight", kHidden, &l.ln1_w) &&
         get(p + "ln1.bias", kHidden, &l.ln1_b) &&
         get(p + "attn_qkv.weight", 3 * sq, &l.qkv_w) &&
         get(p + "attn_qkv.bias", 3 * kHidden, &l.qkv_b) &&
         get(p + "attn_out.weight", sq, &l.o_w) &&
         get(p + "attn_out.bias", kHidden, &l.o_b) &&
         get(p + "ln2.weight", kHidden, &l.ln2_w) &&
         get(p + "ln2.bias", kHidden, &l.ln2_b) &&
         get(p + "ffn_up.weight", ff, &l.up_w) &&
         get(p + "ffn_up.bias", kFfn, &l.up_b) &&
         get(p + "ffn_down.weight", ff, &l.down_w) &&
         get(p + "ffn_down.bias", kHidden, &l.down_b);
  }
  if (!ok) return nullptr;

  const auto* positions = r.FindTensor("v.position_embd.weight");
  if (!positions || positions->dimensions.size() != 2 ||
      positions->dimensions[0] != kHidden ||
      !TensorToF32(*positions, &e->positions_, error)) {
    Fail(error, "ling32 vision: missing or invalid v.position_embd.weight");
    return nullptr;
  }
  const auto cells = positions->dimensions[1];
  e->grid_ = static_cast<std::uint32_t>(
      std::lround(std::sqrt(static_cast<double>(cells))));
  if (std::uint64_t{e->grid_} * e->grid_ != cells) {
    Fail(error, "ling32 vision: position embedding grid is not square");
    return nullptr;
  }
  return e;
}

const std::string& VisionEncoder::Identity() const {
  std::call_once(identity_once_,
                 [&] { identity_ = crypto::Sha256FileHex(path_); });
  return identity_;
}

std::shared_ptr<const DeviceRows> VisionEncoder::Encode(
    const std::uint8_t* rgb, std::uint32_t width, std::uint32_t height,
    std::string* error) {
  if (width == 0 || height == 0 || width % kFactor != 0 ||
      height % kFactor != 0) {
    Fail(error, "ling32 vision: image sides must be positive multiples of 32");
    return nullptr;
  }
  const std::uint32_t gh = height / kPatch;
  const std::uint32_t gw = width / kPatch;
  const std::uint32_t n = gh * gw;
  const std::uint32_t oh = gh / kMerge;
  const std::uint32_t ow = gw / kMerge;
  const std::uint32_t merged = oh * ow;
  hipStream_t st = stream_;

  // Bilinear align_corners=true taps for 48x48 learned position grid.
  struct Tap {
    std::uint32_t i0, i1;
    float l0, l1;
  };
  const auto taps = [&](std::uint32_t side) {
    std::vector<Tap> result(side);
    for (std::uint32_t d = 0; d < side; ++d) {
      if (side <= 1 || grid_ <= 1) {
        result[d] = {0, 0, 1.0f, 0.0f};
      } else {
        const double src = static_cast<double>(d) *
                           static_cast<double>(grid_ - 1) /
                           static_cast<double>(side - 1);
        const auto i0 = static_cast<std::uint32_t>(std::floor(src));
        const std::uint32_t i1 = std::min(i0 + 1, grid_ - 1);
        const float l1 = static_cast<float>(src - static_cast<double>(i0));
        result[d] = {i0, i1, 1.0f - l1, l1};
      }
    }
    return result;
  };
  const auto ty_taps = taps(gh);
  const auto tx_taps = taps(gw);

  // Extract normalized patches, 2D RoPE (y, x), and interpolated position
  // embeddings in 2x2 spatial-merge block order (ty, tx, dy, dx).
  std::vector<float> patches(std::size_t{n} * kPatchValues);
  std::vector<float> pos(std::size_t{n} * kHidden);
  std::vector<std::int32_t> pos_yx(std::size_t{n} * 2);

  std::size_t idx = 0;
  for (std::uint32_t ty = 0; ty < oh; ++ty) {
    for (std::uint32_t tx = 0; tx < ow; ++tx) {
      for (std::uint32_t dy = 0; dy < kMerge; ++dy) {
        for (std::uint32_t dx = 0; dx < kMerge; ++dx) {
          const std::uint32_t py = ty * kMerge + dy;
          const std::uint32_t px = tx * kMerge + dx;

          pos_yx[2 * idx] = static_cast<std::int32_t>(py);
          pos_yx[2 * idx + 1] = static_cast<std::int32_t>(px);

          float* p_out = patches.data() + idx * kPatchValues;
          for (std::uint32_t c = 0; c < 3; ++c) {
            const float mean = image_mean_[c];
            const float inv_std = 1.0f / image_std_[c];
            for (std::uint32_t y = 0; y < kPatch; ++y) {
              for (std::uint32_t x = 0; x < kPatch; ++x) {
                const std::size_t at =
                    ((std::size_t{py} * kPatch + y) * width + px * kPatch + x) *
                        3 +
                    c;
                const float v =
                    static_cast<float>(rgb[at]) * (1.0f / 255.0f);
                p_out[(c * kPatch + y) * kPatch + x] = (v - mean) * inv_std;
              }
            }
          }

          const Tap& yt = ty_taps[py];
          const Tap& xt = tx_taps[px];
          const float* p00 =
              positions_.data() + (std::size_t{yt.i0} * grid_ + xt.i0) * kHidden;
          const float* p01 =
              positions_.data() + (std::size_t{yt.i0} * grid_ + xt.i1) * kHidden;
          const float* p10 =
              positions_.data() + (std::size_t{yt.i1} * grid_ + xt.i0) * kHidden;
          const float* p11 =
              positions_.data() + (std::size_t{yt.i1} * grid_ + xt.i1) * kHidden;
          float* pos_out = pos.data() + idx * kHidden;
          for (std::uint32_t d = 0; d < kHidden; ++d) {
            pos_out[d] = yt.l0 * (xt.l0 * p00[d] + xt.l1 * p01[d]) +
                         yt.l1 * (xt.l0 * p10[d] + xt.l1 * p11[d]);
          }
          ++idx;
        }
      }
    }
  }

  const std::uint64_t attn_halves =
      std::uint64_t{kHeads} * 80 * ling32_vis_attn_padded(n);
  const std::uint64_t xh_halves =
      std::max<std::uint64_t>(std::uint64_t{n} * kFfn,
                              std::uint64_t{merged} * out_width_);
  DevBuf<float> in, x, pos_dev, ffn, m1, out;
  DevBuf<std::uint16_t> qh, kh, vt, xh;
  DevBuf<std::int32_t> pos_yx_dev;
  if (!in.Allocate(std::uint64_t{n} * kPatchValues, error) ||
      !x.Allocate(std::uint64_t{n} * kHidden, error) ||
      !pos_dev.Allocate(std::uint64_t{n} * kHidden, error) ||
      !ffn.Allocate(std::uint64_t{n} * kFfn, error) ||
      !qh.Allocate(attn_halves, error) || !kh.Allocate(attn_halves, error) ||
      !vt.Allocate(attn_halves, error) || !xh.Allocate(xh_halves, error) ||
      !m1.Allocate(std::uint64_t{merged} * out_width_, error) ||
      !out.Allocate(std::uint64_t{merged} * out_width_, error) ||
      !pos_yx_dev.Allocate(std::uint64_t{n} * 2, error)) {
    return nullptr;
  }

  const auto run = [&]() -> bool {
    if (hipMemcpyAsync(in.data, patches.data(), patches.size() * sizeof(float),
                       hipMemcpyHostToDevice, st) != hipSuccess ||
        hipMemcpyAsync(pos_dev.data, pos.data(), pos.size() * sizeof(float),
                       hipMemcpyHostToDevice, st) != hipSuccess ||
        hipMemcpyAsync(pos_yx_dev.data, pos_yx.data(),
                       pos_yx.size() * sizeof(std::int32_t),
                       hipMemcpyHostToDevice, st) != hipSuccess) {
      return Fail(error, "ling32 vision: host-to-device upload failed");
    }

    // 1. Patch embedding + bias + interpolated position embeddings.
    L32V_CHECK(ling32_vis_to_half(in.data, xh.data,
                                  std::uint64_t{n} * kPatchValues, st));
    if (!GemmF16(patch_w_, xh.data, x.data, patch_b_, pos_dev.data, n, kHidden,
                 kPatchValues, error)) {
      return false;
    }

    // 2. 27 ViT layers (pre-LN, fused QKV + 2D Vision RoPE + bidirectional
    //    WMMA attention, tanh-GELU MLP).
    const float scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
    for (const Layer& l : layers_) {
      L32V_CHECK(ling32_vis_layer_norm_half(x.data, l.ln1_w, l.ln1_b, xh.data,
                                            n, kHidden, norm_eps_, st));
      if (!GemmF16(l.qkv_w, xh.data, ffn.data, l.qkv_b, nullptr, n, 3 * kHidden,
                   kHidden, error)) {
        return false;
      }
      L32V_CHECK(ling32_vis_attention(ffn.data, pos_yx_dev.data, scale, qh.data,
                                      kh.data, vt.data, xh.data, n, st));
      if (!GemmF16(l.o_w, xh.data, x.data, l.o_b, x.data, n, kHidden, kHidden,
                   error)) {
        return false;
      }

      L32V_CHECK(ling32_vis_layer_norm_half(x.data, l.ln2_w, l.ln2_b, xh.data,
                                            n, kHidden, norm_eps_, st));
      if (!GemmF16(l.up_w, xh.data, ffn.data, l.up_b, nullptr, n, kFfn, kHidden,
                   error)) {
        return false;
      }
      L32V_CHECK(ling32_vis_gelu_tanh_half(ffn.data, xh.data,
                                           std::uint64_t{n} * kFfn, st));
      if (!GemmF16(l.down_w, xh.data, x.data, l.down_b, x.data, n, kHidden,
                   kFfn, error)) {
        return false;
      }
    }

    // 3. Merger LayerNorm (per-patch 1152) -> zero-copy 2x2 merge (4608) ->
    //    mm.0 (4608 -> 2560) -> tanh GELU -> mm.2 (2560 -> 2560).
    L32V_CHECK(ling32_vis_layer_norm_half(x.data, mm_norm_w_, mm_norm_b_,
                                          xh.data, n, kHidden, norm_eps_, st));
    if (!GemmF16(mm0_w_, xh.data, m1.data, mm0_b_, nullptr, merged, out_width_,
                 4 * kHidden, error)) {
      return false;
    }
    L32V_CHECK(ling32_vis_gelu_tanh_half(
        m1.data, xh.data, std::uint64_t{merged} * out_width_, st));
    if (!GemmF16(mm2_w_, xh.data, out.data, mm2_b_, nullptr, merged, out_width_,
                 out_width_, error)) {
      return false;
    }

    const hipError_t status = hipStreamSynchronize(st);
    if (status != hipSuccess) {
      return Fail(error, HipError("encode sync", status));
    }
    return true;
  };

  if (!run()) {
    (void)hipStreamSynchronize(st);
    return nullptr;
  }
  auto result = std::make_shared<DeviceRows>(out.data, merged, out_width_);
  out.data = nullptr;
  return result;
}

}  // namespace gufo::models::ling32_air

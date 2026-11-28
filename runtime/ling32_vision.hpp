#ifndef LING32AIR_RUNTIME_LING32_VISION_HPP_
#define LING32AIR_RUNTIME_LING32_VISION_HPP_

// Ling-3.2-air ling3vl (qwen3_moe_vit) vision tower and 2x2 spatial merger
// from mmproj-Ling-3.2-air-f16.gguf on gfx1151.

#include <hip/hip_runtime_api.h>

#include <array>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace gufo::models::ling32_air {

/// Device rows [rows][width] of FP32 language-model input embeddings.
class DeviceRows {
 public:
  DeviceRows(float* data, std::uint32_t rows, std::uint32_t width)
      : data_(data), rows_(rows), width_(width) {}
  ~DeviceRows();
  DeviceRows(const DeviceRows&) = delete;
  DeviceRows& operator=(const DeviceRows&) = delete;
  [[nodiscard]] const float* data() const { return data_; }
  [[nodiscard]] std::uint32_t rows() const { return rows_; }
  [[nodiscard]] std::uint32_t width() const { return width_; }

 private:
  float* data_;
  std::uint32_t rows_;
  std::uint32_t width_;
};

/// Ling-3.2-air ling3vl vision encoder: 27-layer ViT (1152 hidden, 16 heads,
/// 4304 FFN, 2D Vision RoPE, align_corners bilinear 48x48 position grid,
/// temporal_patch_size=2 Conv3D) + LayerNorm + 2x2 spatial merge + 2-layer
/// tanh-GELU MLP (4608 -> 2560 -> 2560).
class VisionEncoder {
 public:
  static constexpr std::uint32_t kPatch = 16;
  static constexpr std::uint32_t kMerge = 2;
  static constexpr std::uint32_t kFactor = kPatch * kMerge;  // 32

  ~VisionEncoder();
  VisionEncoder(const VisionEncoder&) = delete;
  VisionEncoder& operator=(const VisionEncoder&) = delete;

  [[nodiscard]] static std::unique_ptr<VisionEncoder> Load(
      const std::string& path, std::uint32_t out_width, hipStream_t stream,
      std::string* error);

  [[nodiscard]] const std::string& Identity() const;
  [[nodiscard]] std::uint64_t ResidentBytes() const noexcept {
    return resident_bytes_;
  }

  /// Encodes RGB8 pixels [height][width][3]; both sides must be positive
  /// multiples of kFactor (32). Produces (height / 32) * (width / 32) rows.
  [[nodiscard]] std::shared_ptr<const DeviceRows> Encode(
      const std::uint8_t* rgb, std::uint32_t width, std::uint32_t height,
      std::string* error);

 private:
  struct Layer;
  VisionEncoder() = default;

  bool GemmF16(const std::uint16_t* w, const std::uint16_t* x, float* y,
               const float* bias, const float* residual, std::uint32_t rows,
               std::uint32_t out, std::uint32_t in, std::string* error);

  std::string path_;
  mutable std::once_flag identity_once_;
  mutable std::string identity_;
  std::uint32_t out_width_ = 0;
  float norm_eps_ = 1e-6f;
  std::array<float, 3> image_mean_{0.48145466f, 0.4578275f, 0.40821073f};
  std::array<float, 3> image_std_{0.26862954f, 0.26130258f, 0.27577711f};
  hipStream_t stream_ = nullptr;
  void* blas_ = nullptr;
  std::vector<Layer> layers_;

  // Combined temporal patch embedding: w0 + w1 [1152][3 * 16 * 16] F16.
  const std::uint16_t* patch_w_ = nullptr;
  const float* patch_b_ = nullptr;
  std::vector<float> positions_;  // [grid][grid][1152] host FP32
  std::uint32_t grid_ = 0;        // 48

  // Merger & projector: mm.input_norm (LayerNorm 1152) -> 2x2 merge (4608) ->
  // mm.0 (4608 -> 2560) -> tanh GELU -> mm.2 (2560 -> 2560).
  const float* mm_norm_w_ = nullptr;
  const float* mm_norm_b_ = nullptr;
  const std::uint16_t* mm0_w_ = nullptr;
  const float* mm0_b_ = nullptr;
  const std::uint16_t* mm2_w_ = nullptr;
  const float* mm2_b_ = nullptr;

  std::vector<void*> allocations_;
  std::uint64_t resident_bytes_ = 0;
};

}  // namespace gufo::models::ling32_air

#endif  // LING32AIR_RUNTIME_LING32_VISION_HPP_

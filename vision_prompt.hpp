#ifndef LING32AIR_VISION_PROMPT_HPP_
#define LING32AIR_VISION_PROMPT_HPP_

// Chat prompts with images for Ling-3.2-air: each image renders as
// `<|vision_start|>`, (height/32)*(width/32) `<|image_pad|>` tokens, and
// `<|vision_end|>`. Adapted from hy4-gufo-extension (vision_prompt.hpp).

#include <array>
#include <cstddef>
#include <cstdint>
#include <gufo/ext/image.hpp>
#include <gufo/ext/text.hpp>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "image_cache.hpp"
#include "runtime/ling32_runtime.hpp"
#include "runtime/tokenizer.hpp"

namespace gufo::models::ling32_air {

struct ImageSize {
  std::uint32_t width = 0;
  std::uint32_t height = 0;
};

/// Smart resize: sides rounded (half-to-even) to multiples of 32, scaled into
/// [min_pixels, max_pixels] preserving aspect ratio.
[[nodiscard]] ImageSize SmartResize(std::uint32_t width, std::uint32_t height,
                                    std::uint64_t min_pixels,
                                    std::uint64_t max_pixels);

/// Decodes and SmartResizes image bytes using antialiased bicubic resize.
[[nodiscard]] core::Image PrepareImage(std::span<const std::uint8_t> bytes,
                                       bool low_detail);

struct ImagePrompt {
  struct Image {
    std::shared_ptr<const PreparedImage> image;
    ImageSpan span;
    std::array<std::uint8_t, 32> prefix_identity{};
  };
  std::vector<std::int32_t> tokens;
  std::vector<Image> images;
  std::size_t stable_prefix_tokens = 0;
  std::vector<std::uint8_t> cache_identity;
  std::string encoder_identity;
  ext::TextRunnerToken image_pad_token = 0;

  [[nodiscard]] std::span<const std::uint8_t> IdentityForPrefix(
      std::size_t token_count) const;
};

[[nodiscard]] ImagePrompt PrepareImagePrompt(const Tokenizer& tokenizer,
                                             const ext::ChatRequest& request,
                                             std::string_view encoder_identity,
                                             std::uint32_t max_context,
                                             ImageCache* cache = nullptr);

/// `prompt` for `tokens`, another tokenization of its text that keeps its
/// first `common` tokens and continues with its tokens from `seam` on at
/// `aligned_seam` (#1539): images before `common` stay, images at or after
/// `seam` move by `aligned_seam - seam`, images inside `[common, seam)` move
/// in order to the `<|image_pad|>` runs `tokens` holds before `aligned_seam`,
/// and cache identities follow the moved positions. Empty when an image
/// straddles `common` or `seam`, or its pads are not found.
[[nodiscard]] std::optional<ImagePrompt> RealignImagePrompt(
    const ImagePrompt& prompt, std::span<const ext::TextRunnerToken> tokens,
    std::size_t common, std::size_t seam, std::size_t aligned_seam);

/// The token count of PrepareImagePrompt's expansion, also beyond any context
/// limit. Keeps no prepared image: each one is released, or left to `cache`,
/// before the next one is read, so a request with many images does not hold
/// them all at once.
[[nodiscard]] std::size_t CountImagePromptTokens(
    const Tokenizer& tokenizer, const ext::ChatRequest& request,
    ImageCache* cache = nullptr);

}  // namespace gufo::models::ling32_air

#endif  // LING32AIR_VISION_PROMPT_HPP_

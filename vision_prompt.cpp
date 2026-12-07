// Adapted from hy4-gufo-extension (vision_prompt.cpp); see UPSTREAM.md.
#include "vision_prompt.hpp"

#include <algorithm>
#include <cmath>
#include <gufo/ext/sha256.hpp>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

#include "chat_template.hpp"
#include "image_resize.hpp"

namespace gufo::models::ling32_air {
namespace {

// Ling-3.2-air preprocessor_config.json pixel bounds; detail:low caps at 512^2.
constexpr std::uint32_t kFactor = 32;
constexpr std::uint64_t kMinPixels = 4096;
constexpr std::uint64_t kMaxPixels = 4194304;
constexpr std::uint64_t kLowDetailPixels = 512 * 512;

void HashU32(crypto::Sha256Hasher& hash, std::uint32_t value) {
  const std::array<std::uint8_t, 4> bytes{
      static_cast<std::uint8_t>(value), static_cast<std::uint8_t>(value >> 8),
      static_cast<std::uint8_t>(value >> 16),
      static_cast<std::uint8_t>(value >> 24)};
  hash.Update(bytes);
}

void HashText(crypto::Sha256Hasher& hash, std::string_view text) {
  hash.Update(
      {reinterpret_cast<const std::uint8_t*>(text.data()), text.size()});
}

crypto::Sha256Hasher StartIdentity(std::string_view encoder_identity) {
  crypto::Sha256Hasher identity;
  HashText(identity, "ling32-image-bicubic-rgb8-f32-v1");
  HashText(identity, encoder_identity);
  return identity;
}

void HashImage(crypto::Sha256Hasher& identity, const ImageSpan& span,
               const PreparedImage& image) {
  HashU32(identity, span.first);
  HashU32(identity, image.pixels.width);
  HashU32(identity, image.pixels.height);
  identity.Update(image.digest);
}

std::int32_t SingleToken(const Tokenizer& tokenizer,
                         std::string_view spelling) {
  const std::int32_t id = tokenizer.Find(spelling);
  if (id >= 0) return id;
  const auto tokens = tokenizer.EncodeWithSpecials(spelling);
  if (tokens.size() != 1) {
    throw std::logic_error("Ling-3.2-air vocabulary lacks " +
                           std::string(spelling));
  }
  return tokens.front();
}

}  // namespace

ImageSize SmartResize(std::uint32_t width, std::uint32_t height,
                      std::uint64_t min_pixels, std::uint64_t max_pixels) {
  constexpr double factor = kFactor;
  if (width == 0 || height == 0) {
    throw std::invalid_argument("empty image");
  }
  if (std::max(width, height) / std::min(width, height) > 200) {
    throw std::invalid_argument("image aspect ratio exceeds 200");
  }
  double h = std::max(factor, std::nearbyint(height / factor) * factor);
  double w = std::max(factor, std::nearbyint(width / factor) * factor);
  if (h * w > static_cast<double>(max_pixels)) {
    const double beta = std::sqrt(static_cast<double>(height) * width /
                                  static_cast<double>(max_pixels));
    h = std::max(factor, std::floor(height / beta / factor) * factor);
    w = std::max(factor, std::floor(width / beta / factor) * factor);
  } else if (h * w < static_cast<double>(min_pixels)) {
    const double beta = std::sqrt(static_cast<double>(min_pixels) /
                                  (static_cast<double>(height) * width));
    h = std::ceil(height * beta / factor) * factor;
    w = std::ceil(width * beta / factor) * factor;
  }
  return {static_cast<std::uint32_t>(w), static_cast<std::uint32_t>(h)};
}

core::Image PrepareImage(std::span<const std::uint8_t> bytes, bool low_detail) {
  const core::Image decoded = core::DecodeImage(bytes);
  const ImageSize size =
      SmartResize(decoded.width, decoded.height, kMinPixels,
                  low_detail ? kLowDetailPixels : kMaxPixels);
  return ResizeBicubic(decoded, size.width, size.height);
}

std::span<const std::uint8_t> ImagePrompt::IdentityForPrefix(
    std::size_t token_count) const {
  for (auto image = images.rbegin(); image != images.rend(); ++image) {
    if (image->span.first < token_count) return image->prefix_identity;
  }
  return {};
}

namespace {

// Expands the prompt for PrepareImagePrompt. Without keep_images it keeps no
// prepared image and no cache identity: each image is released, or left to
// the bounded cache, before the next one is read.
ImagePrompt BuildImagePrompt(const Tokenizer& tokenizer,
                             const ext::ChatRequest& request,
                             std::string_view encoder_identity,
                             std::uint32_t max_context, ImageCache* cache,
                             bool keep_images) {
  std::vector<std::size_t> offsets;
  std::vector<ContentSpan> spans;
  std::size_t stable = 0;
  const std::string text = RenderChat(request, &offsets, &spans, &stable);
  const std::int32_t start = SingleToken(tokenizer, Ling32Tokens::kVisionStart);
  const std::int32_t pad = SingleToken(tokenizer, Ling32Tokens::kImagePad);
  const std::int32_t end = SingleToken(tokenizer, Ling32Tokens::kVisionEnd);

  ImagePrompt prompt;
  bool counted = false;
  const auto append = [&](std::string_view piece) {
    const auto base = static_cast<std::size_t>(piece.data() - text.data());
    const auto tokens = tokenizer.EncodeWithSpecials(piece, spans, base);
    if (!counted && stable <= base + piece.size()) {
      prompt.stable_prefix_tokens =
          prompt.tokens.size() +
          tokenizer.TokensBefore(piece, stable - base, tokens.size(), spans,
                                 base);
      counted = true;
    }
    if (tokens.size() >
        max_context - std::min<std::size_t>(max_context, prompt.tokens.size())) {
      throw std::length_error(
          "prompt exceeds the " + std::to_string(max_context) +
          "-token context; increase --context or shorten the conversation");
    }
    prompt.tokens.insert(prompt.tokens.end(), tokens.begin(), tokens.end());
  };

  crypto::Sha256Hasher identity = StartIdentity(encoder_identity);

  std::vector<const ext::ChatMessage::ImagePart*> parts;
  for (const auto& message : request.messages) {
    std::vector<const ext::ChatMessage::ImagePart*> own;
    for (const auto& part : message.images) own.push_back(&part);
    std::ranges::stable_sort(own, {},
                             [](const auto* part) { return part->offset; });
    parts.insert(parts.end(), own.begin(), own.end());
  }
  if (parts.size() != offsets.size()) {
    throw std::logic_error("Ling-3.2-air image rendering lost a part");
  }

  std::size_t cursor = 0;
  for (std::size_t i = 0; i < parts.size(); ++i) {
    append(std::string_view(text).substr(cursor, offsets[i] - cursor));
    cursor = offsets[i];
    if (!parts[i]->bytes) {
      throw std::invalid_argument("image part has no data");
    }
    const bool low = parts[i]->detail == ext::ChatMessage::ImageDetail::kLow;
    std::shared_ptr<const PreparedImage> image;
    core::Image alone;
    if (cache) {
      image = cache->Get(parts[i]->bytes, low);
    } else if (keep_images) {
      image = PrepareAndHash(*parts[i]->bytes, low);
    } else {
      alone = PrepareImage(*parts[i]->bytes, low);
    }
    const core::Image& pixels = image ? image->pixels : alone;
    const ImageSpan span{static_cast<std::uint32_t>(prompt.tokens.size() + 1),
                         pixels.height / kFactor, pixels.width / kFactor};
    if (std::size_t{span.Rows()} + 2 >
        max_context -
            std::min<std::size_t>(max_context, prompt.tokens.size())) {
      throw std::length_error("image tokens exceed the model context");
    }
    prompt.tokens.push_back(start);
    prompt.tokens.insert(prompt.tokens.end(), span.Rows(), pad);
    prompt.tokens.push_back(end);
    if (keep_images) {
      HashImage(identity, span, *image);
      prompt.images.push_back({std::move(image), span, identity.Digest()});
    }
  }
  append(std::string_view(text).substr(cursor));
  if (keep_images) {
    const auto digest = identity.Finish();
    prompt.cache_identity.assign(digest.begin(), digest.end());
    prompt.encoder_identity = std::string(encoder_identity);
    prompt.image_pad_token = static_cast<ext::TextRunnerToken>(pad);
  }
  return prompt;
}

}  // namespace

ImagePrompt PrepareImagePrompt(const Tokenizer& tokenizer,
                               const ext::ChatRequest& request,
                               std::string_view encoder_identity,
                               std::uint32_t max_context, ImageCache* cache) {
  return BuildImagePrompt(tokenizer, request, encoder_identity, max_context,
                          cache, true);
}

std::optional<ImagePrompt> RealignImagePrompt(
    const ImagePrompt& prompt, std::span<const ext::TextRunnerToken> tokens,
    std::size_t common, std::size_t seam, std::size_t aligned_seam) {
  if (common > seam || common > aligned_seam || aligned_seam > tokens.size()) {
    return std::nullopt;
  }
  const auto move = [&](std::size_t position) {
    return position >= seam ? position - seam + aligned_seam : position;
  };

  ImagePrompt out;
  out.tokens.reserve(tokens.size());
  for (const ext::TextRunnerToken t : tokens) {
    if (t > static_cast<ext::TextRunnerToken>(
                std::numeric_limits<std::int32_t>::max())) {
      return std::nullopt;
    }
    out.tokens.push_back(static_cast<std::int32_t>(t));
  }
  out.stable_prefix_tokens = move(prompt.stable_prefix_tokens);
  out.encoder_identity = prompt.encoder_identity;
  out.image_pad_token = prompt.image_pad_token;

  crypto::Sha256Hasher identity = StartIdentity(prompt.encoder_identity);
  // Where the next replaced image's pads may begin.
  std::size_t from = common;
  for (const auto& image : prompt.images) {
    if (!image.image) return std::nullopt;
    ImageSpan span = image.span;
    const std::size_t count = span.Rows();
    const std::size_t first = span.first;
    const std::size_t end = first + count;
    if (end > common && first < seam) {
      if (first < common || end > seam) return std::nullopt;
      const auto at = ext::FindPlaceholderRun(tokens.first(aligned_seam), from,
                                              prompt.image_pad_token, count);
      if (!at || *at > std::numeric_limits<std::uint32_t>::max()) {
        return std::nullopt;
      }
      span.first = static_cast<std::uint32_t>(*at);
      from = *at + count;
    } else {
      const std::size_t moved = move(first);
      if (moved + count > tokens.size() ||
          moved > std::numeric_limits<std::uint32_t>::max()) {
        return std::nullopt;
      }
      span.first = static_cast<std::uint32_t>(moved);
    }
    HashImage(identity, span, *image.image);
    out.images.push_back({image.image, span, identity.Digest()});
  }
  if (!out.images.empty()) {
    const auto digest = identity.Finish();
    out.cache_identity.assign(digest.begin(), digest.end());
  }
  return out;
}

std::size_t CountImagePromptTokens(const Tokenizer& tokenizer,
                                   const ext::ChatRequest& request,
                                   ImageCache* cache) {
  return BuildImagePrompt(tokenizer, request, {},
                          std::numeric_limits<std::uint32_t>::max(), cache,
                          false)
      .tokens.size();
}

}  // namespace gufo::models::ling32_air

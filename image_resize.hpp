// Antialiased bicubic RGB8 resize, adapted from hy4-gufo-extension
// (image_resize.hpp), originally from gemma4-gufo-extension (see UPSTREAM.md).
#ifndef LING32AIR_IMAGE_RESIZE_HPP_
#define LING32AIR_IMAGE_RESIZE_HPP_

#include <cstdint>
#include <gufo/ext/image.hpp>

namespace gufo::models::ling32_air {

/// Antialiased bicubic RGB8 resize, bit-exact with PyTorch/torchvision uint8
/// `resize(..., BICUBIC, antialias=True)` (separable, horizontal first).
[[nodiscard]] core::Image ResizeBicubic(const core::Image& image,
                                        std::uint32_t width,
                                        std::uint32_t height);

}  // namespace gufo::models::ling32_air

#endif  // LING32AIR_IMAGE_RESIZE_HPP_

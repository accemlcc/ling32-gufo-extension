// LRU cache for decoded, resized, and hashed images across multi-turn
// conversations. Adapted from hy4-gufo-extension (image_cache.hpp); see
// UPSTREAM.md.
#ifndef LING32AIR_IMAGE_CACHE_HPP_
#define LING32AIR_IMAGE_CACHE_HPP_

#include <array>
#include <cstddef>
#include <cstdint>
#include <gufo/ext/image.hpp>
#include <list>
#include <memory>
#include <mutex>
#include <vector>

namespace gufo::models::ling32_air {

struct PreparedImage {
  core::Image pixels;  ///< resized RGB8, sides multiples of 32
  std::array<std::uint8_t, 32> digest{};
};

class ImageCache {
 public:
  static constexpr std::size_t kDefaultCapacityBytes = 256u << 20;
  explicit ImageCache(std::size_t capacity_bytes = kDefaultCapacityBytes)
      : capacity_bytes_(capacity_bytes) {}

  struct Stats {
    std::size_t entries = 0;
    std::size_t bytes = 0;
    std::size_t hits = 0;
    std::size_t misses = 0;
    std::size_t evictions = 0;
  };

  [[nodiscard]] std::shared_ptr<const PreparedImage> Get(
      const std::shared_ptr<const std::vector<std::uint8_t>>& encoded,
      bool low_detail);
  [[nodiscard]] Stats GetStats() const;

 private:
  struct Entry {
    std::size_t key;
    bool low_detail;
    std::shared_ptr<const std::vector<std::uint8_t>> encoded;
    std::shared_ptr<const PreparedImage> image;
    std::size_t bytes;
  };
  std::list<Entry>::iterator Find(std::size_t key,
                                  const std::vector<std::uint8_t>& encoded,
                                  bool low_detail);

  const std::size_t capacity_bytes_;
  mutable std::mutex mutex_;
  std::list<Entry> entries_;
  Stats stats_;
};

[[nodiscard]] std::shared_ptr<const PreparedImage> PrepareAndHash(
    const std::vector<std::uint8_t>& encoded, bool low_detail);

}  // namespace gufo::models::ling32_air

#endif  // LING32AIR_IMAGE_CACHE_HPP_

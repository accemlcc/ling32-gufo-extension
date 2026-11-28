// Host-side tests for Ling-3.2-air SmartResize, ResizeBicubic, and ImageCache.
#include <cstdint>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <vector>

#include "image_cache.hpp"
#include "image_resize.hpp"
#include "vision_prompt.hpp"

namespace {

using namespace gufo::models::ling32_air;

int g_failures = 0;

void Expect(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++g_failures;
  }
}

void TestSmartResize() {
  // Exact multiple of 32 inside range stays unchanged.
  {
    const auto s = SmartResize(640, 480, 4096, 4194304);
    Expect(s.width == 640 && s.height == 480, "exact multiple unchanged");
  }
  // Upscale tiny image to meet min_pixels=4096 (64x64).
  {
    const auto s = SmartResize(32, 32, 4096, 4194304);
    Expect(s.width == 64 && s.height == 64, "min_pixels upscale");
  }
  // Downscale large image into low_detail 512^2.
  {
    const auto s = SmartResize(2048, 1024, 4096, 512 * 512);
    Expect(s.width % 32 == 0 && s.height % 32 == 0, "multiples of 32");
    Expect(std::uint64_t{s.width} * s.height <= 512 * 512, "below max_pixels");
  }
  // Invalid dimensions throw.
  bool threw = false;
  try {
    (void)SmartResize(0, 100, 4096, 4194304);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  Expect(threw, "zero dim throws");
}

void TestResizeBicubic() {
  gufo::core::Image img{64, 64, std::vector<std::uint8_t>(64 * 64 * 3, 123)};
  const auto same = ResizeBicubic(img, 64, 64);
  Expect(same.width == 64 && same.height == 64 && same.pixels[0] == 123,
         "identity resize");

  const auto down = ResizeBicubic(img, 32, 32);
  Expect(down.width == 32 && down.height == 32, "downscale dims");
  bool flat_ok = true;
  for (std::uint8_t px : down.pixels) {
    if (px != 123) {
      flat_ok = false;
      break;
    }
  }
  Expect(flat_ok, "flat color preserved across bicubic downscale");
}

}  // namespace

int main() {
  TestSmartResize();
  TestResizeBicubic();
  if (g_failures == 0) {
    std::printf("ALL VISION PROMPT TESTS PASSED\n");
    return 0;
  }
  std::fprintf(stderr, "%d vision prompt test failures\n", g_failures);
  return 1;
}

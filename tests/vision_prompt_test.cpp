// Host-side tests for Ling-3.2-air SmartResize, ResizeBicubic, ImageCache, and
// RealignImagePrompt (#1539).
#include <algorithm>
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

std::shared_ptr<const PreparedImage> MakePrepared(std::uint32_t w,
                                                  std::uint32_t h,
                                                  std::uint8_t tag) {
  auto img = std::make_shared<PreparedImage>();
  img->pixels = {w, h, std::vector<std::uint8_t>(std::size_t{w} * h * 3, tag)};
  img->digest.fill(tag);
  return img;
}

void TestRealignImagePrompt() {
  constexpr gufo::ext::TextRunnerToken kPad = 157166;
  constexpr gufo::ext::TextRunnerToken kStart = 157164;
  constexpr gufo::ext::TextRunnerToken kEnd = 157165;

  const auto img0 = MakePrepared(64, 64, 0x11);  // 2x2 = 4 pads
  const auto img1 = MakePrepared(96, 64, 0x22);  // 3x2 = 6 pads

  // Base prompt: [10, kStart, 4*kPad, kEnd, 20, 21, kStart, 6*kPad, kEnd, 30]
  // img0 span: first=2, Rows=4, End=6.  img1 span: first=10, Rows=6, End=16.
  const std::vector<gufo::ext::TextRunnerToken> base_tokens = {
      10, kStart, kPad, kPad, kPad, kPad, kEnd, 20,   21,
      kStart, kPad, kPad, kPad, kPad, kPad, kPad, kEnd, 30};

  ImagePrompt seed;
  seed.encoder_identity = "ling32-mmproj-test";
  seed.image_pad_token = kPad;
  seed.stable_prefix_tokens = 17;
  seed.images = {
      {img0, ImageSpan{2, 2, 2}, {}},
      {img1, ImageSpan{10, 2, 3}, {}},
  };
  // Populate exact prefix_identity and cache_identity via an identity realign.
  const auto base = RealignImagePrompt(seed, base_tokens, base_tokens.size(),
                                       base_tokens.size(), base_tokens.size());
  Expect(base.has_value(), "identity realign succeeds");
  if (!base) return;
  Expect(!base->cache_identity.empty(), "base cache_identity non-empty");
  Expect(base->images.size() == 2, "base keeps 2 images");
  Expect(base->IdentityForPrefix(2).empty(), "no image before pos 2");
  Expect(std::ranges::equal(base->IdentityForPrefix(8),
                            base->images[0].prefix_identity),
         "prefix at 8 covers img0");

  // 1) Insert one extra token between img0 and img1 (common=8, seam=8,
  // aligned_seam=9): img0 stays at 2, img1 moves 10 -> 11, stable 17 -> 18.
  std::vector<gufo::ext::TextRunnerToken> longer_tokens = base_tokens;
  longer_tokens.insert(longer_tokens.begin() + 8, 999);
  const auto moved = RealignImagePrompt(*base, longer_tokens, 8, 8, 9);
  Expect(moved.has_value(), "shift after seam succeeds");
  if (!moved) return;
  Expect(moved->images[0].span.first == 2, "img0 before common unchanged");
  Expect(moved->images[1].span.first == 11, "img1 after seam shifted +1");
  Expect(moved->stable_prefix_tokens == 18, "stable_prefix shifted +1");
  Expect(moved->encoder_identity == "ling32-mmproj-test",
         "encoder_identity preserved");
  Expect(moved->image_pad_token == kPad, "image_pad_token preserved");
  Expect(moved->images[0].prefix_identity == base->images[0].prefix_identity,
         "img0 prefix_identity matches live frontier before seam");
  Expect(moved->cache_identity != base->cache_identity,
         "full cache_identity reflects moved img1 offset");

  // 2) Roundtrip back to base_tokens restores identical identities and spans.
  const auto back = RealignImagePrompt(*moved, base_tokens, 8, 9, 8);
  Expect(back.has_value(), "roundtrip back succeeds");
  if (!back) return;
  Expect(back->images[0].span.first == 2 && back->images[1].span.first == 10,
         "roundtrip restores spans");
  Expect(back->stable_prefix_tokens == base->stable_prefix_tokens,
         "roundtrip restores stable_prefix");
  Expect(back->cache_identity == base->cache_identity,
         "roundtrip restores exact cache_identity");
  Expect(back->images[0].prefix_identity == base->images[0].prefix_identity &&
             back->images[1].prefix_identity == base->images[1].prefix_identity,
         "roundtrip restores exact prefix_identities");

  // 3) Both images inside [common, seam) move to their exact-length pad runs
  // in tokens.first(aligned_seam), skipping stray shorter/longer pad runs.
  const std::vector<gufo::ext::TextRunnerToken> replaced_tokens = {
      10,   42,   kPad, kPad,  // stray 2-pad run (not 4)
      kStart, kPad, kPad, kPad, kPad, kEnd,  // img0 at index 5
      20,   kPad, kPad, kPad, kPad, kPad, kPad, kPad,  // stray 7-pad run (not 6)
      kStart, kPad, kPad, kPad, kPad, kPad, kPad, kEnd,  // img1 at index 19
      30};
  const auto inside = RealignImagePrompt(
      *base, replaced_tokens, 0, base_tokens.size(), replaced_tokens.size());
  Expect(inside.has_value(), "images inside [common, seam) relocate");
  if (!inside) return;
  Expect(inside->images[0].span.first == 5,
         "img0 relocated to exact 4-pad run at 5");
  Expect(inside->images[1].span.first == 19,
         "img1 relocated to exact 6-pad run at 19");

  // 4) Straddling common or seam returns nullopt.
  Expect(!RealignImagePrompt(*base, base_tokens, 2, 3, 3).has_value(),
         "straddling seam rejected");
  Expect(!RealignImagePrompt(*base, base_tokens, 3, 8, 8).has_value(),
         "straddling common rejected");

  // 5) Missing pad run inside [common, aligned_seam) returns nullopt.
  const std::vector<gufo::ext::TextRunnerToken> no_pads(base_tokens.size(), 77);
  Expect(!RealignImagePrompt(*base, no_pads, 0, base_tokens.size(),
                             no_pads.size())
              .has_value(),
         "missing placeholder run rejected");
}

}  // namespace

int main() {
  TestSmartResize();
  TestResizeBicubic();
  TestRealignImagePrompt();
  if (g_failures == 0) {
    std::printf("ALL VISION PROMPT TESTS PASSED\n");
    return 0;
  }
  std::fprintf(stderr, "%d vision prompt test failures\n", g_failures);
  return 1;
}

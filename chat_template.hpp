#ifndef LING32AIR_CHAT_TEMPLATE_HPP_
#define LING32AIR_CHAT_TEMPLATE_HPP_

// Ling-3.2-air's chat encoding: the GGUF's `tokenizer.chat_template`
// (Bailing V3 unified chat template), rendered in C++.

#include <cstddef>
#include <gufo/ext/text.hpp>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::models::ling32_air {

/// Special-token spellings written by the Bailing V3 template.
struct Ling32Tokens {
  static constexpr std::string_view kRoleOpen = "<role>";
  static constexpr std::string_view kRoleClose = "</role>";
  static constexpr std::string_view kRoleEnd = "<|role_end|>";
  static constexpr std::string_view kEndOfText = "<|endoftext|>";
  static constexpr std::string_view kThinkOpen = "<think>";
  static constexpr std::string_view kThinkClose = "</think>";
  static constexpr std::string_view kCallOpen = "<tool_call>";
  static constexpr std::string_view kCallClose = "</tool_call>";
  static constexpr std::string_view kKeyOpen = "<arg_key>";
  static constexpr std::string_view kKeyClose = "</arg_key>";
  static constexpr std::string_view kValueOpen = "<arg_value>";
  static constexpr std::string_view kValueClose = "</arg_value>";
  static constexpr std::string_view kResponseOpen = "<tool_response>";
  static constexpr std::string_view kResponseClose = "</tool_response>";
  static constexpr std::string_view kVisionStart = "<|vision_start|>";
  static constexpr std::string_view kImagePad = "<|image_pad|>";
  static constexpr std::string_view kVisionEnd = "<|vision_end|>";
  static constexpr std::string_view kVideoStart = "<|video_start|>";
  static constexpr std::string_view kVideoPad = "<|video_pad|>";
  static constexpr std::string_view kVideoEnd = "<|video_end|>";
};

/// A byte range of a rendered prompt holding request text: message content,
/// reasoning, tool definitions, call names and arguments. Control-token
/// spellings inside these spans stay plain text, never control tokens.
struct ContentSpan {
  std::size_t offset = 0;
  std::size_t size = 0;
};

/// Renders `request` identically to Ling-3.2-air's Jinja chat template with
/// `add_generation_prompt=True`. `developer` messages render as system
/// messages. An image part renders as `<|vision_start|><|image_pad|><|vision_end|>`
/// (preceded by `Picture N: ` when `request.add_vision_id` is true); with
/// `image_offsets`, the three vision tokens render as nothing and their byte
/// offset in the result is appended instead. `content_spans` receives the
/// request-text byte ranges in order. `stable_prefix_bytes` receives how much
/// of the result a following user turn keeps (always ending on a control-token
/// boundary).
[[nodiscard]] std::string RenderChat(
    const ext::ChatRequest& request,
    std::vector<std::size_t>* image_offsets = nullptr,
    std::vector<ContentSpan>* content_spans = nullptr,
    std::size_t* stable_prefix_bytes = nullptr);

}  // namespace gufo::models::ling32_air

#endif  // LING32AIR_CHAT_TEMPLATE_HPP_

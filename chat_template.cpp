#include "chat_template.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <gufo/ext/json.hpp>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::models::ling32_air {
namespace {

using ext::ChatMessage;
using ext::ChatRole;
using T = Ling32Tokens;

std::string_view StripNewlines(std::string_view v) {
  while (!v.empty() && v.front() == '\n') v.remove_prefix(1);
  while (!v.empty() && v.back() == '\n') v.remove_suffix(1);
  return v;
}

std::string_view LstripNewlines(std::string_view v) {
  while (!v.empty() && v.front() == '\n') v.remove_prefix(1);
  return v;
}

std::string_view RstripNewlines(std::string_view v) {
  while (!v.empty() && v.back() == '\n') v.remove_suffix(1);
  return v;
}

// Serializes one tool definition as the Jinja template's `tool | tojson`.
std::string ToolJson(const ext::ChatTool& tool) {
  if (!tool.definition_json.empty()) {
    return json::parse(tool.definition_json)
        .tojson(json::Value::Numbers::kAsParsed);
  }
  json::Value fn = json::Value::object();
  fn["name"] = tool.name;
  if (!tool.description.empty()) fn["description"] = tool.description;
  fn["parameters"] =
      json::parse(tool.parameters_json.empty() ? "{}" : tool.parameters_json);
  json::Value wrapper = json::Value::object();
  wrapper["type"] = "function";
  wrapper["function"] = std::move(fn);
  return wrapper.tojson(json::Value::Numbers::kAsParsed);
}

// The rendered prompt and, when requested, the byte spans of request text.
class Writer {
 public:
  explicit Writer(std::vector<ContentSpan>* spans) : spans_(spans) {}

  /// Template framing: its control-token spellings tokenize as control tokens.
  void Markup(std::string_view text) { out_ += text; }

  /// Request text: its control-token spellings stay literal text.
  void Text(std::string_view text) {
    if (text.empty()) return;
    if (spans_ != nullptr) {
      if (!spans_->empty() &&
          spans_->back().offset + spans_->back().size == out_.size()) {
        spans_->back().size += text.size();
      } else {
        spans_->push_back({out_.size(), text.size()});
      }
    }
    out_ += text;
  }

  std::string& str() { return out_; }

 private:
  std::string out_;
  std::vector<ContentSpan>* spans_;
};

void ToolsPrompt(Writer& w, const std::vector<ext::ChatTool>& tools) {
  w.Markup(
      "# Tools\n\nYou may call one or more functions to assist with the user "
      "query.\n\nYou are provided with function signatures within "
      "<tools></tools> XML tags:\n<tools>");
  for (const auto& tool : tools) {
    w.Markup("\n");
    w.Text(ToolJson(tool));
  }
  w.Markup(
      "\n</tools>\n\nIf none of the functions can be used, point it out. If "
      "the given question lacks the parameters required by the function, also "
      "point it out.\nIf you need to use a function, for each function call, "
      "output the function name and arguments within the following XML "
      "format:\n");
  w.Markup(T::kCallOpen);
  w.Markup("{function-name}\n");
  w.Markup(T::kKeyOpen);
  w.Markup("{arg-key-1}");
  w.Markup(T::kKeyClose);
  w.Markup("\n");
  w.Markup(T::kValueOpen);
  w.Markup("{arg-value-1}");
  w.Markup(T::kValueClose);
  w.Markup("\n");
  w.Markup(T::kKeyOpen);
  w.Markup("{arg-key-2}");
  w.Markup(T::kKeyClose);
  w.Markup("\n");
  w.Markup(T::kValueOpen);
  w.Markup("{arg-value-2}");
  w.Markup(T::kValueClose);
  w.Markup("\n...\n");
  w.Markup(T::kCallClose);
  w.Markup("\n");
}

void Content(Writer& w, const ChatMessage& message, std::string_view image,
             bool do_vision_count, bool add_vision_id,
             std::size_t* image_count, std::size_t skip_leading_bytes = 0) {
  std::vector<std::size_t> offsets;
  offsets.reserve(message.images.size());
  for (const auto& part : message.images) {
    offsets.push_back(std::min(part.offset, message.content.size()));
  }
  std::ranges::stable_sort(offsets);
  const std::string_view content = message.content;
  std::size_t cursor = std::min(skip_leading_bytes, content.size());
  for (const std::size_t offset : offsets) {
    if (offset > cursor) {
      w.Text(content.substr(cursor, offset - cursor));
      cursor = offset;
    }
    if (do_vision_count && image_count != nullptr) {
      ++(*image_count);
    }
    if (add_vision_id && image_count != nullptr) {
      w.Markup("Picture " + std::to_string(*image_count) + ": ");
    }
    w.Markup(image);
  }
  if (cursor < content.size()) {
    w.Text(content.substr(cursor));
  }
  w.Text(message.framing_suffix);
}

std::string ImageMarker(const ext::ChatRequest& request) {
  static std::atomic<std::uint64_t> counter{std::random_device{}()};
  for (;;) {
    const std::string marker =
        "\x01ling32-image-" + std::to_string(counter++) + "\x01";
    const bool used =
        std::ranges::any_of(request.messages, [&](const ChatMessage& m) {
          return m.content.find(marker) != std::string::npos ||
                 m.framing_suffix.find(marker) != std::string::npos ||
                 m.thought.find(marker) != std::string::npos;
        });
    if (!used) return marker;
  }
}

void RoleHeader(Writer& w, std::string_view role) {
  w.Markup(T::kRoleOpen);
  w.Markup(role);
  w.Markup(T::kRoleClose);
}

std::string ArgumentValue(const ChatMessage::ToolArgument& argument) {
  if (argument.is_string) return argument.value;
  try {
    return json::parse(argument.value)
        .tojson(json::Value::Numbers::kAsParsed);
  } catch (...) {
    return argument.value;
  }
}

bool IsToolResponseUserMessage(const ChatMessage& m) {
  if (!m.images.empty()) return false;
  const std::string full = m.content + m.framing_suffix;
  return full.starts_with(T::kResponseOpen) &&
         full.ends_with(T::kResponseClose);
}

}  // namespace

std::string RenderChat(const ext::ChatRequest& request,
                       std::vector<std::size_t>* image_offsets,
                       std::vector<ContentSpan>* content_spans,
                       std::size_t* stable_prefix_bytes) {
  const auto& messages = request.messages;
  if (messages.empty()) {
    throw std::invalid_argument("Ling-3.2-air chat request has no messages");
  }
  const std::string marker =
      image_offsets ? ImageMarker(request)
                    : std::string(T::kVisionStart) + std::string(T::kImagePad) +
                          std::string(T::kVisionEnd);
  if (content_spans) content_spans->clear();
  Writer w(content_spans);

  std::vector<ext::ChatTool> tools;
  if (request.tool_choice != ext::ChatRequest::ToolChoice::kNone) {
    tools = request.tools;
  }
  const bool enable_thinking = request.reasoning.enabled.value_or(true);
  const std::string_view thinking_instruction =
      enable_thinking ? "detailed thinking on" : "detailed thinking off";
  const bool preserve_thinking =
      request.reasoning.preserve_thinking.value_or(true);
  const bool add_vision_id = request.add_vision_id;
  std::size_t image_count = 0;

  // Find the last real user query (excluding user-wrapped <tool_response>).
  std::size_t last_query_index = messages.size() - 1;
  for (std::size_t idx = messages.size(); idx-- > 0;) {
    if (messages[idx].role == ChatRole::kUser &&
        !IsToolResponseUserMessage(messages[idx])) {
      last_query_index = idx;
      break;
    }
  }

  // Leading system block is always emitted.
  RoleHeader(w, "SYSTEM");
  bool has_thinking_instruction = false;
  if (messages[0].role == ChatRole::kSystem ||
      messages[0].role == ChatRole::kDeveloper) {
    const ChatMessage& sys = messages[0];
    if (!sys.images.empty()) {
      throw std::invalid_argument(
          "Ling-3.2-air system messages cannot contain images");
    }
    const std::size_t before = w.str().size();
    Content(w, sys, marker, /*do_vision_count=*/false, add_vision_id,
            &image_count);
    const std::string_view rendered_sys =
        std::string_view(w.str()).substr(before);
    if (rendered_sys.find("detailed thinking on") != std::string_view::npos ||
        rendered_sys.find("detailed thinking off") != std::string_view::npos) {
      has_thinking_instruction = true;
    }
    if ((!tools.empty() || !has_thinking_instruction) &&
        !rendered_sys.empty() && rendered_sys.back() != '\n') {
      w.Markup("\n");
    }
  }
  if (!tools.empty()) {
    ToolsPrompt(w, tools);
  }
  if (!has_thinking_instruction) {
    w.Markup(thinking_instruction);
  }
  w.Markup(T::kRoleEnd);

  std::optional<std::size_t> stable;

  for (std::size_t i = 0; i < messages.size(); ++i) {
    const ChatMessage& m = messages[i];
    if (m.role == ChatRole::kUser) {
      RoleHeader(w, "HUMAN");
      Content(w, m, marker, /*do_vision_count=*/true, add_vision_id,
              &image_count);
      w.Markup(T::kRoleEnd);
    } else if (m.role == ChatRole::kSystem || m.role == ChatRole::kDeveloper) {
      if (i > 0) {
        if (!m.images.empty()) {
          throw std::invalid_argument(
              "Ling-3.2-air system messages cannot contain images");
        }
        RoleHeader(w, "SYSTEM");
        Content(w, m, marker, /*do_vision_count=*/true, add_vision_id,
                &image_count);
        w.Markup(T::kRoleEnd);
      }
    } else if (m.role == ChatRole::kAssistant) {
      std::string_view reasoning = m.thought;
      std::size_t content_skip = 0;
      bool inline_think_split = false;
      std::string_view raw_content = m.content;
      if (reasoning.empty()) {
        const std::size_t close_pos = raw_content.find(T::kThinkClose);
        if (close_pos != std::string_view::npos) {
          inline_think_split = true;
          std::string_view head =
              RstripNewlines(raw_content.substr(0, close_pos));
          const std::size_t open_pos = head.rfind(T::kThinkOpen);
          if (open_pos != std::string_view::npos) {
            head = head.substr(open_pos + T::kThinkOpen.size());
          }
          reasoning = LstripNewlines(head);
          std::size_t after = close_pos + T::kThinkClose.size();
          while (after < raw_content.size() && raw_content[after] == '\n') {
            ++after;
          }
          content_skip = after;
        }
      }

      RoleHeader(w, "ASSISTANT");
      w.Markup("\n");
      w.Markup(T::kThinkOpen);
      const bool keep_reasoning = preserve_thinking || i > last_query_index;
      const bool emit_reasoning = keep_reasoning && !reasoning.empty();
      if (emit_reasoning) {
        if (!preserve_thinking && !stable) {
          stable = w.str().size();
        }
        w.Text(StripNewlines(reasoning));
      }
      w.Markup(T::kThinkClose);

      std::size_t body_skip = content_skip;
      if (emit_reasoning && !inline_think_split) {
        while (body_skip < raw_content.size() &&
               raw_content[body_skip] == '\n') {
          ++body_skip;
        }
      }
      const std::size_t body_before = w.str().size();
      Content(w, m, marker, /*do_vision_count=*/true, add_vision_id,
              &image_count, body_skip);
      const bool had_content =
          (w.str().size() > body_before) ||
          (!inline_think_split &&
           (!m.content.empty() || !m.framing_suffix.empty()));

      if (!m.tool_calls.empty()) {
        for (std::size_t k = 0; k < m.tool_calls.size(); ++k) {
          if ((k == 0 && had_content) || k > 0) {
            w.Markup("\n");
          }
          const auto& call = m.tool_calls[k];
          w.Markup(T::kCallOpen);
          w.Text(call.name);
          for (const auto& arg : call.arguments) {
            w.Markup("\n");
            w.Markup(T::kKeyOpen);
            w.Text(arg.name);
            w.Markup(T::kKeyClose);
            w.Markup("\n");
            w.Markup(T::kValueOpen);
            w.Text(ArgumentValue(arg));
            w.Markup(T::kValueClose);
          }
          w.Markup("\n");
          w.Markup(T::kCallClose);
        }
      }
      w.Markup(T::kRoleEnd);
    } else if (m.role == ChatRole::kTool) {
      if (i == 0 || messages[i - 1].role != ChatRole::kTool) {
        RoleHeader(w, "OBSERVATION");
      }
      w.Markup("\n");
      w.Markup(T::kResponseOpen);
      w.Markup("\n");
      Content(w, m, marker, /*do_vision_count=*/true, add_vision_id,
              &image_count);
      w.Markup("\n");
      w.Markup(T::kResponseClose);
      if (i + 1 == messages.size() || messages[i + 1].role != ChatRole::kTool) {
        w.Markup(T::kRoleEnd);
      }
    }
  }

  // Generation prompt: always appended per Bailing V3 template.
  if (!stable) {
    // A following user turn starts with `<role>HUMAN</role>`, which shares
    // `<role>` with `<role>ASSISTANT</role>`.
    stable = w.str().size() + T::kRoleOpen.size();
  }
  RoleHeader(w, "ASSISTANT");
  w.Markup("\n");
  w.Markup(T::kThinkOpen);
  if (!enable_thinking) {
    w.Markup(T::kThinkClose);
  }

  std::string& out = w.str();
  std::size_t stable_bytes = stable.value_or(out.size());
  if (image_offsets) {
    image_offsets->clear();
    std::string clean;
    std::vector<std::size_t> removed;
    std::size_t cursor = 0;
    for (std::size_t at = out.find(marker); at != std::string::npos;
         at = out.find(marker, cursor)) {
      clean.append(out, cursor, at - cursor);
      image_offsets->push_back(clean.size());
      removed.push_back(at);
      cursor = at + marker.size();
    }
    clean.append(out, cursor);
    out = std::move(clean);
    const auto rebase = [&](std::size_t offset) {
      std::size_t gone = 0;
      for (const std::size_t at : removed) {
        if (at + marker.size() > offset) break;
        gone += marker.size();
      }
      return offset - gone;
    };
    stable_bytes = rebase(stable_bytes);
    if (content_spans) {
      for (auto& span : *content_spans) {
        const std::size_t begin = rebase(span.offset);
        span.size = rebase(span.offset + span.size) - begin;
        span.offset = begin;
      }
      std::erase_if(*content_spans,
                    [](const ContentSpan& span) { return span.size == 0; });
    }
  }
  if (stable_prefix_bytes) *stable_prefix_bytes = stable_bytes;
  return std::move(out);
}

}  // namespace gufo::models::ling32_air

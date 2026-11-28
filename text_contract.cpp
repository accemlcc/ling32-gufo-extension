#include "text_contract.hpp"

#include <string>

#include "chat_template.hpp"
#include "tool_calls.hpp"

namespace gufo::models::ling32_air {

const sampling::JsonConstraint::ToolSyntax& ToolGrammarSyntax() {
  using T = Ling32Tokens;
  static const sampling::JsonConstraint::ToolSyntax syntax{
      .open = std::string(T::kCallOpen),
      .name_prefix = "",
      .name_suffix = "",
      .repeat_prefix = "",
      .repeat_suffix = "",
      .close = "\n" + std::string(T::kCallClose),
      .call_separator = "\n",
      .block_close = "",
      .name_delimiters = "<\r\n",
      .values = {},
      .tagged =
          sampling::JsonConstraint::TaggedArguments{
              .parameter_open = "\n" + std::string(T::kKeyOpen),
              .raw_value_open =
                  std::string(T::kKeyClose) + "\n" + std::string(T::kValueOpen),
              .typed_value_open =
                  std::string(T::kKeyClose) + "\n" + std::string(T::kValueOpen),
              .value_close = std::string(T::kValueClose),
              .parameter_separator = "",
          },
      .reasoning_header = true,
  };
  return syntax;
}

ext::ToolDialect ToolDialect() {
  return {
      .markers = {Ling32Tokens::kCallOpen},
      .reasoning_markers = {Ling32Tokens::kCallOpen},
      .closers = {},
      .scan_tool_calls = &ScanLing32ToolCalls,
      .id = std::string(kToolDialectId),
      .syntax = ToolGrammarSyntax(),
  };
}

sampling::TextSamplingDefaults SamplingDefaults() {
  sampling::TextSamplingValues values;
  values.temperature = 1.0F;
  values.top_p = 0.95F;
  values.top_k = 20;
  return {values, values, values};
}

std::optional<sampling::TextSamplingDefaults> ProbeSamplingDefaults(
    const core::GgufReader&) {
  return SamplingDefaults();
}

}  // namespace gufo::models::ling32_air

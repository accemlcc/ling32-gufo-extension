#ifndef LING32AIR_TEXT_CONTRACT_HPP_
#define LING32AIR_TEXT_CONTRACT_HPP_

#include <optional>
#include <string_view>

#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/text.hpp>

namespace gufo::models::ling32_air {

/// Identity of the registered Ling-3.2-air tool dialect.
inline constexpr std::string_view kToolDialectId = "ling32air";

/// The native call grammar the dialect constrains generation with.
[[nodiscard]] const sampling::JsonConstraint::ToolSyntax& ToolGrammarSyntax();

/// The dialect the extension registers.
[[nodiscard]] ext::ToolDialect ToolDialect();

/// The GGUF's generation defaults: temperature 1.0, top-p 0.95, top-k 20.
[[nodiscard]] sampling::TextSamplingDefaults SamplingDefaults();

/// `TextProvider::sampling_defaults`.
[[nodiscard]] std::optional<sampling::TextSamplingDefaults>
ProbeSamplingDefaults(const core::GgufReader& reader);

}  // namespace gufo::models::ling32_air

#endif  // LING32AIR_TEXT_CONTRACT_HPP_

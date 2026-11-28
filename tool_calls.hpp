#ifndef LING32AIR_TOOL_CALLS_HPP_
#define LING32AIR_TOOL_CALLS_HPP_

#include <cstddef>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include <gufo/ext/text.hpp>

namespace gufo::models::ling32_air {

/// Scans Ling-3.2-air tool calls:
///   <tool_call>NAME
///   <arg_key>K</arg_key>
///   <arg_value>V</arg_value>
///   </tool_call>
/// Argument values carry no type tag: values that parse as non-string JSON
/// (number, boolean, null, object, array) are typed; all others stay strings.
void ScanLing32ToolCalls(
    std::string_view text, std::span<const std::string_view> markers,
    std::vector<ext::ScannedToolCall>* calls,
    std::vector<std::pair<std::size_t, std::size_t>>* spans, bool partial);

}  // namespace gufo::models::ling32_air

#endif  // LING32AIR_TOOL_CALLS_HPP_

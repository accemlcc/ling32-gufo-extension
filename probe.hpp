#ifndef LING32AIR_PROBE_HPP_
#define LING32AIR_PROBE_HPP_

#include <gufo/ext/gguf_reader.hpp>
#include <string_view>

namespace gufo::models::ling32_air {

/// Matches a `bailingmoe3` trunk GGUF (excluding mmproj / non-model files).
[[nodiscard]] bool ProbeLing32AirGguf(const core::GgufReader& reader);

/// `model_root` is the trunk's first GGUF shard.
[[nodiscard]] bool ProbeLing32Air(std::string_view model_root);

}  // namespace gufo::models::ling32_air

#endif  // LING32AIR_PROBE_HPP_

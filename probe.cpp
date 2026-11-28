#include "probe.hpp"

#include <filesystem>
#include <string>
#include <system_error>

namespace gufo::models::ling32_air {

bool ProbeLing32AirGguf(const core::GgufReader& reader) {
  if (reader.GetMetadataString("general.architecture").value_or("") !=
      "bailingmoe3") {
    return false;
  }
  const auto type = reader.GetMetadataString("general.type").value_or("model");
  return type == "model";
}

bool ProbeLing32Air(std::string_view model_root) {
  try {
    const std::filesystem::path path(model_root);
    std::error_code ec;
    if (path.extension() != ".gguf" ||
        !std::filesystem::is_regular_file(path, ec)) {
      return false;
    }
    std::string error;
    const auto reader = core::GgufReader::OpenFile(path.string(), &error);
    return reader != nullptr && ProbeLing32AirGguf(*reader);
  } catch (...) {
    return false;
  }
}

}  // namespace gufo::models::ling32_air

#ifndef LING32AIR_RUNNER_HPP_
#define LING32AIR_RUNNER_HPP_

#include <gufo/ext/text.hpp>
#include <memory>
#include <string>

namespace gufo::models::ling32_air {

/// `TextProvider::create` for `gufo serve`.
std::shared_ptr<ext::TextModelRunner> CreateLing32TextRunner(
    const ext::TextRunnerOptions& options, std::string* error);

}  // namespace gufo::models::ling32_air

#endif  // LING32AIR_RUNNER_HPP_

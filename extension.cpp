#include <gufo/ext/generated/ling32air_constants.hpp>
#include <gufo/ext/registry.hpp>
#include <gufo/ext/text.hpp>

#include "probe.hpp"
#include "text_contract.hpp"

void ling32air_register(gufo::ext::Registry& registry) {
  gufo::ext::RegisterToolDialect(gufo::models::ling32_air::ToolDialect());
  (void)registry;
}

void ling32air_provider_register(gufo::ext::Registry& registry) {
  namespace ling = gufo::models::ling32_air;
  registry.AddProvider(
      gufo::ext::generated::extension_ling32air::kProvider_ling32air);
  registry.AddTextProvider({
      .id = "ling32air",
      .probe = &ling::ProbeLing32Air,
      .probe_gguf = &ling::ProbeLing32AirGguf,
      .create = nullptr,
      .bench_driver = nullptr,
      .prompt_driver = nullptr,
      .chat_driver = nullptr,
      .sampling_defaults = &ling::ProbeSamplingDefaults,
      .accepts_unsized_tensors = false,
  });
}

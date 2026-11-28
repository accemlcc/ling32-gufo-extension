#include <gufo/ext/generated/ling32air_constants.hpp>
#include <gufo/ext/registry.hpp>
#include <gufo/ext/text.hpp>

#include "probe.hpp"
#include "text_contract.hpp"

// The tool dialect is host-side and registers in every build, before any
// runner is created. HIP builds register the provider from gufo_ling32air_text
// (provider.cpp); without HIP the probes register with no execution factory.
void ling32air_register(gufo::ext::Registry& registry) {
  gufo::ext::RegisterToolDialect(gufo::models::ling32_air::ToolDialect());
#if !defined(ENGINE_ENABLE_HIP)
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
#else
  (void)registry;
#endif
}

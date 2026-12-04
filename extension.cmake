# Ling-3.2-air (bailingmoe3) external model extension.

# Host side: artifact probe, chat template, tool syntax, tokenizer and
# registration.
gufo_extension_target(
  NAME gufo_ling32air
  SOURCES
    chat_template.cpp
    extension.cpp
    probe.cpp
    runtime/tokenizer.cpp
    text_contract.cpp
    tool_calls.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
    gufo_ext_core
    PkgConfig::icu-uc
)

if(TARGET gufo_ling32air)
  target_include_directories(gufo_ling32air PUBLIC
    "$<BUILD_INTERFACE:${GUFO_EXTENSION_BUILD_ROOT}>"
  )
  # Registration leaves the provider to gufo_ling32air_text in HIP builds.
  if(ENGINE_ENABLE_HIP)
    set_property(SOURCE "${GUFO_EXTENSION_BUILD_ROOT}/extension.cpp"
      APPEND PROPERTY COMPILE_DEFINITIONS ENGINE_ENABLE_HIP=1)
  endif()
endif()

# Device side: HIP kernels and runtime.
gufo_extension_target(
  NAME gufo_ling32air_hip
  SOURCES
    runtime/ling32_forward.cpp
    runtime/ling32_model.cpp
    runtime/ling32_vision.cpp
  LINK_LIBRARIES
    gufo_ling32air
    gufo_ext_runtime
    gufo_ext_core
    gufo_ext_hip
    roc::hipblas
    Threads::Threads
)

if(TARGET gufo_ling32air_hip)
  gufo_extension_hip_sources(gufo_ling32air_hip
    SOURCES
      kernels/rocm/ling32_f16_mm.hip.cpp
      kernels/rocm/ling32_gemv.hip.cpp
      kernels/rocm/ling32_kda.hip.cpp
      kernels/rocm/ling32_kernels.hip.cpp
      kernels/rocm/ling32_vision.hip.cpp
  )
  target_compile_options(gufo_ling32air_hip PRIVATE
    -O3 $<$<COMPILE_LANGUAGE:HIP>:-Wno-unused-command-line-argument>)
  target_include_directories(gufo_ling32air_hip PUBLIC
    "$<BUILD_INTERFACE:${GUFO_EXTENSION_BUILD_ROOT}>")
endif()

# Serving runner, component cache continuation, vision prompt, and provider.
gufo_extension_target(
  NAME gufo_ling32air_text
  SOURCES
    continuation_adapter.cpp
    image_cache.cpp
    image_resize.cpp
    provider.cpp
    runner.cpp
    vision_prompt.cpp
  LINK_LIBRARIES
    gufo_ling32air_hip
    gufo_ling32air
    gufo_ext_cache
    gufo_ext_runtime
    gufo_ext_hip
)
if(TARGET gufo_ling32air_text)
  target_compile_options(gufo_ling32air_text PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3>)
endif()

# Probes against a model GGUF: built by `ling32air_probes`.
if(BUILD_TESTING AND NOT TARGET ling32air_probes)
  add_custom_target(ling32air_probes)
endif()
gufo_extension_target(
  NAME ling32air_tokenize_probe
  SOURCES tools/probe/tokenize_probe.cpp
  LINK_LIBRARIES gufo_ling32air gufo_ext_core gufo_ext_runtime
)
if(TARGET ling32air_tokenize_probe)
  set_target_properties(ling32air_tokenize_probe PROPERTIES
    EXCLUDE_FROM_ALL TRUE OUTPUT_NAME ling32_tokenize_probe)
  add_dependencies(ling32air_probes ling32air_tokenize_probe)
endif()

gufo_extension_target(
  NAME ling32air_eval_probe
  SOURCES tools/probe/eval_probe.cpp
  LINK_LIBRARIES gufo_ling32air_hip gufo_ling32air gufo_ext_hip gufo_ext_core gufo_ext_runtime
)
if(TARGET ling32air_eval_probe)
  set_target_properties(ling32air_eval_probe PROPERTIES
    EXCLUDE_FROM_ALL TRUE OUTPUT_NAME ling32_eval_probe)
  add_dependencies(ling32air_probes ling32air_eval_probe)
endif()

# Tests. Host contracts need no GPU.
if(BUILD_TESTING AND NOT TARGET ling32air_tests)
  add_custom_target(ling32air_tests)
endif()

function(_ling32air_test name labels)
  cmake_parse_arguments(ARG "" "" "LINK_LIBRARIES" ${ARGN})
  set(target ling32air_${name}_test)
  gufo_extension_target(
    NAME ${target}
    SOURCES tests/${name}_test.cpp
    LINK_LIBRARIES ${ARG_LINK_LIBRARIES} gufo_ext_runtime
  )
  if(NOT TARGET ${target})
    return()
  endif()
  target_compile_definitions(${target} PRIVATE
    GUFO_LING32_CHAT_GOLDENS="${GUFO_EXTENSION_BUILD_ROOT}/tests/fixtures/chat_goldens.json")
  add_test(NAME ling32air.${name} COMMAND ${target})
  set_tests_properties(ling32air.${name} PROPERTIES
    LABELS "ling32air;${labels}" SKIP_RETURN_CODE 77)
  add_dependencies(ling32air_tests ${target})
endfunction()

_ling32air_test(chat_template "cpu;tokenization;tools"
  LINK_LIBRARIES gufo_ling32air gufo_ext_core)
_ling32air_test(vision_prompt "cpu;vision"
  LINK_LIBRARIES gufo_ling32air_text gufo_ling32air_hip gufo_ling32air gufo_ext_hip)
_ling32air_test(kernels "hip;gpu;gfx1151"
  LINK_LIBRARIES gufo_ling32air_hip gufo_ext_hip)
_ling32air_test(vision_kernels "hip;gpu;gfx1151;vision"
  LINK_LIBRARIES gufo_ling32air_hip gufo_ext_hip)

install(FILES
  "${GUFO_EXTENSION_BUILD_ROOT}/LICENSE"
  DESTINATION share/licenses/gufo/extensions/ling32air)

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

install(FILES
  "${GUFO_EXTENSION_BUILD_ROOT}/LICENSE"
  DESTINATION share/licenses/gufo/extensions/ling32air)

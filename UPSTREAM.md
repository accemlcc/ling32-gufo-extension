# Upstream

Code this extension copies or adapts from elsewhere, and where it came from.

| files | origin | notes |
| --- | --- | --- |
| `chat_template.cpp`, `tool_calls.cpp`, `tests/chat_template_test.cpp`, `tools/chat_goldens.py` | Structure modeled on `franzmoca/hy4-gufo-extension` (`ContentSpan`, `stable_prefix_bytes`, Jinja golden harness) | Implemented from scratch for Ling-3.2-air's `bailingmoe3` chat template and `<tool_call>` dialect |
| `kernels/rocm/ling32_gemv_tasks.hpp`, `kernels/rocm/ling32_gemv.hip.cpp` | Adapted from `franzmoca/hy4-gufo-extension` / `ds41-gufo-extension` (`hy4_gemv_tasks.hpp`, `hy4_gemv.hip.cpp`) | Extended with `Q4_0` support (for MTP `blk.42`) and `bailingmoe3` SwiGLU clamp (`min(silu(gate), limit) * clamp(up, +-limit)`) |

Reference implementations (not copied):

- Mainline `llama.cpp` (`src/models/bailingmoe3.cpp`, `src/models/delta-net-base.cpp`): correctness oracle on the same GGUF.
- `inclusionAI/Ling-3.2-air` (`config.json`, `tokenizer.chat_template`): model hyperparameters and framing specification.

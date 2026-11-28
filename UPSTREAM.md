# Upstream

Code this extension copies or adapts from elsewhere, and where it came from.

| files | origin | notes |
| --- | --- | --- |
| `chat_template.cpp`, `tool_calls.cpp`, `tests/chat_template_test.cpp`, `tools/chat_goldens.py` | Structure modeled on `franzmoca/hy4-gufo-extension` (`ContentSpan`, `stable_prefix_bytes`, Jinja golden harness) | Implemented from scratch for Ling-3.2-air's `bailingmoe3` chat template and `<tool_call>` dialect |

Reference implementations (not copied):

- Mainline `llama.cpp` (`src/models/bailingmoe3.cpp`, `src/models/delta-net-base.cpp`): correctness oracle on the same GGUF.
- `inclusionAI/Ling-3.2-air` (`config.json`, `tokenizer.chat_template`): model hyperparameters and framing specification.

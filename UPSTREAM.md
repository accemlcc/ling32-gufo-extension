# Upstream

Code this extension copies or adapts from elsewhere, and where it came from.

| files | origin | notes |
| --- | --- | --- |
| `chat_template.cpp`, `tool_calls.cpp`, `tests/chat_template_test.cpp`, `tools/chat_goldens.py` | Structure modeled on `franzmoca/hy4-gufo-extension` (`ContentSpan`, `stable_prefix_bytes`, Jinja golden harness) | Implemented from scratch for Ling-3.2-air's `bailingmoe3` chat template and `<tool_call>` dialect |
| `kernels/rocm/ling32_gemv_tasks.hpp`, `kernels/rocm/ling32_gemv.hip.cpp` | Adapted from `franzmoca/hy4-gufo-extension` / `ds41-gufo-extension` (`hy4_gemv_tasks.hpp`, `hy4_gemv.hip.cpp`) | Extended with `Q4_0` support (for MTP `blk.42`) and `bailingmoe3` SwiGLU clamp (`min(silu(gate), limit) * clamp(up, +-limit)`) |
| `kernels/rocm/ling32_f16_mm.hip.cpp` | Adapted from `franzmoca/hy4-gufo-extension` / `ds41-gufo-extension` (`hy4_f16_mm.hip.cpp`) | Extended with `Q5_K`, `Q4_0`, fused residual add, FP16 routed output (`ling32_f16_routed_f16`), GPU-side routed MoE planning (`ling32_f16_routed_plan_gpu`), and `bailingmoe3` post-SiLU SwiGLU clamp |
| `kernels/rocm/ling32_kda.hip.cpp` | `XorLane` DPP/`v_permlanex16` wave32 reduction helper adapted from Gufo `qwen38_flash_next` (`kernels.hip.cpp`) | Fused 1-block-per-head 16-token LDS-tiled KDA prefill kernel (`KdaFusedBlockKernel`) and state-snapshot verify recurrence written for Ling-3.2-air |
| `prompt_lookup.hpp` | Adapted from `franzmoca/hy4-gufo-extension` / `ds41-gufo-extension` (`prompt_lookup.hpp`) | Agreement-gated prompt lookup for lossless speculative copy proposals |
| `image_resize.{hpp,cpp}`, `image_cache.{hpp,cpp}`, `vision_prompt.{hpp,cpp}`, `kernels/rocm/ling32_vision.hip.cpp` | Adapted from `franzmoca/hy4-gufo-extension` (`image_resize`, `image_cache`, `vision_prompt`, `hy4_vision.hip.cpp` WMMA `FusedAttention` originally from `gemma4-gufo-extension`) | Extended with fused QKV unpack + 2D Vision RoPE (`GGML_ROPE_TYPE_VISION`), `gelu_pytorch_tanh`, and Ling-3.2-air `ling3vl` (`qwen3_moe_vit`) spatial merger |

Reference implementations & inspiration (not copied):

- Mainline `llama.cpp` (`src/models/bailingmoe3.cpp`, `src/models/delta-net-base.cpp`, `tools/mtmd/models/ling3vl.cpp`): correctness oracle on the same GGUF and `mmproj`.
- `inclusionAI/Ling-3.2-air` (`config.json`, `preprocessor_config.json`, `tokenizer.chat_template`): model hyperparameters, vision preprocessing, and framing specification.
- [`mikealanni/gufo`](https://github.com/mikealanni/gufo) (`fork-enhancements`): GPU prefill benchmark reference and design inspiration for 4096-token prefill tiling, non-absorbed Flash-MLA, and wave-per-row KDA prefill.
- [`barrymaiawang-droid/ling-fast`](https://github.com/barrymaiawang-droid/ling-fast) (MIT): design inspiration for KV-only MTP catch-up, short-vocabulary MTP draft head with automatic miss-rate fallback, and adaptive confidence-gated MTP drafting + lookup pause gating.

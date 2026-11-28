# Ling-3.2-air as a Gufo extension: plan

Status: Phase 0 (2026-11-28). Host contract, probe, chat template and tool
dialect scaffolded; HIP runtime and kernels next.

## Goal

An experimental Gufo source extension that serves inclusionAI's
[Ling-3.2-air](https://huggingface.co/inclusionAI/Ling-3.2-air) (`bailingmoe3`)
on Linux x86-64 AMD Strix Halo (`gfx1151`, ROCm 10.x via Nix). The full Q4_K_M
trunk stays resident in unified memory, the 7 MLA layers hold a compact FP16
latent KV cache (~2 GB at full 262,144 context), the 35 KDA linear-attention
layers hold a constant ~75 MB recurrent state, the native MTP layer (`blk.42`,
`nextn`) drives speculative decoding, and `mmproj-Ling-3.2-air-f16.gguf`
(`ling3vl`) adds vision.

## Model files

Primary target:
[`bartowski/Ling-3.2-air-GGUF`](https://huggingface.co/bartowski/Ling-3.2-air-GGUF)
`Q4_K_M` (computed per-tensor layout + chat/tool imatrix `calibration-v6`):

| File | Size | Use |
| --- | ---: | --- |
| `Ling-3.2-air-Q4_K_M-00001-of-00003.gguf` | 37 GiB | Trunk layers 0–21, embeddings, LM head |
| `Ling-3.2-air-Q4_K_M-00002-of-00003.gguf` | 38 GiB | Trunk layers 22–41 + part of MTP layer 42 |
| `Ling-3.2-air-Q4_K_M-00003-of-00003.gguf` | 1.1 GiB | Remainder of MTP layer 42 (`Q4_0`) |
| `mmproj-Ling-3.2-air-f16.gguf` | 835 MiB | Vision tower (`ling3vl` / `qwen3_moe_vit`) |

Why `bartowski Q4_K_M`:
- Tied for lowest KL among Q4_K_M K-quant builds in Xylolabs' 2026-11-28 BF16
  benchmark (Chat KL `0.0379` vs Xylolabs `0.0383`, Wiki KL `0.0471` vs
  `0.0465`, ~2× better than `mradermacher i1` at `0.0700`).
- Includes the native MTP layer (`blk.42`) quantized in fast `Q4_0`.
- Uses only clean K-quants (`Q8_0`, `Q6_K`, `Q5_K`, `Q4_K`, `Q4_0`, `F32`), so
  supporting these types also supports `Xylolabs Q4_K_M` and `Q5_K_M`
  (97.6 GB, Chat KL `0.0243`).

## Architecture (`config.json` & mainline `llama.cpp` `bailingmoe3.cpp`)

- **Backbone:** 42 main layers + 1 MTP (`nextn`) layer (`block_count = 43`),
  hidden size `2560`, vocab `157,184`, `max_position_embeddings = 262,144`,
  `rms_norm_eps = 1e-6`, untied `token_embd` and `output` (`Q8_0`).
- **FFN:**
  - Layers `0–1`: dense SwiGLU (`feed_forward_length = 6144`).
  - Layers `2–41` (and MTP `42`): sparse MoE with `512` routed experts,
    `expert_used_count = 8`, grouped routing (`n_group = 8`, `topk_group = 4`),
    `sigmoid` gating with `exp_probs_b.bias`, `norm_topk_prob = true`,
    `routed_scaling_factor = 2.5`, `expert_ffn = 768`, plus 1 shared expert
    (`768`).
  - **SwiGLU clamp:** `swiglu_clamp_exp = 4.0` on layers `35–41`;
    `swiglu_clamp_shexp = 5.0` on layers `34–39` and `7.0` on layers `40–41`.
- **Hybrid Attention (5:1 KDA : MLA):**
  - **35 KDA (Kimi Delta Attention) layers:** `0–4, 6–10, 12–16, 18–22, 24–28,
    30–34, 36–40`.
    - `32` heads × `head_dim = 128` (`d_inner = 4096`).
    - Separate Q, K, V projections (`2560 → 4096`), each followed by causal
      depthwise conv1d (`d_conv = 4`, state `3 × 4096` per Q/K/V) and SiLU.
    - L2 normalization on Q and K (`eps = 1e-6`).
    - Safe diagonal decay gate: `g = lower_bound * sigmoid(a * (ssm_f_a(x) +
      ssm_dt_b))` with `lower_bound = -5.0`, `a = ssm_a [1, 32]`, per-channel
      `[128, 32]`.
    - Update rate `beta = sigmoid(ssm_beta(x))` `[1, 32]`.
    - Recurrent state `S [128, 128, 32]` in FP32 (2.0 MiB/layer → 70 MiB total;
      conv state 144 KiB/layer → 5 MiB total).
    - Output: `RMSNorm(out, ssm_norm[128]) * sigmoid(ssm_g_a(x))` → `wo`.
  - **7 Gated MLA layers:** `5, 11, 17, 23, 29, 35, 41` (and MTP `42`).
    - `32` heads, no `q_lora` (direct `wq: 2560 → 32 × 192 = 6144`),
      `qk_nope = 128`, `qk_rope = 64`, `kv_lora_rank = 512`, `v_head_dim = 128`,
      `kq_scale = 1 / sqrt(192)`.
    - M-RoPE with `rope_theta = 6,000,000`, `mrope_section = [8, 12, 12, 0]`.
    - Absorbed MQA latent KV cache: one `576`-wide row (`512` normed `kv` +
      `64` roped `k_pe`) per token per layer.
    - Head-wise output gate: `sigmoid(attn_gate(attn_input)) [1, 32]` before
      `wo (4096 → 2560)`.
- **MTP layer (`blk.42`, `nextn`):**
  - Fuses `enorm(E(tok))` and `hnorm(h_prev)` via `eh_proj (5120 → 2560)`, runs
    one Gated MLA + MoE block, applies `layer_output_norm`, and projects via
    the shared LM head (`output.weight`).
- **Vision (`mmproj-Ling-3.2-air-f16.gguf`, `ling3vl` / `qwen3_moe_vit`):**
  - 27 ViT layers, `hidden_size = 1152`, `intermediate = 4304`, `16` heads,
    `patch_size = 16`, `spatial_merge_size = 2`, `2304` position embeddings,
    2-layer GELU MLP projector (`4608 → 2560 → 2560`).
- **Tokenizer & Chat Template:**
  - Byte-level GPT-2 BPE (`tokenizer.ggml.pre = bailingmoe2`, NFC normalizer,
    `clean_spaces = false`, vocab `157,184`, EOS `156895` `<|role_end|>`).
  - Roles `<role>SYSTEM</role>`, `<role>HUMAN</role>`, `<role>ASSISTANT</role>`,
    `<role>OBSERVATION</role>` terminated by `<|role_end|>`.
  - Thinking controlled by `detailed thinking on` / `off` + `<think>...</think>`.
  - Tool calls: `<tool_call>NAME\n<arg_key>K</arg_key>\n<arg_value>V</arg_value>\n</tool_call>`.

## Memory & Bandwidth Budget (124 GiB Strix Halo)

- **Resident weights (`bartowski Q4_K_M`):** ~74.9 GiB trunk (+ 0.8 GiB mmproj).
- **Session state (full 262,144 context):**
  - 7 MLA layers × 576 × 2 B (FP16) = **8.06 KB/token → 2.02 GiB** at 256K!
  - 35 KDA layers recurrent + conv state = **75 MiB** (constant!).
  - MTP layer KV cache (1 MLA layer) = **0.29 GiB** at 256K.
- **Headroom:** >40 GiB left for prompt cache, concurrent sessions and prefill
  scratch.

Weights read per decoded token (main 42 layers, `bartowski Q4_K_M`):

| Component | GB/token | Share |
| --- | ---: | ---: |
| KDA attention (35 layers, `Q8_0`) | 2.359 | 49.6% |
| Routed experts (8/512, `Q4_K`/`Q6_K`) | 1.166 | 24.5% |
| Dense layers 0–1 + shared experts (`Q8_0`) | 0.561 | 11.8% |
| LM head (`Q8_0`) | 0.428 | 9.0% |
| MLA attention (7 layers, `Q8_0`) | 0.240 | 5.0% |
| **Total** | **4.753** | **100%** |

At ~215 GB/s achieved on Strix Halo, the AR decode ceiling is **~45 tok/s**
(and significantly higher with native MTP speculative decoding + prompt lookup).

## Correctness Oracle

Mainline `llama.cpp` (`src/models/bailingmoe3.cpp`) on the exact same
`bartowski Q4_K_M` GGUF. Every phase validates per-layer hidden states, logits
and KL divergence against `llama.cpp` before moving to the next optimization.

## Phases

0. **Repository & Build.** Manifest (`extension.json`), `extension.cmake`,
   pinned Nix flake (ROCm 10.1 via Gufo), GGUF probe, C++ chat template,
   tool-call scanner, Jinja golden test suite.
1. **Oracle & Baseline.** Capture golden tokenizations, per-layer dumps,
   KL base and llama.cpp pp/tg speed on `bartowski Q4_K_M`.
2. **Loader & Tokenizer.** Multi-shard GGUF weight loader (resident HIP
   upload) and `bailingmoe2` GPT-2 BPE tokenizer with NFC normalization,
   verified token-for-token against `llama.cpp`.
3. **Single-Session AR Decoder.** Layer-by-layer forward pass against oracle:
   embeddings → KDA recurrent kernel → Gated MLA → Dense & Group-TopK MoE
   (with SwiGLU clamp) → LM head, plus double-precision HIP unit tests.
4. **Serving & Prompt Cache.** `gufo serve llm`, component cache continuation
   (MLA KV append rows + KDA recurrent/conv state checkpoints), Gufo functional
   suites (`conversation`, `tools`, `long-context`, `cache`).
5. **Batched Prefill & Throughput.** Chunked KDA prefill, FP16/WMMA matrix-core
   projections, row-independent prefill passes, multi-user batched decode.
6. **Native MTP Speculative Decoding.** `blk.42` (`nextn`) drafter + prompt
   lookup + exact verify pass (`--passcheck`).
7. **Vision (`ling3vl`).** 27-layer ViT, 2×2 merger, M-RoPE `[8, 12, 12]`,
   `image-inputs` and `tool-images` suites.

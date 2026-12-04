# Ling-3.2-air for Gufo

A Gufo source extension for inclusionAI's
[Ling-3.2-air](https://huggingface.co/inclusionAI/Ling-3.2-air) (`bailingmoe3`,
124B total / 5.1B active, 5:1 hybrid KDA + Gated MLA + 512-expert Grouped Top-K
MoE + embedded MTP `blk.42`) on Linux x86-64 / AMD Strix Halo (`gfx1151`,
ROCm 10.1).

**Status:** Phases 0–8 complete (chat template, tool dialect, BPE tokenizer,
HIP kernels, multi-shard GGUF loader, 4096-token FP16 WMMA batched prefill,
fused 1-block/head DPP/`permlanex16` KDA recurrence, non-absorbed WMMA
Flash-MLA, GPU-side MoE routed planning, native MTP `blk.42` + prompt lookup
speculative decoding, `ling3vl` multimodal vision with 3D M-RoPE, and
`gufo serve llm` with KDA+MLA+MTP+Vision component cache continuation). See
[docs/PLAN.md](docs/PLAN.md) for the full roadmap.

> **Important RoPE note (`ggml-org/llama.cpp#33079` fixed here):**
> `inclusionAI/Ling-3.2-air` (`BailingMoeV3VL`, `rope_interleave=True` / SGLang
> `is_neox_style=False`) rotates **adjacent channel pairs `(2i, 2i+1)`** with
> the `apply_video_rope` section layout (`mrope_section = [8, 12, 12]` → pairs
> `0..23` alternating H/W, pairs `24..31` T). Mainline `llama.cpp` M-RoPE
> applies NEOX half-split pairs `(i, i+32)` on unpermuted GGUF weights, which
> causes long-context repetition loops (`ggml-org/llama.cpp#33079`). This
> extension implements the exact reference interleaved M-RoPE in
> `kernels/rocm/ling32_kernels.hip.cpp` across all 7 MLA layers and MTP `blk.42`.

## Model files

Recommended quant:
[`bartowski/Ling-3.2-air-GGUF`](https://huggingface.co/bartowski/Ling-3.2-air-GGUF)
`Q4_K_M` (3 shards, 74.87 GiB weights, including native MTP `blk.42` in `Q4_0`)
plus `mmproj-Ling-3.2-air-f16.gguf` (835 MiB `ling3vl` vision sidecar, auto-discovered
when placed alongside the model or passed via `--mmproj`).
Compatible with `Xylolabs/Ling-3.2-air-GGUF` (`Q4_K_M`, `Q5_K_M`) as well.

## Benchmarks on AMD Strix Halo (`gfx1151`, ROCm 10.1)

### `gufo bench` (GPU-only, `bartowski/Ling-3.2-air-GGUF:Q4_K_M`, Vision enabled, `mtp=off`)

| Prompt (`-p`) | Prefill (`pp`, tok/s) | Plain Decode (`tg128`, tok/s, no MTP) |
| --- | ---: | ---: |
| `512` | **`1,419.5`** | `36.3` |
| `2048` | **`1,940.0`** | `35.5` |
| `4096` | **`1,882.5`** | `34.8` |
| `8192` | **`1,732.8`** | `33.5` |
| `16384` | **`1,572.8`** | `31.1` |

### Speculative Decode (`--speculative mtp`, native `blk.42`, `K=2`)

Measured on `bartowski/Ling-3.2-air-GGUF:Q4_K_M` against mainline `llama.cpp`
(`llama-server` Vulkan) on the same machine:

| Prompt | `llama.cpp` (Vulkan AR) | Gufo `ling32air` (AR) | Gufo `ling32air` (Native MTP `K=2`) |
| --- | --- | --- | --- |
| `capital` (5 tok) | `51.7 pp` / `34.9 tg` | `79.7 pp` / `36.6 tg` | `72.6 pp` / **`56.9 tg`** (87% acc) |
| `chat_math` (33 tok) | `126.7 pp` / `34.8 tg` | `262.1 pp` / `37.1 tg` | `207.6 pp` / **`50.3 tg`** (83% acc) |
| `long_repeat` (638 tok) | `530.7 pp` / `33.9 tg` | `1,246 pp` / `36.6 tg` | **`1,217.6 pp`** / **`47.9 tg`** (67% acc) |

Live `gufo serve llm --speculative mtp` serving metrics (including 1×-KV batched split-K MLA verify `N=1..4`, FP16 WMMA Flash-MLA prefill, KV-only MTP catch-up, zero-config 32K short-vocab MTP draft head with automatic full-vocab fallback, and adaptive confidence-gated `K=2→3` drafting):

- Short-context text chat (232/256 cached prefix tokens via KDA+MLA+MTP component cache): **`53.1 tok/s`** HTTP decode, **5.4 ms** snapshot capture.
- Short-context code & tool-calling over live HTTP (`bartowski Q4_K_M`, `fastattn-q6q6`, `mtp_drafts=3` adaptive + 32K short-vocab draft head): **`68.3 tok/s`** Python code HTTP decode (`80.8%` acceptance, `3.00 tok/round`); across 373 sequential `tool-eval-bench` requests (109 scenarios, thinking enabled): **`55.5 tok/s`** median / **`60.3 tok/s`** p90 / **`69.4 tok/s`** peak decode (`58,403 / 85,061` drafts accepted = `68.7%`).
- Multimodal vision chat (384×256 PNG via `mmproj-Ling-3.2-air-f16.gguf`, 96 image tokens + 3D M-RoPE + MTP): **`61.0 tok/s`** HTTP decode (`19.3 ms` mean inter-token latency), followed by **156/185 cached prefix tokens** on turn 2 (`ImageCache` + `rope_offset` persistence).
- Long-context prefill with MTP enabled (`bartowski Q4_K_M`, `fastattn-q6q6`): **`1,315 tok/s`** at 17.6K (with 960×1280 JPEG vision input), **`943 tok/s`** over 0→59K, **`471 tok/s`** over 59K→119K, **`330 tok/s`** over 119K→160K (`511 tok/s` overall 0→160K), chunked in 4096-token steps.
- Long-context MTP decode (`K=2`): **`27–32 tok/s`** at 53K–63K, **`19.6–22.2 tok/s`** at 125K–132K, and **`16.7 tok/s`** at **188K** context (`62.6%` MTP draft acceptance, zero repetition loops).

### Optional decode speedup: dense-tensor requant ([`ling32-fastattn-requant`](https://github.com/accemlcc/ling32-fastattn-requant))

In `bartowski/Ling-3.2-air-GGUF:Q4_K_M`, the 350 trunk dense projections (`attn_*`, `ssm_{f,g}_a`, `*_shexp`, dense FFN) are stored in `Q8_0` and make up ~75% of active per-token decode bandwidth while representing <4% of file size. The companion tool [`accemlcc/ling32-fastattn-requant`](https://github.com/accemlcc/ling32-fastattn-requant) surgically downcasts only those 350 tensors in shards 1 & 2 (leaving all ~70 GiB routed experts, `output.weight`, MLA `wk_b`/`wv_b`, routers, MTP `blk.42`, and shard 3 untouched) with zero extension changes:

| Preset | Plain `tg128` (`p2048` / `p4096`, no MTP) | `pp2048` | MTP `K=2` (`cap` / `long`) | 6-Lang Mean KLD (`15.3k tok`, RoPE-fixed) |
| --- | --- | ---: | --- | ---: |
| **`q6q6`** *(recommended for MTP)* | **`39.5`** / `38.3 tok/s` *(+11%)* | `1,860 tok/s` | **`61.6`** / **`50.0 tok/s`** | **`0.0291`** (`94.8%` Top-1) |
| **`q5q6`** *(balanced)* | **`39.9`** / `38.9 tok/s` *(+12%)* | `1,850 tok/s` | **`62.7`** / **`49.3 tok/s`** | **`0.0395`** (`93.9%` Top-1) |
| **`q4q6`** *(max plain speed)* | **`43.1`** / **`42.0 tok/s`** *(+21%)* | `1,879 tok/s` | `61.7` / `45.1 tok/s` | **`0.0683`** (`91.8%` Top-1) |

## Install & Serve

### Option A: Install as a Gufo module (recommended)

Requires Gufo on Linux x86-64 (`gfx1151`, extension API `>= 0.3.29`, tested through Gufo `f816a9bf` / API `0.3.64`) with the Gufo SDK toolchain:

```sh
# From the Gufo extension registry (once listed):
gufo extension install ling32air

# Or directly from a pinned commit:
gufo extension install https://github.com/accemlcc/ling32-gufo-extension@<commit>

# Verify module registration
gufo diagnose --section extensions
```

### Option B: Compile into a Gufo source build

From a Gufo checkout at the revision pinned in `flake.nix` (inside `nix develop`):

```sh
# Production release binary (ling32air only)
cmake --preset release -B build/ling32-release \
  -DGUFO_EXTENSIONS=ling32air \
  -DGUFO_EXTENSION_DIRS=/path/to/ling32-gufo-extension
cmake --build build/ling32-release --target gufo -j

# Verify registration
./build/ling32-release/gufo diagnose --section extensions

# Serve with native embedded MTP (blk.42) + prompt lookup + KDA/MLA prefix cache
./build/ling32-release/gufo serve llm \
  -m /path/to/Ling-3.2-air-Q4_K_M-00001-of-00003.gguf \
  --context 32768 --sessions 2 --speculative mtp
```

Optional provider flag: `--mtp-drafts <1..7>` (default `3`, adaptive `K=2→3`
with confidence-gated chaining and zero-config 32K short-vocab draft head;
env overrides `LING32_MTP_KV_ONLY=0`, `LING32_DRAFT_VOCAB=0|<cap>`,
`LING32_DRAFT_POLICY=fixed|<maxk>,<floor>`).

## Tests & Probes

```sh
cmake --preset gpu-test -B build/ling32 \
  -DGUFO_EXTENSIONS='*' \
  -DGUFO_EXTENSION_DIRS=/path/to/ling32-gufo-extension
cmake --build build/ling32 --target ling32air_tests ling32air_probes -j
ctest --test-dir build/ling32 -R '^ling32air\.' --output-on-failure
```

## Platforms, Limits & Maintenance

- **Maintainer:** `@accemlcc`
- **Supported platforms:** Linux x86-64 with AMD Strix Halo (`gfx1151`, ROCm 10.1). Windows module builds are not yet supported.
- **Supported Gufo revisions:** Extension API `>= 0.3.29` (verified on Gufo `71440da3` / API `0.3.29` and `f816a9bf` / API `0.3.64` via `gufo extension install`).
- **Known limits:**
  - Multi-session decode uses serial execution (`kSerial`, width 1); prefix cache retention and continuation work across sessions.
  - Vision sidecar (`--mmproj`) expects the FP16 `ling3vl` projector (`mmproj-Ling-3.2-air-f16.gguf`).
- **Licenses:**
  - Extension source code: MIT ([LICENSE](LICENSE)); adapted Gufo helper notices in [LICENSES/gufo.txt](LICENSES/gufo.txt) and [UPSTREAM.md](UPSTREAM.md).
  - Model weights: [`inclusionAI/Ling-3.2-air`](https://huggingface.co/inclusionAI/Ling-3.2-air) is released under the **MIT** license. Weights are not bundled; obtain GGUFs from [`bartowski/Ling-3.2-air-GGUF`](https://huggingface.co/bartowski/Ling-3.2-air-GGUF) or [`Xylolabs/Ling-3.2-air-GGUF`](https://huggingface.co/Xylolabs/Ling-3.2-air-GGUF).
- **Release history:**
  - `0.1.0`: Initial release — full `bailingmoe3` text + `ling3vl` vision runtime on `gfx1151`, interleaved M-RoPE (`ggml-org/llama.cpp#33079`), FP16 WMMA Flash-MLA prefill across all 7 MLA + MTP `blk.42` layers, fused DPP KDA, GPU-planned MoE, 1×-KV batched split-K MLA verify (`N=1..4`), 4096-token chunked prefill, and KDA+MLA+MTP+Vision component cache continuation.

## Acknowledgments

- **[Francesco (`@franzmoca`)](https://github.com/franzmoca)** and [`franzmoca/hy4-gufo-extension`](https://github.com/franzmoca/hy4-gufo-extension) for the exemplary standalone Gufo extension architecture, serving/vision/cache structure, and `gfx1151` GEMV/WMMA kernel foundation (see [UPSTREAM.md](UPSTREAM.md)).
- **[`@mikealanni`](https://github.com/mikealanni)** and [`mikealanni/gufo`](https://github.com/mikealanni/gufo) (`fork-enhancements`) for the GPU prefill benchmark reference and architectural inspiration around 4096-token tiling, non-absorbed Flash-MLA, and wave-per-row KDA prefill that helped push our prefill from ~838 to >1,920 tok/s.
- **[`gufo-org/gufo`](https://github.com/gufo-org/gufo)** for the Gufo inference runtime, extension SDK, and `gfx1151` DPP/`permlanex16` patterns.
- **[`barrymaiawang-droid/ling-fast`](https://github.com/barrymaiawang-droid/ling-fast)** (MIT) for the Strix Halo MTP optimization ideas that inspired our KV-only MTP catch-up, short-vocabulary draft head with automatic language fallback, and adaptive confidence-gated drafting + lookup pause policy.

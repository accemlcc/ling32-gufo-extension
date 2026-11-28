# Ling-3.2-air for Gufo

A Gufo source extension for inclusionAI's
[Ling-3.2-air](https://huggingface.co/inclusionAI/Ling-3.2-air) (`bailingmoe3`,
124B total / 5.1B active, 5:1 hybrid KDA + Gated MLA + 512-expert Grouped Top-K
MoE + embedded MTP `blk.42`) on Linux x86-64 / AMD Strix Halo (`gfx1151`,
ROCm 10.1).

**Status:** Phases 0–7 complete (chat template, tool dialect, BPE tokenizer,
HIP kernels, multi-shard GGUF loader, FP16 WMMA batched prefill, native MTP
`blk.42` + prompt lookup speculative decoding, `ling3vl` multimodal vision
with 3D M-RoPE, and `gufo serve llm` with KDA+MLA+MTP+Vision component cache
continuation). See [docs/PLAN.md](docs/PLAN.md) for the full roadmap.

## Model files

Recommended quant:
[`bartowski/Ling-3.2-air-GGUF`](https://huggingface.co/bartowski/Ling-3.2-air-GGUF)
`Q4_K_M` (3 shards, 74.87 GiB weights, including native MTP `blk.42` in `Q4_0`)
plus `mmproj-Ling-3.2-air-f16.gguf` (835 MiB `ling3vl` vision sidecar, auto-discovered
when placed alongside the model or passed via `--mmproj`).
Compatible with `Xylolabs/Ling-3.2-air-GGUF` (`Q4_K_M`, `Q5_K_M`) as well.

## Benchmarks on AMD Strix Halo (`gfx1151`, ROCm 10.1)

Measured on `bartowski/Ling-3.2-air-GGUF:Q4_K_M` against mainline `llama.cpp`
(`llama-server` Vulkan) on the same machine (`3/3` exact greedy matches):

| Prompt | `llama.cpp` (Vulkan AR) | Gufo `ling32air` (AR) | Gufo `ling32air` (Native MTP `K=2`) |
| --- | --- | --- | --- |
| `capital` (5 tok) | `51.7 pp` / `34.9 tg` | `79.7 pp` / `36.6 tg` | `76.8 pp` / **`57.6 tg`** (87% acc) |
| `chat_math` (33 tok) | `126.7 pp` / `34.8 tg` | `262.1 pp` / `37.1 tg` | `247.9 pp` / **`49.2 tg`** (83% acc) |
| `long_repeat` (638 tok) | `530.7 pp` / `33.9 tg` | `757.4 pp` / `36.6 tg` | **`805.4 pp`** / **`44.9 tg`** (55% acc) |

Live `gufo serve llm --speculative mtp` serving metrics:

- Multi-turn text chat (232/256 cached prefix tokens via KDA+MLA+MTP component cache): **`53.1 tok/s`** HTTP decode, **5.4 ms** snapshot capture.
- Multimodal vision chat (384×256 PNG via `mmproj-Ling-3.2-air-f16.gguf`, 96 image tokens + 3D M-RoPE + MTP): **`61.0 tok/s`** HTTP decode (`19.3 ms` mean inter-token latency), followed by **156/185 cached prefix tokens** on turn 2 (`ImageCache` + `rope_offset` persistence).

## Build & Serve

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

Optional provider flag: `--mtp-drafts <1..7>` (default `2`, tuned for the
512-expert MoE bandwidth profile).

## Tests & Probes

```sh
cmake --preset gpu-test -B build/ling32 \
  -DGUFO_EXTENSIONS='*' \
  -DGUFO_EXTENSION_DIRS=/path/to/ling32-gufo-extension
cmake --build build/ling32 --target ling32air_tests ling32air_probes -j
ctest --test-dir build/ling32 -R '^ling32air\.' --output-on-failure
```

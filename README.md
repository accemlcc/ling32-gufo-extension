# Ling-3.2-air for Gufo

An experimental Gufo source extension for inclusionAI's
[Ling-3.2-air](https://huggingface.co/inclusionAI/Ling-3.2-air) (`bailingmoe3`)
on Linux x86-64 / AMD Strix Halo (`gfx1151`, ROCm 10.x).

**Status:** Phase 0 (host contract, GGUF probe, chat template and tool dialect
scaffolded). See [docs/PLAN.md](docs/PLAN.md) for the full architecture and
implementation roadmap.

## Model files

The target quant is
[`bartowski/Ling-3.2-air-GGUF`](https://huggingface.co/bartowski/Ling-3.2-air-GGUF)
`Q4_K_M` (80.39 GB in 3 shards, computed per-tensor layout + chat/tool imatrix,
including the native MTP layer `blk.42` in `Q4_0`) paired with
`mmproj-Ling-3.2-air-f16.gguf` (835 MiB) for vision. Compatible with
`Xylolabs/Ling-3.2-air-GGUF` (`Q4_K_M`, `Q5_K_M`) as well.

## Build with Gufo

```sh
nix build                    # Gufo with this extension: ./result/bin/gufo
./result/bin/gufo diagnose --section extensions
```

From a Gufo checkout at the revision pinned in `flake.nix`:

```sh
cmake --preset gpu-test -B build/ling32 \
  -DGUFO_EXTENSIONS='*' \
  -DGUFO_EXTENSION_DIRS=/path/to/ling32-gufo-extension
cmake --build build/ling32 --target gufo ling32air_tests --parallel 4
ctest --test-dir build/ling32 -R '^ling32air\.' --output-on-failure
```

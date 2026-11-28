# AGENTS.md

This repository is a Gufo source extension for inclusionAI's **Ling-3.2-air**
(provider `ling32air`, GGUF architecture `bailingmoe3`), its HIP kernels,
tools, tests and documentation. The production target is Linux x86-64 AMD Strix
Halo (`gfx1151`) with ROCm 10.x via Nix. [docs/PLAN.md](docs/PLAN.md) holds
the architecture facts, design decisions and phased roadmap.

## Build

```sh
nix build                    # Gufo with this extension: ./result/bin/gufo
nix flake update gufo        # move the pinned upstream Gufo (flake.lock)
```

The flake builds tracked files only; stage new files before `nix build`.
Development builds and tests run from a Gufo checkout at the pinned revision,
with this repository as an extension directory:

```sh
cd /path/to/gufo
nix develop -c cmake --preset gpu-test -B build/ling32 \
  -DGUFO_EXTENSIONS='*' -DGUFO_EXTENSION_DIRS=/path/to/ling32-gufo-extension
nix develop -c cmake --build build/ling32 --target ling32air_tests
cd build/ling32 && nix develop /path/to/gufo -c ctest -R '^ling32air\.' --output-on-failure
```

`ling32air_tests` builds every test binary. The `cpu` tests need no GPU; the
`hip` tests check each kernel against a double-precision reference on `gfx1151`
without a model. Chat template goldens come from the GGUF's own Jinja template:
regenerate them with `tools/chat_goldens.py` whenever the template or cases
change.

## Extension API

Code includes Gufo only through `<gufo/ext/...>`. `extension.json` declares the
minimum API version (`>= 0.3.29`). Never include private Gufo headers.

## Correctness

The text oracle is mainline `llama.cpp` (`src/models/bailingmoe3.cpp`) on the
same `bartowski/Ling-3.2-air-GGUF` `Q4_K_M` GGUF: per-layer hidden states,
logits and KL divergence over fixed prompts. Vision (`ling3vl`) checks against
both `llama.cpp` `mtmd` and float64 reference rows from the mmproj weights.

## Formatting

`.clang-format` applies to new and changed C++ lines. Check touched files with
`clang-format --dry-run`.

## Development

- Follow Conventional Commits with a single-line message, scope `ling32air`.
- Record copied code and its origin in [UPSTREAM.md](UPSTREAM.md).
- Committed artifacts contain no usernames, host names or private paths.

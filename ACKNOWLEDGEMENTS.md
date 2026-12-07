# Acknowledgements

All replication bundles in this repository credit the original authors, pinned upstream repositories, open-weight checkpoints, and prior literature at the point of use. No upstream model weight files are redistributed in this repository; each study pins exact upstream commits and model-file SHA-256 digests so anyone can re-run offline against their own local cache.

## `sauersml/` — `@Sauers_` / `SauersML`

The four studies under `sauersml/` independently reproduce, extend, and falsify public empirical analyses and open-source benchmarks authored by **`@Sauers_` / `SauersML`** (`https://github.com/SauersML`):

1. **`sauersml/3pc-scale-27b-35b/`** — Extends the Dec 2026 `@Sauers_` / `SauersML` 3-PC residual-stream persona-geometry finding (`warm <-> antagonistic`, `fiction <-> analytic`, `everyday <-> solemn`, with `plain assistant` next to `researcher`/`examiner`) up to `27B` dense (`Arete-27B`) and `35B-A3B` MoE (`Qwen3.5-35B-A3B`) checkpoints, with a pure-softmax control (`Qwen3-VL-8B-Instruct`).
2. **`sauersml/honesty-heads/`** — Reproduces and stress-tests [`SauersML/honesty-heads`](https://github.com/SauersML/honesty-heads) (commit `6c658755c400b95806bef2bca3f1cabfbddab342`, MIT License) on `Qwen/Qwen3.5-4B` (frozen `R6` bundle; verifier checks SHA-256 custody, `44` self-test controls, and `2,392` rate / `3,588` summary blocks).
3. **`sauersml/weight-lens/`** — Reproduces and stress-tests [`SauersML/weight-lens`](https://github.com/SauersML/weight-lens) (commit `d3fa62df61783c07e74f0ddebc2fce91dedbe4e6`, MIT License; building on Dar et al., 2022; Millidge & Black, 2022; Zhong & Raghunathan, 2025) on `Qwen/Qwen3.5-0.8B` and `Qwen/Qwen3.5-4B`.
4. **`sauersml/sandbench-retained-reply-state/`** — Reproduces and tests [`SauersML/sandbench`](https://github.com/SauersML/sandbench) (commit `785c88ff84a1873f7739246b739a257f731cf468`) and [`SauersML/retained-reply-state`](https://github.com/SauersML/retained-reply-state) (commit `da5d20948757c929cac0bf2dd312d97fe078afb4`) across `DeepHermes-3-Llama-3-3B-Preview`, `Qwen2.5-7B-Instruct`, `Qwen3.5-0.8B`, and `Qwen3.5-4B`.

## Upstream Open-Weight Checkpoints Referenced

- **Qwen Team (Alibaba Cloud):** `Qwen/Qwen3.5-0.8B`, `Qwen/Qwen3.5-4B`, `Qwen/Qwen3.5-35B-A3B`, `Qwen/Qwen2.5-7B-Instruct`, `Qwen/Qwen3-VL-8B-Instruct`.
- **NousResearch:** `NousResearch/DeepHermes-3-Llama-3-3B-Preview`.
- **Arete:** `Arete-27B` (`Qwen3_5ForConditionalGeneration`, 27B dense hybrid `3:1` Gated DeltaNet + full attention).

Each study directory retains its exact license attribution, pinned upstream commit SHA, and file-level checksums.

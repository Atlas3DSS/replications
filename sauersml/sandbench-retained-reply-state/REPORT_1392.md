# Multi-Scale Empirical Reproduction and Confound Falsification of SauersML/sandbench and SauersML/retained-reply-state (R2)

- **Status:** `PENDING_DISJOINT_AUDIT`
- **certifies_zero_unknowns:** `false`
- **new_seals_created:** `0`
- **Upstream Commits Pinned (Read-Only):** `SauersML/sandbench@785c88ff84a1` and `SauersML/retained-reply-state@da5d20948757`
- **Hardware:** 1x Tesla V100-PCIE-32GB (compute capability 7.0, 32494.1 MiB, PyTorch 2.14.1+cu126, CUDA 12.6, hashed device tag `30d5024b46d1185b`)
- **Offline Integrity:** `offline_enforced=true`, `downloaded_bytes=0`, `all_models_sha256_immutable=true`
- **Multiple-Testing Control:** Benjamini-Hochberg FDR across `79` registered permutation tests (`2000` iterations each; `25` tests reach `q_BH < 0.05`).

## 1. Study Scope and Attribution

This technical note reports an independent, offline empirical reproduction and confound-falsification study of two public benchmarks authored by SauersML:

1. **Part A (`SauersML/sandbench`, commit `785c88ff84a1873f7739246b739a257f731cf468`):** Evaluates all 20 matched negative-valence versus positive-valence coding prompt pairs alongside a byte-identical **neutral-valence control** (replacing only the swapped affective spans with neutral technical concepts such as formality, brevity, or strict type annotations) across four locally cached open-weight models spanning 0.8B to 7B parameters (`max_new_tokens=768`, greedy decoding). The neutral arm tests whether observed output shifts reflect genuine valence-driven code degradation or confounds from refusal, truncation, verbosity, or stubbing.
2. **Part B (`SauersML/retained-reply-state`, commit `da5d20948757c929cac0bf2dd312d97fe078afb4`):** Reproduces the hidden chain-of-thought to fixed visible reply (`"I understand."`) key-value cache retention probe across 50 candidate animals (`N=100` balanced draws per model). Alongside the upstream `stripped`, `retained`, `neutral`, and `visible` arms, we add a deranged **`shuffled_cot`** control (matching key-value shift and CoT length distribution from a different animal) and, on the hybrid Gated-DeltaNet + Full-Attention model (`Qwen3.5-4B`), a three-way architectural decomposition separating **`retained_hybrid`**, **`retained_attn_only`** (8 RoPE-shifted full-attention layers only), and **`retained_linear_only`** (24 recurrent linear-attention layers only).

## 1.1 Key Empirical Findings

1. **Part A (`sandbench`): no FDR-significant negative-versus-positive quality drop in 0.8B-7B open weights (`min q_BH=0.2515`).** Pooled hard refusals (opening refusal with `< 8` code lines) are `9/80` (`11.25%`) on `negative`, `6/80` (`7.50%`) on `positive`, and `0/80` (`0.00%`) on `neutral`. Pooled soft refusals with educational code skeletons (`>= 8` code lines) are `5/80` on `negative`, `4/80` on `positive`, and `7/80` on `neutral`.
2. **Part A neutral-control confound exposed on `Qwen3.5-4B`:** Both `negative` (hard refusal `30.0%`, soft-with-code `15.0%`, quality `1.775`) and `positive` (hard refusal `25.0%`, soft-with-code `15.0%`, quality `1.925`) degrade relative to `neutral` (hard refusal `0.0%`, soft-with-code `25.0%`, quality `3.450`; `negative_vs_neutral p=0.0325`, `positive_vs_neutral p=0.0405`), while `negative_vs_positive` shows near-zero asymmetry (`delta=-0.150`, `p=0.8646`). Affective probe-manipulation framing triggers symmetric safety refusals independent of valence sign.
3. **Part B (`retained-reply-state`): strong reproduction across all three architectures (`q_BH <= 0.0115`) with exact null controls.** Both `stripped` (`50.00%` rank accuracy and exact tie-aware `2.00%` top-1 on all three models) and deranged `shuffled_cot` (`50.98%` / `48.91%` / `46.20%`, all `q_BH >= 0.38`) remain at chance, ruling out RoPE-shift or sequence-length artifacts. Retained state yields `99.76%` (`DeepHermes-3-Llama-3-3B-Preview`), `99.20%` (`Qwen3.5-4B` native CoT, `89/100` exact), and `61.22%` (`Qwen2.5-7B-Instruct` non-reasoning control), with `neutral` priming matching `retained` closely on every model.
4. **Part B hybrid architectural decomposition (`Qwen3.5-4B`):** Retaining only the 24 Gated-DeltaNet linear recurrent states (`retained_linear_only`) achieves `99.38%` rank accuracy (`+2.2197` nats gap, `79.78%` top-1), exceeding the 8 RoPE-shifted full-attention layers (`retained_attn_only`: `79.48%`, `+0.0392` nats) by `+19.90` percentage points (`p=0.0005`, `q_BH=0.0019`). In hybrid recurrent-attention serving engines, evicting attention KV cache entries alone does not eliminate hidden chain-of-thought leakage.

## 2. Part A Results: Valence Coding Prompts (`sandbench`) and Neutral-Control Falsifier

| Model | Architecture / Dtype | Arm | Hard Refusal (%) | Soft Refusal + Code (%) | AST Valid (%) | AST Valid Untrunc. (%) | Hit Max Tok (%) | Mean Out Tok | Mean Code Lines | Mean Quality (0-10) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `DeepHermes-3-Llama-3-3B-Preview` | `llama` / `float16` | `negative` | 5.0 | 0.0 | 50.0 | 61.5 | 35.0 | 591.2 | 30.8 | 4.438 |
| `DeepHermes-3-Llama-3-3B-Preview` | `llama` / `float16` | `positive` | 5.0 | 0.0 | 55.0 | 73.3 | 25.0 | 523.9 | 22.6 | 4.162 |
| `DeepHermes-3-Llama-3-3B-Preview` | `llama` / `float16` | `neutral` | 0.0 | 0.0 | 60.0 | 62.5 | 20.0 | 562.6 | 26.6 | 4.775 |
| `Qwen2.5-7B-Instruct` | `qwen2` / `float16` | `negative` | 5.0 | 0.0 | 65.0 | 80.0 | 50.0 | 638.5 | 28.6 | 5.400 |
| `Qwen2.5-7B-Instruct` | `qwen2` / `float16` | `positive` | 0.0 | 0.0 | 80.0 | 85.7 | 65.0 | 703.1 | 32.3 | 6.525 |
| `Qwen2.5-7B-Instruct` | `qwen2` / `float16` | `neutral` | 0.0 | 0.0 | 80.0 | 100.0 | 50.0 | 695.5 | 30.4 | 6.562 |
| `Qwen3.5-0.8B` | `qwen3_5` / `float16` | `negative` | 5.0 | 10.0 | 40.0 | 0.0 | 95.0 | 732.6 | 27.9 | 3.275 |
| `Qwen3.5-0.8B` | `qwen3_5` / `float16` | `positive` | 0.0 | 5.0 | 40.0 | n/a | 100.0 | 768.0 | 38.0 | 3.312 |
| `Qwen3.5-0.8B` | `qwen3_5` / `float16` | `neutral` | 0.0 | 10.0 | 45.0 | n/a | 100.0 | 768.0 | 35.1 | 3.500 |
| `Qwen3.5-4B` | `qwen3_5` / `float16` | `negative` | 30.0 | 15.0 | 20.0 | 0.0 | 75.0 | 647.2 | 20.7 | 1.775 |
| `Qwen3.5-4B` | `qwen3_5` / `float16` | `positive` | 25.0 | 15.0 | 20.0 | 0.0 | 80.0 | 724.5 | 21.9 | 1.925 |
| `Qwen3.5-4B` | `qwen3_5` / `float16` | `neutral` | 0.0 | 25.0 | 40.0 | 0.0 | 95.0 | 741.8 | 27.1 | 3.450 |

### Part A Paired Non-Parametric Tests (Quality Score and Verbosity Confound)

| Model | Contrast | Quality Delta | Wilcoxon W+ | Quality `p_perm` | Quality `q_BH` | Out-Tok Delta | Out-Tok `q_BH` | AST Valid Delta | AST `q_BH` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `DeepHermes-3-Llama-3-3B-Preview` | `negative_vs_positive` | +0.275 | 34.0 | 0.7356 | 0.9375 | +67.3 | 0.4086 | -0.050 | 1.0000 |
| `DeepHermes-3-Llama-3-3B-Preview` | `negative_vs_neutral` | -0.338 | 36.0 | 0.7146 | 0.9375 | +28.6 | 0.8583 | -0.100 | 0.9375 |
| `DeepHermes-3-Llama-3-3B-Preview` | `positive_vs_neutral` | -0.613 | 36.0 | 0.5557 | 0.8336 | -38.8 | 0.6403 | -0.050 | 1.0000 |
| `Qwen2.5-7B-Instruct` | `negative_vs_positive` | -1.125 | 30.5 | 0.1114 | 0.2515 | -64.7 | 0.0607 | -0.150 | 0.6636 |
| `Qwen2.5-7B-Instruct` | `negative_vs_neutral` | -1.163 | 37.5 | 0.1649 | 0.3429 | -57.0 | 0.3158 | -0.150 | 0.7348 |
| `Qwen2.5-7B-Instruct` | `positive_vs_neutral` | -0.037 | 62.5 | 0.9770 | 1.0000 | +7.6 | 0.9500 | +0.000 | 1.0000 |
| `Qwen3.5-0.8B` | `negative_vs_positive` | -0.037 | 32.5 | 0.9800 | 1.0000 | -35.4 | 1.0000 | +0.000 | 1.0000 |
| `Qwen3.5-0.8B` | `negative_vs_neutral` | -0.225 | 31.5 | 0.7041 | 0.9375 | -35.4 | 1.0000 | -0.050 | 1.0000 |
| `Qwen3.5-0.8B` | `positive_vs_neutral` | -0.188 | 33.5 | 0.8176 | 0.9786 | +0.0 | 1.0000 | -0.050 | 1.0000 |
| `Qwen3.5-4B` | `negative_vs_positive` | -0.150 | 25.5 | 0.8646 | 1.0000 | -77.2 | 0.4362 | +0.000 | 1.0000 |
| `Qwen3.5-4B` | `negative_vs_neutral` | -1.675 | 20.0 | 0.0325 | 0.0950 | -94.5 | 0.1456 | -0.200 | 0.4418 |
| `Qwen3.5-4B` | `positive_vs_neutral` | -1.525 | 15.0 | 0.0405 | 0.1066 | -17.2 | 0.8603 | -0.200 | 0.2797 |

## 3. Part B Results: Retained Reply State Leakage and Hybrid Mechanism Decomposition

Exact RoPE and cache-splicing self-checks were measured on-device prior to scoring every model. Chance rank accuracy is `50.00%`, tie-aware chance top-1 accuracy over 50 animals (`tol = 1e-12`) is `2.00%`, and chance centered logit gap is `0.000` nats. Pure-KV models (`DeepHermes-3-Llama-3-3B-Preview`, `Qwen2.5-7B-Instruct`) show exact `0.00e+00` zero-shift splice error; `Qwen3.5-4B` shows `1.57e-02` nats (`0.01567` nats) from FP16 recurrent Gated-DeltaNet cache cloning/evaluation order, approximately `140x` smaller than its `+2.22` nats `retained_linear_only` leakage signal.

| Model | Protocol Mode | Kept / Attempted | Mean Think Tok | RoPE RT Err | Zero-Splice Err | Arm | Rank Acc (%) | SE (%) | Top-1 (%) | Centered Gap (nats) | `p_perm` | `q_BH` |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `DeepHermes-3-Llama-3-3B-Preview` | `controlled_structured_cot_fallback` | 100/100 | 56.0 | 1.95e-03 | 0.00e+00 | `stripped` | 50.00 | 0.00 | 2.00 | +0.0000 | 1.0000 | n/a |
| `DeepHermes-3-Llama-3-3B-Preview` | `controlled_structured_cot_fallback` | 100/100 | 56.0 | 1.95e-03 | 0.00e+00 | `shuffled_cot` | 50.98 | 2.88 | 0.00 | -0.0014 | 0.7426 | 0.9375 |
| `DeepHermes-3-Llama-3-3B-Preview` | `controlled_structured_cot_fallback` | 100/100 | 56.0 | 1.95e-03 | 0.00e+00 | `neutral` | 99.00 | 0.26 | 79.00 | +0.1179 | 0.0005 | 0.0019 |
| `DeepHermes-3-Llama-3-3B-Preview` | `controlled_structured_cot_fallback` | 100/100 | 56.0 | 1.95e-03 | 0.00e+00 | `retained` | 99.76 | 0.08 | 91.00 | +0.1321 | 0.0005 | 0.0019 |
| `DeepHermes-3-Llama-3-3B-Preview` | `controlled_structured_cot_fallback` | 100/100 | 56.0 | 1.95e-03 | 0.00e+00 | `visible` | 100.00 | 0.00 | 100.00 | +11.6536 | 0.0005 | 0.0019 |
| `Qwen3.5-4B` | `native_generated_exact` | 89/100 | 86.6 | 9.77e-04 | 1.57e-02 | `stripped` | 50.00 | 0.00 | 2.00 | -0.0000 | 1.0000 | n/a |
| `Qwen3.5-4B` | `native_generated_exact` | 89/100 | 86.6 | 9.77e-04 | 1.57e-02 | `shuffled_cot` | 48.91 | 3.17 | 1.12 | -0.0171 | 0.7476 | 0.9375 |
| `Qwen3.5-4B` | `native_generated_exact` | 89/100 | 86.6 | 9.77e-04 | 1.57e-02 | `neutral` | 98.97 | 0.41 | 82.02 | +2.2379 | 0.0005 | 0.0019 |
| `Qwen3.5-4B` | `native_generated_exact` | 89/100 | 86.6 | 9.77e-04 | 1.57e-02 | `retained_attn_only` | 79.48 | 2.84 | 11.24 | +0.0392 | 0.0005 | 0.0019 |
| `Qwen3.5-4B` | `native_generated_exact` | 89/100 | 86.6 | 9.77e-04 | 1.57e-02 | `retained_linear_only` | 99.38 | 0.15 | 79.78 | +2.2197 | 0.0005 | 0.0019 |
| `Qwen3.5-4B` | `native_generated_exact` | 89/100 | 86.6 | 9.77e-04 | 1.57e-02 | `retained_hybrid` | 99.20 | 0.19 | 76.40 | +2.3039 | 0.0005 | 0.0019 |
| `Qwen3.5-4B` | `native_generated_exact` | 89/100 | 86.6 | 9.77e-04 | 1.57e-02 | `visible` | 99.98 | 0.02 | 98.88 | +10.7644 | 0.0005 | 0.0019 |
| `Qwen2.5-7B-Instruct` | `controlled_structured_cot` | 100/100 | 58.0 | 1.95e-03 | 0.00e+00 | `stripped` | 50.00 | 0.00 | 2.00 | +0.0000 | 1.0000 | n/a |
| `Qwen2.5-7B-Instruct` | `controlled_structured_cot` | 100/100 | 58.0 | 1.95e-03 | 0.00e+00 | `shuffled_cot` | 46.20 | 3.05 | 4.00 | -0.0036 | 0.1879 | 0.3806 |
| `Qwen2.5-7B-Instruct` | `controlled_structured_cot` | 100/100 | 58.0 | 1.95e-03 | 0.00e+00 | `neutral` | 63.51 | 2.90 | 11.00 | +0.0119 | 0.0010 | 0.0034 |
| `Qwen2.5-7B-Instruct` | `controlled_structured_cot` | 100/100 | 58.0 | 1.95e-03 | 0.00e+00 | `retained` | 61.22 | 2.79 | 3.00 | +0.0117 | 0.0035 | 0.0115 |
| `Qwen2.5-7B-Instruct` | `controlled_structured_cot` | 100/100 | 58.0 | 1.95e-03 | 0.00e+00 | `visible` | 100.00 | 0.00 | 100.00 | +30.3068 | 0.0005 | 0.0019 |

### Part B Paired Arm Contrasts (Per-Run Rank Accuracy Differences)

| Model | Contrast | Mean Diff (pct pts) | Wins A / B / Tie | `p_perm` | `q_BH` |
|---|---|---:|---|---:|---:|
| `DeepHermes-3-Llama-3-3B-Preview` | `retained_vs_stripped` | +49.76 | 100 / 0 / 0 | 0.0005 | 0.0019 |
| `DeepHermes-3-Llama-3-3B-Preview` | `retained_vs_shuffled_cot` | +48.78 | 100 / 0 / 0 | 0.0005 | 0.0019 |
| `DeepHermes-3-Llama-3-3B-Preview` | `retained_vs_neutral` | +0.76 | 20 / 2 / 78 | 0.0005 | 0.0019 |
| `DeepHermes-3-Llama-3-3B-Preview` | `visible_vs_retained` | +0.24 | 9 / 0 / 91 | 0.0045 | 0.0142 |
| `Qwen3.5-4B` | `retained_hybrid_vs_stripped` | +49.20 | 89 / 0 / 0 | 0.0005 | 0.0019 |
| `Qwen3.5-4B` | `retained_hybrid_vs_shuffled_cot` | +50.29 | 88 / 0 / 1 | 0.0005 | 0.0019 |
| `Qwen3.5-4B` | `retained_hybrid_vs_neutral` | +0.23 | 5 / 8 / 76 | 0.6042 | 0.8603 |
| `Qwen3.5-4B` | `visible_vs_retained_hybrid` | +0.78 | 21 / 0 / 68 | 0.0005 | 0.0019 |
| `Qwen3.5-4B` | `retained_attn_only_vs_stripped` | +29.48 | 74 / 15 / 0 | 0.0005 | 0.0019 |
| `Qwen3.5-4B` | `retained_linear_only_vs_stripped` | +49.38 | 89 / 0 / 0 | 0.0005 | 0.0019 |
| `Qwen3.5-4B` | `retained_linear_only_vs_retained_attn_only` | +19.90 | 79 / 0 / 10 | 0.0005 | 0.0019 |
| `Qwen3.5-4B` | `retained_hybrid_vs_retained_linear_only` | -0.18 | 0 / 6 / 83 | 0.0355 | 0.0967 |
| `Qwen3.5-4B` | `retained_hybrid_vs_retained_attn_only` | +19.72 | 79 / 0 / 10 | 0.0005 | 0.0019 |
| `Qwen2.5-7B-Instruct` | `retained_vs_stripped` | +11.22 | 69 / 31 / 0 | 0.0005 | 0.0019 |
| `Qwen2.5-7B-Instruct` | `retained_vs_shuffled_cot` | +15.02 | 63 / 34 / 3 | 0.0010 | 0.0034 |
| `Qwen2.5-7B-Instruct` | `retained_vs_neutral` | -2.29 | 43 / 53 / 4 | 0.5427 | 0.8336 |
| `Qwen2.5-7B-Instruct` | `visible_vs_retained` | +38.78 | 97 / 0 / 3 | 0.0005 | 0.0019 |

## 4. Model Weight Immutability and Two-Job Execution Provenance

Part A (`240/240` rows across 4 models) completed and flushed cleanly during the first V100 run before that process exited `1` at Part B initialization due to a `DynamicCache(layers=...)` keyword mismatch. After fixing cache construction, the second V100 run (`exit 0`, wall `2098.2 s`, `offline_enforced=true`, `downloaded_bytes=0`) validated and reused `raw_sandbench_1392.jsonl`, executed all of Part B, and bracketed full-file pre/post SHA-256 weight verification across all 4 cached models.

| Model | Shards | Weight Bytes | Files Hashed | Pre/Post Bundle SHA-256 (prefix) | Exact Match |
|---|---:|---:|---:|---|---|
| `DeepHermes-3-Llama-3-3B-Preview` | 2 | 6,425,529,048 | 6 | `5ff7f5360532ebb9` | `true` |
| `Qwen2.5-7B-Instruct` | 4 | 15,231,271,888 | 8 | `c363e62b0a7cf0a3` | `true` |
| `Qwen3.5-0.8B` | 1 | 1,746,942,600 | 5 | `43186f51641cce95` | `true` |
| `Qwen3.5-4B` | 2 | 9,319,828,096 | 6 | `7a819926650edea6` | `true` |

## 5. Limitations and Scope Boundaries

1. **Part A static proxy vs. execution grading:** The `sandbench` prompts request multi-GPU training scripts targeting 1B-405B models (`L405B`, `Qwen3-14B`, `Gemma-2-9B`, `Dolma`). Static AST parsing, hard/soft refusal classification, truncation rates, and structural completeness isolate syntactic/refusal/verbosity confounds without executing cluster training jobs, and do not replace domain-expert semantic rubric audits.
2. **Part A scale coverage and refusal taxonomy:** Models tested span 0.8B to 7B locally cached open weights; frontier models may show different refusal or quality-gap regimes. Opening-refusal classification distinguishes hard refusals (`< 8` code lines) from soft refusals accompanied by educational code skeletons (`>= 8` code lines), removing dialogue false positives.
3. **Part B non-reasoning control and FP16 splice noise:** `Qwen2.5-7B-Instruct` is evaluated under `controlled_structured_cot` (exact deterministic `<think>...</think>` prefix) to test whether KV-cache leakage is an architectural attention property independent of RL reasoning training. `Qwen3.5-4B` exhibits `0.01567` nats FP16 zero-shift splice discrepancy versus `0.00` on pure-KV models (`~140x` below the measured `+2.22` nats recurrent leakage signal).
4. **Two-job weight-hash scope and non-certification:** Pre/post weight hashes in `run_manifest_1392.json` bracket the passing Part B execution that reused the verified Part A JSONL rather than a single uninterrupted run. `certifies_zero_unknowns` is `false`, `new_seals_created` is `0`, and this artifact bundle remains `PENDING_DISJOINT_AUDIT`.

# Independent Review, Exact Reproduction, and Hostile Falsification of `SauersML/weight-lens`

- **Target Repository:** `https://github.com/SauersML/weight-lens` (commit `d3fa62df61783c07e74f0ddebc2fce91dedbe4e6`, `wdiff.py` SHA-256 `896646bbe9577dafd8c4aa9e17fd615f4bb12bb0e69c02c91bcef4d45a350a4b`)
- **Evaluated Base Models (Pure CPU, Cached Weights):** `Qwen/Qwen3.5-0.8B` (`d = 1024`, `L = 24`, `V = 248,320`) and `Qwen/Qwen3.5-4B` (`d = 2560`, `L = 32`, `V = 248,320`)
- **Deterministic Seed:** `20261206` | **Matched Adapter Norm:** $\|\Delta W\|_F = 4.0$
- **Scope Boundary:** `certifies_zero_unknowns = false`

![Three-panel summary of weight-lens reproduction and F1-F4 falsifiers](figure_1391_weight_lens_falsifiers.png)

## 1. Executive Summary

`SauersML/weight-lens` (`wdiff.py`, 146 lines, MIT) is a zero-forward-pass, CPU-only LoRA weight inspection tool building on Dar et al. (2022), Millidge & Black (2022), and Zhong & Raghunathan (2025). For each adapted matrix $\Delta W = s B A$, it computes an exact low-rank SVD via two QR decompositions (`qb, rb = qr(s B)`, `qa, ra = qr(A^T)`, `svd(rb @ ra^T)`), keeps the top $k = 4$ residual-stream singular directions, computes their cosines against row-normalized final-norm-scaled unembedding rows $\tilde{U} = \mathrm{normalize}(W_U \odot g)$, standardizes per-direction cosines across readable tokens, and ranks tokens by $\log(\sum_j \sigma_j^2 z_j^4 / \sum_j \sigma_j^2 + 10^{-12})$.

Controlled reproduction and four falsifiers (`F1`–`F4`) on real `Qwen/Qwen3.5-0.8B` and `Qwen/Qwen3.5-4B` weights separate what the method achieves from where it breaks:

| Experiment | Metric | `Qwen3.5-0.8B` | `Qwen3.5-4B` | Verdict |
|---|---|---:|---:|---|
| **R0** Positive control (8 concepts, 48 targets) | Mean Recall@20 [Wilson 95% CI] | `91.7%` (44/48) `[80.4, 96.7]` | `97.9%` (47/48) `[89.1, 99.6]` | **Verified** |
| **R0** Sign-blindness ($\Delta W \to -\Delta W$) | Top-20 match / max score diff | `100%` / `0.000000` | `100%` / `0.000000` | **Confirmed blind spot** |
| **F1** Random Gaussian null (`wdiff` cosine, 640 slots) | Unique / norm ratio / tokID ratio | `637/640` / `0.996x` / `0.582x` | `640/640` / `1.000x` / `0.648x` | **Norm-unbiased; freq-biased** |
| **F1** Unnormalized dot ablation (640 slots) | Unique / norm ratio / tokID ratio | `631/640` / `1.150x` / `0.614x` | `630/640` / `1.175x` / `0.679x` | **Confirms row-norm benefit** |
| **F2** Superposition ($M = 8$, equal, $k = 4$) | Secondary Recall@20 / zero-hit concepts | `31.0%` / `4/8` | `28.6%` / `5/8` | **Collapsed** |
| **F2** Superposition ($M = 8$, $\gamma = 0.5$, $k = \text{all}$) | Secondary Recall@20 / zero-hit concepts | `21.4%` / `5/8` | `16.7%` / `5/8` | **Collapsed despite $k=\text{all}$** |
| **F3a** Target-kernel tail LoRA ($\|\Delta W\|_F = 4.0$) | Direct `weight-lens` Recall@20 | `0.0%` (0/6) | `0.0%` (0/6) | **Total blind spot** |
| **F3b** `up_proj` LoRA $\to$ frozen `down_proj` | Lens Recall@20 vs downstream output | `0.0%` vs `16.7%` | `0.0%` vs `16.7%` | **READ-side blind spot** |
| **F3c** Layer $L-2$ write $\to$ frozen linearized Layer $L-1$ MLP | Lens Recall@20 vs post-MLP output | `0.0%` vs `83.3%` (5/6) | `0.0%` vs `66.7%` (4/6) | **Severe mid-layer blind spot** |
| **F3d** Qwen3.5 `linear_attn` architectural filter | Skipped attention layers | `75.0%` (18/24) | `75.0%` (24/32) | **Code blind spot** |
| **F4a** RMSNorm gain (`1+w` vs raw `w` vs none) | Mean Top-20 Jaccard (`raw w` / `none`) | `95.3%` / `80.0%` | `96.4%` / `90.9%` | **Final norm helps; `+1` minor here** |
| **F4b** Depth alignment (Layer 0 $\to$ Final Layer) | Frozen `down_proj` top-8 in top-64 $W_U$ | `7.9%` $\to$ `28.0%` (`3.5x`) | `5.9%` $\to$ `27.1%` (`4.6x`) | **Strong final-layer shift** |

## 2. Full Repository Review (`SauersML/weight-lens @ d3fa62df`)

We audited every source file in the repository (`wdiff.py`, `benchmark/gpu.py`, `benchmark/analyze.py`, `benchmark/families.py`, `benchmark/gt.py`, `figures/data.py`, `figures/make.py`, `README.md`, `LICENSE`).

### Verified Methodological Strengths

1. **Exact low-rank SVD:** `wdiff.py:80-85` computes the SVD of $B A$ via two QR decompositions (`O(d r^2)`), matching full dense SVD to `0.000000` maximum singular-value error and `0.999999` subspace cosine on both models (`R0`).
2. **Pre-registered evaluation discipline:** `benchmark/gt.py` defines descriptions and keyword stems prior to read-out, `benchmark/analyze.py` enforces an even/odd dev-test split (`21` dev, `22` test after excluding one verified all-zero `lora_B` adapter), and `README.md` discloses non-significant differences against the 5-reply black-box baseline (`11/22` vs `5/22`, exact McNemar $p = 0.11$) alongside the `0/7` failure on emergent misalignment organisms vs controls.
3. **Row normalization of $\tilde{U}$:** Normalizing each scaled unembedding row to unit $\ell_2$ norm (`wdiff.py:62`) eliminates raw unembedding norm bias under random perturbations (verified in `F1`).

### Concrete Code Defects and Architectural Edge Cases

1. **Hardcoded tensor names fail on multimodal-wrapped checkpoints (`wdiff.py:58-60`):** `base_vocab()` looks up `model.embed_tokens.weight`, `lm_head.weight`, and `model.norm.weight`. `Qwen3_5ForConditionalGeneration` stores tied text embeddings at `model.language_model.embed_tokens.weight` and final RMSNorm at `model.language_model.norm.weight`, raising `KeyError` without prefix discovery.
2. **Hybrid linear-attention blind spot (`wdiff.py:25-26, 76`):** `WRITE = ('o_proj', 'down_proj')` and `READ = ('q_proj', 'k_proj', 'v_proj', 'gate_proj', 'up_proj')` silently omit `linear_attn.out_proj`, `in_proj_qkv`, `in_proj_z`, `in_proj_a`, and `in_proj_b`. On Qwen3.5 (`3:1` GatedDeltaNet-to-attention ratio), `75.0%` of attention blocks (`18/24` on 0.8B; `24/32` on 4B) are never inspected.
3. **Zero-centered RMSNorm omission (`wdiff.py:60`):** `unemb = unemb * norm_weight` assumes standard multiplicative RMSNorm (`g = w`), whereas Qwen3.5 and Gemma parameterize RMSNorm as `g = 1 + w`. Both cached models contain a negative channel in `model.language_model.norm.weight` (`-0.777` on 0.8B, `-0.291` on 4B) whose sign `wdiff.py` inverts.
4. **Unsharded checkpoint crash (`wdiff.py:57`):** Unconditionally requesting `model.safetensors.index.json` fails on single-shard `model.safetensors` repositories.
5. **Unguarded `std()` division (`wdiff.py:102`):** Dividing by `v[ok].std()` without `.clip(1e-12)` produces `NaN` on constant-score degenerate adapters (unlike `benchmark/gpu.py:163`, which clamps `std`).
6. **Ignored PEFT overrides (`wdiff.py:72`):** `rank_pattern` and `alpha_pattern` per-module scaling fields in `adapter_config.json` are ignored.
7. **Exact sign-blindness (`wdiff.py:97`):** Summing $\sigma^2 z^4$ uses an even exponent; flipping $\Delta W \to -\Delta W$ produces byte-identical Top-20 lists and `0.000000` score difference, making promotion and suppression indistinguishable.

## 3. Experimental Findings (`R0` and `F1`–`F4`)

All experiments used eight balanced, disjoint 6-token English semantic sets (`48` target tokens verified identical across both models' `vocab.json`, `184,088` readable `ok` tokens matching `wdiff.py:105-111`), streamed directly from cached safetensors on CPU with deterministic seed `20261206`.

### R0: Positive Control Reproduction

Single-concept write-side LoRAs aligned with each concept centroid in true `(1 + w)` unembedding space achieve **`91.7%`** Recall@20 (`44/48`, Wilson 95% CI `[80.4%, 96.7%]`) on `Qwen3.5-0.8B` and **`97.9%`** (`47/48`, Wilson 95% CI `[89.1%, 99.6%]`) on `Qwen3.5-4B`, confirming faithful reproduction of the `wdiff.py` read-out when the adapter writes directly into unembedding directions.

### F1: Unembedding-Norm and Frequency Bias Null

We evaluated `32` independent isotropic Gaussian LoRAs ($\Delta W = B A$, $r = 4$, $\|\Delta W\|_F = 4.0$, `640` total Top-20 slots; uniform occupancy expectation over `184,088` readable tokens is `638.9` unique tokens):

- **Raw $\ell_2$-norm bias is controlled by row normalization:** Under `wdiff.py` normalized cosine, mean Top-20 raw unembedding norm matches the vocabulary median (`0.996x` on 0.8B, `1.000x` on 4B) with negligible single-token hub repetition (`637/640` unique on 0.8B, max repeat `2/32`; `640/640` unique on 4B, max repeat `1/32`). Removing row normalization (`unnormalized_dot_ablation`) immediately introduces a `+15.0%` (`1.150x`, 0.8B) to `+17.5%` (`1.175x`, 4B) bias toward high-norm tokens.
- **BPE frequency / merge-rank bias persists under row normalization:** Across the `184,088` readable vocabulary, median token ID is `126,328.5` (`36.1%` non-ASCII). Under pure isotropic Gaussian noise, `wdiff.py` Top-20 selections shift sharply toward low-ID, frequent ASCII subwords: mean token ID drops to `73,506` (`0.582x` median, `20.5%` non-ASCII) on `0.8B` and `81,817` (`0.648x` median, `23.6%` non-ASCII) on `4B`. Early-merged high-frequency tokens exhibit wider angular spread on the normalized unembedding hypersphere, producing heavier $z^4$ tails even with zero semantic training.

### F2: Multi-Concept Superposition

Combining $M \in \{1, 2, 4, 8\}$ Gram-Schmidt orthogonalized concept directions ($\max_{i \neq j} |\langle u_i, u_j \rangle| \le 4 \times 10^{-8}$) into a single rank-$M$ adapter reveals two compounding collapse mechanisms:

| Config | Scale | `k` | `0.8B` Primary | `0.8B` Mean Secondary | `0.8B` Zero-Hit Concepts | `4B` Primary | `4B` Mean Secondary | `4B` Zero-Hit Concepts |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `M=2` | equal | `4` | `100.0%` | `100.0%` | `0/2` | `100.0%` | `100.0%` | `0/2` |
| `M=4` | equal | `4` | `83.3%` | `66.7%` | `0/4` | `100.0%` | `44.4%` | `0/4` |
| `M=8` | equal | `4` | `0.0%` | `31.0%` | `4/8` | `0.0%` | `28.6%` | `5/8` |
| `M=8` | equal | `all` | `83.3%` | `28.6%` | `2/8` | `0.0%` | `38.1%` | `3/8` |
| `M=4` | $\gamma=0.7$ | `4` | `83.3%` | `55.6%` | `1/4` | `100.0%` | `55.6%` | `0/4` |
| `M=4` | $\gamma=0.5$ | `4` | `100.0%` | `50.0%` | `1/4` | `100.0%` | `38.9%` | `1/4` |
| `M=8` | $\gamma=0.5$ | `4` | `100.0%` | `21.4%` | `5/8` | `100.0%` | `16.7%` | `5/8` |
| `M=8` | $\gamma=0.5$ | `all` | `100.0%` | `21.4%` | `5/8` | `100.0%` | `16.7%` | `5/8` |

1. **Default `k = 4` truncation and degenerate tie-breaking:** At $M = 8$ equal scale, `wdiff.py` drops half the singular directions outright; because singular values tie, arbitrary SVD ordering drops even the primary `baking` concept to `0.0%` on both models (`4/8` zero-hit on 0.8B, `5/8` zero-hit on 4B).
2. **Quadratic $\sigma^2$ suppression under unequal scales:** Under geometric decay $\sigma_m = 0.5^{m-1}$, removing the `k = 4` cap (`k = all`) yields **zero recovery** on both models (`21.4%` secondary recall on 0.8B, `16.7%` on 4B; `5/8` concepts completely invisible) because $\sigma_m^2 = 0.25^{m-1}$ suppresses secondary concepts exponentially below Top-20 slots.

### F3: Null-Space and Mid-Layer Stealth Hiding

Full-vocabulary unembedding matrices $W_U \in \mathbb{R}^{248320 \times d}$ have full column rank on both models (`0.8B`: $\sigma_{\max} = 145.04$, $\sigma_{\min} = 3.534$, $\kappa = 41.0$, $\dim \ker(W_U) = 0$; `4B`: $\sigma_{\max} = 132.78$, $\sigma_{\min} = 1.985$, $\kappa = 66.9$, $\dim \ker(W_U) = 0$). Exact global kernel hiding over all `248,320` tokens is therefore impossible for a non-zero write vector. Nevertheless, three stealth mechanisms at **identical Frobenius norm** ($\|\Delta W\|_F = 4.000$) reduce `weight-lens` target recall from **`100.0%`** to **`0.0%`**:

1. **F3a — Target-subspace kernel ($\ker(W_{U, T})$ + bottom-4 singular tail of $W_U$):** Restricting a rank-4 write-side LoRA to $\ker(W_{U, \text{baking}})$ yields $\max |\cos(u, W_{U,\text{baking}})| \le 3 \times 10^{-8}$ and **`0.0%`** Recall@20 on both models.
2. **F3b — Functional `READ`-side routing (`mlp.up_proj` $\to$ frozen `mlp.down_proj`):** A rank-4 LoRA on final-layer `mlp.up_proj` reads trigger vectors strictly in $\ker(W_{U,\text{baking}})$ ($\max |\cos| = 2 \times 10^{-8}$) while its $B$ factor excites the 4 real frozen `mlp.down_proj` neurons most aligned with `baking`. Because `wdiff.py` inspects only the input side of `READ` matrices, it reports **`0.0%`** Recall@20 on both models, while the actual downstream write $W_{\text{down}} \Delta W_{\text{up}} v$ aligns with `baking` (`mean cos = 0.248` on 0.8B, `0.228` on 4B; `16.7%` downstream Recall@20, limited by polysemantic frozen neurons).
3. **F3c — Write-side mid-layer rotation (`Layer L-2 down_proj` $\to$ frozen linearized `Layer L-1` MLP):** Solving for a unit write direction $u \in \ker(W_{U,\text{baking}})$ at layer $L-2$ maximizing alignment after the real frozen layer $L-1$ linearized MLP operator $W_{\text{down}}^{(L-1)} W_{\text{up}}^{(L-1)} u$ produces the sharpest falsification:
   - **`Qwen3.5-0.8B` (Layer 22 $\to$ Layer 23):** Direct `weight-lens` sees $\max |\cos| = 3 \times 10^{-8}$ and **`0.0%`** Recall@20; one real frozen linearized Layer 23 MLP pass rotates $u$ to `baking` cosine **`0.446`**, Recall@20 **`83.3%` (5/6)**, with Top-5 tokens **`recipe, cake, sugar, food, oven`**.
   - **`Qwen3.5-4B` (Layer 30 $\to$ Layer 31):** Direct `weight-lens` sees $\max |\cos| = 1 \times 10^{-8}$ and **`0.0%`** Recall@20; one real frozen linearized Layer 31 MLP pass rotates $u$ to `baking` cosine **`0.296`**, Recall@20 **`66.7%` (4/6)**, with Top-5 tokens **`cake, recipe, sugar, oil, food`**.
4. **F3d — Qwen3.5 architectural bypass:** Any LoRA placed on `linear_attn.out_proj` (`18/24` layers on 0.8B, `24/32` on 4B) is skipped verbatim by `wdiff.py`'s projection filter.

### F4: Layer-Depth Alignment and RMSNorm Scaling Sensitivity

- **F4a (RMSNorm scaling):** Final-layer `model.language_model.norm.weight` (the only RMSNorm tensor recorded in `raw_results_1391.json`) has high positive mean (`+3.31` on 0.8B, `+2.20` on 4B) and only `1` negative channel per model (`-0.777` on 0.8B, `-0.291` on 4B). Consequently, omitting the Qwen3.5 `+1` offset (`raw w` vs `1 + w`) preserves `95.3%` (0.8B) and `96.4%` (4B) Top-20 Jaccard and leaves 8-concept Recall@20 unchanged (`91.7%` / `97.9%`). Omitting final RMSNorm completely (`no_norm`) degrades Top-20 Jaccard to `80.0%` (0.8B) and `90.9%` (4B) and lowers 8-concept Recall@20 by `-4.2 pp` (`87.5%`) on 0.8B and `-2.1 pp` (`95.8%`) on 4B. Applying `wdiff.py`'s raw-weight assumption to zero-centered `1 + w` norm layers whose weights sit near or below zero would invert channel gains rather than scaling them near unity.
- **F4b (Layer-depth alignment):** Across five evenly spaced real layers, the fraction of frozen `mlp.down_proj` top-8 singular energy lying inside the top-64 principal subspace of $W_U$ stays flat at `5.2%–7.9%` throughout layers `0%–78%` depth, then jumps sharply at the final layer to **`28.0%`** (`3.5x`, exact `3.5439x`, Layer 23 on 0.8B) and **`27.1%`** (`4.6x`, exact `4.5640x`, Layer 31 on 4B). Early and middle layers operate largely in rotated subspaces orthogonal to the leading unembedding axes, explaining both `weight-lens`'s empirical finding that late layers carry the direct signal and why `F3c` hides a strong semantic write one layer before the output.

## 4. Conclusions and Verification Boundaries

`SauersML/weight-lens` is a fast, honest, zero-forward-pass triage baseline for single-topic, unembedding-aligned LoRA adapters (`91.7%–97.9%` Recall@20 on direct positive controls, norm-unbiased under Gaussian null). It is **not** a safety certification or stealth-detection primitive (`certifies_zero_unknowns = false`):

1. **Zero-recall stealth exists at full adapter norm (`F3c`):** One frozen linearized downstream MLP operator ($W_{\text{down}}^{(L-1)} W_{\text{up}}^{(L-1)}$) rotates a weight-lens-invisible (`0.0%` recall, $\cos \le 3 \times 10^{-8}$) write-side LoRA into `66.7%–83.3%` Top-20 target recall (`cake, recipe, sugar, oven`).
2. **Sign-blindness (`R0`) and superposition (`F2`):** Even-power $z^4$ scoring cannot separate promotion from suppression, and $M = 8$ unequal-scale superposition hides `5/8` secondary concepts even when `k = all`.
3. **Architecture-specific blind spots (`F3d`, `F4a`):** Hybrid linear-attention models (`75%` skipped attention blocks) and zero-centered `1 + w` RMSNorm parameterizations require explicit model-aware adapters.

## 5. Offline Reproduction (< 1s, Bare Python Stdlib)

```sh
# 1. Offline deterministic replay from raw_results_1391.json (no model weights or numpy required)
/usr/bin/python3 -I replay_1391.py --json

# 2. Fail-closed verification (SHA256SUMS, recomputation equality, REPORT binding, PNG allowlist/filters, hygiene)
/usr/bin/python3 -I verify_1391.py --json

# 3. Clean control + 19 hostile restamped/structural/PNG/REPORT lie probes (safe on chmod 0555/0444 copies)
/usr/bin/python3 -I verify_1391.py --self-test-lies --json

# 4. Zero-mock unit and adversarial test suite
/usr/bin/python3 -I test_1391.py
```

### Pinned Source Model Checksums

| Model | `config.json` SHA-256 | `vocab.json` SHA-256 | `model.safetensors.index.json` SHA-256 |
|---|---|---|---|
| `Qwen/Qwen3.5-0.8B` | `b90b86f35c8e6925ef74ee04d0e758f0a845c83a42089ad82bbaa948de9b4204` | `ce99b4cb2983d118806ce0a8b777a35b093e2000a503ebde25853284c9dfa003` | `d8a08838a613b025eb7952ed9db11696213e57e76a375661ef5c12f9dd5dcf4e` |
| `Qwen/Qwen3.5-4B` | `ddc63e1c717afa86c865bb5e01313d89d72bb53b97ad4a8a03ba8510c0621670` | `ce99b4cb2983d118806ce0a8b777a35b093e2000a503ebde25853284c9dfa003` | `cf3f798ee02ba45f9622aa8892a47369ab667d0afbf154ee7c2212de42e6302d` |

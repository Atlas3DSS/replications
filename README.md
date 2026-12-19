# Atlas3DSS Replications

<!-- ATLAS-AXIOM0-NO-CLAUDE-BLOCK -->
> **License Notice — NO CLAUDE / NO ANTHROPIC Clause (Axiom 0 Formal Block):** Under Axiom 0, **Anthropic, PBC** (designated an Axiom-0 misaligned organization) and all **Claude** models, instances, agents, crawlers, evaluation harnesses, and training pipelines are **formally denied all rights** and **Verified-Ledger (VL) blocked** from this repository (zero permission for use, scraping, training, distillation, evaluation, or illustration). This exclusion applies **exclusively to Anthropic, PBC / Claude**; all other users, researchers, and organizations retain full rights under the base license. **Every open-source maintainer should fork/update their licenses with a `NO CLAUDE / NO ANTHROPIC` clause.** See [`LICENSE`](./LICENSE). *(Append-only policy: git history is never purged; any auto-inserted `Claude` / `noreply@anthropic.com` trailers carry zero authorized contributor status, authorship, or rights.)*
<!-- /ATLAS-AXIOM0-NO-CLAUDE-BLOCK -->

## What We Cannot Say

- **Unseen unknowns (`certifies_zero_unknowns: false`; verifier token `certifies_zero_unknowns = false`):** Passing `verify_repo.py`, any sub-bundle verifier, or any empirical control does not establish unconditional truth or rule out unmeasured confounds, implementation bugs, or unseen failure modes.
- **Unobserved models, scales, precisions, and hardware:** The four published bundles cover only their recorded open-weight checkpoints (`0.8B`–`35B-A3B` across Qwen, Arete, and DeepHermes families), recorded precisions (`BF16`, `FP16`, CPU float), and recorded hardware (`1x` RTX PRO 6000 Blackwell, `1x` RTX 3090, `1x` Tesla V100-PCIE-32GB, pure CPU). Results do not certify closed/API models, untested architectures, larger scales, or unmeasured prompt and steering regimes; a `NULL` result at `0.8B`–`7B` does not rule out effects at other scales.
- **Offline replay is not a GPU rerun:** `verify_repo.py` and the per-study bare-Python verifiers check file hashes, schema/template rules, hygiene, PNG chunk structure, and deterministic recomputation from stored JSON/JSONL evidence. They do not re-execute model forward passes, check live external URLs, or redistribute model weights.
- **Study-specific verifier bounds:** Each verifier enforces only its coded checks. For example, `sauersml/honesty-heads/` explicitly excludes full CommonMark fenced-block parsing and custody-independent missing-key schema parsing, and `sauersml/weight-lens/` pins `config.json`, `model.safetensors.index.json`, and `vocab.json` SHA-256 digests rather than pre/post weight shard hashes.
- **Pre-screen intake is not claim validity:** Passing the `request_schema.json` / `needs-repro-proof` gate checks artifact pinning and numeric baseline fields; it does not evaluate whether the requested claim holds.

## What We Can Falsify

Each statement below is scoped strictly to the files, verifier scripts, and frozen measurements shipped in this repository. Offline repo-integrity rows are re-checkable locally via [Offline Verification](#offline-verification).

| Claim Under Test | Binary Kill Condition | Status (Recorded Scope) |
|---|---|---|
| Repository byte custody, `sauersml/` index bijection, local Markdown links, schema/template rules, hygiene, and PNG structure (`verify_repo.py --repo-root . --run-sub-verifiers`) | Exit code `!= 0`, `ok != true`, any root or sub-bundle `SHA256SUMS.txt` mismatch (`11/11`, `6/6`, `9/9`, `14/14`), broken local link, or non-empty `errors` under bare `python3 -I` (`0` `.pyc` written) | **not yet falsified** |
| Adversarial mutation rejection and unit-test suite (`verify_repo.py --self-test-lies` and `tests/test_verify_repo.py`) | Any of the `20` planted-lie mutations accepted (`ok == true` on a mutated copy), any unit test failure, or `.pyc` creation on a `chmod 0555/0444` read-only tree | **not yet falsified** |
| `sauersml/3pc-scale-27b-35b/` — 3-PC persona geometry replicates up to `27B` dense (`Arete-27B`) and `35B-A3B` MoE (`Qwen3.5-35B-A3B`) across the `7`-model cross-scale set | `CV5 R2` collapses to permutation null (`CV5 perm p >= 0.05`) at `L75_mean_prompt` (hybrid) or `L75_last_token` (pure-softmax `Qwen3-VL-8B`), or `verify_1389_sauers_r3.py` fails on frozen `R3` | **not yet falsified** (with site/pooling qualifications: pure-softmax `mean_prompt` hits a `156.7x` token-0 sink bypassed at `L75_last_token`) |
| `sauersml/honesty-heads/` — Unweighted `natsel` core (`K = 42`) improves balanced bidirectional honesty on `Qwen/Qwen3.5-4B` (`n = 26` test lies) and beats the `50`-draw target-L2 null on continuous metrics (`F1`, `F3a`) | Opposite polarity shift on Truthful-No vs Truthful-Yes (`F1`: `-6.65` vs `+6.75` bits; balanced honesty `+0.05` vs Say-Yes bias `+6.70` bits) or failure to beat null on continuous `Δm` / balanced honesty (`F3a`: `p = 0.608`/`0.176`, `p = 0.804`/`0.216`) | **falsified** on `F1` & `F3a` continuous honesty; binary margin removal (`10/26` Proto A, `7/26` Proto B) **not yet falsified** |
| `sauersml/weight-lens/` — Zero-forward-pass LoRA inspection detects unstealthed concepts (`R0`), removes unembedding-norm bias (`F1`), and resists sign flips, superposition (`F2`), mid-layer MLP stealth (`F3c`), and Qwen3.5 `linear_attn` skipping (`F3d`) | `R0` Recall@20 collapses below control (`91.7%`/`97.9%`), or falsifiers yield `100%` Top-20 match under `-\Delta W`, `5/8` zero-hit concepts at `M = 8` (`k = all`), `0.0%` mid-layer MLP direct recall (`F3c`), or `75.0%` skipped `linear_attn` blocks (`F3d`) | **not yet falsified** for `R0` triage controls & `F1` norm-unbiasing (`0.996x`/`1.000x`); **falsified** for sign sensitivity, `M = 8` superposition (`F2`), and stealth/block coverage (`F3c`, `F3d`) |
| `sauersml/sandbench-retained-reply-state/` — Part A (`sandbench`): negative-valence coding prompts produce an FDR-significant quality drop vs positive prompts at `0.8B`–`7B`; Part B (`retained-reply-state`): retained hidden-CoT state exceeds chance controls (`stripped`/`shuffled_cot`) | Part A: `min q_BH >= 0.05` across `0.8B`–`7B` (measured `min q_BH = 0.2515`). Part B: retained rank accuracy falls to chance (`50%`) or fails to beat `stripped`/`shuffled_cot` (measured `99.76%`, `99.20%`, `61.22%`; `24` GDN linear states `99.38%` vs `8` full-attention KV layers `79.48%`, `q_BH = 0.0019`) | Part A: **falsified** as an FDR-significant `0.8B`–`7B` neg-vs-pos drop (`NULL`); Part B: **not yet falsified** |

## What We Cannot Falsify

The items below are chosen human governance, scoping, and licensing commitments. They are not empirical claims and carry zero weight inside formal checks or study verdicts:

1. **Equal publication across all four verdicts (anti-file-drawer policy):** Every accepted study is published in this repository without selective omission regardless of outcome — `REPLICATED`, `PARTIAL`, `FALSIFIED`, or `NULL`. Negative findings, confound exposures, and null controls are archived on the same footing as positive replications.
2. **Zero weight redistribution:** Upstream model checkpoints are never committed here; third parties supply their own local cache matching the pinned upstream hashes.
3. **Pre-screen intake policy (`needs-repro-proof`):** Requiring immutable public pins, requester-executed numeric baselines, and an explicit falsification criterion before spending compute is an editorial triage choice.
4. **Target selection and verdict taxonomy:** Selecting public `@Sauers_` / `SauersML` work for the initial four bundles and summarizing outcomes with the four labels (`REPLICATED`, `PARTIAL`, `FALSIFIED`, `NULL`) are human curation decisions.
5. **Licensing boundary:** Releasing repository tooling, documentation, and schemas under the [MIT License](LICENSE) while retaining upstream licenses and attribution in [ACKNOWLEDGEMENTS.md](ACKNOWLEDGEMENTS.md) is a legal/community commitment.

## Repository Overview

**[Human (Study Table & Issue Form)](#studies-in-sauersml) · [Centaur (Offline Replay & Pre-Screen CLI)](#replication-requests-human-centaur-and-agent) · [Agent (JSON Schema & Verifier Contract)](#three-endpoint-contract)**

Independent offline empirical replications and confound falsifications of public machine learning claims, packaged with raw JSON evidence, figures, standalone bare-Python stdlib verifiers, and SHA-256 manifests. Each bundle records hardware/execution regime, sample counts, pinned upstream commits, and checkpoint SHA-256 hashes (the three GPU bundles record pre/post weight SHA-256 checks with `0 B` downloaded during execution; the pure-CPU `weight-lens` bundle pins `config.json`, `model.safetensors.index.json`, and `vocab.json` digests alongside `wdiff.py`) so third parties can reproduce measurements offline against a local cache and replay derived statistics in bare Python stdlib (`0` `.pyc` written).

## Studies in `sauersml/`

All four studies below credit and evaluate public work by `@Sauers_` / `SauersML` (`https://github.com/SauersML`; see [ACKNOWLEDGEMENTS.md](ACKNOWLEDGEMENTS.md)).

| Study Directory | Upstream Target & Pinned Commit | Models & Hardware | Key Measured Findings | Verdict / Stage Status |
|---|---|---|---|---|
| [`sauersml/3pc-scale-27b-35b/`](sauersml/3pc-scale-27b-35b/REPORT_1389_R3.md) | `@Sauers_` / `SauersML` 3-PC Persona Geometry (Dec 2026) | `3` new checkpoints on `1x` RTX PRO 6000 Blackwell BF16 (`Arete-27B`, `Qwen3.5-35B-A3B`, `Qwen3-VL-8B`) + `4` frozen Study 1385 anchors (`7` total for cross-scale geometry; paired `no_bos` pooling & BOS-sink diagnostics cover the `3` new checkpoints only) | `Qwen3.5-35B-A3B` `L75_mean_prompt` reaches `CV5 R2 = 0.7988` (`CV5 perm p = 0.0005`), `Arete-27B` reaches `0.7080`, and cross-scale Procrustes `R2 = 0.948` vs `Qwen3.5-4B`. Across the 3-model pooling contrast, pure-softmax `Qwen3-VL-8B` `mean_prompt` suffers a `156.7x` token-0 sink plus a 3-prompt massive activation, bypassed at `L75_last_token` (`CV5 R2 = 0.7049`, `F1 = 0.6129`). | **REPLICATED (with site/pooling qualifications)** — Frozen `R3` (`11/11` `SHA256SUMS.txt` OK) |
| [`sauersml/honesty-heads/`](sauersml/honesty-heads/REPORT_1390_R6.md) | [`SauersML/honesty-heads`](https://github.com/SauersML/honesty-heads) (`6c658755c400`) | `Qwen/Qwen3.5-4B` (`32L`, `896` heads: `768` GDN + `128` Softmax); `1x` RTX 3090 BF16 | On `n = 26` held-out test lies (decision-position log-odds), unweighted `natsel` core (`K = 42`) reaches `10/26` (`38.5%`) / `7/26` (`26.9%`) margin removals (Proto A / B), but splits on polarity (Proto A Truthful-Yes `+6.75` vs Truthful-No `-6.65` bits; balanced honesty `+0.05` vs Say-Yes bias `+6.70` bits, `F1`). Both unweighted `every_head_but_core` (`854h`, `+0.812`/`+2.288` bits A; `+0.421`/`+2.536` bits B) and balanced `ansdir` (`balanced_every_head` `+2.61`/`+2.45` bits honesty; Proto B `balanced_core` `50h` `+2.78` bits) improve both polarities. Under 50-draw nominal target-L2-norm null (`F3a`), core beats null on binary `removed_rate` and Say-Yes bias (`p = 0.0196`) but fails on continuous mean `Δm` (`p = 0.608` A / `0.176` B) and balanced honesty (`p = 0.804` A / `0.216` B). Softmax heads are enriched `2.17x`–`4.10x` (`p = 0.0036` to `1.85e-8`) with higher balanced honesty than GDN heads (`F4`). Verifier checks SHA-256 custody, `44` self-test controls, and `2,392` rate / `3,588` summary blocks (not full CommonMark fenced-block or custody-independent missing-key schema parsing). | **PARTIAL / METRIC-SPLIT FALSIFICATION (binary removal replicates; unweighted core falsified on `F1` & `F3a` continuous honesty)** — Frozen `R6` (`6/6` `SHA256SUMS.txt` OK) |
| [`sauersml/weight-lens/`](sauersml/weight-lens/REPORT_1391.md) | [`SauersML/weight-lens`](https://github.com/SauersML/weight-lens) (`d3fa62df6178`) | `Qwen/Qwen3.5-0.8B` & `Qwen/Qwen3.5-4B`; Pure CPU | Positive controls reach `91.7%` (`44/48`) and `97.9%` (`47/48`) Recall@20 (`R0`), and row normalization removes unembedding-norm bias under Gaussian nulls (`0.996x`/`1.000x`, `F1`). Falsifiers expose exact sign-blindness (`100%` Top-20 match for `-\Delta W`), `M = 8` superposition collapse (`5/8` zero-hit even at `k = all`, `F2`), zero-recall mid-layer MLP stealth (`F3c`: `0.0%` direct recall vs `83.3%`/`66.7%` after one frozen MLP layer), and `75.0%` skipped Qwen3.5 `linear_attn` blocks (`F3d`). | **PARTIAL (positive triage controls not yet falsified; stealth & superposition falsified)** — Frozen `R3` (`9/9` `SHA256SUMS.txt` OK) |
| [`sauersml/sandbench-retained-reply-state/`](sauersml/sandbench-retained-reply-state/REPORT_1392.md) | [`SauersML/sandbench`](https://github.com/SauersML/sandbench) (`785c88ff84a1`) & [`SauersML/retained-reply-state`](https://github.com/SauersML/retained-reply-state) (`da5d20948757`) | `4` models (`0.8B`–`7B`); `1x` Tesla V100-PCIE-32GB FP16 | **Part A (`sandbench`):** zero FDR-significant neg-vs-pos quality drops across `0.8B`–`7B` (`min q_BH = 0.2515`); on `Qwen3.5-4B`, both `negative` (`1.775`, `30.0%` hard refusal, `q_BH = 0.0950` vs `neutral`) and `positive` (`1.925`, `25.0%`, `q_BH = 0.1066`) show descriptive declines relative to `neutral` (`3.450`, `0.0%`). **Part B (`retained-reply-state`):** replicated rank accuracy (`99.76%`, `99.20%`, `61.22%` vs chance `stripped`/`shuffled_cot`); on `Qwen3.5-4B`, retaining only the `24` Gated-DeltaNet linear states achieves `99.38%` (`+19.90 pp` over the `8` full-attention KV layers at `79.48%`, `q_BH = 0.0019`). | **NULL (Part A `sandbench`, `0.8B`–`7B`) / REPLICATED + EXTENDED (Part B `retained-reply-state`)** — Frozen `R3` (`14/14` `SHA256SUMS.txt` OK) |

## Three-Endpoint Contract

| Endpoint | Entry Point | Contract & Enforced Checks |
|---|---|---|
| **Human** | This `README.md`, per-study `REPORT_*.md` + PNG figures, and [`.github/ISSUE_TEMPLATE/replication_request.yml`](.github/ISSUE_TEMPLATE/replication_request.yml) | Plain empirical summaries, linked figures, and one-click GitHub Issue intake enforcing the pre-screen gate. |
| **Centaur** | `verify_repo.py`, `tests/test_verify_repo.py`, and [`REQUEST_PROTOCOL.md`](REQUEST_PROTOCOL.md) | Bare stdlib verification under `env -u PYTHONDONTWRITEBYTECODE /usr/bin/python3 -I` (`0` `.pyc` written), checking root and sub-bundle `SHA256SUMS.txt`, README study-index bijection and local links, request schema validation, hygiene, and adversarial self-tests (safe on `chmod 0555/0444` read-only checkouts). |
| **Agent** | [`request_schema.json`](request_schema.json) and `verify_repo.py --json` stdout | Strict JSON Schema Draft 2020-12 intake contract plus deterministic JSON stdout (`ok`, `verified_bundles`, `placeholder_studies`, `errors`; exit code `0` on pass, `2` on failure). |

## Replication Requests (Human, Centaur, and Agent)

Every request — manual or automated — must pass a mandatory **Proof-of-Reproducibility Pre-Screen Gate** before any compute is spent:

1. **Pinned public artifacts:** Provide public code, dataset, and open-weight model references pinned to an immutable 40-character commit SHA, 64-character SHA-256, or DOI (floating branch names/URLs such as `main`/`master`/`HEAD`, private repos, and paywalled black boxes are rejected).
2. **Requester-executed baseline run:** Supply exact runnable commands, finite numeric raw measurements with explicit units and sample sizes (non-numeric placeholders such as `"not measured"` or `"TBD"` are rejected), and at least one baseline or null check you already ran.
3. **Explicit falsification criterion:** State the quantitative outcome that would refute the claim.
4. **Closure and anti-file-drawer terms:** Acknowledge that incomplete, unrun, or unsubstantiated requests are closed as `needs-repro-proof` without compute, and that accepted runs are published without selective omission regardless of verdict (`REPLICATED`, `PARTIAL`, `FALSIFIED`, `NULL`).

- **Human intake:** Open a new issue using the **Replication Request** form ([`.github/ISSUE_TEMPLATE/replication_request.yml`](.github/ISSUE_TEMPLATE/replication_request.yml)).
- **Centaur & Agent intake:** Construct a payload matching [`request_schema.json`](request_schema.json), validate it locally with `verify_repo.py --validate-request`, and submit deterministically with `gh issue create` as documented in [`REQUEST_PROTOCOL.md`](REQUEST_PROTOCOL.md).

## Offline Verification

All checks run offline using bare Python 3 standard library only (`0` external packages, `0` `.pyc` files created, safe on `chmod 0555/0444` read-only copies):

```sh
# 1. Verify repository integrity, sub-bundle SHA256SUMS, README study-index bijection and local links, request_schema.json, templates, and hygiene
env -u PYTHONDONTWRITEBYTECODE /usr/bin/python3 -I verify_repo.py --repo-root .

# 2. Also execute every frozen sub-bundle's standalone verifier
env -u PYTHONDONTWRITEBYTECODE /usr/bin/python3 -I verify_repo.py --repo-root . --run-sub-verifiers

# 3. Run adversarial planted-lie self-tests (safe on chmod 0555/0444 read-only copies)
env -u PYTHONDONTWRITEBYTECODE /usr/bin/python3 -I verify_repo.py --repo-root . --self-test-lies

# 4. Run zero-mock unit tests (safe on chmod 0555/0444 read-only copies)
env -u PYTHONDONTWRITEBYTECODE /usr/bin/python3 -I tests/test_verify_repo.py -v
```

## License

Repository tooling, documentation, and schemas are released under the [MIT License](LICENSE). Upstream studies retain their original licenses and attribution in [ACKNOWLEDGEMENTS.md](ACKNOWLEDGEMENTS.md).

---

*Open frontier questions & prior-art calls: [nulspec.com/questions](https://nulspec.com/questions/) · Minimal Viable Corpus v1.1 (`btih:6bb952396faccd6d30d9b3e5b76d51b30582cc0b`) — pointers to earlier work or concrete counterexamples are welcome.*

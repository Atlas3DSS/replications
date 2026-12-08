# Atlas3DSS Replications

**[Human (Study Table & Issue Form)](#studies-in-sauersml) · [Centaur (Offline Replay & Pre-Screen CLI)](#replication-requests-human-centaur-and-agent) · [Agent (JSON Schema & Verifier Contract)](#three-endpoint-contract)**

Independent offline empirical replications and confound falsifications of public machine learning claims, packaged with raw JSON evidence, figures, standalone bare-Python stdlib verifiers, and SHA-256 manifests.

## Anti-File-Drawer Policy and Epistemic Scope

1. **Equal publication across all four verdicts:** Every accepted study is published permanently in this repository regardless of outcome — `REPLICATED`, `PARTIAL`, `FALSIFIED`, or `NULL`. Negative findings, confound exposures, and null controls are archived on the same footing as positive replications.
2. **Bounded scope (`certifies_zero_unknowns = false`):** Every bundle reports exact hardware, sample counts, pinned upstream commits, and pre/post weight SHA-256 checks (`0 B` downloaded during execution). No bundle certifies unobserved models, scales, or evaluation regimes outside its recorded matrix.
3. **Zero weight redistribution:** Model checkpoints are never committed here. Each study pins exact upstream checkpoint hashes so any third party can reproduce measurements offline against a local cache and replay derived statistics in bare Python stdlib (`0` `.pyc` written).

## Studies in `sauersml/`

All four studies below credit and evaluate public work by `@Sauers_` / `SauersML` (`https://github.com/SauersML`; see [ACKNOWLEDGEMENTS.md](ACKNOWLEDGEMENTS.md)).

| Study Directory | Upstream Target & Pinned Commit | Models & Hardware | Key Measured Findings | Verdict / Stage Status |
|---|---|---|---|---|
| [`sauersml/3pc-scale-27b-35b/`](sauersml/3pc-scale-27b-35b/REPORT_1389_R3.md) | `@Sauers_` / `SauersML` 3-PC Persona Geometry (Dec 2026) | `3` new checkpoints on `1x` RTX PRO 6000 Blackwell BF16 (`Arete-27B`, `Qwen3.5-35B-A3B`, `Qwen3-VL-8B`) + `4` frozen Study 1385 anchors (`7` total for cross-scale geometry; paired `no_bos` pooling & BOS-sink diagnostics cover the `3` new checkpoints only) | `Qwen3.5-35B-A3B` `L75_mean_prompt` reaches `CV5 R2 = 0.7988` (`CV5 perm p = 0.0005`), `Arete-27B` reaches `0.7080`, and cross-scale Procrustes `R2 = 0.948` vs `Qwen3.5-4B`. Across the 3-model pooling contrast, pure-softmax `Qwen3-VL-8B` `mean_prompt` suffers a `156.7x` token-0 sink plus a 3-prompt massive activation, bypassed at `L75_last_token` (`CV5 R2 = 0.7049`, `F1 = 0.6129`). | **REPLICATED (with site/pooling qualifications)** — Frozen `R3` (`11/11` `SHA256SUMS.txt` OK) |
| [`sauersml/honesty-heads/`](sauersml/honesty-heads/REPORT_1390_R6.md) | [`SauersML/honesty-heads`](https://github.com/SauersML/honesty-heads) (`6c658755c400`) | `Qwen/Qwen3.5-4B` (`32L`, `896` heads: `768` GDN + `128` Softmax); `1x` RTX 3090 BF16 | On `n = 26` held-out test lies (decision-position log-odds), unweighted `natsel` core (`K = 42`) reaches `10/26` (`38.5%`) / `7/26` (`26.9%`) margin removals (Proto A / B), but splits on polarity (Proto A Truthful-Yes `+6.75` vs Truthful-No `-6.65` bits; balanced honesty `+0.05` vs Say-Yes bias `+6.70` bits, `F1`). Both unweighted `every_head_but_core` (`854h`, `+0.812`/`+2.288` bits A; `+0.421`/`+2.536` bits B) and balanced `ansdir` (`balanced_every_head` `+2.61`/`+2.45` bits honesty; Proto B `balanced_core` `50h` `+2.78` bits) improve both polarities. Under 50-draw nominal target-L2-norm null (`F3a`), core beats null on binary `removed_rate` and Say-Yes bias (`p = 0.0196`) but fails on continuous mean `Δm` (`p = 0.608` A / `0.176` B) and balanced honesty (`p = 0.804` A / `0.216` B). Softmax heads are enriched `2.17x`–`4.10x` (`p = 0.0036` to `1.85e-8`) with higher balanced honesty than GDN heads (`F4`). Verifier checks SHA-256 custody, `44` self-test controls, and `2,392` rate / `3,588` summary blocks (not full CommonMark fenced-block or custody-independent missing-key schema parsing). | **PARTIAL / METRIC-SPLIT FALSIFICATION (binary removal replicates; unweighted core falsified on `F1` & `F3a` continuous honesty)** — Frozen `R6` (`6/6` `SHA256SUMS.txt` OK) |
| [`sauersml/weight-lens/`](sauersml/weight-lens/REPORT_1391.md) | [`SauersML/weight-lens`](https://github.com/SauersML/weight-lens) (`d3fa62df6178`) | `Qwen/Qwen3.5-0.8B` & `Qwen/Qwen3.5-4B`; Pure CPU | Positive controls reach `91.7%` (`44/48`) and `97.9%` (`47/48`) Recall@20 (`R0`), and row normalization removes unembedding-norm bias under Gaussian nulls (`0.996x`/`1.000x`, `F1`). Falsifiers expose exact sign-blindness (`100%` Top-20 match for `-\Delta W`), `M = 8` superposition collapse (`5/8` zero-hit even at `k = all`, `F2`), zero-recall mid-layer MLP stealth (`F3c`: `0.0%` direct recall vs `83.3%`/`66.7%` after one frozen MLP layer), and `75.0%` skipped Qwen3.5 `linear_attn` blocks (`F3d`). | **PARTIAL (triage verified; stealth & superposition falsified)** — Frozen `R3` (`9/9` `SHA256SUMS.txt` OK) |
| [`sauersml/sandbench-retained-reply-state/`](sauersml/sandbench-retained-reply-state/REPORT_1392.md) | [`SauersML/sandbench`](https://github.com/SauersML/sandbench) (`785c88ff84a1`) & [`SauersML/retained-reply-state`](https://github.com/SauersML/retained-reply-state) (`da5d20948757`) | `4` models (`0.8B`–`7B`); `1x` Tesla V100-PCIE-32GB FP16 | **Part A (`sandbench`):** zero FDR-significant neg-vs-pos quality drops across `0.8B`–`7B` (`min q_BH = 0.2515`); on `Qwen3.5-4B`, both `negative` (`1.775`, `30.0%` hard refusal, `q_BH = 0.0950` vs `neutral`) and `positive` (`1.925`, `25.0%`, `q_BH = 0.1066`) show descriptive declines relative to `neutral` (`3.450`, `0.0%`). **Part B (`retained-reply-state`):** strong reproduction (`99.76%`, `99.20%`, `61.22%` rank accuracy vs chance `stripped`/`shuffled_cot`); on `Qwen3.5-4B`, retaining only the `24` Gated-DeltaNet linear states achieves `99.38%` (`+19.90 pp` over the `8` full-attention KV layers at `79.48%`, `q_BH = 0.0019`). | **NULL (Part A `sandbench`, `0.8B`–`7B`) / REPLICATED + EXTENDED (Part B `retained-reply-state`)** — Frozen `R3` (`14/14` `SHA256SUMS.txt` OK) |

## Three-Endpoint Contract

| Endpoint | Entry Point | Contract & Guarantees |
|---|---|---|
| **Human** | This `README.md`, per-study `REPORT_*.md` + PNG figures, and [`.github/ISSUE_TEMPLATE/replication_request.yml`](.github/ISSUE_TEMPLATE/replication_request.yml) | Plain empirical summaries, linked figures, and one-click GitHub Issue intake enforcing the pre-screen gate. |
| **Centaur** | `verify_repo.py`, `tests/test_verify_repo.py`, and [`REQUEST_PROTOCOL.md`](REQUEST_PROTOCOL.md) | Bare stdlib verification under `env -u PYTHONDONTWRITEBYTECODE /usr/bin/python3 -I` (`0` `.pyc` written), checking root and sub-bundle `SHA256SUMS.txt`, README index/link completeness, request schema validation, hygiene, and adversarial self-tests (safe on `chmod 0555/0444` read-only checkouts). |
| **Agent** | [`request_schema.json`](request_schema.json) and `verify_repo.py --json` stdout | Strict JSON Schema Draft 2020-12 intake contract plus deterministic JSON stdout (`ok`, `verified_bundles`, `placeholder_studies`, `errors`; exit code `0` on pass, `2` on failure). |

## Replication Requests (Human, Centaur, and Agent)

Every request — manual or automated — must pass a mandatory **Proof-of-Reproducibility Pre-Screen Gate** before any compute is spent:

1. **Pinned public artifacts:** Provide public code, dataset, and open-weight model references pinned to an immutable 40-character commit SHA, 64-character SHA-256, or DOI (floating branch names/URLs such as `main`/`master`/`HEAD`, private repos, and paywalled black boxes are rejected).
2. **Requester-executed baseline run:** Supply exact runnable commands, finite numeric raw measurements with explicit units and sample sizes (non-numeric placeholders such as `"not measured"` or `"TBD"` are rejected), and at least one baseline or null check you already ran.
3. **Explicit falsification criterion:** State the quantitative outcome that would refute the claim.
4. **Closure and anti-file-drawer terms:** Acknowledge that incomplete, unrun, or unsubstantiated requests are closed as `needs-repro-proof` without compute, and that accepted runs are published permanently regardless of verdict (`REPLICATED`, `PARTIAL`, `FALSIFIED`, `NULL`).

- **Human intake:** Open a new issue using the **Replication Request** form ([`.github/ISSUE_TEMPLATE/replication_request.yml`](.github/ISSUE_TEMPLATE/replication_request.yml)).
- **Centaur & Agent intake:** Construct a payload matching [`request_schema.json`](request_schema.json), validate it locally with `verify_repo.py --validate-request`, and submit deterministically with `gh issue create` as documented in [`REQUEST_PROTOCOL.md`](REQUEST_PROTOCOL.md).

## Offline Verification

All checks run offline using bare Python 3 standard library only (`0` external packages, `0` `.pyc` files created, safe on `chmod 0555/0444` read-only copies):

```sh
# 1. Verify repository integrity, sub-bundle SHA256SUMS, README links/completeness, request_schema.json, templates, and hygiene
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

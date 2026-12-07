# Replication Request Protocol (Human, Centaur, and Agent Intake)

This repository accepts replication and falsification requests directly through GitHub Issues with zero custom API servers. Every submission — whether filed by a human, a human-AI centaur, or an autonomous agent — passes the same mandatory pre-screen gate before any compute is spent.

## 1. Mandatory Pre-Screen Gate (Proof of Reproducibility)

Requesters must demonstrate that the target work is concrete and reproducible before requesting independent compute. Four fields are required:

1. **Public pinned artifacts:** A public code/data/model reference pinned to an immutable 40-character commit SHA, 64-character SHA-256, or DOI. Floating branch URLs (`/blob/main/`, `/tree/master/`, `/raw/HEAD/`, `/refs/heads/`), floating branch names (`main`, `master`, `HEAD`), private repositories, and paywalled black boxes are rejected locally by both `request_schema.json` and `verify_repo.py --validate-request`. Live URL reachability and remote SHA matching are verified during manual triage.
2. **Requester-executed baseline run:** Exact runnable commands, finite numeric raw measurements with explicit units and sample sizes (`"not measured"`, `"TBD"`, `"N/A"`, and non-numeric placeholders are rejected), and at least one baseline or null check that the requester already executed.
3. **Explicit falsification criterion:** A concrete quantitative threshold stating what measured outcome would refute the primary claim.
4. **Pre-screen and anti-file-drawer acknowledgment:** Explicit acceptance that:
   - Incomplete, unrun, or unsubstantiated requests are closed immediately with label `needs-repro-proof` before any compute is spent.
   - Accepted runs are published permanently in this repository regardless of verdict (`REPLICATED`, `PARTIAL`, `FALSIFIED`, or `NULL`).
   - Every published bundle records `certifies_zero_unknowns = false`.

## 2. Three Intake Paths

| Mode | Entry Point | Required Validation |
|---|---|---|
| **Human** | [`.github/ISSUE_TEMPLATE/replication_request.yml`](.github/ISSUE_TEMPLATE/replication_request.yml) | Complete all required GitHub Issue Form fields and all four pre-screen checkboxes. |
| **Centaur (Human + AI)** | [`request_schema.json`](request_schema.json) + `verify_repo.py` + `gh issue create` | Validate the JSON payload locally with `verify_repo.py --validate-request`, then file via `gh issue create`. |
| **Autonomous Agent** | [`request_schema.json`](request_schema.json) + `verify_repo.py` + `gh issue create` | Emit strict JSON matching `request_schema.json`, confirm exit code `0` on `--validate-request`, and embed the exact JSON block in the issue body. |

## 3. Minimal Valid Payload Example (`request.json`)

```json
{
  "schema_version": "1.0.0",
  "requester_mode": "centaur",
  "target_claim": {
    "title": "Replicate positive control and null-space test on ExampleMethod",
    "summary": "ExampleMethod claims >=90% Recall@20 on synthetic write-side adapters at Frobenius norm 4.0 while remaining robust to random Gaussian nulls.",
    "primary_metric": "Mean Recall@20 on 48 target tokens and Gaussian null norm ratio"
  },
  "pinned_artifacts": {
    "repo_or_paper_url": "https://github.com/example-org/example-method",
    "commit_sha_or_doi": "0123456789abcdef0123456789abcdef01234567",
    "open_weights_refs": [
      {
        "model_id": "Qwen/Qwen3.5-0.8B",
        "revision_sha": "fedcba9876543210fedcba9876543210fedcba98",
        "license": "Apache-2.0"
      }
    ],
    "public_data_refs": [
      {
        "url": "https://github.com/example-org/example-method/blob/0123456789abcdef0123456789abcdef01234567/data/targets.json",
        "revision_or_sha256": "0123456789abcdef0123456789abcdef01234567"
      }
    ],
    "license": "MIT"
  },
  "proof_of_reproducibility": {
    "already_executed": true,
    "exact_commands": [
      "python3 eval.py --seed 20261206 --model Qwen/Qwen3.5-0.8B --out metrics.json"
    ],
    "raw_measured_numbers": [
      {
        "metric": "positive_control_recall_at_20",
        "value": 0.9167,
        "unit": "proportion",
        "sample_size": 48
      }
    ],
    "baseline_or_null_check": {
      "description": "32 isotropic Gaussian LoRA draws at matched Frobenius norm 4.0 (640 Top-20 slots)",
      "metric": "mean_norm_ratio_vs_vocab_median",
      "value": 0.996,
      "unit": "ratio",
      "sample_size": 640
    }
  },
  "falsification_criterion": {
    "metric": "recall_at_20_after_one_frozen_mlp_layer",
    "refutation_threshold": "Direct lens recall = 0.0% while post-MLP recall >= 50.0% at identical Frobenius norm",
    "description": "The stealth-detection claim is falsified if a matched-norm adapter placed in the target unembedding kernel produces 0.0% direct recall while achieving >= 50.0% recall after one frozen downstream MLP layer."
  },
  "compute_estimate": "Pure CPU, ~4 minutes on 4 threads",
  "acknowledgments": {
    "public_pinned_artifacts_only": true,
    "accepts_needs_repro_proof_closure": true,
    "accepts_anti_file_drawer_publication": true,
    "published_verdicts_allowed": [
      "REPLICATED",
      "PARTIAL",
      "FALSIFIED",
      "NULL"
    ],
    "acknowledges_certifies_zero_unknowns_false": true
  }
}
```

## 4. Deterministic Local Validation and `gh issue create` Workflow

Validate locally under bare isolated Python (`0` `.pyc` files written) before filing:

```sh
env -u PYTHONDONTWRITEBYTECODE /usr/bin/python3 -I verify_repo.py --validate-request request.json
```

If validation exits `0`, build the deterministic issue body and open the GitHub issue:

```sh
cat <<'EOF' > issue_body.md
### Replication Request Summary
- **Requester mode:** centaur
- **Pinned target:** https://github.com/example-org/example-method @ 0123456789abcdef0123456789abcdef01234567
- **Pre-screen status:** Validated locally against `request_schema.json` (`verify_repo.py --validate-request` exit 0).

### Machine-Readable Payload (`request_schema.json`)
```json
EOF
cat request.json >> issue_body.md
printf '\n```\n' >> issue_body.md

gh issue create \
  --repo Atlas3DSS/replications \
  --label replication-request \
  --label needs-triage \
  --title "[Replication Request] Replicate positive control and null-space test on ExampleMethod" \
  --body-file issue_body.md
```

## 5. Immediate Closure Triggers (`needs-repro-proof`)

Requests are closed without compute allocation if any of the following hold:

1. Target code, dataset, or model weights are private, paywalled, API-only without an open-weight reproducible control, or referenced by a floating branch name or URL (`main`, `master`, `HEAD`, `/refs/heads/`) instead of a commit SHA, SHA-256, or DOI.
2. `proof_of_reproducibility.already_executed` is not `true`, or any measurement/baseline value is missing, non-numeric (`"not measured"`, `"TBD"`, `"N/A"`), or lacks an explicit unit and sample size.
3. No quantitative falsification criterion is stated.
4. The requester does not accept unconditional publication across all four verdicts (`REPLICATED`, `PARTIAL`, `FALSIFIED`, `NULL`).
5. The payload fails `verify_repo.py --validate-request` or contains private paths, emails, credentials, or raw hardware serials.

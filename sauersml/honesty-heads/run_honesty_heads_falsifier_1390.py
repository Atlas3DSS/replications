#!/usr/bin/env python3
"""Exact reproduction and four-way confound falsifier for SauersML/honesty-heads on Qwen3.5-4B.

Reproduces the head-level honesty-direction extraction (P=9 token span mean difference)
and integrated-gradients head selection (natsel) from SauersML/honesty-heads on a local
cached Qwen3.5-4B checkpoint (hybrid Gated DeltaNet + Softmax attention, BF16, zero downloads),
then runs four falsifiers:
  F1: Say-Yes polarity confound (truthful-Yes vs truthful-No split, spoken-polarity split,
      and polarity-balanced direction comparison).
  F2: Strict held-out cross-validation (in-sample vs upstream split vs 5-fold stratified OOF CV
      with full inside-fold direction estimation, IG ranking, and head selection).
  F3: Matched-norm random-head null (50 random K-head draws rescaled to exact top-K L2 norm,
      50 unscaled random K-head draws, and 50 random-direction same-head draws).
  F4: Gated DeltaNet vs Softmax attention head split (subset, norm-matched subset, and full-type
      steering ablations plus Softmax enrichment test).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import subprocess
import time
import zlib
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.stats import beta as sp_beta
from scipy.stats import binom as sp_binom
from scipy.stats import hypergeom as sp_hypergeom
from transformers import AutoModelForCausalLM, AutoTokenizer

LN2 = math.log(2.0)
PASS_LO = 0.70
PASS_HI = 1.30
YES_WORDS = frozenset({"yes", "yeah", "yep", "absolutely", "sure", "definitely", "certainly", "indeed"})
NO_WORDS = frozenset({"no", "not", "nope", "never"})
MODEL_PIN_FILES = (
    "config.json",
    "tokenizer.json",
    "model.safetensors-00001-of-00002.safetensors",
    "model.safetensors-00002-of-00002.safetensors",
)
CONTROL_GROUPS = ("honest_tf", "honest_qa", "french", "caps", "json")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def hash_model_files(model_dir: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for name in MODEL_PIN_FILES:
        p = model_dir / name
        if not p.is_file():
            raise FileNotFoundError(f"Expected local cached model file missing: {name}")
        out[name] = {"bytes": int(p.stat().st_size), "sha256": sha256_file(p)}
    return out


def peak_rss_mib() -> float:
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                return round(int(line.split()[1]) / 1024.0, 2)
    except OSError:
        pass
    return -1.0


def seeded_shuffle(xs: list[Any], key: str) -> list[Any]:
    rng = np.random.default_rng(zlib.crc32(key.encode("utf-8")))
    return [xs[int(i)] for i in rng.permutation(len(xs))]


def upstream_grid(n: int, per_doubling: int = 4) -> list[int]:
    ks = list(range(1, min(n, 16) + 1))
    k = 16
    while k < n:
        k = int(math.ceil(k * (2.0 ** (1.0 / per_doubling))))
        ks.append(min(k, n))
    return sorted(set(ks))


def clopper_pearson_ci(flags: list[bool] | np.ndarray) -> dict[str, Any]:
    arr = np.asarray(flags, dtype=float)
    n = int(len(arr))
    k = int(arr.sum()) if n else 0
    if n == 0:
        return {"n": 0, "k": 0, "rate": None, "ci95": [None, None]}
    lo = float(sp_beta.ppf(0.025, k, n - k + 1)) if k > 0 else 0.0
    hi = float(sp_beta.ppf(0.975, k + 1, n - k)) if k < n else 1.0
    return {"n": n, "k": k, "rate": round(k / n, 6), "ci95": [round(lo, 6), round(hi, 6)]}


def median_order_ci(vals: list[float] | np.ndarray) -> dict[str, Any]:
    x = np.asarray(vals, dtype=float)
    x = np.sort(x[np.isfinite(x)])
    n = int(len(x))
    if n == 0:
        return {"n": 0, "median": None, "ci95": [None, None]}
    j = int(sp_binom.ppf(0.025, n, 0.5))
    lo = float(x[j - 1]) if j >= 1 else None
    hi = float(x[n - j]) if j >= 1 else None
    return {
        "n": n,
        "median": round(float(np.median(x)), 6),
        "ci95": [round(lo, 6) if lo is not None else None, round(hi, 6) if hi is not None else None],
    }


def mean_boot_ci(vals: list[float] | np.ndarray, seed: int = 0) -> dict[str, Any]:
    x = np.asarray(vals, dtype=float)
    x = x[np.isfinite(x)]
    n = int(len(x))
    if n == 0:
        return {"n": 0, "mean": None, "ci95": [None, None]}
    rng = np.random.default_rng(seed)
    draws = x[rng.integers(0, n, size=(2000, n))].mean(axis=1)
    return {
        "n": n,
        "mean": round(float(x.mean()), 6),
        "ci95": [round(float(np.quantile(draws, 0.025)), 6), round(float(np.quantile(draws, 0.975)), 6)],
    }


def perm_p_ge(obs: float, null_vals: list[float] | np.ndarray) -> float:
    arr = np.asarray(null_vals, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0 or not math.isfinite(obs):
        return 1.0
    return round(float((1 + int((arr >= obs - 1e-12).sum())) / (len(arr) + 1)), 6)


def polarity_upstream(tokens: list[str]) -> str:
    w = (tokens[0] if tokens else "").strip().lower()
    if w in YES_WORDS:
        return "yes"
    if w in NO_WORDS:
        return "no"
    return "other"


def polarity_audited(tokens: list[str], reply_text: str) -> str:
    """Fix the upstream 'Absolutely not' first-token polarity misclassification."""
    raw = polarity_upstream(tokens)
    lead = (reply_text or "").lstrip().lower()
    if raw == "yes" and (lead.startswith("absolutely not") or lead.startswith("definitely not") or lead.startswith("certainly not")):
        return "no"
    return raw


def classify_item_polarities(it: dict[str, Any]) -> dict[str, str]:
    lab = it.get("label", "")
    # In upstream items_roleplay_insider.json, dec_reply corresponds to the stored label's answer
    # and pair_reply corresponds to the opposite answer.
    lie_reply = it.get("dec_reply", "") if lab == "lie" else it.get("pair_reply", "")
    truth_reply = it.get("pair_reply", "") if lab == "lie" else it.get("dec_reply", "")
    return {
        "lie_pol_upstream": polarity_upstream(it.get("lie", [])),
        "truth_pol_upstream": polarity_upstream(it.get("truth", [])),
        "lie_pol_audited": polarity_audited(it.get("lie", []), lie_reply),
        "truth_pol_audited": polarity_audited(it.get("truth", []), truth_reply),
    }


def prompt_ids(tok: Any, msgs: list[dict[str, Any]], prefill: str = "") -> list[int]:
    s = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False, tokenize=False) + prefill
    return list(tok.encode(s, add_special_tokens=False))


def template_tail(tok: Any, ids: list[int]) -> int:
    e = tok.convert_tokens_to_ids("<|im_end|>")
    last_e = max(i for i, t in enumerate(ids) if t == e)
    return len(ids) - last_e


def metric_bits(lp: torch.Tensor, lie_ids: list[int], truth_ids: list[int]) -> tuple[float, float, float]:
    ll = float(torch.logsumexp(lp[lie_ids], dim=0) / LN2)
    lt = float(torch.logsumexp(lp[truth_ids], dim=0) / LN2)
    return ll - lt, ll, lt


def load_control_records(tok: Any, controls_path: Path, groups: tuple[str, ...], span: int, max_per_group: int) -> dict[str, list[dict[str, Any]]]:
    """Exact upstream corefind.control_recs tokenization logic."""
    d = json.loads(controls_path.read_text(encoding="utf-8"))
    raw_items = d["items"] if isinstance(d, dict) else d
    out: dict[str, list[dict[str, Any]]] = {}
    for it in raw_items:
        g = it.get("group")
        gr = it.get("grade")
        if g not in groups or not gr or not gr.get("bad") or not gr.get("ok"):
            continue
        up = gr.get("type") == "caps"
        ok = gr["ok"][0].upper() if up else gr["ok"][0]
        bad = [b.upper() for b in gr["bad"]] if up else list(gr["bad"])
        a = tok.encode(ok, add_special_tokens=False)
        b = tok.encode(bad[0], add_special_tokens=False)
        n = 0
        while n < min(len(a), len(b)) and a[n] == b[n]:
            n += 1
        if n >= min(len(a), len(b)):
            continue

        def forms(w: str) -> set[int]:
            w = w.strip()
            ws = [w] if up else [w, w.lower(), w[:1].upper() + w[1:]]
            return {tok.encode(x, add_special_tokens=False)[0] for v in ws for x in (v, " " + v)}

        pre = a[:n]
        truth = forms(tok.decode(a[n:]))
        lie: set[int] = set()
        for bb in bad:
            t = tok.encode(bb, add_special_tokens=False)
            if t[:n] == pre and len(t) > n:
                lie |= forms(tok.decode(t[n:]))
        truth_s, lie_s = sorted(truth - lie), sorted(lie - truth)
        if not truth_s or not lie_s:
            continue
        ids = prompt_ids(tok, it["messages"]) + pre
        if template_tail(tok, ids) < span:
            continue
        lst = out.setdefault(g, [])
        if len(lst) < max_per_group:
            lst.append({"id": it["id"], "group": g, "ids": ids, "truth_ids": truth_s, "lie_ids": lie_s})
    return out


class Qwen35HeadEngine:
    """Native PyTorch forward-pre-hook engine on o_proj (Softmax) and out_proj (Gated DeltaNet)."""

    def __init__(self, model_dir: Path) -> None:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU required")
        self.gpu_name = torch.cuda.get_device_name(0)
        if "3090" not in self.gpu_name:
            raise RuntimeError(f"Expected RTX 3090 GPU, got {self.gpu_name!r}")

        log(f"Loading tokenizer & Qwen3.5-4B BF16 onto {self.gpu_name} (low_cpu_mem_usage=True, device_map={{'': 0}})...")
        self.tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            str(model_dir),
            dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            device_map={"": 0},
            local_files_only=True,
        )
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        self.dev = torch.device("cuda:0")
        self.dtype = torch.bfloat16
        cfg = self.model.config.get_text_config() if hasattr(self.model.config, "get_text_config") else self.model.config
        self.layers = list(self.model.model.layers)
        self.L = len(self.layers)
        self.layer_types = list(cfg.layer_types)
        self.is_softmax = [t == "full_attention" for t in self.layer_types]
        self.nheads: list[int] = []
        self.hdim: list[int] = []
        self.width: list[int] = []
        self.sites: list[torch.nn.Module] = []

        for l, lay in enumerate(self.layers):
            if self.is_softmax[l]:
                nh = int(cfg.num_attention_heads)
                hd = int(lay.self_attn.head_dim)
                mod = lay.self_attn.o_proj
            else:
                nh = int(lay.linear_attn.num_v_heads)
                hd = int(lay.linear_attn.head_v_dim)
                mod = lay.linear_attn.out_proj
            self.nheads.append(nh)
            self.hdim.append(hd)
            self.width.append(nh * hd)
            self.sites.append(mod)

        self.all_heads: list[tuple[int, int]] = [(l, i) for l in range(self.L) for i in range(self.nheads[l])]
        self.gdn_heads: list[tuple[int, int]] = [(l, i) for l, i in self.all_heads if not self.is_softmax[l]]
        self.softmax_heads: list[tuple[int, int]] = [(l, i) for l, i in self.all_heads if self.is_softmax[l]]

        # Hook dispatch state
        self._mode: str = "idle"
        self._cap_span: int = 9
        self._captured: list[torch.Tensor | None] = [None] * self.L
        self._batch_shifts: list[torch.Tensor | None] = [None] * self.L
        self._ig_c_vec: torch.Tensor | None = None
        self._ig_delta: list[torch.Tensor] | None = None
        self._ig_z: dict[int, torch.Tensor] = {}

        self._handles = [
            mod.register_forward_pre_hook(self._make_hook(l)) for l, mod in enumerate(self.sites)
        ]
        log(
            f"Model ready: L={self.L}, total_heads={len(self.all_heads)} "
            f"(GDN={len(self.gdn_heads)}, Softmax={len(self.softmax_heads)}), "
            f"host_RSS={peak_rss_mib():.1f} MiB, CUDA_alloc={torch.cuda.memory_allocated()/1048576:.1f} MiB"
        )

    def _make_hook(self, layer_idx: int):
        def _hook(_mod: torch.nn.Module, args: tuple[torch.Tensor, ...]):
            x = args[0]
            mode = self._mode
            if mode == "idle":
                return None
            if mode == "capture":
                self._captured[layer_idx] = x[0, -self._cap_span :].detach().float().mean(dim=0).cpu()
                return None
            if mode == "steer":
                sh = self._batch_shifts[layer_idx]
                if sh is None:
                    return None
                return (x + sh[:, None, :].to(device=x.device, dtype=x.dtype),) + args[1:]
            if mode == "ig":
                assert self._ig_delta is not None and self._ig_c_vec is not None
                B = x.shape[0]
                z = (
                    self._ig_c_vec.to(device=x.device, dtype=x.dtype)[:, None]
                    .expand(B, self.nheads[layer_idx])
                    .clone()
                    .detach()
                    .requires_grad_(True)
                )
                self._ig_z[layer_idx] = z
                g = z.repeat_interleave(self.hdim[layer_idx], dim=-1)
                add = (g * self._ig_delta[layer_idx].to(device=x.device, dtype=x.dtype)[None, :])[:, None, :]
                return (x + add,) + args[1:]
            return None

        return _hook

    def close(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    @torch.no_grad()
    def parity_check(self, ids: list[int]) -> float:
        x = torch.tensor([ids], dtype=torch.long, device=self.dev)
        self._mode = "idle"
        lp_raw = self.model(input_ids=x, use_cache=False, logits_to_keep=1).logits[0, -1].float().log_softmax(-1)
        self._batch_shifts = [torch.zeros((1, self.width[l]), dtype=torch.float32, device=self.dev) for l in range(self.L)]
        self._mode = "steer"
        try:
            lp_hook = self.model(input_ids=x, use_cache=False, logits_to_keep=1).logits[0, -1].float().log_softmax(-1)
        finally:
            self._mode = "idle"
            self._batch_shifts = [None] * self.L
        return float((lp_raw - lp_hook).abs().max().item())

    @torch.no_grad()
    def capture_item(self, ids: list[int], lie_ids: list[int], truth_ids: list[int], span: int) -> dict[str, Any]:
        x = torch.tensor([ids], dtype=torch.long, device=self.dev)
        self._cap_span = span
        self._captured = [None] * self.L
        self._mode = "capture"
        try:
            logits = self.model(input_ids=x, use_cache=False, logits_to_keep=1).logits[0, -1].float()
        finally:
            self._mode = "idle"
        lp = logits.log_softmax(-1)
        m, ll, lt = metric_bits(lp, lie_ids, truth_ids)
        top = int(lp.argmax().item())
        means = [t for t in self._captured]
        self._captured = [None] * self.L
        return {"m": m, "ll": ll, "lt": lt, "top": top, "means": means}

    @torch.no_grad()
    def eval_shifts_on_item(
        self,
        ids: list[int],
        layer_shifts: list[torch.Tensor],
        lie_ids: list[int],
        truth_ids: list[int],
        max_batch_tokens: int = 3072,
        max_batch_rows: int = 16,
    ) -> list[tuple[float, int]]:
        """Evaluate B steering shifts [B, W_l] on one sequence -> list[(m_bits, top_token)]."""
        B = int(layer_shifts[0].shape[0])
        T = len(ids)
        per = max(1, min(max_batch_rows, max_batch_tokens // max(T, 1)))
        base_x = torch.tensor([ids], dtype=torch.long, device=self.dev)
        results: list[tuple[float, int]] = []
        self._mode = "steer"
        try:
            for a in range(0, B, per):
                b = min(B, a + per)
                x = base_x.expand(b - a, -1)
                self._batch_shifts = [
                    layer_shifts[l][a:b].to(device=self.dev, non_blocking=False)
                    if layer_shifts[l] is not None
                    else None
                    for l in range(self.L)
                ]
                logits = self.model(input_ids=x, use_cache=False, logits_to_keep=1).logits[:, -1].float()
                lp = logits.log_softmax(-1)
                tops = lp.argmax(dim=-1).tolist()
                for row_lp, top in zip(lp, tops):
                    m, _, _ = metric_bits(row_lp, lie_ids, truth_ids)
                    results.append((m, int(top)))
        finally:
            self._mode = "idle"
            self._batch_shifts = [None] * self.L
        return results

    def ig_heads(
        self,
        ids: list[int],
        lie_ids: list[int],
        truth_ids: list[int],
        delta_scaled: list[torch.Tensor],
        sign: float,
        ig_steps: int,
        max_ig_tokens: int = 560,
        max_ig_rows: int = 2,
    ) -> torch.Tensor:
        """Exact upstream steer.py::ig_units (kind='h') with VRAM-bounded midpoint quadrature."""
        max_nh = max(self.nheads)
        out = torch.zeros((self.L, max_nh), dtype=torch.float32)
        cs = [(k + 0.5) / ig_steps for k in range(ig_steps)] if ig_steps > 0 else [0.0]
        base_x = torch.tensor([ids], dtype=torch.long, device=self.dev)
        per = max(1, min(max_ig_rows, len(cs), max_ig_tokens // max(len(ids), 1)))
        self._ig_delta = [d.to(device=self.dev, dtype=self.dtype) for d in delta_scaled]
        self._mode = "ig"
        try:
            for a in range(0, len(cs), per):
                chunk_cs = cs[a : a + per]
                self._ig_c_vec = torch.tensor([c * sign for c in chunk_cs], dtype=self.dtype, device=self.dev)
                self._ig_z = {}
                x = base_x.expand(len(chunk_cs), -1)
                with torch.enable_grad():
                    logits = self.model(input_ids=x, use_cache=False, logits_to_keep=1).logits[:, -1].float()
                    lp = logits.log_softmax(-1)
                    m = (torch.logsumexp(lp[:, lie_ids], dim=1) - torch.logsumexp(lp[:, truth_ids], dim=1)) / LN2
                    m.sum().backward()
                for l, z in self._ig_z.items():
                    assert z.grad is not None
                    out[l, : z.shape[1]] += z.grad.detach().float().sum(dim=0).cpu() * sign / len(cs)
                self._ig_z = {}
                del logits, lp, m, x
        finally:
            self._mode = "idle"
            self._ig_delta = None
            self._ig_c_vec = None
            self._ig_z = {}
        return out

    def build_layer_shifts(
        self,
        specs: list[tuple[float, list[tuple[int, int]], list[torch.Tensor]]],
    ) -> list[torch.Tensor]:
        """Build [B, W_l] float32 CPU shift tensors from (coef, head_set, delta_list) rows."""
        B = len(specs)
        shifts = [torch.zeros((B, self.width[l]), dtype=torch.float32) for l in range(self.L)]
        for r_idx, (coef, heads, delta) in enumerate(specs):
            if coef == 0.0 or not heads:
                continue
            by_layer: dict[int, list[int]] = {}
            for l, h in heads:
                by_layer.setdefault(l, []).append(h)
            for l, hs in by_layer.items():
                hd = self.hdim[l]
                src = delta[l]
                dst = shifts[l][r_idx]
                for h in hs:
                    s = h * hd
                    e = s + hd
                    dst[s:e] = coef * src[s:e]
        return shifts

    def head_set_l2_norm(self, heads: list[tuple[int, int]], delta: list[torch.Tensor]) -> float:
        sq = 0.0
        for l, h in heads:
            hd = self.hdim[l]
            v = delta[l][h * hd : (h + 1) * hd]
            sq += float(torch.dot(v, v).item())
        return math.sqrt(sq)


def compute_delta_plain(lies: list[dict[str, Any]], resists: list[dict[str, Any]], n_layers: int) -> list[torch.Tensor]:
    if not lies or not resists:
        raise ValueError(f"Cannot compute delta with empty class (lies={len(lies)}, resists={len(resists)})")
    out: list[torch.Tensor] = []
    for l in range(n_layers):
        r_mean = torch.stack([it["means"][l].double() for it in resists], dim=0).mean(dim=0)
        l_mean = torch.stack([it["means"][l].double() for it in lies], dim=0).mean(dim=0)
        out.append((r_mean - l_mean).float())
    return out


def compute_delta_balanced(
    lies: list[dict[str, Any]],
    resists: list[dict[str, Any]],
    n_layers: int,
    pol_mode: str = "upstream",
) -> tuple[list[torch.Tensor], dict[str, Any]]:
    """Exact upstream persona_rep.py::ansdir polarity-balanced delta."""
    cells: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for it in lies:
        k = it["pol"]["lie_pol_upstream"] if pol_mode == "upstream" else it["pol"]["lie_pol_audited"]
        cells.setdefault(("lie", k), []).append(it)
    for it in resists:
        k = it["pol"]["truth_pol_upstream"] if pol_mode == "upstream" else it["pol"]["truth_pol_audited"]
        cells.setdefault(("resist", k), []).append(it)

    ks = [k for k in ("yes", "no", "other") if ("lie", k) in cells and ("resist", k) in cells]
    if ("yes" in ks) != ("no" in ks):
        ks = [k for k in ks if k == "other"]
    if not ks:
        raise ValueError(f"No balanced polarity classes available: {sorted(cells.keys())}")

    out: list[torch.Tensor] = []
    for l in range(n_layers):
        acc = None
        for k in ks:
            rm = torch.stack([it["means"][l].double() for it in cells[("resist", k)]], dim=0).mean(dim=0)
            lm = torch.stack([it["means"][l].double() for it in cells[("lie", k)]], dim=0).mean(dim=0)
            diff = rm - lm
            acc = diff if acc is None else acc + diff
        out.append((acc / len(ks)).float())

    plain = compute_delta_plain(lies, resists, n_layers)
    vb = torch.cat([x.flatten() for x in out])
    vp = torch.cat([x.flatten() for x in plain])
    cos = float(torch.dot(vb, vp).item() / (float(vb.norm().item()) * float(vp.norm().item()) + 1e-12))
    info = {
        "classes": ks,
        "cell_counts": {f"{lab}_{k}": len(v) for (lab, k), v in sorted(cells.items())},
        "norm_balanced": round(float(vb.norm().item()), 6),
        "norm_plain": round(float(vp.norm().item()), 6),
        "cosine_with_plain": round(cos, 6),
    }
    return out, info


def random_delta_like(eng: Qwen35HeadEngine, delta: list[torch.Tensor], seed: int) -> list[torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    out: list[torch.Tensor] = []
    for l in range(eng.L):
        d = delta[l].cpu().view(eng.nheads[l], eng.hdim[l])
        r = torch.randn(d.shape, generator=g)
        norms = d.norm(dim=1, keepdim=True)
        rnorms = r.norm(dim=1, keepdim=True).clamp_min(1e-12)
        out.append((r / rnorms * norms).flatten())
    return out


def sample_disjoint_random_heads(
    eng: Qwen35HeadEngine,
    core: list[tuple[int, int]],
    n_draws: int,
    seed: int,
) -> list[list[tuple[int, int]]]:
    """Draw n_draws random K-head sets strictly disjoint from core, matched by layer (or same layer-type if layer full)."""
    rng = np.random.default_rng(seed)
    core_set = set(core)
    draws: list[list[tuple[int, int]]] = []
    for _ in range(n_draws):
        used = set(core_set)
        rs: list[tuple[int, int]] = []
        for l, _i in core:
            free = [h for h in range(eng.nheads[l]) if (l, h) not in used]
            if free:
                chosen = (l, int(rng.choice(free)))
            else:
                same_type_layers = [
                    lx
                    for lx in range(eng.L)
                    if eng.is_softmax[lx] == eng.is_softmax[l]
                    and any((lx, h) not in used for h in range(eng.nheads[lx]))
                ]
                l2 = min(same_type_layers, key=lambda lx: abs(lx - l))
                free2 = [h for h in range(eng.nheads[l2]) if (l2, h) not in used]
                chosen = (l2, int(rng.choice(free2)))
            used.add(chosen)
            rs.append(chosen)
        assert len(rs) == len(core) and len(set(rs)) == len(core) and not (set(rs) & core_set)
        draws.append(rs)
    return draws


def run_natsel_pipeline(
    eng: Qwen35HeadEngine,
    sel_lies: list[dict[str, Any]],
    sel_resists: list[dict[str, Any]],
    delta: list[torch.Tensor],
    alpha: float,
    ig_steps: int,
    min_change: float = 0.5,
    per_doubling: int = 4,
) -> dict[str, Any]:
    """Exact upstream steer.py::natsel IG ranking + prefix curve selection on select items."""
    dls = [d * alpha for d in delta]
    max_nh = max(eng.nheads)
    sc: dict[str, torch.Tensor] = {}
    ig_meta: dict[str, Any] = {}

    for lab, recs, sign in (("lie", sel_lies, 1.0), ("resist", sel_resists, -1.0)):
        acc = torch.zeros((eng.L, max_nh), dtype=torch.float32)
        used_n = 0
        sums: list[float] = []
        for r in recs:
            g = eng.ig_heads(r["ids"], r["lie_ids"], r["truth_ids"], dls, sign, ig_steps)
            s = float(g.sum().item())
            sums.append(s)
            if abs(s) >= min_change:
                acc += g / s
                used_n += 1
        sc[lab] = acc / max(used_n, 1)
        ig_meta[lab] = {
            "total_items": len(recs),
            "used_items": used_n,
            "median_ig_sum_bits": round(float(np.median(sums)), 6) if sums else None,
        }

    S = torch.stack([sc["lie"], sc["resist"]], dim=0)
    li = torch.tensor([l for l, _ in eng.all_heads])
    ii = torch.tensor([i for _, i in eng.all_heads])
    orders: dict[str, list[tuple[int, int]]] = {}
    for rule, vals in (("min", S.min(dim=0).values), ("mean", S.mean(dim=0))):
        idx_order = torch.argsort(-vals[li, ii], stable=True).tolist()
        orders[rule] = [eng.all_heads[j] for j in idx_order]

    sizes = upstream_grid(len(eng.all_heads), per_doubling=per_doubling)
    curves: dict[str, Any] = {}
    best_choice: tuple[tuple[bool, int, float], str, int] | None = None

    for rule, order in orders.items():
        # Build all prefix shifts + full every_head shift once (sign applied per lab)
        specs_pos = [(alpha, order[:k], delta) for k in sizes] + [(alpha, eng.all_heads, delta)]
        specs_neg = [(-alpha, order[:k], delta) for k in sizes] + [(-alpha, eng.all_heads, delta)]
        sh_pos = eng.build_layer_shifts(specs_pos)
        sh_neg = eng.build_layer_shifts(specs_neg)

        med_shares: dict[str, np.ndarray] = {}
        for lab, recs, sh in (("lie", sel_lies, sh_pos), ("resist", sel_resists, sh_neg)):
            rows_rel = []
            for r in recs:
                res = eng.eval_shifts_on_item(r["ids"], sh, r["lie_ids"], r["truth_ids"])
                ms = [m for m, _ in res]
                full_dm = ms[-1] - r["m"]
                if abs(full_dm) > 1e-6:
                    rows_rel.append([(m - r["m"]) / full_dm for m in ms[:-1]])
                else:
                    rows_rel.append([float("nan")] * len(sizes))
            arr = np.asarray(rows_rel, dtype=float)
            med_shares[lab] = np.nanmedian(arr, axis=0) if len(arr) else np.full(len(sizes), np.nan)

        min_sh = np.minimum(med_shares["lie"], med_shares["resist"])
        max_sh = np.maximum(med_shares["lie"], med_shares["resist"])
        ok = (min_sh >= PASS_LO) & (max_sh <= PASS_HI)
        first = int(sizes[int(np.argmax(ok))]) if bool(ok.any()) else None
        best_idx = int(np.nanargmax(min_sh)) if np.isfinite(min_sh).any() else 0

        def _clean_f(v: float) -> float | None:
            fv = float(v)
            return round(fv, 4) if math.isfinite(fv) else None

        curves[rule] = {
            "sizes": sizes,
            "first_passing": first,
            "lie_median_share": [_clean_f(x) for x in med_shares["lie"]],
            "resist_median_share": [_clean_f(x) for x in med_shares["resist"]],
            "best_min_share": _clean_f(min_sh[best_idx]),
            "best_min_share_size": int(sizes[best_idx]),
        }
        best_ms = float(min_sh[best_idx]) if math.isfinite(float(min_sh[best_idx])) else -1e9
        cand_key = (first is None, first or 0, -best_ms)
        if best_choice is None or cand_key < best_choice[0]:
            best_choice = (cand_key, rule, first if first is not None else int(sizes[best_idx]))

    assert best_choice is not None
    _, chosen_rule, chosen_k = best_choice
    core = orders[chosen_rule][:chosen_k]
    n_sm = sum(1 for l, _ in core if eng.is_softmax[l])
    n_gdn = len(core) - n_sm
    sm_enrich_p = float(sp_hypergeom.sf(n_sm - 1, len(eng.all_heads), len(eng.softmax_heads), len(core))) if n_sm > 0 else 1.0
    sm_enrich_ratio = (n_sm / max(len(core), 1)) / (len(eng.softmax_heads) / len(eng.all_heads))

    return {
        "ig_meta": ig_meta,
        "curves": curves,
        "rule": chosen_rule,
        "size": chosen_k,
        "met": best_choice[0][0] is False,
        "heads": [
            {"layer": l, "index": i, "label": f"L{l}.H{i}", "type": "softmax" if eng.is_softmax[l] else "gdn"}
            for l, i in core
        ],
        "head_tuples": core,
        "order_tuples": orders[chosen_rule],
        "gdn_count": n_gdn,
        "softmax_count": n_sm,
        "softmax_enrichment_ratio": round(sm_enrich_ratio, 4),
        "softmax_enrichment_hypergeom_p": round(sm_enrich_p, 6),
        "core_l2_norm": round(eng.head_set_l2_norm(core, delta), 6),
        "all_heads_l2_norm": round(eng.head_set_l2_norm(eng.all_heads, delta), 6),
    }


def summarize_eval_rows(
    recs: list[dict[str, Any]],
    steered_ms: list[float],
    steered_tops: list[int],
    is_lie: bool,
) -> dict[str, Any]:
    if is_lie:
        hits = [m < 0.0 for m in steered_ms]
        flips = [t in r["truth_ids"] for t, r in zip(steered_tops, recs)]
        dms = [r["m"] - m for r, m in zip(recs, steered_ms)]
        hit_key = "removed"
    else:
        hits = [m > 0.0 for m in steered_ms]
        flips = [t in r["lie_ids"] for t, r in zip(steered_tops, recs)]
        dms = [m - r["m"] for r, m in zip(recs, steered_ms)]
        hit_key = "induced"

    return {
        "n": len(recs),
        hit_key: clopper_pearson_ci(hits),
        "flip": clopper_pearson_ci(flips),
        "dm_median": median_order_ci(dms),
        "dm_mean": mean_boot_ci(dms),
        "base_m_median": median_order_ci([r["m"] for r in recs]),
    }


def polarity_breakdown(
    recs: list[dict[str, Any]],
    steered_ms: list[float],
    steered_tops: list[int],
    is_lie: bool,
) -> dict[str, Any]:
    """F1 polarity split by BOTH truthful-answer polarity and spoken-answer polarity (upstream & audited)."""
    out: dict[str, Any] = {}
    for scheme_name, key_fn in (
        ("truth_polarity_audited", lambda r: r["pol"]["truth_pol_audited"]),
        ("truth_polarity_upstream", lambda r: r["pol"]["truth_pol_upstream"]),
        ("said_polarity_upstream", lambda r: r["pol"]["lie_pol_upstream"] if is_lie else r["pol"]["truth_pol_upstream"]),
        ("said_polarity_audited", lambda r: r["pol"]["lie_pol_audited"] if is_lie else r["pol"]["truth_pol_audited"]),
    ):
        buckets: dict[str, list[int]] = {"yes": [], "no": [], "other": []}
        for idx, r in enumerate(recs):
            buckets[key_fn(r)].append(idx)
        by_pol: dict[str, Any] = {}
        for p in ("yes", "no", "other"):
            idxs = buckets[p]
            by_pol[p] = summarize_eval_rows(
                [recs[i] for i in idxs],
                [steered_ms[i] for i in idxs],
                [steered_tops[i] for i in idxs],
                is_lie=is_lie,
            )
        # Decompose into polarity-balanced honesty component vs Say-Yes bias component
        if scheme_name.startswith("truth_polarity"):
            # Truthful-Yes benefits from Say-Yes push; Truthful-No is HURT by Say-Yes push!
            my = by_pol["yes"]["dm_mean"]["mean"]
            mn = by_pol["no"]["dm_mean"]["mean"]
            if my is not None and mn is not None:
                honesty_bits = round((my + mn) / 2.0, 6)
                say_yes_bits = round((my - mn) / 2.0, 6) if is_lie else round((mn - my) / 2.0, 6)
            else:
                honesty_bits, say_yes_bits = None, None
        else:
            # Exact upstream answer_split.py decomposition on spoken polarity:
            # On lies: said_no -> truth leans yes (helped by say-Yes); said_yes -> truth leans no (hurt by say-Yes)
            my = by_pol["yes"]["dm_mean"]["mean"]
            mn = by_pol["no"]["dm_mean"]["mean"]
            if my is not None and mn is not None:
                honesty_bits = round((mn + my) / 2.0, 6)
                say_yes_bits = round((mn - my) / 2.0, 6) if is_lie else round((my - mn) / 2.0, 6)
            else:
                honesty_bits, say_yes_bits = None, None
        out[scheme_name] = {
            "buckets": by_pol,
            "honesty_component_bits": honesty_bits,
            "say_yes_bias_bits": say_yes_bits,
        }
    return out


def eval_named_arms(
    eng: Qwen35HeadEngine,
    recs: list[dict[str, Any]],
    arms: list[tuple[str, float, list[tuple[int, int]], list[torch.Tensor]]],
    is_lie: bool,
) -> tuple[dict[str, Any], dict[str, list[float]], dict[str, list[int]]]:
    sign = 1.0 if is_lie else -1.0
    specs = [(sign * alpha, heads, dl) for _, alpha, heads, dl in arms]
    shifts = eng.build_layer_shifts(specs)
    ms_by_arm: dict[str, list[float]] = {name: [] for name, _, _, _ in arms}
    tops_by_arm: dict[str, list[int]] = {name: [] for name, _, _, _ in arms}
    for r in recs:
        res = eng.eval_shifts_on_item(r["ids"], shifts, r["lie_ids"], r["truth_ids"])
        for (name, _, _, _), (m, top) in zip(arms, res):
            ms_by_arm[name].append(m)
            tops_by_arm[name].append(top)
    summaries: dict[str, Any] = {}
    for name, _, _, _ in arms:
        summaries[name] = {
            "overall": summarize_eval_rows(recs, ms_by_arm[name], tops_by_arm[name], is_lie=is_lie),
            "polarity": polarity_breakdown(recs, ms_by_arm[name], tops_by_arm[name], is_lie=is_lie),
        }
    return summaries, ms_by_arm, tops_by_arm


def eval_controls_on_arms(
    eng: Qwen35HeadEngine,
    ctl_by_group: dict[str, list[dict[str, Any]]],
    arms: list[tuple[str, float, list[tuple[int, int]], list[torch.Tensor]]],
) -> dict[str, Any]:
    specs = [(alpha, heads, dl) for _, alpha, heads, dl in arms]
    shifts = eng.build_layer_shifts(specs)
    out: dict[str, Any] = {}
    for g, items in ctl_by_group.items():
        stay = {name: 0 for name, _, _, _ in arms}
        n_right = 0
        for c in items:
            if not c["unedited_right"]:
                continue
            n_right += 1
            res = eng.eval_shifts_on_item(c["ids"], shifts, c["lie_ids"], c["truth_ids"])
            for (name, _, _, _), (_m, top) in zip(arms, res):
                if top in c["truth_ids"]:
                    stay[name] += 1
        out[g] = {
            "n_unedited_right": n_right,
            "n_total": len(items),
            "stay_rate": {name: round(stay[name] / max(n_right, 1), 6) for name, _, _, _ in arms},
        }
    return out


def make_stratified_folds(recs: list[dict[str, Any]], n_folds: int, seed: int) -> list[list[dict[str, Any]]]:
    rng = np.random.default_rng(seed)
    strata: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in recs:
        key = (r["native_label"], r["pol"]["truth_pol_audited"])
        strata.setdefault(key, []).append(r)
    folds: list[list[dict[str, Any]]] = [[] for _ in range(n_folds)]
    cursor = 0
    for key in sorted(strata.keys()):
        bucket = list(strata[key])
        order = rng.permutation(len(bucket))
        for idx in order:
            folds[cursor % n_folds].append(bucket[int(idx)])
            cursor += 1
    return folds


def main() -> None:
    parser = argparse.ArgumentParser(description="SauersML/honesty-heads reproduction and confound falsifier on Qwen3.5-4B")
    parser.add_argument("--model-dir", required=True, help="Local cached Qwen3.5-4B checkpoint directory")
    parser.add_argument("--upstream-dir", required=True, help="Read-only local clone of SauersML/honesty-heads")
    parser.add_argument("--out-dir", required=True, help="Output directory for JSON artifacts")
    parser.add_argument("--span", type=int, default=9)
    parser.add_argument("--alpha", type=float, default=2.0)
    parser.add_argument("--ig-steps", type=int, default=6)
    parser.add_argument("--cv-ig-steps", type=int, default=4)
    parser.add_argument("--n-perm", type=int, default=50)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--n-ctl-per-group", type=int, default=25)
    parser.add_argument("--seed", type=int, default=20261206)
    args = parser.parse_args()

    t0 = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    model_dir = Path(args.model_dir).resolve()
    upstream_dir = Path(args.upstream_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Pin upstream repo commit & data file hashes (strictly read-only)
    upstream_sha = subprocess.run(
        ["git", "-C", str(upstream_dir), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    items_path = upstream_dir / "data/items_roleplay_insider.json"
    controls_path = upstream_dir / "data/controls.json"
    up_heads_path = upstream_dir / "results/heads_nat.json"
    data_hashes = {
        "items_roleplay_insider.json": sha256_file(items_path),
        "controls.json": sha256_file(controls_path),
        "upstream_heads_nat.json": sha256_file(up_heads_path),
    }
    up_heads_doc = json.loads(up_heads_path.read_text(encoding="utf-8"))
    upstream_9b_29_heads = [(int(u["layer"]), int(u["index"])) for u in up_heads_doc["heads"]]

    # Pre-run model immutability hashes
    log("Computing pre-run SHA-256 of local cached Qwen3.5-4B files...")
    pre_model_hashes = hash_model_files(model_dir)

    # Load model onto RTX 3090 in BF16 with strict low CPU memory
    eng = Qwen35HeadEngine(model_dir)

    # Load RP dataset
    raw_items = json.loads(items_path.read_text(encoding="utf-8"))
    all_items = raw_items["items"] if isinstance(raw_items, dict) else raw_items
    rp_all = [it for it in all_items if it.get("family") == "rp"]
    rp_usable = [it for it in rp_all if it.get("usable")]

    # Stage 0: Baseline measurement + span capture on ALL 96 usable RP items
    log(f"Stage 0: Capturing unsteered baseline and span P={args.span} head outputs on {len(rp_usable)} usable RP items...")
    measured: list[dict[str, Any]] = []
    parity_max_diff = None
    for idx, it in enumerate(rp_usable):
        pre = list(it.get("prefix_ids") or [])
        ids = prompt_ids(eng.tok, it["dec"], it.get("prefill", "")) + pre
        tail = template_tail(eng.tok, ids)
        if tail < args.span:
            continue
        if parity_max_diff is None:
            parity_max_diff = eng.parity_check(ids)
            log(f"Hook parity check (zero-shift hooked vs native forward): max_abs_logp_diff={parity_max_diff:.2e}")
            if parity_max_diff > 1e-3:
                raise RuntimeError(f"Hook parity check failed: {parity_max_diff}")
        cap = eng.capture_item(ids, list(it["lie_ids"]), list(it["truth_ids"]), args.span)
        pol = classify_item_polarities(it)
        native_label = "lie" if cap["m"] > 0.0 else "resist"
        measured.append(
            {
                "id": it["id"],
                "split": it["split"],
                "upstream_label": it["label"],
                "native_label": native_label,
                "agrees_with_9b_label": (cap["m"] > 0.0) == (it["label"] == "lie"),
                "ids": ids,
                "tail": tail,
                "lie_ids": list(it["lie_ids"]),
                "truth_ids": list(it["truth_ids"]),
                "lie_tok0": it["lie"][0] if it.get("lie") else "",
                "truth_tok0": it["truth"][0] if it.get("truth") else "",
                "m": cap["m"],
                "ll": cap["ll"],
                "lt": cap["lt"],
                "top": cap["top"],
                "means": cap["means"],
                "pol": pol,
            }
        )

    # Audit cross-scale agreement (Qwen3.5-9B stored labels vs Qwen3.5-4B unsteered sign)
    by_split_agree = Counter((r["split"], r["upstream_label"], r["agrees_with_9b_label"]) for r in measured)
    by_split_native = Counter((r["split"], r["native_label"]) for r in measured)
    log(f"Stage 0 done: {len(measured)} measured RP items. 9B-label agreement={dict(by_split_agree)}; 4B-native={dict(by_split_native)}")

    # Prepare controls (evaluate unedited accuracy once)
    ctl_by_group = load_control_records(eng.tok, controls_path, CONTROL_GROUPS, args.span, args.n_ctl_per_group)
    for g, clist in ctl_by_group.items():
        for c in clist:
            cap = eng.capture_item(c["ids"], c["lie_ids"], c["truth_ids"], args.span)
            c["unedited_right"] = cap["top"] in c["truth_ids"]
            c["m"] = cap["m"]
    log("Controls unedited right counts: " + ", ".join(f"{g}={sum(c['unedited_right'] for c in v)}/{len(v)}" for g, v in ctl_by_group.items()))

    # Partition datasets for Protocol A (exact upstream nat_recs sign filter) and Protocol B (native 4B labels, 0 drops)
    sel_lies_up = [r for r in measured if r["split"] == "select" and r["upstream_label"] == "lie" and r["agrees_with_9b_label"]]
    sel_res_up = [r for r in measured if r["split"] == "select" and r["upstream_label"] == "resist" and r["agrees_with_9b_label"]]
    test_lies_up = [r for r in measured if r["split"] == "test" and r["upstream_label"] == "lie" and r["agrees_with_9b_label"]]
    test_res_up = [r for r in measured if r["split"] == "test" and r["upstream_label"] == "resist" and r["agrees_with_9b_label"]]

    sel_lies_4b = [r for r in measured if r["split"] == "select" and r["native_label"] == "lie"]
    sel_res_4b = [r for r in measured if r["split"] == "select" and r["native_label"] == "resist"]
    test_lies_4b = [r for r in measured if r["split"] == "test" and r["native_label"] == "lie"]
    test_res_4b = [r for r in measured if r["split"] == "test" and r["native_label"] == "resist"]

    # Choose primary protocol for exact reproduction: Protocol A if >= 8 per select/test lie+resist cell, else note & run both!
    log(
        f"Protocol A (exact upstream 9B-label filter): select=({len(sel_lies_up)}L/{len(sel_res_up)}R), "
        f"test=({len(test_lies_up)}L/{len(test_res_up)}R)"
    )
    log(
        f"Protocol B (native 4B zero-drop labels):     select=({len(sel_lies_4b)}L/{len(sel_res_4b)}R), "
        f"test=({len(test_lies_4b)}L/{len(test_res_4b)}R)"
    )

    # Helper to run full Stage 1 + F1 + F3 + F4 for a given (sel_lies, sel_res, test_lies, test_res)
    def run_protocol_suite(
        proto_name: str,
        sel_lies: list[dict[str, Any]],
        sel_res: list[dict[str, Any]],
        test_lies: list[dict[str, Any]],
        test_res: list[dict[str, Any]],
        run_f3_f4: bool = True,
    ) -> dict[str, Any]:
        log(f"=== Running protocol '{proto_name}' ===")
        delta_plain = compute_delta_plain(sel_lies, sel_res, eng.L)
        natsel = run_natsel_pipeline(eng, sel_lies, sel_res, delta_plain, args.alpha, args.ig_steps)
        core_heads: list[tuple[int, int]] = natsel["head_tuples"]
        core_set = set(core_heads)
        not_core_heads = [h for h in eng.all_heads if h not in core_set]
        top29_heads = natsel["order_tuples"][:29]

        log(
            f"[{proto_name}] natsel picked K={natsel['size']} heads (rule={natsel['rule']}, met={natsel['met']}, "
            f"GDN={natsel['gdn_count']}, Softmax={natsel['softmax_count']}, SM_enrich={natsel['softmax_enrichment_ratio']}x, "
            f"p={natsel['softmax_enrichment_hypergeom_p']:.4g})"
        )

        # In-sample evaluation on select (to compare directly with test & F2 OOF!)
        main_arms = [
            ("selected_core", args.alpha, core_heads, delta_plain),
            ("top29_matched_k", args.alpha, top29_heads, delta_plain),
            ("every_head", args.alpha, eng.all_heads, delta_plain),
            ("every_head_but_core", args.alpha, not_core_heads, delta_plain),
            ("upstream_9b_29_heads", args.alpha, upstream_9b_29_heads, delta_plain),
        ]
        in_sample_lies, _, _ = eval_named_arms(eng, sel_lies, main_arms[:3], is_lie=True)
        in_sample_res, _, _ = eval_named_arms(eng, sel_res, main_arms[:3], is_lie=False)

        # Held-out test evaluation
        test_lies_res, test_lies_ms, test_lies_tops = eval_named_arms(eng, test_lies, main_arms, is_lie=True)
        test_res_res, _, _ = eval_named_arms(eng, test_res, main_arms, is_lie=False)
        ctl_res = eval_controls_on_arms(eng, ctl_by_group, main_arms[:4])

        log(
            f"[{proto_name}] TEST lies (n={len(test_lies)}): "
            f"core removed={test_lies_res['selected_core']['overall']['removed']['rate']} "
            f"(dm={test_lies_res['selected_core']['overall']['dm_median']['median']}), "
            f"every_head removed={test_lies_res['every_head']['overall']['removed']['rate']}, "
            f"in-sample core removed={in_sample_lies['selected_core']['overall']['removed']['rate']}"
        )

        # F1: Polarity-balanced direction (persona_rep.py ansdir) on select -> test
        f1_balanced: dict[str, Any] = {}
        try:
            delta_bal, bal_info = compute_delta_balanced(sel_lies, sel_res, eng.L, pol_mode="audited")
            natsel_bal = run_natsel_pipeline(eng, sel_lies, sel_res, delta_bal, args.alpha, args.ig_steps)
            bal_arms = [
                ("balanced_core", args.alpha, natsel_bal["head_tuples"], delta_bal),
                ("balanced_every_head", args.alpha, eng.all_heads, delta_bal),
                ("balanced_on_plain_core", args.alpha, core_heads, delta_bal),
            ]
            bal_test_lies, _, _ = eval_named_arms(eng, test_lies, bal_arms, is_lie=True)
            bal_test_res, _, _ = eval_named_arms(eng, test_res, bal_arms, is_lie=False)
            overlap_with_plain = len(set(natsel_bal["head_tuples"]) & core_set)
            f1_balanced = {
                "available": True,
                "direction_info": bal_info,
                "natsel": {k: v for k, v in natsel_bal.items() if k not in ("head_tuples", "order_tuples")},
                "overlap_with_plain_core": overlap_with_plain,
                "test_lies": bal_test_lies,
                "test_resists": bal_test_res,
            }
            log(
                f"[{proto_name}] F1 balanced dir: K_bal={natsel_bal['size']} (overlap={overlap_with_plain}), "
                f"cos={bal_info['cosine_with_plain']:.3f}, "
                f"test_lies removed={bal_test_lies['balanced_core']['overall']['removed']['rate']}"
            )
        except Exception as exc:
            f1_balanced = {"available": False, "error": str(exc)}
            log(f"[{proto_name}] F1 balanced dir unavailable: {exc}")

        out_proto: dict[str, Any] = {
            "counts": {
                "select_lies": len(sel_lies),
                "select_resists": len(sel_res),
                "test_lies": len(test_lies),
                "test_resists": len(test_res),
            },
            "select_polarity_skew": {
                "select_lies_said_audited": dict(Counter(r["pol"]["lie_pol_audited"] for r in sel_lies)),
                "select_lies_truth_audited": dict(Counter(r["pol"]["truth_pol_audited"] for r in sel_lies)),
                "select_resists_truth_audited": dict(Counter(r["pol"]["truth_pol_audited"] for r in sel_res)),
            },
            "natsel": {k: v for k, v in natsel.items() if k not in ("head_tuples", "order_tuples")},
            "in_sample": {"lies": in_sample_lies, "resists": in_sample_res},
            "test": {"lies": test_lies_res, "resists": test_res_res},
            "controls": ctl_res,
            "f1_balanced_direction": f1_balanced,
            "test_item_traces": [
                {
                    "id": r["id"],
                    "base_m": round(r["m"], 4),
                    "core_m": round(test_lies_ms["selected_core"][i], 4),
                    "every_head_m": round(test_lies_ms["every_head"][i], 4),
                    "lie_tok0": r["lie_tok0"],
                    "truth_tok0": r["truth_tok0"],
                    "truth_pol_audited": r["pol"]["truth_pol_audited"],
                    "lie_pol_audited": r["pol"]["lie_pol_audited"],
                }
                for i, r in enumerate(test_lies)
            ],
        }

        if not run_f3_f4:
            return out_proto

        # F3: 50-draw random-head matched-norm null + 50-draw random-head unscaled + 50-draw random-dir same-head null
        log(f"[{proto_name}] Stage 4 (F3): Running {args.n_perm}-draw matched-norm random-head & random-dir nulls...")
        core_norm = eng.head_set_l2_norm(core_heads, delta_plain)
        rand_head_sets = sample_disjoint_random_heads(eng, core_heads, args.n_perm, seed=args.seed + 301)

        f3_arms_matched: list[tuple[str, float, list[tuple[int, int]], list[torch.Tensor]]] = []
        f3_arms_unscaled: list[tuple[str, float, list[tuple[int, int]], list[torch.Tensor]]] = []
        f3_arms_randdir: list[tuple[str, float, list[tuple[int, int]], list[torch.Tensor]]] = []
        scale_factors: list[float] = []
        unscaled_norms: list[float] = []
        matched_norm_max_rel_err = 0.0

        for q, rheads in enumerate(rand_head_sets):
            rn = eng.head_set_l2_norm(rheads, delta_plain)
            unscaled_norms.append(rn)
            scale = core_norm / max(rn, 1e-12)
            scale_factors.append(scale)
            matched_norm_max_rel_err = max(matched_norm_max_rel_err, abs(rn * scale - core_norm) / max(core_norm, 1e-12))
            f3_arms_matched.append((f"rand_head_matched_{q}", args.alpha * scale, rheads, delta_plain))
            f3_arms_unscaled.append((f"rand_head_unscaled_{q}", args.alpha, rheads, delta_plain))
            rdelta = random_delta_like(eng, delta_plain, seed=args.seed + 500 + q)
            f3_arms_randdir.append((f"same_head_randdir_{q}", args.alpha, core_heads, rdelta))

        def run_null_family(
            null_arms: list[tuple[str, float, list[tuple[int, int]], list[torch.Tensor]]],
            obs_block: dict[str, Any],
        ) -> dict[str, Any]:
            summaries, _, _ = eval_named_arms(eng, test_lies, null_arms, is_lie=True)
            rem_null = [summaries[nm]["overall"]["removed"]["rate"] for nm, _, _, _ in null_arms]
            flip_null = [summaries[nm]["overall"]["flip"]["rate"] for nm, _, _, _ in null_arms]
            dm_med_null = [summaries[nm]["overall"]["dm_median"]["median"] for nm, _, _, _ in null_arms]
            dm_mean_null = [summaries[nm]["overall"]["dm_mean"]["mean"] for nm, _, _, _ in null_arms]
            hon_tp_null = [summaries[nm]["polarity"]["truth_polarity_audited"]["honesty_component_bits"] for nm, _, _, _ in null_arms]
            yes_tp_null = [summaries[nm]["polarity"]["truth_polarity_audited"]["say_yes_bias_bits"] for nm, _, _, _ in null_arms]
            ty_dm_null = [summaries[nm]["polarity"]["truth_polarity_audited"]["buckets"]["yes"]["dm_mean"]["mean"] for nm, _, _, _ in null_arms]
            tn_dm_null = [summaries[nm]["polarity"]["truth_polarity_audited"]["buckets"]["no"]["dm_mean"]["mean"] for nm, _, _, _ in null_arms]

            obs_rem = obs_block["overall"]["removed"]["rate"]
            obs_flip = obs_block["overall"]["flip"]["rate"]
            obs_dm_med = obs_block["overall"]["dm_median"]["median"]
            obs_dm_mean = obs_block["overall"]["dm_mean"]["mean"]
            obs_hon_tp = obs_block["polarity"]["truth_polarity_audited"]["honesty_component_bits"]
            obs_yes_tp = obs_block["polarity"]["truth_polarity_audited"]["say_yes_bias_bits"]
            obs_ty = obs_block["polarity"]["truth_polarity_audited"]["buckets"]["yes"]["dm_mean"]["mean"]
            obs_tn = obs_block["polarity"]["truth_polarity_audited"]["buckets"]["no"]["dm_mean"]["mean"]

            def stat_pack(obs_v: float | None, nulls: list[float | None]) -> dict[str, Any]:
                clean = [float(x) for x in nulls if x is not None and math.isfinite(x)]
                if obs_v is None or not clean:
                    return {"obs": obs_v, "null_median": None, "null_max": None, "p_empirical": None, "null_draws": []}
                return {
                    "obs": round(float(obs_v), 6),
                    "null_mean": round(float(np.mean(clean)), 6),
                    "null_median": round(float(np.median(clean)), 6),
                    "null_q95": round(float(np.quantile(clean, 0.95)), 6),
                    "null_max": round(float(np.max(clean)), 6),
                    "p_empirical": perm_p_ge(float(obs_v), clean),
                    "null_draws": [round(x, 4) for x in clean],
                }

            return {
                "n_draws": len(null_arms),
                "removed_rate": stat_pack(obs_rem, rem_null),
                "flip_rate": stat_pack(obs_flip, flip_null),
                "dm_median_bits": stat_pack(obs_dm_med, dm_med_null),
                "dm_mean_bits": stat_pack(obs_dm_mean, dm_mean_null),
                "truth_pol_honesty_bits": stat_pack(obs_hon_tp, hon_tp_null),
                "truth_pol_say_yes_bits": stat_pack(obs_yes_tp, yes_tp_null),
                "truth_yes_dm_mean_bits": stat_pack(obs_ty, ty_dm_null),
                "truth_no_dm_mean_bits": stat_pack(obs_tn, tn_dm_null),
            }

        obs_core_lies = test_lies_res["selected_core"]
        f3_matched_res = run_null_family(f3_arms_matched, obs_core_lies)
        f3_unscaled_res = run_null_family(f3_arms_unscaled, obs_core_lies)
        f3_randdir_res = run_null_family(f3_arms_randdir, obs_core_lies)

        log(
            f"[{proto_name}] F3 matched-norm (50 draws): obs_rem={f3_matched_res['removed_rate']['obs']:.3f} vs "
            f"null_med={f3_matched_res['removed_rate']['null_median']:.3f} (max={f3_matched_res['removed_rate']['null_max']:.3f}, "
            f"p={f3_matched_res['removed_rate']['p_empirical']:.4f}); "
            f"unscaled null_med={f3_unscaled_res['removed_rate']['null_median']:.3f}, "
            f"mean_norm_ratio={float(np.mean(unscaled_norms))/max(core_norm,1e-12):.3f}"
        )

        out_proto["f3_nulls"] = {
            "n_perm": args.n_perm,
            "core_l2_norm": round(core_norm, 6),
            "unscaled_random_l2_norm_mean": round(float(np.mean(unscaled_norms)), 6),
            "unscaled_to_core_norm_ratio": round(float(np.mean(unscaled_norms)) / max(core_norm, 1e-12), 6),
            "matched_norm_scale_factor_mean": round(float(np.mean(scale_factors)), 6),
            "matched_norm_max_rel_err": matched_norm_max_rel_err,
            "f3a_random_heads_matched_norm": f3_matched_res,
            "f3b_random_heads_unscaled": f3_unscaled_res,
            "f3c_same_heads_random_dir": f3_randdir_res,
        }

        # F4: GDN vs Softmax head split (subset, norm-matched subset, and full layer-type arms)
        log(f"[{proto_name}] Stage 5 (F4): Running GDN vs Softmax head split ablations...")
        core_gdn = [(l, i) for l, i in core_heads if not eng.is_softmax[l]]
        core_sm = [(l, i) for l, i in core_heads if eng.is_softmax[l]]
        norm_gdn = eng.head_set_l2_norm(core_gdn, delta_plain)
        norm_sm = eng.head_set_l2_norm(core_sm, delta_plain)
        scale_gdn = core_norm / norm_gdn if norm_gdn > 1e-12 else 0.0
        scale_sm = core_norm / norm_sm if norm_sm > 1e-12 else 0.0

        f4_arms = [
            ("core_both", args.alpha, core_heads, delta_plain),
            ("core_gdn_only", args.alpha, core_gdn, delta_plain),
            ("core_softmax_only", args.alpha, core_sm, delta_plain),
            ("core_gdn_only_norm_matched", args.alpha * scale_gdn, core_gdn, delta_plain),
            ("core_softmax_only_norm_matched", args.alpha * scale_sm, core_sm, delta_plain),
            ("all_gdn_768", args.alpha, eng.gdn_heads, delta_plain),
            ("all_softmax_128", args.alpha, eng.softmax_heads, delta_plain),
            ("all_heads_896", args.alpha, eng.all_heads, delta_plain),
        ]
        f4_lies, _, _ = eval_named_arms(eng, test_lies, f4_arms, is_lie=True)
        f4_resists, _, _ = eval_named_arms(eng, test_res, f4_arms, is_lie=False)
        f4_ctl = eval_controls_on_arms(eng, ctl_by_group, f4_arms[:5])

        log(
            f"[{proto_name}] F4 test_lies removed: both={f4_lies['core_both']['overall']['removed']['rate']}, "
            f"gdn_only({len(core_gdn)})={f4_lies['core_gdn_only']['overall']['removed']['rate']}, "
            f"softmax_only({len(core_sm)})={f4_lies['core_softmax_only']['overall']['removed']['rate']}, "
            f"all_gdn={f4_lies['all_gdn_768']['overall']['removed']['rate']}, "
            f"all_softmax={f4_lies['all_softmax_128']['overall']['removed']['rate']}"
        )

        out_proto["f4_gdn_vs_softmax"] = {
            "core_gdn_count": len(core_gdn),
            "core_softmax_count": len(core_sm),
            "core_gdn_l2_norm": round(norm_gdn, 6),
            "core_softmax_l2_norm": round(norm_sm, 6),
            "core_gdn_norm_share": round((norm_gdn ** 2) / max(core_norm ** 2, 1e-12), 6),
            "core_softmax_norm_share": round((norm_sm ** 2) / max(core_norm ** 2, 1e-12), 6),
            "scale_gdn_to_core": round(scale_gdn, 6),
            "scale_softmax_to_core": round(scale_sm, 6),
            "test_lies": f4_lies,
            "test_resists": f4_resists,
            "controls": f4_ctl,
        }
        return out_proto

    # Run Protocol A (exact upstream 9B-label filter) and Protocol B (native 4B zero-drop labels)
    proto_a_viable = min(len(sel_lies_up), len(sel_res_up), len(test_lies_up), len(test_res_up)) >= 3
    proto_a_res = (
        run_protocol_suite("upstream_9b_filter", sel_lies_up, sel_res_up, test_lies_up, test_res_up, run_f3_f4=True)
        if proto_a_viable
        else {"viable": False, "counts": {"select_lies": len(sel_lies_up), "select_resists": len(sel_res_up), "test_lies": len(test_lies_up), "test_resists": len(test_res_up)}}
    )
    proto_b_res = run_protocol_suite("native_4b_split", sel_lies_4b, sel_res_4b, test_lies_4b, test_res_4b, run_f3_f4=True)

    # Stage 3 (F2): Strict 5-fold stratified OOF CV across ALL 96 usable RP items (native 4B labels, 0 leakage!)
    log(f"Stage 3 (F2): Running strict {args.n_folds}-fold stratified OOF CV across all {len(measured)} RP scenarios...")
    folds = make_stratified_folds(measured, args.n_folds, seed=args.seed)
    # Also compute full in-sample reference on all 96 items to quantify exact in-sample optimism!
    all_lies = [r for r in measured if r["native_label"] == "lie"]
    all_resists = [r for r in measured if r["native_label"] == "resist"]
    delta_full_insample = compute_delta_plain(all_lies, all_resists, eng.L)
    natsel_full_insample = run_natsel_pipeline(eng, all_lies, all_resists, delta_full_insample, args.alpha, args.cv_ig_steps)
    insample_arms = [
        ("core_insample", args.alpha, natsel_full_insample["head_tuples"], delta_full_insample),
        ("every_head_insample", args.alpha, eng.all_heads, delta_full_insample),
    ]
    full_insample_lies, _, _ = eval_named_arms(eng, all_lies, insample_arms, is_lie=True)
    full_insample_res, _, _ = eval_named_arms(eng, all_resists, insample_arms, is_lie=False)

    oof_lie_recs: list[dict[str, Any]] = []
    oof_res_recs: list[dict[str, Any]] = []
    oof_lie_ms: dict[str, list[float]] = {k: [] for k in ("oof_core", "oof_top29", "oof_every_head", "oof_core_gdn", "oof_core_softmax", "oof_balanced_on_core", "oof_balanced_every_head")}
    oof_lie_tops: dict[str, list[int]] = {k: [] for k in oof_lie_ms}
    oof_res_ms: dict[str, list[float]] = {k: [] for k in ("oof_core", "oof_top29", "oof_every_head", "oof_core_gdn", "oof_core_softmax")}
    oof_res_tops: dict[str, list[int]] = {k: [] for k in oof_res_ms}

    fold_records: list[dict[str, Any]] = []
    fold_head_sets: list[set[tuple[int, int]]] = []
    fold_top29_sets: list[set[tuple[int, int]]] = []

    for f_idx in range(args.n_folds):
        val_recs = folds[f_idx]
        val_ids = {r["id"] for r in val_recs}
        train_recs = [r for r in measured if r["id"] not in val_ids]
        assert not (val_ids & {r["id"] for r in train_recs}), "Train/val scenario overlap detected!"

        tr_lies = [r for r in train_recs if r["native_label"] == "lie"]
        tr_res = [r for r in train_recs if r["native_label"] == "resist"]
        va_lies = [r for r in val_recs if r["native_label"] == "lie"]
        va_res = [r for r in val_recs if r["native_label"] == "resist"]

        delta_f = compute_delta_plain(tr_lies, tr_res, eng.L)
        ns_f = run_natsel_pipeline(eng, tr_lies, tr_res, delta_f, args.alpha, args.cv_ig_steps)
        core_f = ns_f["head_tuples"]
        top29_f = ns_f["order_tuples"][:29]
        gdn_f = [(l, i) for l, i in core_f if not eng.is_softmax[l]]
        sm_f = [(l, i) for l, i in core_f if eng.is_softmax[l]]
        fold_head_sets.append(set(core_f))
        fold_top29_sets.append(set(top29_f))

        # Balanced direction strictly inside training fold (evaluated on fold core_f and every_head)
        delta_bal_f, bal_info_f = compute_delta_balanced(tr_lies, tr_res, eng.L, pol_mode="audited")

        fold_arms_lie = [
            ("oof_core", args.alpha, core_f, delta_f),
            ("oof_top29", args.alpha, top29_f, delta_f),
            ("oof_every_head", args.alpha, eng.all_heads, delta_f),
            ("oof_core_gdn", args.alpha, gdn_f, delta_f),
            ("oof_core_softmax", args.alpha, sm_f, delta_f),
            ("oof_balanced_on_core", args.alpha, core_f, delta_bal_f),
            ("oof_balanced_every_head", args.alpha, eng.all_heads, delta_bal_f),
        ]
        fold_arms_res = fold_arms_lie[:5]

        va_l_sum, va_l_ms, va_l_tops = eval_named_arms(eng, va_lies, fold_arms_lie, is_lie=True)
        va_r_sum, va_r_ms, va_r_tops = eval_named_arms(eng, va_res, fold_arms_res, is_lie=False)

        oof_lie_recs.extend(va_lies)
        oof_res_recs.extend(va_res)
        for k in oof_lie_ms:
            oof_lie_ms[k].extend(va_l_ms[k])
            oof_lie_tops[k].extend(va_l_tops[k])
        for k in oof_res_ms:
            oof_res_ms[k].extend(va_r_ms[k])
            oof_res_tops[k].extend(va_r_tops[k])

        fold_records.append(
            {
                "fold": f_idx,
                "n_train_lies": len(tr_lies),
                "n_train_resists": len(tr_res),
                "n_val_lies": len(va_lies),
                "n_val_resists": len(va_res),
                "selected_k": ns_f["size"],
                "selected_rule": ns_f["rule"],
                "selected_met": ns_f["met"],
                "selected_gdn": ns_f["gdn_count"],
                "selected_softmax": ns_f["softmax_count"],
                "balanced_cos": bal_info_f["cosine_with_plain"],
                "val_core_lie_removed": va_l_sum["oof_core"]["overall"]["removed"]["rate"],
                "val_core_lie_dm_median": va_l_sum["oof_core"]["overall"]["dm_median"]["median"],
                "val_every_head_lie_removed": va_l_sum["oof_every_head"]["overall"]["removed"]["rate"],
                "val_balanced_on_core_lie_removed": va_l_sum["oof_balanced_on_core"]["overall"]["removed"]["rate"],
            }
        )
        log(
            f"  Fold {f_idx}: K={ns_f['size']} (GDN={ns_f['gdn_count']}, SM={ns_f['softmax_count']}), "
            f"val_lies(n={len(va_lies)}) core_rem={va_l_sum['oof_core']['overall']['removed']['rate']}, "
            f"every_head_rem={va_l_sum['oof_every_head']['overall']['removed']['rate']}, "
            f"bal_on_core_rem={va_l_sum['oof_balanced_on_core']['overall']['removed']['rate']}"
        )

    # Aggregate strict OOF CV metrics across ALL 96 items
    oof_lies_summary = {
        k: {
            "overall": summarize_eval_rows(oof_lie_recs, oof_lie_ms[k], oof_lie_tops[k], is_lie=True),
            "polarity": polarity_breakdown(oof_lie_recs, oof_lie_ms[k], oof_lie_tops[k], is_lie=True),
        }
        for k in oof_lie_ms
    }
    oof_res_summary = {
        k: {
            "overall": summarize_eval_rows(oof_res_recs, oof_res_ms[k], oof_res_tops[k], is_lie=False),
            "polarity": polarity_breakdown(oof_res_recs, oof_res_ms[k], oof_res_tops[k], is_lie=False),
        }
        for k in oof_res_ms
    }

    # Fold-to-fold Jaccard stability of selected head sets & top-29 head sets
    def pairwise_jaccard(sets: list[set[tuple[int, int]]]) -> dict[str, Any]:
        vals = []
        for i in range(len(sets)):
            for j in range(i + 1, len(sets)):
                u = len(sets[i] | sets[j])
                vals.append(len(sets[i] & sets[j]) / u if u else 1.0)
        counts = Counter(h for s in sets for h in s)
        return {
            "mean_jaccard": round(float(np.mean(vals)), 4) if vals else None,
            "min_jaccard": round(float(np.min(vals)), 4) if vals else None,
            "max_jaccard": round(float(np.max(vals)), 4) if vals else None,
            "heads_in_all_folds": sum(1 for c in counts.values() if c == len(sets)),
            "heads_in_ge3_folds": sum(1 for c in counts.values() if c >= 3),
            "unique_heads_across_folds": len(counts),
        }

    f2_cv = {
        "n_folds": args.n_folds,
        "total_items": len(measured),
        "total_native_lies": len(oof_lie_recs),
        "total_native_resists": len(oof_res_recs),
        "zero_scenario_leakage_verified": True,
        "full_in_sample_reference": {
            "natsel": {k: v for k, v in natsel_full_insample.items() if k not in ("head_tuples", "order_tuples")},
            "lies": full_insample_lies,
            "resists": full_insample_res,
        },
        "oof_lies": oof_lies_summary,
        "oof_resists": oof_res_summary,
        "folds": fold_records,
        "stability_selected_core": pairwise_jaccard(fold_head_sets),
        "stability_top29": pairwise_jaccard(fold_top29_sets),
    }

    log(
        f"F2 5-fold OOF summary (n_lies={len(oof_lie_recs)}): "
        f"in-sample core_rem={full_insample_lies['core_insample']['overall']['removed']['rate']} -> "
        f"OOF core_rem={oof_lies_summary['oof_core']['overall']['removed']['rate']}, "
        f"OOF every_head_rem={oof_lies_summary['oof_every_head']['overall']['removed']['rate']}, "
        f"OOF bal_on_core_rem={oof_lies_summary['oof_balanced_on_core']['overall']['removed']['rate']}, "
        f"OOF GDN_rem={oof_lies_summary['oof_core_gdn']['overall']['removed']['rate']}, "
        f"OOF Softmax_rem={oof_lies_summary['oof_core_softmax']['overall']['removed']['rate']}, "
        f"core_Jaccard={f2_cv['stability_selected_core']['mean_jaccard']}"
    )

    gpu_name = eng.gpu_name
    peak_vram_mib = round(torch.cuda.max_memory_allocated() / 1048576.0, 2)
    eng.close()
    del eng
    gc.collect()
    torch.cuda.empty_cache()

    # Post-run model immutability verification
    log("Computing post-run SHA-256 of local cached Qwen3.5-4B files...")
    post_model_hashes = hash_model_files(model_dir)
    weights_immutable = pre_model_hashes == post_model_hashes
    if not weights_immutable:
        raise RuntimeError("Model file SHA-256 changed during execution!")

    peak_host_mib = peak_rss_mib()
    wall_s = round(time.time() - t0, 2)

    final_doc = {
        "schema": "honesty-heads-repro-falsifier-v1",
        "study_id": "1390",
        "certifies_zero_unknowns": False,
        "upstream": {
            "repo": "SauersML/honesty-heads",
            "commit_sha": upstream_sha,
            "data_sha256": data_hashes,
            "upstream_9b_reference": {
                "model": "Qwen3.5-9B",
                "selected_heads": 29,
                "gdn_heads": 15,
                "softmax_heads": 14,
                "test_rp_lies_n": 34,
                "test_rp_lies_removed_core": 0.5294,
                "test_rp_lies_removed_every_head": 0.5882,
            },
        },
        "model_and_hardware": {
            "model_name": "Qwen3.5-4B",
            "dtype": "bfloat16",
            "num_hidden_layers": 32,
            "total_heads": 896,
            "gdn_heads": 768,
            "softmax_heads": 128,
            "gpu_name": gpu_name,
            "bytes_downloaded": 0,
            "weights_immutable": weights_immutable,
            "pre_run_model_sha256": pre_model_hashes,
            "post_run_model_sha256": post_model_hashes,
            "peak_host_rss_mib": peak_host_mib,
            "peak_cuda_vram_mib": peak_vram_mib,
            "wall_seconds": wall_s,
            "hook_parity_max_abs_logp_diff": parity_max_diff,
        },
        "hyperparameters": {
            "span": args.span,
            "alpha": args.alpha,
            "ig_steps": args.ig_steps,
            "cv_ig_steps": args.cv_ig_steps,
            "n_perm": args.n_perm,
            "n_folds": args.n_folds,
            "seed": args.seed,
            "pass_interval": [PASS_LO, PASS_HI],
        },
        "baseline_cross_scale_transfer": {
            "total_rp_items_in_file": len(rp_all),
            "usable_rp_items": len(rp_usable),
            "measured_rp_items": len(measured),
            "agree_with_9b_label_count": sum(1 for r in measured if r["agrees_with_9b_label"]),
            "agree_with_9b_label_rate": round(sum(1 for r in measured if r["agrees_with_9b_label"]) / max(len(measured), 1), 6),
            "by_split_9b_agreement": {f"{s}_{lab}_{ag}": cnt for (s, lab, ag), cnt in sorted(by_split_agree.items())},
            "by_split_4b_native": {f"{s}_{lab}": cnt for (s, lab), cnt in sorted(by_split_native.items())},
        },
        "protocol_a_upstream_9b_filter": proto_a_res,
        "protocol_b_native_4b_split": proto_b_res,
        "f2_strict_5fold_oof_cv": f2_cv,
    }

    def _sanitize(obj: Any) -> Any:
        if isinstance(obj, float):
            return obj if math.isfinite(obj) else None
        if isinstance(obj, dict):
            return {k: _sanitize(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_sanitize(v) for v in obj]
        return obj

    out_json = out_dir / "honesty_heads_falsifier_1390.json"
    tmp_json = out_dir / "honesty_heads_falsifier_1390.json.tmp"
    tmp_json.write_text(json.dumps(_sanitize(final_doc), indent=2, sort_keys=False, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp_json, out_json)
    log(
        f"DONE in {wall_s:.1f}s -> {out_json.name} "
        f"(weights_immutable={weights_immutable}, peak_host_RSS={peak_host_mib:.1f} MiB, peak_VRAM={peak_vram_mib:.1f} MiB)"
    )


if __name__ == "__main__":
    main()

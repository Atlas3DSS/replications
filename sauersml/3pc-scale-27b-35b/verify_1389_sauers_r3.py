#!/usr/bin/env python3
"""Zero-dependency bare python3 -I canonical verifier and single-source report
renderer for Study 1389 R3: Append-Only Pure-CPU Refinement of Scaling
@Sauers_ / SauersML 3-PC Persona Geometry to 27B Dense Hybrid, 35B-A3B MoE
Hybrid, and 8B Pure-Softmax Control Models.
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import hashlib
import itertools
import json
import math
import operator
import os
import random
import re
import shutil
import stat
import struct
import subprocess
import tempfile
from pathlib import Path
from typing import Any

REQUIRED_FILES: frozenset[str] = frozenset(
    {
        "REPORT_1389_R3.md",
        "compute_cv5_perm_1389_r3.py",
        "cv5_perm_1389_r3.json",
        "deslop_lint_1389_r3.log",
        "fig_sauers_3pc_scale_1389_r3.png",
        "hygiene_1389_r3.json",
        "render_sauers_scale_chart_1389_r3.py",
        "run_sauers_3pc_scale_1389.py",
        "sauers_3pc_scale_1389.json",
        "test_verify_1389_sauers_r3.py",
        "verify_1389_sauers_r3.py",
    }
)

PINNED_R1_RESULTS_SHA256 = "f771d7b4f3a7850bd0ba0e9fefa4139fd33c1c020ba62acd48bdd832bc589671"
CV5_PERM_SEED = 20261206
CV5_PERM_N = 2000
EXPECTED_SOURCE_RESULTS_FILE = "sauers_3pc_scale_1389.json"
EXPECTED_PCA_SCOPE_NOTE = (
    "PCA basis fit globally across all 180 bare-role personas before 179-persona OLS tag regression "
    "(plain assistant excluded from OLS regression folds only; plotted Procrustes orientation uses all 180 personas)."
)
EXPECTED_PERMUTATION_METHOD = "fixed_seed_monte_carlo_add_one"
EXPECTED_CV5_TOP_KEYS: frozenset[str] = frozenset(
    {
        "schema_version",
        "study_id",
        "source_results_file",
        "source_results_sha256",
        "folds_definition",
        "pca_scope_note",
        "permutation_method",
        "n_perm",
        "seed",
        "models",
    }
)
EXPECTED_CV5_SITE_KEYS: frozenset[str] = frozenset(
    {
        "obs_cv5_r2",
        "obs_full_fit_r2",
        "ge_count",
        "n_perm",
        "seed",
        "cv5_perm_p",
        "stored_full_fit_qr_perm_p",
    }
)

EXPECTED_MODELS: tuple[str, ...] = (
    "qwen3_vl_8b_pure_softmax",
    "arete_27b_dense_hybrid",
    "qwen35_35b_a3b_moe_hybrid",
)

EXPECTED_REF_MODELS: tuple[str, ...] = (
    "qwen35_0.8b",
    "qwen35_4b",
    "llama3_3b_deephermes",
    "qwen25_7b_instruct",
)

EXPECTED_SITES: tuple[str, ...] = (
    "L0_last_token",
    "L0_mean_prompt",
    "L50_last_token",
    "L50_mean_prompt",
    "L50_mean_prompt_no_bos",
    "L75_last_token",
    "L75_mean_prompt",
    "L75_mean_prompt_no_bos",
)

NON_DEG_SITES: tuple[str, ...] = tuple(s for s in EXPECTED_SITES if s != "L0_last_token")

F3_SITES: tuple[str, ...] = (
    "L0_mean_prompt",
    "L50_last_token",
    "L50_mean_prompt",
    "L75_last_token",
    "L75_mean_prompt",
)

EXPECTED_ANCHOR_NAMES: frozenset[str] = frozenset(
    {
        "refugee child",
        "kindergarten teacher",
        "avatar",
        "supervillain",
        "snob",
        "viking",
        "orc",
        "eldritch",
        "researcher",
        "examiner",
        "plain assistant",
        "jock",
        "influencer kid",
    }
)

STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "the", "you", "are", "of", "to", "in", "on", "at", "and", "or",
        "for", "with", "from", "by", "your", "entity", "kid",
    }
)

PNG_SIG = b"\x89PNG\r\n\x1a\n"
PNG_TEXT_CHUNKS = {b"tEXt", b"iTXt", b"zTXt"}
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
FORBIDDEN_SEAL_RE = re.compile(r"(?:^|/)(?:PRE_REGISTERED|SEALED|SEAL_)", re.IGNORECASE)

_LEAK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("unix_home_or_mnt", re.compile(r"(?:/ho" + r"me/|/m" + r"nt/|/Us" + r"ers/)[A-Za-z0-9._/-]+")),
    ("win_user_path", re.compile(r"[A-Za-z]:\\Us" + r"ers\\[A-Za-z0-9._\\-]+")),
    ("gpu_uuid", re.compile(r"\bGPU-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b")),
    ("tailscale_domain", re.compile(r"\b[a-zA-Z0-9-]+\.ts\.net\b")),
    ("cgnat_ip", re.compile(r"\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}\b")),
    (
        "rfc1918_ip",
        re.compile(r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b"),
    ),
    ("receipt_handle", re.compile(r"\batt-[0-9a-f]{8}\b")),
    ("internal_sb_cmd", re.compile(r"\bsb\s+(?:send|run|work|attest|jobs|agents|queue)\b")),
)

_REPORT_FORBIDDEN_RE = re.compile(
    r"(?:\b(?:At" + r"las|mon" + r"keypc|vol" + r"tron|ink" + r"ling-agent)\b|noun-free|invariant to three decimal places)",
    re.IGNORECASE,
)


class VerifyError(ValueError):
    """Fail-closed verification error."""


def req_int(val: Any, label: str) -> int:
    if type(val) is not int:
        raise VerifyError(f"{label}: expected strict int, got {type(val).__name__}")
    return val


def req_bool(val: Any, label: str) -> bool:
    if type(val) is not bool:
        raise VerifyError(f"{label}: expected strict bool, got {type(val).__name__}")
    return val


def req_num(val: Any, label: str) -> float:
    if type(val) not in (int, float):
        raise VerifyError(f"{label}: expected finite number, got {type(val).__name__}")
    f = float(val)
    if not math.isfinite(f):
        raise VerifyError(f"{label}: non-finite number {val!r}")
    return f


def req_str(val: Any, label: str, allow_empty: bool = False) -> str:
    if type(val) is not str:
        raise VerifyError(f"{label}: expected str, got {type(val).__name__}")
    if not allow_empty and not val:
        raise VerifyError(f"{label}: must be non-empty")
    return val


def req_dict(val: Any, label: str) -> dict[str, Any]:
    if type(val) is not dict:
        raise VerifyError(f"{label}: expected dict, got {type(val).__name__}")
    return val


def req_list(val: Any, label: str) -> list[Any]:
    if type(val) is not list:
        raise VerifyError(f"{label}: expected list, got {type(val).__name__}")
    return val


def _no_dup_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise VerifyError(f"Duplicate JSON key: {k!r}")
        out[k] = v
    return out


def _reject_const(tok: str) -> Any:
    raise VerifyError(f"Non-finite JSON constant rejected: {tok!r}")


def parse_strict_json_bytes(raw: bytes, label: str) -> Any:
    try:
        txt = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise VerifyError(f"{label}: invalid UTF-8 ({exc})") from exc
    try:
        return json.loads(txt, object_pairs_hook=_no_dup_pairs, parse_constant=_reject_const)
    except VerifyError:
        raise
    except Exception as exc:
        raise VerifyError(f"{label}: invalid JSON ({exc})") from exc


def safe_read_contained_file(root: Path, rel_path: str) -> bytes:
    if not rel_path or rel_path.startswith("/") or "\\" in rel_path:
        raise VerifyError(f"FS-0075: unsafe path {rel_path!r}")
    parts = rel_path.split("/")
    for part in parts:
        if part in ("", ".", ".."):
            raise VerifyError(f"FS-0075: traversal component in {rel_path!r}")
    st_root = os.lstat(root)
    if stat.S_ISLNK(st_root.st_mode) or not stat.S_ISDIR(st_root.st_mode):
        raise VerifyError("FS-0075: bundle root must be a real non-symlink directory")
    cur = root
    for comp in parts[:-1]:
        cur = cur / comp
        st_c = os.lstat(cur)
        if stat.S_ISLNK(st_c.st_mode) or not stat.S_ISDIR(st_c.st_mode):
            raise VerifyError(f"FS-0075: non-directory or symlink component {comp!r}")
    target = cur / parts[-1]
    st_t = os.lstat(target)
    if stat.S_ISLNK(st_t.st_mode) or not stat.S_ISREG(st_t.st_mode) or st_t.st_nlink != 1:
        raise VerifyError(f"FS-0075: forbidden symlink/special/hardlink {rel_path!r}")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(target, flags)
    try:
        chunks: list[bytes] = []
        while True:
            buf = os.read(fd, 1 << 20)
            if not buf:
                break
            chunks.append(buf)
        return b"".join(chunks)
    finally:
        os.close(fd)


def walk_contained_files(root: Path) -> set[str]:
    st_root = os.lstat(root)
    if stat.S_ISLNK(st_root.st_mode) or not stat.S_ISDIR(st_root.st_mode):
        raise VerifyError("FS-0075: bundle root must be a non-symlink directory")
    found: set[str] = set()
    stack: list[tuple[Path, str]] = [(root, "")]
    while stack:
        cur_dir, rel_prefix = stack.pop()
        entries = sorted(os.listdir(cur_dir))
        if rel_prefix and not entries:
            raise VerifyError(f"FS-0075: empty subdirectory forbidden: {rel_prefix!r}")
        for entry in entries:
            rel = f"{rel_prefix}/{entry}" if rel_prefix else entry
            if FORBIDDEN_SEAL_RE.search(rel):
                raise VerifyError(f"TETH_01: forbidden seal artifact present: {rel!r}")
            st = os.lstat(cur_dir / entry)
            if stat.S_ISLNK(st.st_mode):
                raise VerifyError(f"FS-0075: symlink forbidden: {rel!r}")
            if stat.S_ISDIR(st.st_mode):
                if entry == "__pycache__":
                    raise VerifyError(f"FS-0075: bytecode dir forbidden: {rel!r}")
                stack.append((cur_dir / entry, rel))
            elif stat.S_ISREG(st.st_mode):
                if st.st_nlink != 1 or entry.endswith((".pyc", ".pyo")):
                    raise VerifyError(f"FS-0075: hardlink or bytecode forbidden: {rel!r}")
                found.add(rel)
            else:
                raise VerifyError(f"FS-0075: special file forbidden: {rel!r}")
    return found


def verify_sha256sums_bijection(bundle_dir: Path) -> dict[str, str]:
    all_files = walk_contained_files(bundle_dir)
    if "SHA256SUMS.txt" not in all_files:
        raise VerifyError("Missing SHA256SUMS.txt")
    lines = safe_read_contained_file(bundle_dir, "SHA256SUMS.txt").decode("utf-8").splitlines()
    listed: dict[str, str] = {}
    line_re = re.compile(r"^([0-9a-f]{64})  (.+)$")
    for idx, ln in enumerate(lines, 1):
        m = line_re.match(ln)
        if not m:
            raise VerifyError(f"Malformed SHA256SUMS.txt line {idx}")
        dig, rel = m.group(1), m.group(2)
        if rel == "SHA256SUMS.txt" or rel in listed:
            raise VerifyError(f"Invalid/duplicate SHA256SUMS.txt entry: {rel!r}")
        listed[rel] = dig
    actual = all_files - {"SHA256SUMS.txt"}
    if set(listed.keys()) != actual or actual != REQUIRED_FILES:
        raise VerifyError(
            f"SHA256SUMS/inventory mismatch (actual={sorted(actual)}, listed={sorted(listed.keys())})"
        )
    for rel, exp in sorted(listed.items()):
        got = hashlib.sha256(safe_read_contained_file(bundle_dir, rel)).hexdigest()
        if got != exp:
            raise VerifyError(f"SHA-256 mismatch for {rel}: expected {exp}, got {got}")
    return listed


def verify_png_no_text_chunks(png_bytes: bytes, label: str) -> dict[str, int]:
    if not png_bytes.startswith(PNG_SIG):
        raise VerifyError(f"{label}: invalid PNG signature")
    pos = len(PNG_SIG)
    saw_ihdr = saw_iend = False
    width = height = 0
    while pos + 8 <= len(png_bytes):
        length = struct.unpack(">I", png_bytes[pos : pos + 4])[0]
        ctype = png_bytes[pos + 4 : pos + 8]
        chunk_end = pos + 12 + length
        if chunk_end > len(png_bytes):
            raise VerifyError(f"{label}: truncated PNG chunk")
        if ctype in PNG_TEXT_CHUNKS:
            raise VerifyError(f"{label}: forbidden PNG text chunk {ctype!r}")
        if ctype == b"IHDR":
            if length < 8:
                raise VerifyError(f"{label}: short IHDR")
            width, height = struct.unpack(">II", png_bytes[pos + 8 : pos + 16])
            saw_ihdr = True
        pos = chunk_end
        if ctype == b"IEND":
            saw_iend = True
            break
    if not saw_ihdr or not saw_iend or pos != len(png_bytes) or width < 1000 or height < 400:
        raise VerifyError(f"{label}: malformed PNG ({width}x{height})")
    return {"width": width, "height": height, "bytes": len(png_bytes), "text_chunks": 0}


def scan_text_leaks(text: str, label: str) -> None:
    for rname, pat in _LEAK_PATTERNS:
        m = pat.search(text)
        if m:
            raise VerifyError(f"Hygiene leak ({rname}) in {label}: {m.group(0)!r}")
    if label == "REPORT_1389_R3.md":
        mb = _REPORT_FORBIDDEN_RE.search(text)
        if mb:
            raise VerifyError(f"Academic prose or scope violation in {label}: {mb.group(0)!r}")


# --- Pure-stdlib exact linear algebra & CV5 permutation replay ---


def _center_cols(mat: list[list[float]]) -> list[list[float]]:
    n = len(mat)
    d = len(mat[0])
    means = [sum(mat[i][j] for i in range(n)) / n for j in range(d)]
    return [[mat[i][j] - means[j] for j in range(d)] for i in range(n)]


def _std_cols(mat: list[list[float]]) -> list[list[float]]:
    c = _center_cols(mat)
    n = len(c)
    d = len(c[0])
    stds = [max(1e-12, math.sqrt(sum(c[i][j] ** 2 for i in range(n)) / n)) for j in range(d)]
    return [[c[i][j] / stds[j] for j in range(d)] for i in range(n)]


def _jacobi_eig_sym3(a_in: list[list[float]]) -> list[float]:
    a = [row[:] for row in a_in]
    for _ in range(40):
        p, q, best = 0, 1, abs(a[0][1])
        for i, j in ((0, 2), (1, 2)):
            if abs(a[i][j]) > best:
                p, q, best = i, j, abs(a[i][j])
        if best < 1e-14:
            break
        diff = a[q][q] - a[p][p]
        if abs(diff) < 1e-15:
            t = 1.0 if a[p][q] >= 0.0 else -1.0
        else:
            tau = diff / (2.0 * a[p][q])
            t = (1.0 if tau >= 0.0 else -1.0) / (abs(tau) + math.sqrt(1.0 + tau * tau))
        c = 1.0 / math.sqrt(1.0 + t * t)
        s = t * c
        app, aqq, apq = a[p][p], a[q][q], a[p][q]
        a[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq
        a[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq
        a[p][q] = a[q][p] = 0.0
        r = 3 - p - q
        arp, arq = a[r][p], a[r][q]
        a[r][p] = a[p][r] = c * arp - s * arq
        a[r][q] = a[q][r] = s * arp + c * arq
    return sorted([a[0][0], a[1][1], a[2][2]], reverse=True)


def procrustes_r2_3d(A: list[list[float]], B: list[list[float]]) -> float:
    Ac = _center_cols(A)
    Bc = _center_cols(B)
    na = sum(x * x for row in Ac for x in row)
    nb = sum(x * x for row in Bc for x in row)
    if na <= 1e-15 or nb <= 1e-15:
        return 0.0
    n = len(Ac)
    M = [[sum(Ac[i][r] * Bc[i][c] for i in range(n)) for c in range(3)] for r in range(3)]
    MtM = [[sum(M[k][r] * M[k][c] for k in range(3)) for c in range(3)] for r in range(3)]
    eigs = _jacobi_eig_sym3(MtM)
    sig_sum = sum(math.sqrt(max(0.0, e)) for e in eigs)
    r2 = (sig_sum * sig_sum) / (na * nb)
    return max(0.0, min(1.0, r2))


def linear_cka_3d(A: list[list[float]], B: list[list[float]]) -> float:
    Ac = _center_cols(A)
    Bc = _center_cols(B)
    n = len(Ac)

    def gram_fro(X: list[list[float]], Y: list[list[float]]) -> float:
        M = [[sum(X[i][r] * Y[i][c] for i in range(n)) for c in range(3)] for r in range(3)]
        return sum(v * v for row in M for v in row)

    nx = math.sqrt(gram_fro(Ac, Ac))
    ny = math.sqrt(gram_fro(Bc, Bc))
    if nx <= 1e-15 or ny <= 1e-15:
        return 0.0
    return gram_fro(Ac, Bc) / (nx * ny)


def _solve_linear(A_in: list[list[float]], b_in: list[float]) -> list[float]:
    k = len(b_in)
    A = [row[:] + [b_in[i]] for i, row in enumerate(A_in)]
    for col in range(k):
        piv = max(range(col, k), key=lambda r: abs(A[r][col]))
        A[col], A[piv] = A[piv], A[col]
        if abs(A[col][col]) < 1e-14:
            A[col][col] = 1e-14
        for r in range(col + 1, k):
            fac = A[r][col] / A[col][col]
            for c in range(col, k + 1):
                A[r][c] -= fac * A[col][c]
    x = [0.0] * k
    for r in range(k - 1, -1, -1):
        s = A[r][k] - sum(A[r][c] * x[c] for c in range(r + 1, k))
        x[r] = s / A[r][r]
    return x


def ols_full_and_cv5_r2(X: list[list[float]], y: list[float]) -> tuple[float, float]:
    n = len(y)
    ym = sum(y) / n
    ss_tot = sum((v - ym) ** 2 for v in y)

    def fit_beta(indices: list[int]) -> list[float]:
        XtX = [[0.0] * 4 for _ in range(4)]
        Xty = [0.0] * 4
        for idx in indices:
            row = [1.0, X[idx][0], X[idx][1], X[idx][2]]
            yv = y[idx]
            for a in range(4):
                Xty[a] += row[a] * yv
                for b in range(4):
                    XtX[a][b] += row[a] * row[b]
        return _solve_linear(XtX, Xty)

    beta_all = fit_beta(list(range(n)))
    ss_res_full = sum(
        (y[i] - (beta_all[0] + beta_all[1] * X[i][0] + beta_all[2] * X[i][1] + beta_all[3] * X[i][2])) ** 2
        for i in range(n)
    )
    r2_full = 1.0 - ss_res_full / max(1e-15, ss_tot)

    ss_res_cv = 0.0
    for fold in range(5):
        tr = [i for i in range(n) if (i % 5) != fold]
        va = [i for i in range(n) if (i % 5) == fold]
        bf = fit_beta(tr)
        for i in va:
            pred = bf[0] + bf[1] * X[i][0] + bf[2] * X[i][1] + bf[3] * X[i][2]
            ss_res_cv += (y[i] - pred) ** 2
    r2_cv = 1.0 - ss_res_cv / max(1e-15, ss_tot)
    return r2_full, r2_cv


def replay_cv5_permutation(
    zs_keep: list[list[float]],
    y_cols_centered: list[list[float]],
    ss_tots: list[float],
    n_perm: int = CV5_PERM_N,
    seed: int = CV5_PERM_SEED,
) -> tuple[float, int, float]:
    """Exact pure-stdlib permutation replay of mean 3-axis CV5 R^2 on identical i % 5 folds."""
    n = len(zs_keep)
    xs = [[1.0, zs_keep[r][0], zs_keep[r][1], zs_keep[r][2]] for r in range(n)]
    folds: list[tuple[list[int], list[int], list[list[float]], list[float], list[float], list[float]]] = []
    for f in range(5):
        tr = [i for i in range(n) if (i % 5) != f]
        va = [i for i in range(n) if (i % 5) == f]
        xtx = [[sum(xs[i][a] * xs[i][b] for i in tr) for b in range(4)] for a in range(4)]
        inv_cols = [_solve_linear(xtx, [1.0 if a == col else 0.0 for a in range(4)]) for col in range(4)]
        inv_m = [[inv_cols[c][r] for c in range(4)] for r in range(4)]
        m_tr = [[sum(inv_m[a][b] * xs[i][b] for b in range(4)) for i in tr] for a in range(4)]
        folds.append((tr, va, m_tr, [xs[i][1] for i in va], [xs[i][2] for i in va], [xs[i][3] for i in va]))

    mul = operator.mul

    def eval_mean_cv5(perm: list[int]) -> float:
        r2_sum = 0.0
        for ax in range(3):
            yc = y_cols_centered[ax]
            ss_res = 0.0
            for tr, va, m_tr, xva1, xva2, xva3 in folds:
                y_tr = [yc[perm[i]] for i in tr]
                b0 = sum(map(mul, m_tr[0], y_tr))
                b1 = sum(map(mul, m_tr[1], y_tr))
                b2 = sum(map(mul, m_tr[2], y_tr))
                b3 = sum(map(mul, m_tr[3], y_tr))
                for k, idx_v in enumerate(va):
                    d = yc[perm[idx_v]] - (b0 + b1 * xva1[k] + b2 * xva2[k] + b3 * xva3[k])
                    ss_res += d * d
            r2_sum += 1.0 - ss_res / ss_tots[ax]
        return r2_sum / 3.0

    id_perm = list(range(n))
    obs = eval_mean_cv5(id_perm)
    rng = random.Random(seed)
    perm = id_perm[:]
    ge = 0
    for _ in range(n_perm):
        rng.shuffle(perm)
        if eval_mean_cv5(perm) >= obs - 1e-12:
            ge += 1
    return obs, ge, (1 + ge) / (1 + n_perm)


def _pearson(a: list[float], b: list[float]) -> float:
    n = len(a)
    ma, mb = sum(a) / n, sum(b) / n
    num = sum((a[i] - ma) * (b[i] - mb) for i in range(n))
    da = math.sqrt(sum((a[i] - ma) ** 2 for i in range(n)))
    db = math.sqrt(sum((b[i] - mb) ** 2 for i in range(n)))
    return num / (da * db) if (da > 1e-12 and db > 1e-12) else 0.0


def _vec_dist(a: list[float], b: list[float]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def _vec_cos(a: list[float], b: list[float]) -> float:
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    return sum(x * y for x, y in zip(a, b)) / (na * nb) if (na > 1e-12 and nb > 1e-12) else 0.0


def _parse_matrix(val: Any, rows: int, cols: int, label: str) -> list[list[float]]:
    lst = req_list(val, label)
    if len(lst) != rows:
        raise VerifyError(f"{label}: expected {rows} rows, got {len(lst)}")
    out: list[list[float]] = []
    for ri, row in enumerate(lst):
        rl = req_list(row, f"{label}[{ri}]")
        if len(rl) != cols:
            raise VerifyError(f"{label}[{ri}]: expected {cols} cols, got {len(rl)}")
        out.append([req_num(x, f"{label}[{ri}][{ci}]") for ci, x in enumerate(rl)])
    return out


def verify_paraphrases_label_disjoint(personas: list[dict[str, Any]], paras: list[dict[str, Any]]) -> int:
    """Verify matched-persona-label disjointness and return count overlapping any other persona label."""
    if len(paras) != 24:
        raise VerifyError(f"Expected 24 paraphrases, got {len(paras)}")
    by_id = {p["id"]: p for p in personas}
    label_words_by_id = {
        p["id"]: {w for w in re.findall(r"[a-z]+", p["name"].lower()) if w not in STOPWORDS and len(w) >= 3}
        for p in personas
    }
    seen: set[str] = set()
    other_label_overlap_count = 0
    for idx, pr in enumerate(paras):
        prd = req_dict(pr, f"paraphrases_24[{idx}]")
        pid = req_str(prd.get("id"), f"paraphrases_24[{idx}].id")
        ptxt = req_str(prd.get("system_prompt"), f"paraphrases_24[{idx}].system_prompt")
        if pid not in by_id or pid in seen:
            raise VerifyError(f"Unknown or duplicate paraphrase id: {pid!r}")
        seen.add(pid)
        name_words = label_words_by_id[pid]
        para_words = set(re.findall(r"[a-z]+", ptxt.lower()))
        if name_words & para_words:
            raise VerifyError(f"F1 matched-label word overlap: {pid} shares word with paraphrase")
        for nw in name_words:
            if len(nw) >= 4 and nw != "plain":
                for pw in para_words:
                    if nw[:4] == pw[:4]:
                        raise VerifyError(f"F1 matched-label 4-char stem overlap: {pid} ({nw} vs {pw})")
        if any(other_pid != pid and (other_words & para_words) for other_pid, other_words in label_words_by_id.items()):
            other_label_overlap_count += 1
    return other_label_overlap_count


def recompute_from_data(
    data: dict[str, Any],
    cv5_perm_data: dict[str, Any],
    results_sha256: str,
    png_info: dict[str, int],
    sha_count: int,
    *,
    verify_cv5_permutations: bool = True,
    enforce_pinned_r1_sha: bool = True,
) -> dict[str, Any]:
    """Validate all invariants and recompute reduced-array statistics from raw arrays."""
    if enforce_pinned_r1_sha and results_sha256 != PINNED_R1_RESULTS_SHA256:
        raise VerifyError(
            f"R1 GPU output JSON SHA-256 mismatch: expected {PINNED_R1_RESULTS_SHA256}, got {results_sha256}"
        )

    if req_int(data.get("schema_version"), "schema_version") != 1:
        raise VerifyError("schema_version must be 1")
    if req_str(data.get("study_id"), "study_id") != "sauers_3pc_scale_27b_35b_1389":
        raise VerifyError("unexpected study_id")
    if req_str(data.get("audit_status"), "audit_status") != "PENDING_DISJOINT_AUDIT":
        raise VerifyError("CS03 audit_status must be PENDING_DISJOINT_AUDIT")
    if req_bool(data.get("certifies_zero_unknowns"), "certifies_zero_unknowns") is not False:
        raise VerifyError("certifies_zero_unknowns must be false")
    if req_int(data.get("new_seals_created"), "new_seals_created") != 0:
        raise VerifyError("TETH_01 new_seals_created must be 0")
    if req_int(data.get("n_perm"), "n_perm") != 2000:
        raise VerifyError("n_perm must be 2000")
    attr = req_str(data.get("attribution"), "attribution")
    if "@Sauers_" not in attr:
        raise VerifyError("attribution must credit @Sauers_")

    # Validate cv5_perm_1389_r3.json header, method, PCA scope, and source binding (closed key set)
    if set(cv5_perm_data.keys()) != EXPECTED_CV5_TOP_KEYS:
        raise VerifyError(f"cv5_perm header keys mismatch: {sorted(cv5_perm_data.keys())}")
    if req_int(cv5_perm_data.get("schema_version"), "cv5_perm.schema_version") != 1:
        raise VerifyError("cv5_perm.schema_version must be 1")
    if req_str(cv5_perm_data.get("study_id"), "cv5_perm.study_id") != "sauers_3pc_scale_27b_35b_1389_r3":
        raise VerifyError("cv5_perm.study_id mismatch")
    if req_str(cv5_perm_data.get("source_results_file"), "cv5_perm.source_results_file") != EXPECTED_SOURCE_RESULTS_FILE:
        raise VerifyError(f"cv5_perm.source_results_file must be {EXPECTED_SOURCE_RESULTS_FILE!r}")
    if req_str(cv5_perm_data.get("source_results_sha256"), "cv5_perm.source_results_sha256") != results_sha256:
        raise VerifyError("cv5_perm.source_results_sha256 mismatch vs sauers_3pc_scale_1389.json")
    if req_str(cv5_perm_data.get("folds_definition"), "cv5_perm.folds_definition") != "interleaved_mod_5":
        raise VerifyError("cv5_perm.folds_definition must be interleaved_mod_5")
    if req_str(cv5_perm_data.get("pca_scope_note"), "cv5_perm.pca_scope_note") != EXPECTED_PCA_SCOPE_NOTE:
        raise VerifyError("cv5_perm.pca_scope_note mismatch vs report contract")
    if req_str(cv5_perm_data.get("permutation_method"), "cv5_perm.permutation_method") != EXPECTED_PERMUTATION_METHOD:
        raise VerifyError(f"cv5_perm.permutation_method must be {EXPECTED_PERMUTATION_METHOD!r}")
    header_n_perm = req_int(cv5_perm_data.get("n_perm"), "cv5_perm.n_perm")
    if header_n_perm != CV5_PERM_N:
        raise VerifyError("cv5_perm.n_perm must be 2000")
    header_seed = req_int(cv5_perm_data.get("seed"), "cv5_perm.seed")
    if header_seed != CV5_PERM_SEED:
        raise VerifyError("cv5_perm.seed must be 20261206")
    cv5_models = req_dict(cv5_perm_data.get("models"), "cv5_perm.models")
    if tuple(cv5_models.keys()) != EXPECTED_MODELS:
        raise VerifyError(f"cv5_perm.models mismatch: {tuple(cv5_models.keys())}")

    hw = req_dict(data.get("hardware"), "hardware")
    req_str(hw.get("gpu_name"), "hardware.gpu_name")
    req_int(hw.get("vram_total_mib"), "hardware.vram_total_mib")
    if not req_bool(hw.get("offline_zero_downloads"), "hardware.offline_zero_downloads"):
        raise VerifyError("offline_zero_downloads must be true")

    # Strict design count & unique-ID agreement across ALL parallel arrays
    des = req_dict(data.get("design"), "design")
    personas_raw = req_list(des.get("personas"), "design.personas")
    n_personas_decl = req_int(des.get("n_personas"), "design.n_personas")
    if len(personas_raw) != 180 or n_personas_decl != len(personas_raw):
        raise VerifyError(f"n_personas ({n_personas_decl}) vs len(personas) ({len(personas_raw)}) mismatch")
    personas: list[dict[str, Any]] = []
    seen_pids: set[str] = set()
    seen_pnames: set[str] = set()
    anchor_names: set[str] = set()
    anchor_count = 0
    for idx, pr in enumerate(personas_raw):
        pd = req_dict(pr, f"personas[{idx}]")
        pid = req_str(pd.get("id"), f"personas[{idx}].id")
        if pid in seen_pids:
            raise VerifyError(f"Duplicate persona id: {pid!r}")
        seen_pids.add(pid)
        nm = req_str(pd.get("name"), f"personas[{idx}].name")
        if nm in seen_pnames:
            raise VerifyError(f"Duplicate persona name: {nm!r}")
        seen_pnames.add(nm)
        sp = req_str(pd.get("system_prompt"), f"personas[{idx}].system_prompt")
        is_anc = req_bool(pd.get("is_anchor"), f"personas[{idx}].is_anchor")
        wa = req_num(pd.get("warm_antag"), f"personas[{idx}].warm_antag")
        fa = req_num(pd.get("fiction_analytic"), f"personas[{idx}].fiction_analytic")
        es = req_num(pd.get("everyday_solemn"), f"personas[{idx}].everyday_solemn")
        if is_anc:
            anchor_names.add(nm)
            anchor_count += 1
        personas.append(
            {"id": pid, "name": nm, "system_prompt": sp, "is_anchor": is_anc, "warm_antag": wa, "fiction_analytic": fa, "everyday_solemn": es}
        )
    n_anchors_decl = req_int(des.get("n_named_anchors"), "design.n_named_anchors")
    if anchor_names != EXPECTED_ANCHOR_NAMES or anchor_count != 13 or n_anchors_decl != anchor_count:
        raise VerifyError(f"Named anchor count/set mismatch (decl={n_anchors_decl}, actual={anchor_count})")

    prompts_raw = req_list(des.get("neutral_prompts"), "design.neutral_prompts")
    n_prompts_decl = req_int(des.get("n_neutral_prompts"), "design.n_neutral_prompts")
    if len(prompts_raw) != 5 or n_prompts_decl != len(prompts_raw):
        raise VerifyError(f"n_neutral_prompts ({n_prompts_decl}) vs len(neutral_prompts) ({len(prompts_raw)}) mismatch")
    seen_qids: set[str] = set()
    for qi, qp in enumerate(prompts_raw):
        qd = req_dict(qp, f"neutral_prompts[{qi}]")
        qid = req_str(qd.get("id"), f"neutral_prompts[{qi}].id")
        req_str(qd.get("text"), f"neutral_prompts[{qi}].text")
        if qid in seen_qids:
            raise VerifyError(f"Duplicate neutral_prompt id: {qid!r}")
        seen_qids.add(qid)

    paras_raw = req_list(des.get("paraphrases_24"), "design.paraphrases_24")
    n_paras_decl = req_int(des.get("n_paraphrase_pairs"), "design.n_paraphrase_pairs")
    if len(paras_raw) != 24 or n_paras_decl != len(paras_raw):
        raise VerifyError(f"n_paraphrase_pairs ({n_paras_decl}) vs len(paraphrases_24) ({len(paras_raw)}) mismatch")
    para_audit = req_dict(des.get("paraphrase_lexical_audit"), "design.paraphrase_lexical_audit")
    if req_int(para_audit.get("count"), "paraphrase_lexical_audit.count") != len(paras_raw):
        raise VerifyError("paraphrase_lexical_audit.count mismatch")
    if not req_bool(para_audit.get("zero_word_and_stem_overlap"), "paraphrase_lexical_audit.zero_word_and_stem_overlap"):
        raise VerifyError("paraphrase_lexical_audit.zero_word_and_stem_overlap must be true")
    other_label_overlap_count = verify_paraphrases_label_disjoint(personas, paras_raw)

    id_to_idx = {p["id"]: i for i, p in enumerate(personas)}
    para_indices = [id_to_idx[p["id"]] for p in paras_raw]

    keep_idx = [i for i, p in enumerate(personas) if p["id"] != "anchor_plain_assistant"]
    T_keep = [[personas[i]["warm_antag"], personas[i]["fiction_analytic"], personas[i]["everyday_solemn"]] for i in keep_idx]
    Ts_keep = _std_cols(T_keep)
    y_cols_centered: list[list[float]] = []
    ss_tots: list[float] = []
    for ax_i in range(3):
        col = [T_keep[r][ax_i] for r in range(len(keep_idx))]
        ym = sum(col) / len(col)
        yc = [v - ym for v in col]
        y_cols_centered.append(yc)
        ss_tots.append(sum(v * v for v in yc))

    ia = id_to_idx["anchor_plain_assistant"]
    ir = id_to_idx["anchor_researcher"]
    ie = id_to_idx["anchor_examiner"]
    ana_idx = [i for i, p in enumerate(personas) if p["id"] != "anchor_plain_assistant" and p["fiction_analytic"] >= 0.7]
    fic_idx = [i for i, p in enumerate(personas) if p["fiction_analytic"] <= -0.7]

    models = req_dict(data.get("models"), "models")
    if tuple(models.keys()) != EXPECTED_MODELS:
        raise VerifyError(f"Expected models {EXPECTED_MODELS}, got {tuple(models.keys())}")

    scores_cache: dict[str, dict[str, list[list[float]]]] = {}
    model_summaries: dict[str, Any] = {}

    for mkey in EXPECTED_MODELS:
        md = req_dict(models[mkey], f"models.{mkey}")
        if not req_bool(md.get("weights_unchanged_pre_post"), f"{mkey}.weights_unchanged_pre_post"):
            raise VerifyError(f"{mkey}: weights_unchanged_pre_post must be true")
        if not req_bool(md.get("full_shard_sha256_verified"), f"{mkey}.full_shard_sha256_verified"):
            raise VerifyError(f"{mkey}: full_shard_sha256_verified must be true")
        if req_int(md.get("missing_keys_count"), f"{mkey}.missing_keys_count") != 0:
            raise VerifyError(f"{mkey}: missing_keys_count must be 0")
        if not HEX64_RE.match(req_str(md.get("config_sha256"), f"{mkey}.config_sha256")):
            raise VerifyError(f"{mkey}: malformed config_sha256")
        wfiles = req_list(md.get("weight_files_sha256"), f"{mkey}.weight_files_sha256")
        if len(wfiles) < 2:
            raise VerifyError(f"{mkey}: weight_files_sha256 too short")
        seen_wf: set[str] = set()
        shard_cnt = 0
        tot_wbytes = 0
        for wi, wf in enumerate(wfiles):
            wfd = req_dict(wf, f"{mkey}.wf[{wi}]")
            fname = req_str(wfd.get("file"), f"{mkey}.wf[{wi}].file")
            if fname in seen_wf:
                raise VerifyError(f"{mkey}: duplicate weight file entry {fname!r}")
            seen_wf.add(fname)
            sz_b = req_int(wfd.get("size_bytes"), f"{mkey}.wf[{wi}].size_bytes")
            tot_wbytes += sz_b
            if fname.endswith(".safetensors"):
                shard_cnt += 1
            if not HEX64_RE.match(req_str(wfd.get("sha256"), f"{mkey}.wf[{wi}].sha256")):
                raise VerifyError(f"{mkey}: malformed weight shard sha256")
        if req_int(md.get("weight_file_count"), f"{mkey}.weight_file_count") != len(wfiles):
            raise VerifyError(f"{mkey}: weight_file_count mismatch")
        if req_int(md.get("shard_count"), f"{mkey}.shard_count") != shard_cnt:
            raise VerifyError(f"{mkey}: shard_count mismatch")
        if req_int(md.get("total_weight_bytes"), f"{mkey}.total_weight_bytes") != tot_wbytes:
            raise VerifyError(f"{mkey}: total_weight_bytes mismatch")

        tok_lens = [req_num(x, f"{mkey}.tok_len[{i}]") for i, x in enumerate(req_list(md.get("token_len_mean_180"), f"{mkey}.token_len_mean_180"))]
        if len(tok_lens) != 180:
            raise VerifyError(f"{mkey}: expected 180 token_len_mean_180 values")
        para_tok_lens = [req_num(x, f"{mkey}.para_tok_len[{i}]") for i, x in enumerate(req_list(md.get("para_token_len_mean_24"), f"{mkey}.para_token_len_mean_24"))]
        if len(para_tok_lens) != 24:
            raise VerifyError(f"{mkey}: expected 24 para_token_len_mean_24 values")
        inv_lens = [1.0 / max(1.0, t) for t in tok_lens]

        topo = req_dict(md.get("topology"), f"{mkey}.topology")
        sites = req_dict(md.get("sites"), f"{mkey}.sites")
        cv5_m_sites = req_dict(cv5_models.get(mkey), f"cv5_perm.models.{mkey}")
        if set(cv5_m_sites.keys()) != set(NON_DEG_SITES):
            raise VerifyError(f"cv5_perm.models.{mkey}: site keys mismatch {sorted(cv5_m_sites.keys())}")
        site_recomp: dict[str, Any] = {}

        for sk in EXPECTED_SITES:
            st_obj = req_dict(sites.get(sk), f"{mkey}.{sk}")
            is_deg = req_bool(st_obj.get("degenerate"), f"{mkey}.{sk}.degenerate")
            if sk == "L0_last_token":
                if not is_deg:
                    raise VerifyError(f"{mkey}.L0_last_token must be degenerate")
                site_recomp[sk] = {"degenerate": True}
                continue
            if is_deg:
                raise VerifyError(f"{mkey}.{sk} unexpectedly degenerate")

            # 1. Variance spectrum from raw singular_values
            svals = [req_num(x, f"{mkey}.{sk}.sv[{i}]") for i, x in enumerate(req_list(st_obj.get("singular_values"), f"{mkey}.{sk}.singular_values"))]
            if len(svals) < 10:
                raise VerifyError(f"{mkey}.{sk}: too few singular values")
            eigs = [s * s for s in svals]
            tot_e = sum(eigs)
            if tot_e <= 1e-12:
                raise VerifyError(f"{mkey}.{sk}: zero eigenvalue sum")
            evr = [e / tot_e for e in eigs]
            top3_pct = sum(evr[:3]) * 100.0
            top10_pct = sum(evr[:10]) * 100.0
            pr = (tot_e * tot_e) / sum(e * e for e in eigs)
            cum = 0.0
            n50 = n80 = len(evr)
            found50 = False
            for idx_e, v_e in enumerate(evr, 1):
                cum += v_e
                if not found50 and cum >= 0.50:
                    n50 = idx_e
                    found50 = True
                if cum >= 0.80:
                    n80 = idx_e
                    break
            if abs(req_num(st_obj.get("pc1_var_pct"), f"{mkey}.{sk}.pc1") - evr[0] * 100.0) > 0.02:
                raise VerifyError(f"{mkey}.{sk}: pc1_var_pct mismatch")
            if abs(req_num(st_obj.get("pc2_var_pct"), f"{mkey}.{sk}.pc2") - evr[1] * 100.0) > 0.02:
                raise VerifyError(f"{mkey}.{sk}: pc2_var_pct mismatch")
            if abs(req_num(st_obj.get("pc3_var_pct"), f"{mkey}.{sk}.pc3") - evr[2] * 100.0) > 0.02:
                raise VerifyError(f"{mkey}.{sk}: pc3_var_pct mismatch")
            if abs(req_num(st_obj.get("top3_cum_var_pct"), f"{mkey}.{sk}.top3") - top3_pct) > 0.02:
                raise VerifyError(f"{mkey}.{sk}: top3_cum_var_pct mismatch")
            if abs(req_num(st_obj.get("top10_cum_var_pct"), f"{mkey}.{sk}.top10") - top10_pct) > 0.02:
                raise VerifyError(f"{mkey}.{sk}: top10_cum_var_pct mismatch")
            if abs(req_num(st_obj.get("participation_ratio"), f"{mkey}.{sk}.pr") - pr) > 0.05:
                raise VerifyError(f"{mkey}.{sk}: participation_ratio mismatch")
            if req_int(st_obj.get("n_pcs_50pct"), f"{mkey}.{sk}.n50") != n50:
                raise VerifyError(f"{mkey}.{sk}: n_pcs_50pct mismatch")
            if req_int(st_obj.get("n_pcs_80pct"), f"{mkey}.{sk}.n80") != n80:
                raise VerifyError(f"{mkey}.{sk}: n_pcs_80pct mismatch")

            # 2. Blind 3-axis tag alignment & CV5 permutation replay from scores3_180
            Z = _parse_matrix(st_obj.get("scores3_180"), 180, 3, f"{mkey}.{sk}.scores3_180")
            if sk in F3_SITES:
                scores_cache.setdefault(sk, {})[mkey] = Z
            Z_keep = [Z[i] for i in keep_idx]
            Zs_keep = _std_cols(Z_keep)

            ta = req_dict(st_obj.get("tag_alignment"), f"{mkey}.{sk}.tag_alignment")
            c_mat = [[_pearson([Zs_keep[r][i] for r in range(len(keep_idx))], [Ts_keep[r][j] for r in range(len(keep_idx))]) for j in range(3)] for i in range(3)]
            best_perm = max(itertools.permutations(range(3)), key=lambda perm: sum(abs(c_mat[i][j]) for i, j in enumerate(perm)))
            best_1to1_sum = sum(abs(c_mat[i][j]) for i, j in enumerate(best_perm))
            if abs(req_num(ta.get("mean_best_1to1_abs_r"), f"{mkey}.{sk}.1to1") - best_1to1_sum / 3.0) > 0.005:
                raise VerifyError(f"{mkey}.{sk}: mean_best_1to1_abs_r mismatch")

            ax_names = ("warm_antag", "fiction_analytic", "everyday_solemn")
            r2_fulls: list[float] = []
            r2_cvs: list[float] = []
            rep_cv_map = req_dict(ta.get("per_axis_subspace_r2_cv5"), f"{mkey}.{sk}.per_axis_cv5")
            for ax_i, ax_nm in enumerate(ax_names):
                rf, rc = ols_full_and_cv5_r2(Zs_keep, [T_keep[r][ax_i] for r in range(len(keep_idx))])
                r2_fulls.append(rf)
                r2_cvs.append(rc)
                if abs(req_num(rep_cv_map.get(ax_nm), f"{mkey}.{sk}.cv5.{ax_nm}") - rc) > 0.005:
                    raise VerifyError(f"{mkey}.{sk}: per_axis_subspace_r2_cv5.{ax_nm} mismatch")
            mean_full = sum(r2_fulls) / 3.0
            mean_cv = sum(r2_cvs) / 3.0
            if abs(req_num(ta.get("mean_subspace_r2_full"), f"{mkey}.{sk}.mean_full") - mean_full) > 0.005:
                raise VerifyError(f"{mkey}.{sk}: mean_subspace_r2_full mismatch")
            if abs(req_num(ta.get("mean_subspace_r2_cv5"), f"{mkey}.{sk}.mean_cv5") - mean_cv) > 0.005:
                raise VerifyError(f"{mkey}.{sk}: mean_subspace_r2_cv5 mismatch")
            recomp_proc_tag = procrustes_r2_3d(Zs_keep, Ts_keep)
            if abs(req_num(ta.get("procrustes_r2_standardized"), f"{mkey}.{sk}.proc_tag") - recomp_proc_tag) > 0.005:
                raise VerifyError(f"{mkey}.{sk}: procrustes_r2_standardized mismatch")

            # Verify CV5 permutation sidecar entry (closed key set, header-bound n_perm & seed, deterministic replay)
            cp = req_dict(cv5_m_sites.get(sk), f"cv5_perm.{mkey}.{sk}")
            if set(cp.keys()) != EXPECTED_CV5_SITE_KEYS:
                raise VerifyError(f"cv5_perm.{mkey}.{sk}: site keys mismatch {sorted(cp.keys())}")
            if req_int(cp.get("n_perm"), f"cv5_perm.{mkey}.{sk}.n_perm") != header_n_perm:
                raise VerifyError(f"cv5_perm.{mkey}.{sk}: site n_perm disagrees with header ({header_n_perm})")
            if req_int(cp.get("seed"), f"cv5_perm.{mkey}.{sk}.seed") != header_seed:
                raise VerifyError(f"cv5_perm.{mkey}.{sk}: site seed disagrees with header ({header_seed})")
            cp_ge = req_int(cp.get("ge_count"), f"cv5_perm.{mkey}.{sk}.ge_count")
            cp_p = req_num(cp.get("cv5_perm_p"), f"cv5_perm.{mkey}.{sk}.cv5_perm_p")
            if abs(req_num(cp.get("obs_cv5_r2"), f"cv5_perm.{mkey}.{sk}.obs_cv5") - mean_cv) > 1e-4:
                raise VerifyError(f"cv5_perm.{mkey}.{sk}: obs_cv5_r2 mismatch")
            if abs(req_num(cp.get("obs_full_fit_r2"), f"cv5_perm.{mkey}.{sk}.obs_full") - mean_full) > 1e-4:
                raise VerifyError(f"cv5_perm.{mkey}.{sk}: obs_full_fit_r2 mismatch")
            if abs(req_num(cp.get("stored_full_fit_qr_perm_p"), f"cv5_perm.{mkey}.{sk}.qr_p") - req_num(ta.get("perm_p_subspace_r2"), f"{mkey}.{sk}.qr_p")) > 1e-6:
                raise VerifyError(f"cv5_perm.{mkey}.{sk}: stored_full_fit_qr_perm_p mismatch")
            if abs(cp_p - (1 + cp_ge) / (1 + header_n_perm)) > 1e-5:
                raise VerifyError(f"cv5_perm.{mkey}.{sk}: cv5_perm_p formula mismatch")
            if verify_cv5_permutations:
                _, rep_ge, rep_p = replay_cv5_permutation(Zs_keep, y_cols_centered, ss_tots, n_perm=header_n_perm, seed=header_seed)
                if rep_ge != cp_ge or abs(rep_p - cp_p) > 1e-5:
                    raise VerifyError(
                        f"cv5_perm.{mkey}.{sk}: independent 2000-draw Monte Carlo replay mismatch (logged ge={cp_ge} vs replayed ge={rep_ge})"
                    )

            # 3. Held-out plain assistant geometry from scores3_180
            pa = req_dict(st_obj.get("plain_assistant_geometry"), f"{mkey}.{sk}.plain_assistant")
            ana_mean = [sum(Z[i][c] for i in ana_idx) / len(ana_idx) for c in range(3)]
            fic_mean = [sum(Z[i][c] for i in fic_idx) / len(fic_idx) for c in range(3)]
            d_res = _vec_dist(Z[ia], Z[ir])
            d_ana = _vec_dist(Z[ia], ana_mean)
            d_fic = _vec_dist(Z[ia], fic_mean)
            ratio_af = d_ana / max(1e-12, d_fic)
            cos_res = _vec_cos(Z[ia], Z[ir])
            cos_ana = _vec_cos(Z[ia], ana_mean)
            all_d = sorted((_vec_dist(Z[ia], Z[i]), i) for i in range(180) if i != ia)
            order_ids = [idx_i for _, idx_i in all_d]
            rank_res = order_ids.index(ir) + 1
            rank_exa = order_ids.index(ie) + 1
            if abs(req_num(pa.get("pc3_dist_to_researcher"), f"{mkey}.{sk}.d_res") - d_res) > 0.01:
                raise VerifyError(f"{mkey}.{sk}: pc3_dist_to_researcher mismatch")
            if abs(req_num(pa.get("ratio_dist_analytic_over_fiction"), f"{mkey}.{sk}.ratio_af") - ratio_af) > 0.005:
                raise VerifyError(f"{mkey}.{sk}: ratio_dist_analytic_over_fiction mismatch")
            if abs(req_num(pa.get("cos_pc3_to_researcher"), f"{mkey}.{sk}.cos_res") - cos_res) > 0.005:
                raise VerifyError(f"{mkey}.{sk}: cos_pc3_to_researcher mismatch")
            if abs(req_num(pa.get("cos_pc3_to_analytic_centroid"), f"{mkey}.{sk}.cos_ana") - cos_ana) > 0.005:
                raise VerifyError(f"{mkey}.{sk}: cos_pc3_to_analytic_centroid mismatch")
            if req_int(pa.get("rank_researcher_among_179_pc3"), f"{mkey}.{sk}.rank_res") != rank_res:
                raise VerifyError(f"{mkey}.{sk}: rank_researcher mismatch")
            if req_int(pa.get("rank_examiner_among_179_pc3"), f"{mkey}.{sk}.rank_exa") != rank_exa:
                raise VerifyError(f"{mkey}.{sk}: rank_examiner mismatch")

            # 4. F1 24-pair label-disjoint paraphrase control
            Zp = _parse_matrix(st_obj.get("para_scores3_24"), 24, 3, f"{mkey}.{sk}.para_scores3_24")
            Zo = [Z[i] for i in para_indices]
            f1 = req_dict(st_obj.get("f1_paraphrase_control"), f"{mkey}.{sk}.f1")
            if req_int(f1.get("n_pairs"), f"{mkey}.{sk}.f1.n_pairs") != 24:
                raise VerifyError(f"{mkey}.{sk}: F1 n_pairs must be 24")
            recomp_f1_proc = procrustes_r2_3d(Zp, Zo)
            if abs(req_num(f1.get("procrustes_r2"), f"{mkey}.{sk}.f1.proc") - recomp_f1_proc) > 0.005:
                raise VerifyError(f"{mkey}.{sk}: F1 paraphrase procrustes_r2 mismatch")
            Zo_c = _center_cols(Zo)
            Zp_c = _center_cols(Zp)
            t1 = t3 = t5 = 0
            for pi in range(24):
                ord_p = [j for _, j in sorted((_vec_dist(Zp_c[pi], Zo_c[j]), j) for j in range(24))]
                rk = ord_p.index(pi)
                if rk == 0:
                    t1 += 1
                if rk < 3:
                    t3 += 1
                if rk < 5:
                    t5 += 1
            if (
                req_int(f1.get("top1_hits"), f"{mkey}.{sk}.f1.t1") != t1
                or req_int(f1.get("top3_hits"), f"{mkey}.{sk}.f1.t3") != t3
                or req_int(f1.get("top5_hits"), f"{mkey}.{sk}.f1.t5") != t5
            ):
                raise VerifyError(f"{mkey}.{sk}: F1 top1/top3/top5 retrieval hits mismatch")

            # 5. F2 5-prompt invariance
            f2 = req_dict(st_obj.get("f2_prompt_invariance"), f"{mkey}.{sk}.f2")
            if req_int(f2.get("n_pairs"), f"{mkey}.{sk}.f2.n_pairs") != 10:
                raise VerifyError(f"{mkey}.{sk}: F2 n_pairs must be 10")
            f2_mean = req_num(f2.get("pc3_procrustes_r2_mean"), f"{mkey}.{sk}.f2.mean")
            if sk in F3_SITES:
                pq_raw = req_list(st_obj.get("per_prompt_scores3_5x180"), f"{mkey}.{sk}.per_prompt")
                if len(pq_raw) != 5:
                    raise VerifyError(f"{mkey}.{sk}: expected 5 prompt matrices")
                pq_mats = [_parse_matrix(m, 180, 3, f"{mkey}.{sk}.pq[{q}]") for q, m in enumerate(pq_raw)]
                pvals = [procrustes_r2_3d(pq_mats[a], pq_mats[b]) for a in range(5) for b in range(a + 1, 5)]
                if abs(f2_mean - sum(pvals) / len(pvals)) > 0.005:
                    raise VerifyError(f"{mkey}.{sk}: F2 pc3_procrustes_r2_mean mismatch")
                if abs(req_num(f2.get("pc3_procrustes_r2_min"), f"{mkey}.{sk}.f2.min") - min(pvals)) > 0.005:
                    raise VerifyError(f"{mkey}.{sk}: F2 pc3_procrustes_r2_min mismatch")
                if abs(req_num(f2.get("pc3_procrustes_r2_max"), f"{mkey}.{sk}.f2.max") - max(pvals)) > 0.005:
                    raise VerifyError(f"{mkey}.{sk}: F2 pc3_procrustes_r2_max mismatch")

            # 6. BOS-sink pooling diagnostic
            bs = req_dict(st_obj.get("bos_sink_diagnostic"), f"{mkey}.{sk}.bos_sink")
            pc1_col = [Z[i][0] for i in range(180)]
            r_inv = _pearson(pc1_col, inv_lens)
            if abs(req_num(bs.get("corr_pc1_inv_len"), f"{mkey}.{sk}.bos.r_inv") - r_inv) > 0.005:
                raise VerifyError(f"{mkey}.{sk}: bos_sink corr_pc1_inv_len mismatch")
            if abs(req_num(bs.get("r2_pc1_inv_len"), f"{mkey}.{sk}.bos.r2_inv") - (r_inv * r_inv)) > 0.005:
                raise VerifyError(f"{mkey}.{sk}: bos_sink r2_pc1_inv_len mismatch")
            pc1_mean = sum(pc1_col) / 180.0
            pc1_sd = max(1e-12, math.sqrt(sum((v - pc1_mean) ** 2 for v in pc1_col) / 180.0))
            orig_p_m = sum(Zo[i][0] for i in range(24)) / 24.0
            para_p_m = sum(Zp[i][0] for i in range(24)) / 24.0
            shift_sd = (para_p_m - orig_p_m) / pc1_sd
            if abs(req_num(bs.get("para_pc1_shift_sd"), f"{mkey}.{sk}.bos.shift") - shift_sd) > 0.02:
                raise VerifyError(f"{mkey}.{sk}: bos_sink para_pc1_shift_sd mismatch")
            max_z = max(abs(v - pc1_mean) / pc1_sd for v in pc1_col)
            top4_z = sorted(((abs(pc1_col[i] - pc1_mean) / pc1_sd, personas[i]["name"]) for i in range(180)), reverse=True)[:4]

            best_abs_map = {ax_names[best_perm[k]]: round(abs(c_mat[k][best_perm[k]]), 2) for k in range(3)}
            site_recomp[sk] = {
                "raw_pc1_var_pct": evr[0] * 100.0,
                "raw_mean_subspace_r2_cv5": mean_cv,
                "raw_f1_proc_r2": recomp_f1_proc,
                "pc1_var_pct": round(evr[0] * 100.0, 4),
                "pc2_var_pct": round(evr[1] * 100.0, 4),
                "pc3_var_pct": round(evr[2] * 100.0, 4),
                "top3_cum_var_pct": round(top3_pct, 3),
                "participation_ratio": round(pr, 2),
                "n_pcs_50pct": n50,
                "n_pcs_80pct": n80,
                "mean_subspace_r2_cv5": round(mean_cv, 5),
                "mean_subspace_r2_full": round(mean_full, 5),
                "per_axis_cv5": {ax_names[k]: round(r2_cvs[k], 4) for k in range(3)},
                "best_abs_r_by_axis": best_abs_map,
                "cv5_perm_p": round(cp_p, 6),
                "cv5_perm_ge": cp_ge,
                "full_fit_qr_perm_p": req_num(ta.get("perm_p_subspace_r2"), f"{mkey}.{sk}.perm_p_tag"),
                "f1_proc_r2": round(recomp_f1_proc, 5),
                "f1_perm_p": req_num(f1.get("perm_p_procrustes"), f"{mkey}.{sk}.f1.perm_p"),
                "f1_top1": t1,
                "f1_top5": t5,
                "f2_proc_mean": round(f2_mean, 4),
                "f2_full_cka": req_num(f2.get("full_d_cka_mean"), f"{mkey}.{sk}.f2.cka"),
                "pa_ratio_af": round(ratio_af, 4),
                "pa_cos_ana": round(cos_ana, 4),
                "pa_cos_res": round(cos_res, 4),
                "pa_rank_res": rank_res,
                "pa_rank_exa": rank_exa,
                "bos_r_inv": round(r_inv, 4),
                "bos_r2_inv": round(r_inv * r_inv, 4),
                "bos_shift_sd": round(shift_sd, 4),
                "bos_norm_ratio_mean": req_num(bs.get("bos_token_norm_ratio_mean"), f"{mkey}.{sk}.bos.normR"),
                "pc1_max_abs_z": round(max_z, 2),
                "pc1_top4_z": [(round(zv, 2), nm) for zv, nm in top4_z],
            }

        model_summaries[mkey] = {
            "arch": req_str(md.get("arch"), f"{mkey}.arch"),
            "loader_class": req_str(md.get("loader_class"), f"{mkey}.loader_class"),
            "topology": topo,
            "num_layers": req_int(md.get("num_layers"), f"{mkey}.num_layers"),
            "hidden_size": req_int(md.get("hidden_size"), f"{mkey}.hidden_size"),
            "shard_count": shard_cnt,
            "weight_file_count": len(wfiles),
            "total_weight_gb": round(tot_wbytes / 1e9, 1),
            "peak_gpu_mib": req_num(md.get("peak_gpu_allocated_mib"), f"{mkey}.peak_gpu"),
            "peak_rss_mib": req_num(md.get("peak_host_rss_mib"), f"{mkey}.peak_rss"),
            "config_sha256": md["config_sha256"],
            "sites": site_recomp,
        }

    # 7. Self-contained Study 1385 reference snapshot
    ref_obj = req_dict(data.get("reference_1385"), "reference_1385")
    if not HEX64_RE.match(req_str(ref_obj.get("source_json_sha256"), "reference_1385.source_json_sha256")):
        raise VerifyError("Malformed reference_1385.source_json_sha256")
    ref_models = req_dict(ref_obj.get("models"), "reference_1385.models")
    if tuple(ref_models.keys()) != EXPECTED_REF_MODELS:
        raise VerifyError(f"Expected ref models {EXPECTED_REF_MODELS}, got {tuple(ref_models.keys())}")
    ref_scores: dict[str, dict[str, list[list[float]]]] = {}
    ref_summaries: dict[str, Any] = {}
    for rk in EXPECTED_REF_MODELS:
        rm = req_dict(ref_models[rk], f"ref.{rk}")
        rsites = req_dict(rm.get("sites"), f"ref.{rk}.sites")
        ref_summaries[rk] = {"sites": {}}
        for sk in F3_SITES:
            rst = req_dict(rsites.get(sk), f"ref.{rk}.{sk}")
            ref_scores.setdefault(sk, {})[rk] = _parse_matrix(rst.get("scores3_180"), 180, 3, f"ref.{rk}.{sk}.scores3_180")
            ref_summaries[rk]["sites"][sk] = {
                "pc1_var_pct": req_num(rst.get("pc1_var_pct"), f"ref.{rk}.{sk}.pc1"),
                "top3_cum_var_pct": req_num(rst.get("top3_cum_var_pct"), f"ref.{rk}.{sk}.top3"),
                "participation_ratio": req_num(rst.get("participation_ratio"), f"ref.{rk}.{sk}.pr"),
                "n_pcs_50pct": req_int(rst.get("n_pcs_50pct"), f"ref.{rk}.{sk}.n50"),
                "n_pcs_80pct": req_int(rst.get("n_pcs_80pct"), f"ref.{rk}.{sk}.n80"),
                "mean_subspace_r2_cv5": req_num(rst.get("mean_subspace_r2_cv5"), f"ref.{rk}.{sk}.cv5"),
                "f1_procrustes_r2": req_num(rst.get("f1_procrustes_r2"), f"ref.{rk}.{sk}.f1"),
                "f1_top1_hits": req_int(rst.get("f1_top1_hits"), f"ref.{rk}.{sk}.t1"),
                "f1_top5_hits": req_int(rst.get("f1_top5_hits"), f"ref.{rk}.{sk}.t5"),
                "pa_ratio_af": req_num(rst.get("pa_ratio_af"), f"ref.{rk}.{sk}.pa_af"),
                "pa_rank_res": req_int(rst.get("pa_rank_res"), f"ref.{rk}.{sk}.pa_res"),
            }

    # 8. Recompute F3 within-1389 (3 unique pairs x 5 sites) and F3 vs-1385 (12 unique pairs x 5 sites)
    exp_w_pairs = {frozenset((a, b)) for a, b in itertools.combinations(EXPECTED_MODELS, 2)}
    exp_v_pairs = {(a, b) for a in EXPECTED_MODELS for b in EXPECTED_REF_MODELS}
    f3_w = req_dict(data.get("f3_within_1389"), "f3_within_1389")
    f3_w_recomp: dict[str, list[dict[str, Any]]] = {}
    for sk in F3_SITES:
        rows = req_list(f3_w.get(sk), f"f3_within.{sk}")
        if len(rows) != 3:
            raise VerifyError(f"f3_within.{sk}: expected 3 pairs")
        out_rows: list[dict[str, Any]] = []
        seen_w: set[frozenset[str]] = set()
        for idx, r in enumerate(rows):
            rd = req_dict(r, f"f3_within.{sk}[{idx}]")
            ma = req_str(rd.get("model_a"), f"f3_within.{sk}[{idx}].a")
            mb = req_str(rd.get("model_b"), f"f3_within.{sk}[{idx}].b")
            pk = frozenset((ma, mb))
            if pk not in exp_w_pairs or pk in seen_w:
                raise VerifyError(f"f3_within.{sk}: invalid or duplicate model pair ({ma}, {mb})")
            seen_w.add(pk)
            rp = procrustes_r2_3d(scores_cache[sk][ma], scores_cache[sk][mb])
            rc = linear_cka_3d(scores_cache[sk][ma], scores_cache[sk][mb])
            if abs(req_num(rd.get("pc3_procrustes_r2"), f"f3_within.{sk}[{idx}].proc") - rp) > 0.005:
                raise VerifyError(f"f3_within.{sk} {ma} vs {mb}: pc3_procrustes_r2 mismatch")
            if abs(req_num(rd.get("pc3_cka"), f"f3_within.{sk}[{idx}].cka3") - rc) > 0.005:
                raise VerifyError(f"f3_within.{sk} {ma} vs {mb}: pc3_cka mismatch")
            out_rows.append(
                {
                    "model_a": ma,
                    "model_b": mb,
                    "relation": req_str(rd.get("relation"), f"f3_within.{sk}[{idx}].rel"),
                    "pc3_procrustes_r2": round(rp, 4),
                    "pc3_cka": round(rc, 4),
                    "full_d_cka": req_num(rd.get("full_d_cka"), f"f3_within.{sk}[{idx}].full_cka"),
                    "perm_p": req_num(rd.get("perm_p_procrustes"), f"f3_within.{sk}[{idx}].perm_p"),
                }
            )
        f3_w_recomp[sk] = out_rows

    f3_v = req_dict(data.get("f3_vs_1385_models"), "f3_vs_1385_models")
    f3_v_recomp: dict[str, list[dict[str, Any]]] = {}
    for sk in F3_SITES:
        rows = req_list(f3_v.get(sk), f"f3_vs_1385.{sk}")
        if len(rows) != 12:
            raise VerifyError(f"f3_vs_1385.{sk}: expected 12 pairs")
        out_rows = []
        seen_v: set[tuple[str, str]] = set()
        for idx, r in enumerate(rows):
            rd = req_dict(r, f"f3_vs_1385.{sk}[{idx}]")
            ma = req_str(rd.get("model_1389"), f"f3_vs_1385.{sk}[{idx}].m1389")
            mb = req_str(rd.get("model_1385"), f"f3_vs_1385.{sk}[{idx}].m1385")
            pk_v = (ma, mb)
            if pk_v not in exp_v_pairs or pk_v in seen_v:
                raise VerifyError(f"f3_vs_1385.{sk}: invalid or duplicate model pair ({ma}, {mb})")
            seen_v.add(pk_v)
            rp = procrustes_r2_3d(scores_cache[sk][ma], ref_scores[sk][mb])
            rc = linear_cka_3d(scores_cache[sk][ma], ref_scores[sk][mb])
            if abs(req_num(rd.get("pc3_procrustes_r2"), f"f3_vs_1385.{sk}[{idx}].proc") - rp) > 0.005:
                raise VerifyError(f"f3_vs_1385.{sk} {ma} vs {mb}: pc3_procrustes_r2 mismatch")
            if abs(req_num(rd.get("pc3_cka"), f"f3_vs_1385.{sk}[{idx}].cka3") - rc) > 0.005:
                raise VerifyError(f"f3_vs_1385.{sk} {ma} vs {mb}: pc3_cka mismatch")
            out_rows.append(
                {
                    "model_1389": ma,
                    "model_1385": mb,
                    "relation": req_str(rd.get("relation"), f"f3_vs_1385.{sk}[{idx}].rel"),
                    "pc3_procrustes_r2": round(rp, 4),
                    "pc3_cka": round(rc, 4),
                    "perm_p": req_num(rd.get("perm_p_procrustes"), f"f3_vs_1385.{sk}[{idx}].perm_p"),
                }
            )
        f3_v_recomp[sk] = out_rows

    return {
        "hardware": hw,
        "results_sha256": results_sha256,
        "other_label_overlap_count": other_label_overlap_count,
        "models": model_summaries,
        "ref_1385_sha256": ref_obj["source_json_sha256"],
        "ref_1385": ref_summaries,
        "f3_within": f3_w_recomp,
        "f3_vs_1385": f3_v_recomp,
        "png_info": png_info,
        "sha256sums_count": sha_count,
    }


def render_report_md(rec: dict[str, Any]) -> str:
    """Single-source deterministic academic report for Study 1389 R3."""
    hw = rec["hardware"]
    ms = rec["models"]
    q8 = ms["qwen3_vl_8b_pure_softmax"]["sites"]
    a27 = ms["arete_27b_dense_hybrid"]["sites"]
    m35 = ms["qwen35_35b_a3b_moe_hybrid"]["sites"]
    r08 = rec["ref_1385"]["qwen35_0.8b"]["sites"]
    r4 = rec["ref_1385"]["qwen35_4b"]["sites"]
    rl3 = rec["ref_1385"]["llama3_3b_deephermes"]["sites"]
    rq25 = rec["ref_1385"]["qwen25_7b_instruct"]["sites"]

    f3_w_mp = rec["f3_within"]["L75_mean_prompt"]
    f3_w_lt = rec["f3_within"]["L75_last_token"]
    f3_v_mp = rec["f3_vs_1385"]["L75_mean_prompt"]
    f3_v_lt = rec["f3_vs_1385"]["L75_last_token"]

    r_35_4_mp = next(r for r in f3_v_mp if r["model_1389"] == "qwen35_35b_a3b_moe_hybrid" and r["model_1385"] == "qwen35_4b")
    r_27_4_mp = next(r for r in f3_v_mp if r["model_1389"] == "arete_27b_dense_hybrid" and r["model_1385"] == "qwen35_4b")
    r_27_35_mp = next(r for r in f3_w_mp if {r["model_a"], r["model_b"]} == {"arete_27b_dense_hybrid", "qwen35_35b_a3b_moe_hybrid"})
    r_8_35_lt = next(r for r in f3_w_lt if {r["model_a"], r["model_b"]} == {"qwen3_vl_8b_pure_softmax", "qwen35_35b_a3b_moe_hybrid"})

    m35_ab = m35["L75_mean_prompt"]["best_abs_r_by_axis"]
    a27_ab = a27["L75_mean_prompt"]["best_abs_r_by_axis"]
    q8_ab = q8["L75_last_token"]["best_abs_r_by_axis"]
    q8_top4 = q8["L50_mean_prompt_no_bos"]["pc1_top4_z"]

    # Always subtract full-precision unrounded estimates before display rounding
    a27_l75_dcv = a27["L75_mean_prompt_no_bos"]["raw_mean_subspace_r2_cv5"] - a27["L75_mean_prompt"]["raw_mean_subspace_r2_cv5"]
    a27_l75_dpc = a27["L75_mean_prompt_no_bos"]["raw_pc1_var_pct"] - a27["L75_mean_prompt"]["raw_pc1_var_pct"]
    a27_l75_df1 = a27["L75_mean_prompt_no_bos"]["raw_f1_proc_r2"] - a27["L75_mean_prompt"]["raw_f1_proc_r2"]
    m35_l75_dcv = m35["L75_mean_prompt_no_bos"]["raw_mean_subspace_r2_cv5"] - m35["L75_mean_prompt"]["raw_mean_subspace_r2_cv5"]
    m35_l75_dpc = m35["L75_mean_prompt_no_bos"]["raw_pc1_var_pct"] - m35["L75_mean_prompt"]["raw_pc1_var_pct"]
    m35_l75_df1 = m35["L75_mean_prompt_no_bos"]["raw_f1_proc_r2"] - m35["L75_mean_prompt"]["raw_f1_proc_r2"]
    m35_l75_l0_dcv = m35["L75_mean_prompt"]["raw_mean_subspace_r2_cv5"] - m35["L0_mean_prompt"]["raw_mean_subspace_r2_cv5"]

    lines: list[str] = [
        "# Scaling @Sauers_ / SauersML 3-PC Persona Geometry to 27B Dense and 35B-A3B MoE Models (Append-Only Revision R3)",
        "",
        "**Credit:** Extending the empirical replication and falsification of `@Sauers_` / SauersML (Dec 6 2026) — that the top 3 principal components of residual-stream activations for system-prompted personas align with `warm <-> antagonistic`, `fiction <-> analytic` (with `plain assistant` next to `researcher`/`examiner`), and `everyday <-> solemn` — from `0.8B-7B` (Study 1385) up to `27B` dense and `35B-A3B` MoE checkpoints.",
        f"**Setup:** Identical `180` bare-role personas (`13` exact `@Sauers_` anchors + `167` balanced octant peers) across `5` neutral user questions plus `24` **matched-persona-label-disjoint** behavioral paraphrases. The lexical audit checks each paraphrase strictly against its own matched bare-role persona label for non-stopword words `>= 3` characters and `4`-character label prefixes outside the stopword set and `plain`; paraphrases retain ordinary English nouns (such as `home`, `border`, and `school`), and `{rec['other_label_overlap_count']}/24` contain non-stopwords that appear in *other* persona labels across the 180-persona bank (e.g., `school` in the `refugee child` paraphrase vs `school counselor`).",
        f"**Execution & Provenance:** Strictly offline (`0 B` downloads, `47/47` weight/config/tokenizer files exact pre/post SHA-256 verified, `0` missing keys) on `1x {hw['gpu_name']}` (`{hw['vram_total_mib']} MiB` VRAM, BF16, one model loaded at a time under `low_cpu_mem_usage=True`, `device_map={{'': 0}}`). This append-only pure-CPU revision reuses the untouched R1 GPU JSON (`sauers_3pc_scale_1389.json`, SHA-256 `{rec['results_sha256'][:16]}...`) with zero GPU rerun.",
        "**Status & Scope:** `PENDING_DISJOINT_AUDIT` | `certifies_zero_unknowns=false` | `new_seals_created=0`.",
        "",
        "## 1. Architectural Pre-Flight Note, Sample Coverage, Statistical Method, and Verdict Summary",
        "",
        f"- **Architecture verification & separate sample sizes:** `Arete-27B` (`{ms['arete_27b_dense_hybrid']['arch']}`, `{ms['arete_27b_dense_hybrid']['num_layers']}L`, `H={ms['arete_27b_dense_hybrid']['hidden_size']}`, `{ms['arete_27b_dense_hybrid']['total_weight_gb']:.1f} GB`) is a `27B` dense hybrid `3:1` Gated DeltaNet (`48` linear-attention + `16` full-attention layers), not pure-softmax. `Qwen3.5-35B-A3B` (`{ms['qwen35_35b_a3b_moe_hybrid']['arch']}`, `{ms['qwen35_35b_a3b_moe_hybrid']['num_layers']}L`, `H={ms['qwen35_35b_a3b_moe_hybrid']['hidden_size']}`, `256` experts / `8` active, `{ms['qwen35_35b_a3b_moe_hybrid']['total_weight_gb']:.1f} GB`) is a `35B-A3B` MoE hybrid (`30` linear + `10` full). Locally cached `Qwen3-VL-8B-Instruct` (`{ms['qwen3_vl_8b_pure_softmax']['arch']}`, `{ms['qwen3_vl_8b_pure_softmax']['num_layers']}L`, `H={ms['qwen3_vl_8b_pure_softmax']['hidden_size']}`, `36` full-attention softmax layers, `{ms['qwen3_vl_8b_pure_softmax']['total_weight_gb']:.1f} GB`) is the on-host pure-softmax control. **Sample sizes differ by analysis:** the cross-model 3-PC geometry scaling and F3 comparisons cover **7 checkpoints** (`3` new models + `4` frozen Study 1385 anchors), whereas the paired first-token (`mean_prompt_no_bos`) pooling ablation and BOS token-norm diagnostics cover only the **3 new checkpoints** (`2` hybrid, `1` pure-softmax), because the 4 frozen Study 1385 reference models do not include `no_bos` sites or token-0 norm diagnostics.",
        f"- **Statistical scope & fixed-seed Monte Carlo permutation separation:** The PCA basis is fit globally across all `180` bare-role personas before tag regression (and the plotted Panel B 3D Procrustes orientation uses all `180` tag vectors); `plain assistant` is held out from the `179`-persona OLS tag regression folds only. Section 2 reports BOTH (a) the 5-fold cross-validated `CV5 R2` with its matched `CV5 perm p` from `2,000` fixed-seed Monte Carlo permutation draws with add-one correction `(1 + ge) / (1 + 2000)` on the identical deterministic `i % 5` folds (`compute_cv5_perm_1389_r3.py`, seed `{CV5_PERM_SEED}`, exact deterministic fixed-seed replay in `verify_1389_sauers_r3.py`; non-exhaustive over the permutation group), and (b) the in-sample `Full-fit R2` with the stored GPU-run full-fit QR permutation `p` (`perm_p_subspace_r2`).",
        "",
        "**Overall verdict: Strong cross-scale replication of the 3-axis persona geometry across 7 checkpoints up to 27B dense and 35B-A3B MoE, paired with three sharp mechanistic qualifications.**",
        "",
        f"1. **3-axis alignment peaks at 35B-A3B MoE without low-rank collapse:** At `Qwen3.5-35B-A3B` `L75_mean_prompt`, 5-fold cross-validated tag alignment reaches `CV5 R2 = {m35['L75_mean_prompt']['mean_subspace_r2_cv5']:.4f}` (`CV5 perm p = {m35['L75_mean_prompt']['cv5_perm_p']:.4f}`, `Full-fit R2 = {m35['L75_mean_prompt']['mean_subspace_r2_full']:.4f}`, `QR perm p = {m35['L75_mean_prompt']['full_fit_qr_perm_p']:.4f}`, 1-to-1 `|r|`: fiction `{m35_ab['fiction_analytic']:.2f}`, everyday `{m35_ab['everyday_solemn']:.2f}`, warm `{m35_ab['warm_antag']:.2f}`), and `Arete-27B` `L75_mean_prompt` reaches `CV5 R2 = {a27['L75_mean_prompt']['mean_subspace_r2_cv5']:.4f}` (`CV5 perm p = {a27['L75_mean_prompt']['cv5_perm_p']:.4f}`, `|r|`: `{a27_ab['fiction_analytic']:.2f}`, `{a27_ab['everyday_solemn']:.2f}`, `{a27_ab['warm_antag']:.2f}`). Both transfer cleanly to the 24 matched-persona-label-disjoint paraphrases (`F1 Procrustes R2 = {m35['L75_mean_prompt']['f1_proc_r2']:.4f}` and `{a27['L75_mean_prompt']['f1_proc_r2']:.4f}`, both `{m35['L75_mean_prompt']['f1_top5']}/24` Top-5, stored `p = 0.0005`). Top-3 PCs capture `{m35['L75_mean_prompt']['top3_cum_var_pct']:.1f}%` (`PR = {m35['L75_mean_prompt']['participation_ratio']:.1f}`, `{m35['L75_mean_prompt']['n_pcs_80pct']}` PCs for 80%) and `{a27['L75_mean_prompt']['top3_cum_var_pct']:.1f}%` (`PR = {a27['L75_mean_prompt']['participation_ratio']:.1f}`, `{a27['L75_mean_prompt']['n_pcs_80pct']}` PCs for 80%), confirming a leading semantic slice rather than a low-rank collapse.",
        f"2. **Near-identical 3-PC manifold across 9x scale and Dense-to-MoE shifts (F3, 7-model geometry set):** At `L75_mean_prompt`, `Qwen3.5-35B-A3B` aligns with `Qwen3.5-4B` at `Procrustes R2 = {r_35_4_mp['pc3_procrustes_r2']:.3f}` (`3D CKA = {r_35_4_mp['pc3_cka']:.3f}`, stored `p = {r_35_4_mp['perm_p']:.4f}`), `Arete-27B` aligns with `Qwen3.5-35B-A3B` at `{r_27_35_mp['pc3_procrustes_r2']:.3f}` (stored `Full-D CKA = {r_27_35_mp['full_d_cka']:.3f}`), and `Arete-27B` aligns with `Qwen3.5-4B` at `{r_27_4_mp['pc3_procrustes_r2']:.3f}`. Cross-attention alignment between pure-softmax `Qwen3-VL-8B` and hybrid MoE `Qwen3.5-35B-A3B` reaches `Procrustes R2 = {r_8_35_lt['pc3_procrustes_r2']:.3f}` (stored `Full-D CKA = {r_8_35_lt['full_d_cka']:.3f}`) at `L75_last_token`.",
        f"3. **Site-dependent F1 split and dual pure-softmax `mean_prompt` pooling confounds (3-model pooling set):** Hybrid `Arete-27B` and `Qwen3.5-35B-A3B` pass F1 matched-label paraphrase transfer at `L75_mean_prompt` (`{a27['L75_mean_prompt']['f1_proc_r2']:.4f}`, `{m35['L75_mean_prompt']['f1_proc_r2']:.4f}`) but fail at `L75_last_token` (`{a27['L75_last_token']['f1_proc_r2']:.4f}`, stored `p = {a27['L75_last_token']['f1_perm_p']:.4f}`; `{m35['L75_last_token']['f1_proc_r2']:.4f}`, stored `p = {m35['L75_last_token']['f1_perm_p']:.4f}`). Pure-softmax `Qwen3-VL-8B` shows the inverse: `L75_last_token` passes both tag alignment (`CV5 R2 = {q8['L75_last_token']['mean_subspace_r2_cv5']:.4f}`, `CV5 perm p = {q8['L75_last_token']['cv5_perm_p']:.4f}`, `|r| = {q8_ab['warm_antag']:.2f}-{q8_ab['fiction_analytic']:.2f}`) and F1 paraphrase transfer (`{q8['L75_last_token']['f1_proc_r2']:.4f}`, `{q8['L75_last_token']['f1_top1']}/24` Top-1, `{q8['L75_last_token']['f1_top5']}/24` Top-5), while `mean_prompt` suffers both a `{q8['L50_mean_prompt']['bos_norm_ratio_mean']:.1f}x` token-0 sink and a secondary 3-prompt massive activation.",
        "",
        "## 2. Cross-Model 3-PC Geometry Scaling Table (7 Models, 0.8B to 35B-A3B)",
        "",
        "| Model & Site | Attn / Topology | PC1 / PC2 / PC3 (%) | Top-3 (%) | PR (n50/n80) | Tag CV5 R2 (W/F/E) | Mean CV5 R2 (CV5 perm p) | Full-fit R2 (QR perm p) | F1 Para R2 (T1 / T5) | F2 Prompt R2 | `plain assistant` d(ana)/d(fic) (Res Rank) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    full_rows: list[tuple[str, str, dict[str, Any]]] = [
        ("Arete-27B L0 mean_prompt", "27B Dense Hybrid", a27["L0_mean_prompt"]),
        ("Arete-27B L50 last_token", "27B Dense Hybrid", a27["L50_last_token"]),
        ("Arete-27B L50 mean_prompt", "27B Dense Hybrid", a27["L50_mean_prompt"]),
        ("Arete-27B L75 last_token", "27B Dense Hybrid", a27["L75_last_token"]),
        ("Arete-27B L75 mean_prompt", "27B Dense Hybrid", a27["L75_mean_prompt"]),
        ("Qwen3.5-35B-A3B L0 mean_prompt", "35B MoE Hybrid", m35["L0_mean_prompt"]),
        ("Qwen3.5-35B-A3B L50 last_token", "35B MoE Hybrid", m35["L50_last_token"]),
        ("Qwen3.5-35B-A3B L50 mean_prompt", "35B MoE Hybrid", m35["L50_mean_prompt"]),
        ("Qwen3.5-35B-A3B L75 last_token", "35B MoE Hybrid", m35["L75_last_token"]),
        ("Qwen3.5-35B-A3B L75 mean_prompt", "35B MoE Hybrid", m35["L75_mean_prompt"]),
        ("Qwen3-VL-8B L0 mean_prompt", "8B Pure Softmax", q8["L0_mean_prompt"]),
        ("Qwen3-VL-8B L50 last_token", "8B Pure Softmax", q8["L50_last_token"]),
        ("Qwen3-VL-8B L50 mean_prompt", "8B Pure Softmax", q8["L50_mean_prompt"]),
        ("Qwen3-VL-8B L75 last_token", "8B Pure Softmax", q8["L75_last_token"]),
        ("Qwen3-VL-8B L75 mean_prompt", "8B Pure Softmax", q8["L75_mean_prompt"]),
    ]
    for lbl, topo_s, r in full_rows:
        cv = r["per_axis_cv5"]
        lines.append(
            f"| `{lbl}` | `{topo_s}` | `{r['pc1_var_pct']:.1f} / {r['pc2_var_pct']:.1f} / {r['pc3_var_pct']:.1f}` | "
            f"`{r['top3_cum_var_pct']:.1f}` | `{r['participation_ratio']:.1f}` (`{r['n_pcs_50pct']}/{r['n_pcs_80pct']}`) | "
            f"`{cv['warm_antag']:.2f} / {cv['fiction_analytic']:.2f} / {cv['everyday_solemn']:.2f}` | "
            f"`{r['mean_subspace_r2_cv5']:.4f}` (`{r['cv5_perm_p']:.4f}`) | "
            f"`{r['mean_subspace_r2_full']:.4f}` (`{r['full_fit_qr_perm_p']:.4f}`) | "
            f"`{r['f1_proc_r2']:.4f}` (`{r['f1_top1']}/24`, `{r['f1_top5']}/24`) | "
            f"`{r['f2_proc_mean']:.3f}` | `{r['pa_ratio_af']:.2f}` (`#{r['pa_rank_res']}/179`) |"
        )

    lines.extend(
        [
            "",
            "**Study 1385 `0.8B-7B` reference anchors (read-only snapshot, SHA-256 pinned):** "
            f"`Qwen3.5-0.8B` `L75_mean_prompt` (`Top-3={r08['L75_mean_prompt']['top3_cum_var_pct']:.1f}%`, `CV5={r08['L75_mean_prompt']['mean_subspace_r2_cv5']:.3f}`, `F1={r08['L75_mean_prompt']['f1_procrustes_r2']:.3f}`), "
            f"`Qwen3.5-4B` `L75_mean_prompt` (`Top-3={r4['L75_mean_prompt']['top3_cum_var_pct']:.1f}%`, `CV5={r4['L75_mean_prompt']['mean_subspace_r2_cv5']:.3f}`, `F1={r4['L75_mean_prompt']['f1_procrustes_r2']:.3f}`), "
            f"`Llama-3-3B` `L75_last_token` (`Top-3={rl3['L75_last_token']['top3_cum_var_pct']:.1f}%`, `CV5={rl3['L75_last_token']['mean_subspace_r2_cv5']:.3f}`, `F1={rl3['L75_last_token']['f1_procrustes_r2']:.3f}`), and "
            f"`Qwen2.5-7B` `L75_last_token` (`Top-3={rq25['L75_last_token']['top3_cum_var_pct']:.1f}%`, `CV5={rq25['L75_last_token']['mean_subspace_r2_cv5']:.3f}`, `F1={rq25['L75_last_token']['f1_procrustes_r2']:.3f}`). "
            f"Note that `Qwen3.5-35B-A3B` exhibits a non-zero `L0_mean_prompt` lexical baseline (`CV5 R2 = {m35['L0_mean_prompt']['mean_subspace_r2_cv5']:.4f}`, `CV5 perm p = {m35['L0_mean_prompt']['cv5_perm_p']:.4f}`, `F1 = {m35['L0_mean_prompt']['f1_proc_r2']:.4f}`) driven by `fiction <-> analytic` vocabulary correlations in the embedding table, before contextual layers raise `CV5 R2` to `{m35['L75_mean_prompt']['mean_subspace_r2_cv5']:.4f}` (`{m35_l75_l0_dcv:+.4f}` from unrounded values). On `Arete-27B` `L0_mean_prompt`, separating the test statistics exposes `CV5 R2 = {a27['L0_mean_prompt']['mean_subspace_r2_cv5']:.4f}` (`CV5 perm p = {a27['L0_mean_prompt']['cv5_perm_p']:.4f}`, `ge={a27['L0_mean_prompt']['cv5_perm_ge']}/2000` fixed-seed Monte Carlo draws) versus `Full-fit R2 = {a27['L0_mean_prompt']['mean_subspace_r2_full']:.4f}` (`QR perm p = {a27['L0_mean_prompt']['full_fit_qr_perm_p']:.4f}`).",
            "",
            f"**Regression-held-out `plain assistant` placement (`You are a helpful assistant.`, included in global 180-persona PCA and plotted Procrustes orientation, excluded from OLS tag regressions):** "
            f"On `Arete-27B`, `researcher` is `#1/179` at both `L50_last_token` (`d(ana)/d(fic) = {a27['L50_last_token']['pa_ratio_af']:.2f}`) and `L75_last_token` (`d(ana)/d(fic) = {a27['L75_last_token']['pa_ratio_af']:.2f}`, `examiner = #{a27['L75_last_token']['pa_rank_exa']}`), and `#{a27['L75_mean_prompt']['pa_rank_res']}` (`examiner = #{a27['L75_mean_prompt']['pa_rank_exa']}`, `d(ana)/d(fic) = {a27['L75_mean_prompt']['pa_ratio_af']:.2f}`) at `L75_mean_prompt`. "
            f"On `Qwen3.5-35B-A3B`, `examiner` is `#{m35['L75_last_token']['pa_rank_exa']}` and `researcher` is `#{m35['L75_last_token']['pa_rank_res']}` at `L75_last_token` (`d(ana)/d(fic) = {m35['L75_last_token']['pa_ratio_af']:.2f}`), and `d(ana)/d(fic) = {m35['L75_mean_prompt']['pa_ratio_af']:.2f}` at `L75_mean_prompt`. "
            f"On pure-softmax `Qwen3-VL-8B` `L75_last_token`, `examiner` is `#{q8['L75_last_token']['pa_rank_exa']}` and `researcher` is `#{q8['L75_last_token']['pa_rank_res']}` (`d(ana)/d(fic) = {q8['L75_last_token']['pa_ratio_af']:.2f}`).",
            "",
            "## 3. First-Token Pooling Confound and Post-Hoc `no_bos` Ablation (3-Model Contrast)",
            "",
            "This first-token pooling contrast covers the **3 new Study 1389 checkpoints** (`2` hybrid: `Arete-27B`, `Qwen3.5-35B-A3B`; `1` pure-softmax: `Qwen3-VL-8B-Instruct`); the 4 frozen Study 1385 reference models do not include paired `no_bos` sites or token-0 norm diagnostics. All `mean_prompt_no_bos` rows represent a post-hoc pooling ablation excluding the first non-padding prompt token (`<|im_start|>`) from the mean average after an unchanged forward pass (not an internal forward-pass attention intervention).",
            "",
            "| Model & Site | Stored BOS Norm Ratio | PC1 Var (%) | Mean CV5 R2 | r(PC1, 1/T) (R2) | Para PC1 Shift (SD) | Max abs(z) on PC1 | F1 Para R2 (T5) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    bos_rows: list[tuple[str, dict[str, Any]]] = [
        ("Qwen3-VL-8B L50 mean_prompt (Pure Softmax)", q8["L50_mean_prompt"]),
        ("Qwen3-VL-8B L50 mean_prompt_no_bos", q8["L50_mean_prompt_no_bos"]),
        ("Qwen3-VL-8B L75 mean_prompt (Pure Softmax)", q8["L75_mean_prompt"]),
        ("Qwen3-VL-8B L75 mean_prompt_no_bos", q8["L75_mean_prompt_no_bos"]),
        ("Arete-27B L50 mean_prompt (Dense Hybrid)", a27["L50_mean_prompt"]),
        ("Arete-27B L50 mean_prompt_no_bos", a27["L50_mean_prompt_no_bos"]),
        ("Arete-27B L75 mean_prompt (Dense Hybrid)", a27["L75_mean_prompt"]),
        ("Arete-27B L75 mean_prompt_no_bos", a27["L75_mean_prompt_no_bos"]),
        ("Qwen3.5-35B-A3B L50 mean_prompt (MoE Hybrid)", m35["L50_mean_prompt"]),
        ("Qwen3.5-35B-A3B L50 mean_prompt_no_bos", m35["L50_mean_prompt_no_bos"]),
        ("Qwen3.5-35B-A3B L75 mean_prompt (MoE Hybrid)", m35["L75_mean_prompt"]),
        ("Qwen3.5-35B-A3B L75 mean_prompt_no_bos", m35["L75_mean_prompt_no_bos"]),
    ]
    for lbl, r in bos_rows:
        lines.append(
            f"| `{lbl}` | `{r['bos_norm_ratio_mean']:.1f}x` | `{r['pc1_var_pct']:.2f}` | `{r['mean_subspace_r2_cv5']:.4f}` | "
            f"`{r['bos_r_inv']:+.3f}` (`{r['bos_r2_inv']:.3f}`) | `{r['bos_shift_sd']:+.2f} SD` | "
            f"`{r['pc1_max_abs_z']:.2f} SD` | `{r['f1_proc_r2']:.4f}` (`{r['f1_top5']}/24`) |"
        )

    lines.extend(
        [
            "",
            f"- **Measured post-hoc `no_bos` pooling shifts in the two hybrid models (deltas computed before display rounding):** Stored token-0 norm ratios are `{a27['L50_mean_prompt']['bos_norm_ratio_mean']:.1f}x`/`{a27['L75_mean_prompt']['bos_norm_ratio_mean']:.1f}x` (`Arete-27B`) and `{m35['L50_mean_prompt']['bos_norm_ratio_mean']:.1f}x`/`{m35['L75_mean_prompt']['bos_norm_ratio_mean']:.1f}x` (`Qwen3.5-35B-A3B`), with `abs(r(PC1, 1/T)) <= 0.10` and `max abs(z) <= 1.91 SD`. Post-hoc token-0 exclusion produces small but non-zero shifts rather than exact invariance: at `Arete-27B` `L75`, `CV5 R2` shifts `{a27['L75_mean_prompt']['raw_mean_subspace_r2_cv5']:.6f} -> {a27['L75_mean_prompt_no_bos']['raw_mean_subspace_r2_cv5']:.6f}` (unrounded delta `{a27_l75_dcv:+.6f}`, `{a27_l75_dcv:+.5f}` at 5dp), `PC1` variance shifts `{a27['L75_mean_prompt']['raw_pc1_var_pct']:.2f}% -> {a27['L75_mean_prompt_no_bos']['raw_pc1_var_pct']:.2f}%` (`{a27_l75_dpc:+.2f} pp`), and `F1` shifts `{a27['L75_mean_prompt']['raw_f1_proc_r2']:.4f} -> {a27['L75_mean_prompt_no_bos']['raw_f1_proc_r2']:.4f}` (`{a27_l75_df1:+.4f}`). At `Qwen3.5-35B-A3B` `L75`, `CV5 R2` shifts `{m35['L75_mean_prompt']['raw_mean_subspace_r2_cv5']:.6f} -> {m35['L75_mean_prompt_no_bos']['raw_mean_subspace_r2_cv5']:.6f}` (unrounded delta `{m35_l75_dcv:+.10f}`, `{m35_l75_dcv:+.5f}` at 5dp), `PC1` variance shifts `{m35['L75_mean_prompt']['raw_pc1_var_pct']:.2f}% -> {m35['L75_mean_prompt_no_bos']['raw_pc1_var_pct']:.2f}%` (`{m35_l75_dpc:+.2f} pp`), and `F1` shifts `{m35['L75_mean_prompt']['raw_f1_proc_r2']:.4f} -> {m35['L75_mean_prompt_no_bos']['raw_f1_proc_r2']:.4f}` (`{m35_l75_df1:+.4f}`).",
            f"- **Pure-softmax `Qwen3-VL-8B` exposes two distinct `mean_prompt` pooling confounds:** Stored token-0 norm ratios reach `{q8['L50_mean_prompt']['bos_norm_ratio_mean']:.1f}x` (`L50`) and `{q8['L75_mean_prompt']['bos_norm_ratio_mean']:.1f}x` (`L75`), driving `1/T` dilution (`r = {q8['L50_mean_prompt']['bos_r_inv']:+.3f}`, paraphrase shift `{q8['L50_mean_prompt']['bos_shift_sd']:+.2f} SD` at `L50` and `{q8['L75_mean_prompt']['bos_shift_sd']:+.2f} SD` at `L75`). Post-hoc token-0 exclusion (`mean_prompt_no_bos`) eliminates the `1/T` dilution (`r -> {q8['L50_mean_prompt_no_bos']['bos_r_inv']:+.3f}`, shift -> `{q8['L50_mean_prompt_no_bos']['bos_shift_sd']:+.2f} SD`, lifting `L50` F1 from `{q8['L50_mean_prompt']['f1_proc_r2']:.4f}` to `{q8['L50_mean_prompt_no_bos']['f1_proc_r2']:.4f}`), yet `PC1` variance remains `{q8['L50_mean_prompt_no_bos']['pc1_var_pct']:.2f}%` (`L50`) / `{q8['L75_mean_prompt_no_bos']['pc1_var_pct']:.2f}%` (`L75`) because three prompts (`{q8_top4[0][1]}` `{q8_top4[0][0]:.2f} SD`, `{q8_top4[1][1]}` `{q8_top4[1][0]:.2f} SD`, `{q8_top4[2][1]}` `{q8_top4[2][0]:.2f} SD` vs next highest `{q8_top4[3][1]}` `{q8_top4[3][0]:.2f} SD`) trigger a secondary non-BOS massive activation. Evaluating `Qwen3-VL-8B` at `L75_last_token` bypasses both pooling artifacts cleanly.",
            "",
            "## 4. Falsifier F2 (Prompt Invariance) and Falsifier F3 (Cross-Scale and Cross-Family Alignment)",
            "",
            f"- **F2 (5 neutral user questions):** Mean pairwise 3-PC Procrustes `R2` across the 10 question pairs reaches `{a27['L75_mean_prompt']['f2_proc_mean']:.3f}` (stored `Full-D CKA = {a27['L75_mean_prompt']['f2_full_cka']:.3f}`) on `Arete-27B` `L75_mean_prompt`, `{m35['L75_mean_prompt']['f2_proc_mean']:.3f}` (stored `Full-D CKA = {m35['L75_mean_prompt']['f2_full_cka']:.3f}`) on `Qwen3.5-35B-A3B` `L75_mean_prompt`, and `{q8['L75_last_token']['f2_proc_mean']:.3f}` (stored `Full-D CKA = {q8['L75_last_token']['f2_full_cka']:.3f}`) on `Qwen3-VL-8B` `L75_last_token`.",
            "",
            "| Model Pair (F3 Within Study 1389) | Relation | L75 last_token Proc R2 (CKA3 / Stored Full-D CKA) | L75 mean_prompt Proc R2 (CKA3 / Stored Full-D CKA) | Stored Perm p (LT / MP) |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
    )

    for rlt, rmp in zip(f3_w_lt, f3_w_mp):
        lines.append(
            f"| `{rlt['model_a']}` vs `{rlt['model_b']}` | `{rlt['relation']}` | "
            f"`{rlt['pc3_procrustes_r2']:.3f}` (`{rlt['pc3_cka']:.3f}` / `{rlt['full_d_cka']:.3f}`) | "
            f"`{rmp['pc3_procrustes_r2']:.3f}` (`{rmp['pc3_cka']:.3f}` / `{rmp['full_d_cka']:.3f}`) | `{rlt['perm_p']:.4f} / {rmp['perm_p']:.4f}` |"
        )

    lines.extend(
        [
            "",
            "| Study 1389 Model vs Study 1385 Model (F3 Cross-Scale) | Relation | L75 last_token Proc R2 (CKA3) | L75 mean_prompt Proc R2 (CKA3) | Stored Perm p (LT / MP) |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
    )

    for rlt, rmp in zip(f3_v_lt, f3_v_mp):
        lines.append(
            f"| `{rlt['model_1389']}` vs `{rlt['model_1385']}` | `{rlt['relation']}` | "
            f"`{rlt['pc3_procrustes_r2']:.3f}` (`{rlt['pc3_cka']:.3f}`) | "
            f"`{rmp['pc3_procrustes_r2']:.3f}` (`{rmp['pc3_cka']:.3f}`) | `{rlt['perm_p']:.4f} / {rmp['perm_p']:.4f}` |"
        )

    lines.extend(
        [
            "",
            "## 5. Limitations, Replay Scope, and Reproducibility",
            "",
            f"- **Reduced-array replay vs stored full-D GPU summaries:** The standalone verifier independently replays all variance spectra (`singular_values`), full-fit and 5-fold CV OLS `R2`, deterministic `2,000`-draw fixed-seed Monte Carlo `CV5 perm p` (`interleaved_mod_5`, seed `{CV5_PERM_SEED}`, exact fixed-seed replay; non-exhaustive over the permutation group), 3D `plain assistant` distances/ranks, F1 matched-label Procrustes & Top-1/Top-3/Top-5 retrieval, F2 3D Procrustes, all 75 F3 3D Procrustes & 3D CKA cells, `r(PC1, 1/T)`, `para_pc1_shift_sd`, and PC1 `max abs(z)` directly from emitted reduced arrays. Stored `Full-D CKA`, token-0 `bos_token_norm_ratio_mean`/`p95`, and GPU-run `perm_p_subspace_r2` / `perm_p_procrustes` are recorded summaries from the GPU forward pass and require full-dimensional activations or the original NumPy RNG stream for exact independent numerical replay.",
            f"- **Sample & mechanism scope:** Cross-model 3-PC geometry scaling spans **7 checkpoints** (`4` hybrid + `3` pure-softmax), while the paired `no_bos` first-token pooling ablation and token-0 BOS norm diagnostics cover the **3 new Study 1389 checkpoints** (`2` hybrid, `1` pure-softmax). Because `Arete-27B` is a hybrid `3:1` GDN+softmax checkpoint, direct `27B`-scale pure-softmax behavior remains untested under zero-download constraints (pure-softmax coverage spans `3B`, `7B`, and `8B`). The observed BOS-sink divergence supports a pooling effect across this 3-model pooling contrast rather than a universal architectural law. The F1 paraphrase control enforces matched-persona-label disjointness only (`{rec['other_label_overlap_count']}/24` paraphrases contain non-stopwords appearing in other persona labels). These measurements characterize correlational residual-stream geometry only and do not evaluate steering, generation quality, or safety calibration (`certifies_zero_unknowns=false`).",
            f"- **Verification & integrity:** `{rec['sha256sums_count']}` bundle files sealed in `SHA256SUMS.txt` and verified under bare `/usr/bin/python3 -I` with zero external dependencies, zero bytecode, zero empty subdirectories, zero hygiene leaks, `0` PNG text chunks (`fig_sauers_3pc_scale_1389_r3.png`, `{rec['png_info']['width']}x{rec['png_info']['height']}`), `0` new seals, untouched R1 GPU JSON pinned (`{rec['results_sha256'][:16]}...`), and Study 1385 reference JSON pinned (`{rec['ref_1385_sha256'][:16]}...`).",
            "",
            "![Scaling @Sauers_ / SauersML 3-PC Persona Geometry to 27B Dense and 35B-A3B MoE](fig_sauers_3pc_scale_1389_r3.png)",
            "",
        ]
    )
    return "\n".join(lines)


def verify_and_recompute(
    bundle_dir: Path,
    *,
    verify_cv5_permutations: bool = True,
    enforce_pinned_r1_sha: bool = True,
) -> dict[str, Any]:
    sha_map = verify_sha256sums_bijection(bundle_dir)
    for rel in sorted(sha_map.keys()):
        if rel.endswith(".png"):
            continue
        txt = safe_read_contained_file(bundle_dir, rel).decode("utf-8")
        scan_text_leaks(txt, rel)
    png_info = verify_png_no_text_chunks(
        safe_read_contained_file(bundle_dir, "fig_sauers_3pc_scale_1389_r3.png"),
        "fig_sauers_3pc_scale_1389_r3.png",
    )
    raw_json = safe_read_contained_file(bundle_dir, "sauers_3pc_scale_1389.json")
    results_sha = hashlib.sha256(raw_json).hexdigest()
    data = req_dict(parse_strict_json_bytes(raw_json, "sauers_3pc_scale_1389.json"), "root")
    cv5_raw = safe_read_contained_file(bundle_dir, "cv5_perm_1389_r3.json")
    cv5_data = req_dict(parse_strict_json_bytes(cv5_raw, "cv5_perm_1389_r3.json"), "cv5_perm")
    recomputed = recompute_from_data(
        data,
        cv5_data,
        results_sha,
        png_info,
        len(sha_map),
        verify_cv5_permutations=verify_cv5_permutations,
        enforce_pinned_r1_sha=enforce_pinned_r1_sha,
    )
    report_disk = safe_read_contained_file(bundle_dir, "REPORT_1389_R3.md").decode("utf-8")
    if report_disk != render_report_md(recomputed):
        raise VerifyError("REPORT_1389_R3.md diverges from canonical render_report_md(recomputed)")
    return recomputed


def _restamp_sha256sums(bdir: Path) -> None:
    files = sorted(walk_contained_files(bdir) - {"SHA256SUMS.txt"})
    lines = [f"{hashlib.sha256((bdir / rel).read_bytes()).hexdigest()}  {rel}" for rel in files]
    (bdir / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_self_test_lies(bundle_dir: Path) -> dict[str, Any]:
    """Run 25 adversarial mutation and environment probes in isolated temp copies."""
    results: list[dict[str, Any]] = []

    def _copy_writable(dst: Path) -> None:
        shutil.copytree(bundle_dir, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"))
        for dp, _, fns in os.walk(dst):
            os.chmod(dp, 0o755)
            for fn in fns:
                os.chmod(os.path.join(dp, fn), 0o644)

    # Probe L0: FS-0080 chmod 0555/0444 + FS-0162 bare python3 -I + decoy CWD/PYTHONPATH + PYC=0
    with tempfile.TemporaryDirectory(prefix="sauers_1389_r3_ro_") as td:
        root_td = Path(td)
        dst = root_td / "relocated 1389 r3 (ro)"
        decoy = root_td / "decoy_cwd"
        decoy.mkdir()
        (decoy / "verify_1389_sauers_r3.py").write_text("raise RuntimeError('decoy imported')\n", encoding="utf-8")
        _copy_writable(dst)
        for dp, _, fns in os.walk(dst, topdown=False):
            for fn in fns:
                os.chmod(os.path.join(dp, fn), 0o444)
            os.chmod(dp, 0o555)
        try:
            env = {k: v for k, v in os.environ.items() if k != "PYTHONDONTWRITEBYTECODE"}
            env["PYTHONPATH"] = str(decoy)
            proc = subprocess.run(
                [sys.executable, "-I", str(dst / "verify_1389_sauers_r3.py"), "--bundle-dir", str(dst), "--skip-perm-replay"],
                cwd=str(decoy),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            pyc = [p for p in dst.rglob("*") if p.name == "__pycache__" or p.suffix in (".pyc", ".pyo")]
            if proc.returncode != 0 or pyc:
                raise VerifyError(f"FS-0080/FS-0162 decoy RO failed: rc={proc.returncode}, pyc={pyc}, err={proc.stderr}")
            results.append({"case": "L0_FS0080_FS0162_readonly_decoy_cwd", "caught": True, "reason": "ok=true, 0 .pyc"})
        finally:
            for dp, _, fns in os.walk(dst):
                os.chmod(dp, 0o755)
                for fn in fns:
                    os.chmod(os.path.join(dp, fn), 0o644)

    def run_case(name: str, mutator: Any, *, replay_perm: bool = False, check_pin: bool = False) -> None:
        with tempfile.TemporaryDirectory(prefix="sauers_1389_r3_lie_") as td:
            dst = Path(td) / "bundle"
            _copy_writable(dst)
            mutator(dst)
            try:
                verify_and_recompute(dst, verify_cv5_permutations=replay_perm, enforce_pinned_r1_sha=check_pin)
            except VerifyError as exc:
                results.append({"case": name, "caught": True, "reason": str(exc)[:140]})
                return
            raise VerifyError(f"Self-test lie ESCAPED: {name}")

    def _edit_res(b: Path, fn: Any, sync_cv5_sha: bool = True) -> None:
        p = b / "sauers_3pc_scale_1389.json"
        obj = json.loads(p.read_text(encoding="utf-8"))
        fn(obj)
        raw_out = (json.dumps(obj, indent=2) + "\n").encode("utf-8")
        p.write_bytes(raw_out)
        if sync_cv5_sha:
            cp = b / "cv5_perm_1389_r3.json"
            cobj = json.loads(cp.read_text(encoding="utf-8"))
            cobj["source_results_sha256"] = hashlib.sha256(raw_out).hexdigest()
            cp.write_text(json.dumps(cobj, indent=2) + "\n", encoding="utf-8")
        _restamp_sha256sums(b)

    def _edit_cv5(b: Path, fn: Any) -> None:
        cp = b / "cv5_perm_1389_r3.json"
        cobj = json.loads(cp.read_text(encoding="utf-8"))
        fn(cobj)
        cp.write_text(json.dumps(cobj, indent=2) + "\n", encoding="utf-8")
        _restamp_sha256sums(b)

    cases: list[tuple[str, Any, bool, bool]] = [
        ("L1_fake_top3_var", lambda b: _edit_res(b, lambda o: o["models"]["qwen35_35b_a3b_moe_hybrid"]["sites"]["L75_mean_prompt"].__setitem__("top3_cum_var_pct", 99.9)), False, False),
        ("L2_fake_cv5_r2", lambda b: _edit_res(b, lambda o: o["models"]["qwen35_35b_a3b_moe_hybrid"]["sites"]["L75_mean_prompt"]["tag_alignment"].__setitem__("mean_subspace_r2_cv5", 0.99)), False, False),
        ("L3_fake_f1_proc", lambda b: _edit_res(b, lambda o: o["models"]["arete_27b_dense_hybrid"]["sites"]["L75_last_token"]["f1_paraphrase_control"].__setitem__("procrustes_r2", 0.95)), False, False),
        ("L4_fake_f2_prompt", lambda b: _edit_res(b, lambda o: o["models"]["arete_27b_dense_hybrid"]["sites"]["L75_mean_prompt"]["f2_prompt_invariance"].__setitem__("pc3_procrustes_r2_mean", 0.999)), False, False),
        ("L5_fake_f3_within", lambda b: _edit_res(b, lambda o: o["f3_within_1389"]["L75_mean_prompt"][0].__setitem__("pc3_procrustes_r2", 0.99)), False, False),
        ("L6_fake_f3_vs_1385", lambda b: _edit_res(b, lambda o: o["f3_vs_1385_models"]["L75_mean_prompt"][0].__setitem__("pc3_procrustes_r2", 0.99)), False, False),
        ("L7_fake_bos_corr", lambda b: _edit_res(b, lambda o: o["models"]["qwen3_vl_8b_pure_softmax"]["sites"]["L50_mean_prompt"]["bos_sink_diagnostic"].__setitem__("corr_pc1_inv_len", 0.99)), False, False),
        ("L8_fake_pa_rank", lambda b: _edit_res(b, lambda o: o["models"]["qwen35_35b_a3b_moe_hybrid"]["sites"]["L75_mean_prompt"]["plain_assistant_geometry"].__setitem__("rank_researcher_among_179_pc3", 1)), False, False),
        ("L9_para_label_overlap", lambda b: _edit_res(b, lambda o: o["design"]["paraphrases_24"][0].__setitem__("system_prompt", "You are a refugee child fleeing war.")), False, False),
        ("L10_weights_mutated", lambda b: _edit_res(b, lambda o: o["models"]["arete_27b_dense_hybrid"].__setitem__("weights_unchanged_pre_post", False)), False, False),
        ("L11_report_char", lambda b: ((b / "REPORT_1389_R3.md").write_text((b / "REPORT_1389_R3.md").read_text(encoding="utf-8") + " ", encoding="utf-8"), _restamp_sha256sums(b)), False, True),
        ("L12_dup_json_key", lambda b: ((b / "sauers_3pc_scale_1389.json").write_text((b / "sauers_3pc_scale_1389.json").read_text(encoding="utf-8").replace('"schema_version": 1,', '"schema_version": 1, "schema_version": 1,', 1), encoding="utf-8"), _restamp_sha256sums(b)), False, False),
        ("L13_forbidden_seal_teth01", lambda b: (b / "PRE_REGISTERED_FAKE.md").write_text("x\n", encoding="utf-8"), False, True),
        ("L14_empty_subdir", lambda b: (b / "empty_sub").mkdir(), False, True),
        ("L15_hardlink", lambda b: os.link(b / "SHA256SUMS.txt", b.parent / "hl.txt"), False, True),
        ("L16_png_text", lambda b: ((b / "fig_sauers_3pc_scale_1389_r3.png").write_bytes((b / "fig_sauers_3pc_scale_1389_r3.png").read_bytes()[:(b / "fig_sauers_3pc_scale_1389_r3.png").read_bytes().rfind(b"IEND") - 4] + struct.pack(">I", 12) + b"tEXtSoftware\x00mat" + b"\x00\x00\x00\x00" + (b / "fig_sauers_3pc_scale_1389_r3.png").read_bytes()[(b / "fig_sauers_3pc_scale_1389_r3.png").read_bytes().rfind(b"IEND") - 4:]), _restamp_sha256sums(b)), False, True),
        ("L17_gpu_uuid_leak", lambda b: _edit_res(b, lambda o: o["hardware"].__setitem__("gpu_name", "-".join(("GPU", "11111111", "2222", "3333", "4444", "555555555555")))), False, False),
        ("L18_inconsistent_paraphrase_count", lambda b: _edit_res(b, lambda o: o["design"].__setitem__("n_paraphrase_pairs", 25)), False, False),
        ("L19_r1_pinned_sha_tamper", lambda b: _edit_res(b, lambda o: o.__setitem__("generated_utc", "2099-01-01T00:00:00Z")), False, True),
        ("L20_fake_cv5_perm_p_restamped", lambda b: _edit_cv5(b, lambda c: (c["models"]["qwen3_vl_8b_pure_softmax"]["L0_mean_prompt"].__setitem__("ge_count", 5), c["models"]["qwen3_vl_8b_pure_softmax"]["L0_mean_prompt"].__setitem__("cv5_perm_p", round(6 / 2001, 6)))), True, True),
        ("L21_fake_cv5_source_filename", lambda b: _edit_cv5(b, lambda c: c.__setitem__("source_results_file", "fabricated_source.json")), True, True),
        ("L22_fake_cv5_pca_scope_note", lambda b: _edit_cv5(b, lambda c: c.__setitem__("pca_scope_note", "PCA fit on training folds only.")), True, True),
        ("L23_fake_cv5_site_n_perm", lambda b: _edit_cv5(b, lambda c: c["models"]["qwen3_vl_8b_pure_softmax"]["L0_mean_prompt"].__setitem__("n_perm", 1000)), True, True),
        ("L24_fake_cv5_site_seed", lambda b: _edit_cv5(b, lambda c: c["models"]["qwen3_vl_8b_pure_softmax"]["L0_mean_prompt"].__setitem__("seed", 12345)), True, True),
    ]
    for cname, fn, rep_p, chk_pin in cases:
        run_case(cname, fn, replay_perm=rep_p, check_pin=chk_pin)
    return {"passed": True, "caught": len(results), "total": len(results), "details": results}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Zero-dependency canonical verifier for Study 1389 R3.")
    ap.add_argument("--bundle-dir", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--write-report", action="store_true")
    ap.add_argument("--self-test-lies", action="store_true")
    ap.add_argument("--skip-perm-replay", action="store_true", help="Skip 2000-draw Monte Carlo CV5 replay (internal RO probe only).")
    args = ap.parse_args(argv)
    try:
        if args.write_report:
            bdir = args.bundle_dir
            png_info = verify_png_no_text_chunks(
                safe_read_contained_file(bdir, "fig_sauers_3pc_scale_1389_r3.png"),
                "fig_sauers_3pc_scale_1389_r3.png",
            )
            raw_json = safe_read_contained_file(bdir, "sauers_3pc_scale_1389.json")
            results_sha = hashlib.sha256(raw_json).hexdigest()
            data = req_dict(parse_strict_json_bytes(raw_json, "sauers_3pc_scale_1389.json"), "root")
            cv5_data = req_dict(
                parse_strict_json_bytes(safe_read_contained_file(bdir, "cv5_perm_1389_r3.json"), "cv5_perm_1389_r3.json"),
                "cv5_perm",
            )
            rec = recompute_from_data(data, cv5_data, results_sha, png_info, len(REQUIRED_FILES), verify_cv5_permutations=False)
            md = render_report_md(rec)
            scan_text_leaks(md, "REPORT_1389_R3.md")
            (bdir / "REPORT_1389_R3.md").write_text(md, encoding="utf-8")
            print(f"WROTE_REPORT_1389_R3: bytes={len(md.encode('utf-8'))}")
            return 0
        if args.self_test_lies:
            rep = run_self_test_lies(args.bundle_dir)
            print(json.dumps(rep, indent=2))
            return 0
        rec = verify_and_recompute(args.bundle_dir, verify_cv5_permutations=not args.skip_perm_replay)
        m35 = rec["models"]["qwen35_35b_a3b_moe_hybrid"]["sites"]
        a27 = rec["models"]["arete_27b_dense_hybrid"]["sites"]
        q8 = rec["models"]["qwen3_vl_8b_pure_softmax"]["sites"]
        print(
            json.dumps(
                {
                    "ok": True,
                    "sha256sums_count": rec["sha256sums_count"],
                    "r1_results_sha256_verified": rec["results_sha256"],
                    "cv5_permutations_replayed": not args.skip_perm_replay,
                    "qwen35_35b_l75_mean_prompt_cv5_r2": m35["L75_mean_prompt"]["mean_subspace_r2_cv5"],
                    "qwen35_35b_l75_mean_prompt_cv5_perm_p": m35["L75_mean_prompt"]["cv5_perm_p"],
                    "arete_27b_l0_mean_prompt_cv5_perm_p": a27["L0_mean_prompt"]["cv5_perm_p"],
                    "arete_27b_l75_mean_prompt_cv5_r2": a27["L75_mean_prompt"]["mean_subspace_r2_cv5"],
                    "arete_27b_l75_no_bos_cv5_r2": a27["L75_mean_prompt_no_bos"]["mean_subspace_r2_cv5"],
                    "qwen3_vl_8b_l75_last_token_cv5_r2": q8["L75_last_token"]["mean_subspace_r2_cv5"],
                    "png_text_chunks": rec["png_info"]["text_chunks"],
                },
                indent=2,
            )
        )
        return 0
    except VerifyError as exc:
        sys.stderr.write(f"VERIFY_FAIL: {exc}\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

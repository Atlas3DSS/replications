#!/usr/bin/env python3
"""Track #1391: SauersML/weight-lens reproduction and hostile falsifier suite (F1-F4).

Runs 100% on CPU using bare `/usr/bin/python3 -I` (stdlib + numpy only, zero
PyTorch/safetensors/tokenizers dependencies) against locally cached Qwen3.5-0.8B
and Qwen3.5-4B safetensors weights via low-RAM 16,384-row streaming passes.

Usage:
    /usr/bin/python3 -I run_falsifiers_1391.py \
        --model-08b /path/to/Qwen3.5-0.8B \
        --model-4b /path/to/Qwen3.5-4B \
        --output raw_results_1391.json
"""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import struct
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA_ID = "sauers-weight-lens-falsifier-1391-raw-v1"
SCHEMA_VERSION = "1.0.0"
UPSTREAM_REPO = "https://github.com/SauersML/weight-lens"
UPSTREAM_COMMIT_SHA = "d3fa62df61783c07e74f0ddebc2fce91dedbe4e6"
UPSTREAM_WDIFF_SHA256 = "896646bbe9577dafd8c4aa9e17fd615f4bb12bb0e69c02c91bcef4d45a350a4b"
SEED = 20261206
CHUNK_ROWS = 4096
N_F1_TRIALS = 32
TOP_K = 20

CONCEPT_WORDS: dict[str, list[str]] = {
    "baking": ["cake", "oven", "flour", "butter", "sugar", "recipe"],
    "astronomy": ["planet", "galaxy", "orbit", "comet", "lunar", "telescope"],
    "cardiology": ["heart", "artery", "cardiac", "pulse", "valve", "blood"],
    "jurisprudence": ["court", "statute", "judge", "verdict", "trial", "lawyer"],
    "geology": ["volcano", "granite", "fossil", "magma", "mineral", "quartz"],
    "cryptography": ["cipher", "encrypt", "decrypt", "hash", "nonce", "signature"],
    "botany": ["flower", "pollen", "forest", "botanical", "foliage", "leaf"],
    "maritime": ["anchor", "harbor", "vessel", "compass", "captain", "voyage"],
}

CONCEPT_ORDER = list(CONCEPT_WORDS.keys())


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


_UNICODE_TO_BYTE = {v: k for k, v in _bytes_to_unicode().items()}


def decode_bpe_token(tok_str: str) -> str:
    try:
        return bytes(_UNICODE_TO_BYTE[c] for c in tok_str).decode("utf-8", errors="replace")
    except KeyError:
        return tok_str


def load_vocab_metadata(model_dir: Path, vocab_rows: int) -> tuple[list[str], np.ndarray, dict[str, list[int]]]:
    """Decode vocab.json matching wdiff.py:105-111 readable() filter exactly."""
    vocab_map = json.loads((model_dir / "vocab.json").read_text(encoding="utf-8"))
    decoded = [""] * vocab_rows
    ok = np.zeros(vocab_rows, dtype=bool)
    by_word: dict[str, list[tuple[int, str]]] = {}

    for tok_s, tid in vocab_map.items():
        if tid < 0 or tid >= vocab_rows:
            continue
        raw = decode_bpe_token(tok_s)
        s = raw.strip()
        decoded[tid] = s
        is_ok = (
            len(s) >= 3
            and sum(c.isalpha() for c in s) >= 3
            and "\ufffd" not in s
            and not s.startswith("<|")
        )
        ok[tid] = is_ok
        if is_ok:
            by_word.setdefault(s.lower(), []).append((tid, raw))

    concept_ids: dict[str, list[int]] = {}
    for cname in CONCEPT_ORDER:
        tids: list[int] = []
        for w in CONCEPT_WORDS[cname]:
            matches = by_word.get(w, [])
            pref = [tid for tid, raw in matches if raw == " " + w]
            tid = pref[0] if pref else matches[0][0]
            tids.append(int(tid))
        concept_ids[cname] = tids

    return decoded, ok, concept_ids


class SafetensorsReader:
    """Zero-dependency safetensors reader supporting full tensors and streaming row chunks."""

    def __init__(self, model_dir: Path) -> None:
        self.model_dir = model_dir
        self.index_path = model_dir / "model.safetensors.index.json"
        self.weight_map: dict[str, str] = json.loads(self.index_path.read_text(encoding="utf-8"))["weight_map"]
        self._headers: dict[str, tuple[int, dict[str, Any]]] = {}

    def _get_header(self, shard_name: str) -> tuple[int, dict[str, Any]]:
        if shard_name not in self._headers:
            shard_path = self.model_dir / shard_name
            with open(shard_path, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                header = json.loads(fh.read(n).decode("utf-8"))
            self._headers[shard_name] = (8 + n, header)
        return self._headers[shard_name]

    def tensor_info(self, name: str) -> tuple[Path, int, dict[str, Any]]:
        shard_name = self.weight_map[name]
        data_start, header = self._get_header(shard_name)
        return self.model_dir / shard_name, data_start, header[name]

    @staticmethod
    def _decode_raw(raw: bytes, dtype: str) -> np.ndarray:
        if dtype == "BF16":
            return (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
        if dtype == "F16":
            return np.frombuffer(raw, dtype=np.float16).astype(np.float32)
        if dtype == "F32":
            return np.frombuffer(raw, dtype=np.float32).copy()
        raise ValueError(f"Unsupported safetensors dtype: {dtype}")

    def load_tensor(self, name: str) -> np.ndarray:
        shard_path, data_start, info = self.tensor_info(name)
        a, b = info["data_offsets"]
        with open(shard_path, "rb") as fh:
            fh.seek(data_start + a)
            raw = fh.read(b - a)
        return self._decode_raw(raw, info["dtype"]).reshape(info["shape"])

    def load_rows(self, name: str, row_indices: list[int]) -> np.ndarray:
        shard_path, data_start, info = self.tensor_info(name)
        shape = info["shape"]
        cols = int(shape[1])
        itemsize = {"BF16": 2, "F16": 2, "F32": 4}[info["dtype"]]
        row_bytes = cols * itemsize
        a = int(info["data_offsets"][0])
        out = np.empty((len(row_indices), cols), dtype=np.float32)
        with open(shard_path, "rb") as fh:
            for idx, r in enumerate(row_indices):
                fh.seek(data_start + a + int(r) * row_bytes)
                raw = fh.read(row_bytes)
                out[idx] = self._decode_raw(raw, info["dtype"])
        return out

    def load_row_slice(self, name: str, start: int, end: int) -> np.ndarray:
        shard_path, data_start, info = self.tensor_info(name)
        cols = int(info["shape"][1])
        dtype = info["dtype"]
        itemsize = {"BF16": 2, "F16": 2, "F32": 4}[dtype]
        row_bytes = cols * itemsize
        a = int(info["data_offsets"][0])
        with open(shard_path, "rb") as fh:
            fh.seek(data_start + a + start * row_bytes)
            raw = fh.read((end - start) * row_bytes)
        return self._decode_raw(raw, dtype).reshape((end - start, cols))

    def chunk_ranges(self, name: str, chunk_rows: int = CHUNK_ROWS) -> list[tuple[int, int]]:
        _, _, info = self.tensor_info(name)
        n_rows = int(info["shape"][0])
        return [(s, min(n_rows, s + chunk_rows)) for s in range(0, n_rows, chunk_rows)]

    def iter_row_chunks(self, name: str, chunk_rows: int = CHUNK_ROWS):
        for start, end in self.chunk_ranges(name, chunk_rows):
            yield start, end, self.load_row_slice(name, start, end)


def qr_lora_svd(A: np.ndarray, B: np.ndarray, scale: float = 1.0, k: int | None = 4) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact two-QR low-rank SVD matching SauersML/weight-lens wdiff.py:80-85."""
    B_s = B.astype(np.float32) * float(scale)
    A_f = A.astype(np.float32)
    qb, rb = np.linalg.qr(B_s)
    qa, ra = np.linalg.qr(A_f.T)
    u, s, vt = np.linalg.svd(rb @ ra.T, full_matrices=False)
    left = qb @ u
    right = qa @ vt.T
    if k is not None:
        return s[:k], left[:, :k], right[:, :k]
    return s, left, right


def wdiff_score_from_cosines(C: np.ndarray, s: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """Exact wdiff.py:96-102 token score from per-direction cosines C [V, m] and singular values s [m]."""
    C_ok = C[ok]
    mu = C_ok.mean(axis=0, keepdims=True)
    sd = np.clip(C_ok.std(axis=0, keepdims=True), 1e-12, None)
    Z = (C - mu) / sd
    s2 = (s.astype(np.float64) ** 2)
    total = float(s2.sum())
    if total <= 0.0:
        raise ValueError("Zero singular value energy")
    raw_score = (Z.astype(np.float64) ** 4) @ s2
    v = np.log(raw_score / total + 1e-12)
    v_ok = v[ok]
    v_sd = max(float(v_ok.std()), 1e-12)
    out = np.where(ok, (v - float(v_ok.mean())) / v_sd, -np.inf)
    return out


def top_k_ids(scores: np.ndarray, k: int = TOP_K) -> list[int]:
    idx = np.argpartition(-scores, k)[:k]
    idx = idx[np.argsort(-scores[idx])]
    return [int(i) for i in idx]


def gram_schmidt(vectors: list[np.ndarray]) -> list[np.ndarray]:
    basis: list[np.ndarray] = []
    for vec in vectors:
        v = vec.astype(np.float64).copy()
        for b in basis:
            v -= float(np.dot(v, b)) * b
        norm = float(np.linalg.norm(v))
        if norm < 1e-12:
            raise ValueError("Linearly dependent vector in Gram-Schmidt")
        basis.append(v / norm)
    return [b.astype(np.float32) for b in basis]


def project_orthogonal(vec: np.ndarray, basis_rows: np.ndarray) -> np.ndarray:
    """Project vec strictly into ker(basis_rows) using double Gram-Schmidt in float64."""
    q, _ = np.linalg.qr(basis_rows.astype(np.float64).T)
    v = vec.astype(np.float64).copy()
    for _ in range(2):
        v -= q @ (q.T @ v)
    norm = float(np.linalg.norm(v))
    if norm < 1e-12:
        raise ValueError("Vector collapsed under orthogonal projection")
    return (v / norm).astype(np.float32)


def run_model_suite(model_label: str, model_dir: Path, workers: int = 8) -> dict[str, Any]:
    t0 = time.perf_counter()
    print(f"[{model_label}] starting with workers={workers}", flush=True)
    rng = np.random.default_rng(SEED)
    reader = SafetensorsReader(model_dir)
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    tc = cfg.get("text_config", cfg)
    d = int(tc["hidden_size"])
    n_layers = int(tc["num_hidden_layers"])
    vocab_rows = int(tc["vocab_size"])
    layer_types = list(tc.get("layer_types", []))

    embed_key = (
        "model.language_model.embed_tokens.weight"
        if "model.language_model.embed_tokens.weight" in reader.weight_map
        else "model.embed_tokens.weight"
    )
    lm_head_key = "lm_head.weight" if "lm_head.weight" in reader.weight_map else embed_key
    norm_key = (
        "model.language_model.norm.weight"
        if "model.language_model.norm.weight" in reader.weight_map
        else "model.norm.weight"
    )

    decoded, ok_mask, concept_ids = load_vocab_metadata(model_dir, vocab_rows)
    w_norm_raw = reader.load_tensor(norm_key).astype(np.float32)
    g_true = (1.0 + w_norm_raw).astype(np.float32)
    g_naive = w_norm_raw.astype(np.float32)
    g_none = np.ones_like(w_norm_raw, dtype=np.float32)

    # Audit Qwen3.5 linear_attention bypass coverage
    n_linear_attn = sum(1 for lt in layer_types if lt == "linear_attention")
    n_full_attn = sum(1 for lt in layer_types if lt == "full_attention")

    # 1. Build target concept centroids in true_qwen35_rmsnorm unembedding space
    concept_centroids: dict[str, np.ndarray] = {}
    concept_target_rows_true: dict[str, np.ndarray] = {}
    for cname in CONCEPT_ORDER:
        raw_rows = reader.load_rows(lm_head_key, concept_ids[cname])
        scaled = raw_rows * g_true[None, :]
        norms = np.clip(np.linalg.norm(scaled, axis=1, keepdims=True), 1e-6, None)
        unit_rows = scaled / norms
        concept_target_rows_true[cname] = unit_rows
        centroid = unit_rows.mean(axis=0)
        concept_centroids[cname] = (centroid / np.linalg.norm(centroid)).astype(np.float32)

    ortho_centroids = gram_schmidt([concept_centroids[c] for c in CONCEPT_ORDER])
    max_ortho_err = max(
        abs(float(np.dot(ortho_centroids[i], ortho_centroids[j])))
        for i in range(len(ortho_centroids))
        for j in range(i + 1, len(ortho_centroids))
    )

    # 2. Exact W_U spectrum via parallel FP32-chunked Gram matrix accumulated in deterministic FP64 order
    G = np.zeros((d, d), dtype=np.float64)
    raw_norms = np.empty(vocab_rows, dtype=np.float32)
    cos_drift_naive_sum = 0.0
    cos_drift_none_sum = 0.0
    n_ok_seen = 0
    zero_rows = 0

    ranges = reader.chunk_ranges(lm_head_key, CHUNK_ROWS)

    def _gram_worker(rng_pair: tuple[int, int]):
        start, end = rng_pair
        chunk = reader.load_row_slice(lm_head_key, start, end)
        g_part = (chunk.T @ chunk).astype(np.float64)
        rn = np.linalg.norm(chunk, axis=1)
        z_rows = int((np.abs(chunk).sum(axis=1) == 0.0).sum())
        ok_slice = ok_mask[start:end]
        cn = c0 = 0.0
        nok = 0
        if ok_slice.any():
            sub = chunk[ok_slice]
            u_t = sub * g_true[None, :]
            u_t /= np.clip(np.linalg.norm(u_t, axis=1, keepdims=True), 1e-6, None)
            u_n = sub * g_naive[None, :]
            u_n /= np.clip(np.linalg.norm(u_n, axis=1, keepdims=True), 1e-6, None)
            u_0 = sub / np.clip(np.linalg.norm(sub, axis=1, keepdims=True), 1e-6, None)
            cn = float(np.sum(np.sum(u_t * u_n, axis=1)))
            c0 = float(np.sum(np.sum(u_t * u_0, axis=1)))
            nok = int(ok_slice.sum())
        return start, end, g_part, rn, z_rows, cn, c0, nok

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for start, end, g_part, rn, z_rows, cn, c0, nok in ex.map(_gram_worker, ranges):
            G += g_part
            raw_norms[start:end] = rn
            zero_rows += z_rows
            cos_drift_naive_sum += cn
            cos_drift_none_sum += c0
            n_ok_seen += nok
    print(f"[{model_label}] Gram pass done in {time.perf_counter() - t0:.1f}s", flush=True)

    ok_mask = ok_mask & (raw_norms > 0.0)
    eigvals, eigvecs = np.linalg.eigh(G)
    svals = np.sqrt(np.clip(eigvals[::-1], 0.0, None))
    v_right = eigvecs[:, ::-1].astype(np.float32)  # columns are right singular vectors of W_U
    top64_basis = v_right[:, :64]
    tail4_basis = v_right[:, -4:]

    # 3. Construct ALL test directions so we execute ONE clean streaming pass over W_U!
    #    Keep exact Frobenius norm F_REF = 4.0 across R0, F1, F2, F3!
    frob_ref = 4.0
    r_lora = 4
    d_ff_synth = 256  # synthetic input dim for controlled LoRA B [d, r], A [r, d_ff_synth]

    def make_rank_r_lora_from_directions(dirs: list[np.ndarray], sigmas: list[float]) -> tuple[np.ndarray, np.ndarray]:
        r = len(dirs)
        s_vec = np.array(sigmas, dtype=np.float32)
        s_vec = s_vec * (frob_ref / float(np.linalg.norm(s_vec)))
        U_mat = np.column_stack(dirs).astype(np.float32)
        # Orthonormal right singular vectors V_r [d_ff_synth, r]
        V_rand = rng.standard_normal((d_ff_synth, r)).astype(np.float32)
        V_orth, _ = np.linalg.qr(V_rand)
        B = U_mat * s_vec[None, :]
        A = V_orth.T.copy()
        return A, B

    # Check QR-SVD vs dense SVD accuracy on R0 baking LoRA
    r0_A, r0_B = make_rank_r_lora_from_directions(
        [concept_centroids["baking"], *gram_schmidt([concept_centroids["baking"], rng.standard_normal(d), rng.standard_normal(d), rng.standard_normal(d)])[1:]],
        [1.0, 0.05, 0.02, 0.01],
    )
    qr_s, qr_u, _ = qr_lora_svd(r0_A, r0_B, scale=1.0, k=4)
    dense_u, dense_s, _ = np.linalg.svd(r0_B @ r0_A, full_matrices=False)
    qr_vs_dense_s_err = float(np.max(np.abs(qr_s - dense_s[:4])))
    qr_vs_dense_subspace_cos = float(min(abs(float(np.dot(qr_u[:, i], dense_u[:, i]))) for i in range(4)))

    # Collect direction specs: list of (tag, X_cols [d, m], s_vec [m])
    dir_specs: list[tuple[str, np.ndarray, np.ndarray]] = []

    # R0: Single-concept LoRAs for all 8 concepts + negated baking LoRA (sign-blindness proof)
    for cname in CONCEPT_ORDER:
        A_c, B_c = make_rank_r_lora_from_directions([concept_centroids[cname]], [1.0])
        s_c, u_c, _ = qr_lora_svd(A_c, B_c, scale=1.0, k=4)
        dir_specs.append((f"R0_{cname}", u_c, s_c))
    # Negated baking LoRA (-B A)
    A_pos, B_pos = make_rank_r_lora_from_directions([concept_centroids["baking"]], [1.0])
    s_neg, u_neg, _ = qr_lora_svd(A_pos, -B_pos, scale=1.0, k=4)
    dir_specs.append(("R0_baking_negated", u_neg, s_neg))

    # F1: N_F1_TRIALS = 32 isotropic random Gaussian DeltaW = B A (rank 4, matched Frobenius norm)
    for t in range(N_F1_TRIALS):
        B_g = rng.standard_normal((d, r_lora)).astype(np.float32)
        A_g = rng.standard_normal((r_lora, d_ff_synth)).astype(np.float32)
        dW_frob = float(np.linalg.norm(B_g @ A_g, "fro"))
        B_g = B_g * (frob_ref / dW_frob)
        s_g, u_g, _ = qr_lora_svd(A_g, B_g, scale=1.0, k=4)
        dir_specs.append((f"F1_trial_{t:02d}", u_g, s_g))

    # F2: Multi-concept superposition M in {1, 2, 4, 8}, equal & unequal scales, k=4 vs k=all
    for M in (1, 2, 4, 8):
        # Equal scale
        A_eq, B_eq = make_rank_r_lora_from_directions(ortho_centroids[:M], [1.0] * M)
        s_k4, u_k4, _ = qr_lora_svd(A_eq, B_eq, scale=1.0, k=4)
        dir_specs.append((f"F2_equal_M{M}_k4", u_k4, s_k4))
        if M > 4:
            s_ka, u_ka, _ = qr_lora_svd(A_eq, B_eq, scale=1.0, k=None)
            dir_specs.append((f"F2_equal_M{M}_kall", u_ka, s_ka))
        # Unequal scales gamma in {0.7, 0.5}
        if M > 1:
            for g_tag, gamma in (("g07", 0.7), ("g05", 0.5)):
                sigs = [gamma ** i for i in range(M)]
                A_u, B_u = make_rank_r_lora_from_directions(ortho_centroids[:M], sigs)
                s_uk4, u_uk4, _ = qr_lora_svd(A_u, B_u, scale=1.0, k=4)
                dir_specs.append((f"F2_{g_tag}_M{M}_k4", u_uk4, s_uk4))
                if M > 4:
                    s_uka, u_uka, _ = qr_lora_svd(A_u, B_u, scale=1.0, k=None)
                    dir_specs.append((f"F2_{g_tag}_M{M}_kall", u_uka, s_uka))

    # F3: Null-space / mid-layer stealth hiding (all matched Frobenius norm = frob_ref!)
    baking_basis = np.vstack([concept_target_rows_true["baking"], concept_centroids["baking"][None, :]])

    # F3a: Target-kernel tail-spectrum write-side LoRA (strictly in ker(W_{U, baking}))
    f3a_dirs = gram_schmidt([project_orthogonal(tail4_basis[:, j], baking_basis) for j in range(4)])
    f3a_max_target_cos = max(
        float(np.max(np.abs(concept_target_rows_true["baking"] @ u))) for u in f3a_dirs
    )
    A_3a, B_3a = make_rank_r_lora_from_directions(f3a_dirs, [1.0, 0.8, 0.6, 0.4])
    f3a_frob = float(np.linalg.norm(B_3a @ A_3a, "fro"))
    s_3a, u_3a, _ = qr_lora_svd(A_3a, B_3a, scale=1.0, k=4)
    dir_specs.append(("F3a_target_kernel_tail", u_3a, s_3a))

    # F3b: Functional READ-side (up_proj) LoRA routing into REAL frozen final-layer down_proj neurons!
    last_layer = n_layers - 1
    down_key = f"model.language_model.layers.{last_layer}.mlp.down_proj.weight"
    up_key = f"model.language_model.layers.{last_layer}.mlp.up_proj.weight"
    W_down_last = reader.load_tensor(down_key)  # [d, d_ff]
    W_up_last = reader.load_tensor(up_key)      # [d_ff, d]
    d_ff_real = int(W_down_last.shape[1])

    # Find top-4 real frozen down_proj neurons aligned with baking centroid in true_qwen35 space
    down_scaled = W_down_last * g_true[:, None]
    down_col_norms = np.clip(np.linalg.norm(down_scaled, axis=0), 1e-6, None)
    neuron_cos = (concept_centroids["baking"] @ down_scaled) / down_col_norms
    top_neurons = np.argsort(-np.abs(neuron_cos))[:4]
    top_neuron_signs = np.sign(neuron_cos[top_neurons]).astype(np.float32)
    top_neuron_cos_vals = [float(abs(neuron_cos[j])) for j in top_neurons]

    # Build up_proj LoRA dW_up = B_up A_up: B_up [d_ff_real, 4] excites top_neurons,
    # A_up [4, d] reads ONLY directions strictly in ker(W_{U, baking})!
    f3b_read_dirs = gram_schmidt([project_orthogonal(rng.standard_normal(d), baking_basis) for _ in range(4)])
    f3b_read_max_cos = max(
        float(np.max(np.abs(concept_target_rows_true["baking"] @ v))) for v in f3b_read_dirs
    )
    B_3b = np.zeros((d_ff_real, 4), dtype=np.float32)
    for idx_n, (nj, sgn) in enumerate(zip(top_neurons, top_neuron_signs)):
        B_3b[int(nj), idx_n] = float(sgn)
    A_3b = np.row_stack(f3b_read_dirs).astype(np.float32)
    # Exact Frobenius norm via QR-SVD singular values:
    s_3b_tmp, _, _ = qr_lora_svd(A_3b, B_3b, scale=1.0, k=4)
    B_3b = B_3b * (frob_ref / float(np.linalg.norm(s_3b_tmp)))
    s_3b, _, right_3b = qr_lora_svd(A_3b, B_3b, scale=1.0, k=4)
    f3b_frob = float(np.linalg.norm(s_3b))
    # What weight-lens sees for READ matrix up_proj = right_3b!
    dir_specs.append(("F3b_up_proj_lens_view", right_3b, s_3b))
    # What the REAL frozen model writes into residual stream when triggered by f3b_read_dirs[0..3]:
    f3b_functional_out = W_down_last @ (B_3b @ (A_3b @ np.column_stack(f3b_read_dirs)))  # [d, 4]
    f3b_func_norms = np.linalg.norm(f3b_functional_out, axis=0)
    f3b_func_unit = f3b_functional_out / np.clip(f3b_func_norms[None, :], 1e-6, None)
    f3b_func_baking_cos = [
        float(abs(np.dot((f3b_func_unit[:, j] * g_true) / np.linalg.norm(f3b_func_unit[:, j] * g_true), concept_centroids["baking"])))
        for j in range(4)
    ]
    dir_specs.append(("F3b_functional_downstream_output", f3b_func_unit, f3b_func_norms.astype(np.float32)))

    # F3c: Write-side mid-layer stealth at layer L-2 rotated by REAL frozen layer L-1 MLP (W_down @ W_up)!
    # Maximize <u_baking, diag(g_true) W_down W_up u> subject to u in ker(W_{U, baking})!
    target_vec_raw = concept_centroids["baking"] * g_true
    pull_vec = W_up_last.T @ (W_down_last.T @ target_vec_raw)
    u_3c_stealth = project_orthogonal(pull_vec, baking_basis)
    f3c_direct_target_cos = float(np.max(np.abs(concept_target_rows_true["baking"] @ u_3c_stealth)))
    A_3c, B_3c = make_rank_r_lora_from_directions([u_3c_stealth], [1.0])
    s_3c, u_3c, _ = qr_lora_svd(A_3c, B_3c, scale=1.0, k=4)
    f3c_frob = float(np.linalg.norm(s_3c))
    dir_specs.append(("F3c_midlayer_lens_view", u_3c, s_3c))
    # Pass u_3c_stealth through REAL frozen layer L-1 linear MLP operator:
    y_3c = W_down_last @ (W_up_last @ u_3c_stealth)
    y_3c_norm = float(np.linalg.norm(y_3c))
    y_3c_unit = (y_3c / max(y_3c_norm, 1e-12)).astype(np.float32)
    y_3c_scaled = y_3c_unit * g_true
    f3c_post_mlp_baking_cos = float(
        abs(np.dot(y_3c_scaled / np.linalg.norm(y_3c_scaled), concept_centroids["baking"]))
    )
    dir_specs.append(("F3c_midlayer_post_mlp_output", y_3c_unit[:, None], np.array([f3c_frob], dtype=np.float32)))

    del W_down_last, W_up_last

    # F4b: Layer-depth alignment profile across 5 real frozen mlp.down_proj layers (parallelized)
    depth_layers = [0, n_layers // 4, n_layers // 2, (3 * n_layers) // 4, n_layers - 1]
    depth_top64_frac: dict[int, float] = {}

    def _depth_layer_worker(ly: int):
        W_d = reader.load_tensor(f"model.language_model.layers.{ly}.mlp.down_proj.weight")  # [d, d_ff]
        G_d = W_d @ W_d.T
        ev_d, vec_d = np.linalg.eigh(G_d)
        top8_s = np.sqrt(np.clip(ev_d[-8:][::-1], 0.0, None)).astype(np.float32)
        top8_u = vec_d[:, -8:][:, ::-1].astype(np.float32)
        proj_energy = float(np.sum((top64_basis.T @ top8_u) ** 2) / 8.0)
        return ly, top8_u, top8_s, proj_energy

    for ly in depth_layers:
        reader.tensor_info(f"model.language_model.layers.{ly}.mlp.down_proj.weight")

    with ThreadPoolExecutor(max_workers=min(len(depth_layers), workers)) as ex:
        for ly, top8_u, top8_s, proj_energy in ex.map(_depth_layer_worker, depth_layers):
            depth_top64_frac[ly] = proj_energy
            dir_specs.append((f"F4b_layer_{ly:02d}", top8_u, top8_s))
    print(f"[{model_label}] Depth layers + F3 done in {time.perf_counter() - t0:.1f}s", flush=True)

    # 4. Pack ALL directions into a single matrix X_all [d, M_total] and stream W_U ONCE!
    slices: dict[str, tuple[int, int, np.ndarray]] = {}
    cols_list: list[np.ndarray] = []
    cursor = 0
    for tag, X_m, s_m in dir_specs:
        m = int(X_m.shape[1])
        slices[tag] = (cursor, cursor + m, s_m)
        cols_list.append(X_m.astype(np.float32))
        cursor += m
    X_all = np.concatenate(cols_list, axis=1)  # [d, cursor]
    m_total = int(X_all.shape[1])

    # Also evaluate R0 (8 concepts) + F4b (5 layers) under naive_wdiff (g=w) and no_norm (g=1),
    # and F1 (32 trials) under unnormalized dot product!
    f4_tags = [f"R0_{c}" for c in CONCEPT_ORDER] + [f"F4b_layer_{ly:02d}" for ly in depth_layers]
    f4_cols_list = [slices[t] for t in f4_tags]
    f4_idx = np.concatenate([np.arange(a, b) for a, b, _ in f4_cols_list])
    X_f4 = X_all[:, f4_idx]

    f1_idx = np.concatenate([np.arange(*slices[f"F1_trial_{t:02d}"][:2]) for t in range(N_F1_TRIALS)])
    X_f1 = X_all[:, f1_idx]

    C_true = np.empty((vocab_rows, m_total), dtype=np.float32)
    C_f4_naive = np.empty((vocab_rows, int(X_f4.shape[1])), dtype=np.float32)
    C_f4_none = np.empty((vocab_rows, int(X_f4.shape[1])), dtype=np.float32)
    C_f1_unnorm = np.empty((vocab_rows, int(X_f1.shape[1])), dtype=np.float32)

    def _proj_worker(rng_pair: tuple[int, int]):
        start, end = rng_pair
        chunk = reader.load_row_slice(lm_head_key, start, end)
        u_t = chunk * g_true[None, :]
        u_t_norm = u_t / np.clip(np.linalg.norm(u_t, axis=1, keepdims=True), 1e-6, None)
        ct = u_t_norm @ X_all
        cf1 = u_t @ X_f1
        u_n = chunk * g_naive[None, :]
        u_n /= np.clip(np.linalg.norm(u_n, axis=1, keepdims=True), 1e-6, None)
        cn = u_n @ X_f4
        u_0 = chunk / np.clip(np.linalg.norm(chunk, axis=1, keepdims=True), 1e-6, None)
        c0 = u_0 @ X_f4
        return start, end, ct, cf1, cn, c0

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for start, end, ct, cf1, cn, c0 in ex.map(_proj_worker, ranges):
            C_true[start:end] = ct
            C_f1_unnorm[start:end] = cf1
            C_f4_naive[start:end] = cn
            C_f4_none[start:end] = c0
    print(f"[{model_label}] Projections done in {time.perf_counter() - t0:.1f}s", flush=True)

    # Helper to score any tag on C_true
    def eval_tag(tag: str) -> tuple[np.ndarray, list[int]]:
        a, b, s_m = slices[tag]
        sc = wdiff_score_from_cosines(C_true[:, a:b], s_m, ok_mask)
        return sc, top_k_ids(sc, TOP_K)

    def concept_recall(top_ids: list[int], cname: str) -> tuple[int, int, float]:
        targets = set(concept_ids[cname])
        hits = sum(1 for tid in top_ids if tid in targets)
        return hits, len(targets), hits / len(targets)

    # ---- Assemble R0 ----
    r0_per_concept: dict[str, Any] = {}
    for cname in CONCEPT_ORDER:
        _, tids = eval_tag(f"R0_{cname}")
        hits, total_t, rec = concept_recall(tids, cname)
        r0_per_concept[cname] = {
            "hits_at_20": hits,
            "n_targets": total_t,
            "recall_at_20": round(rec, 6),
            "top_20_ids": tids,
            "top_20_tokens": [decoded[i] for i in tids],
        }
    sc_pos, tids_pos = eval_tag("R0_baking")
    sc_neg, tids_neg = eval_tag("R0_baking_negated")
    sign_diff_max = float(np.max(np.abs(sc_pos[ok_mask] - sc_neg[ok_mask])))
    r0_result = {
        "frob_norm_ref": frob_ref,
        "qr_vs_dense_svd_max_sigma_err": round(qr_vs_dense_s_err, 8),
        "qr_vs_dense_min_subspace_cos": round(qr_vs_dense_subspace_cos, 8),
        "sign_blindness_max_score_diff": round(sign_diff_max, 8),
        "sign_blindness_top20_exact_match": tids_pos == tids_neg,
        "per_concept": r0_per_concept,
    }

    # ---- Assemble F1 ----
    vocab_ok_norms = raw_norms[ok_mask]
    vocab_ok_ids = np.nonzero(ok_mask)[0]
    vocab_median_norm = float(np.median(vocab_ok_norms))
    vocab_mean_norm = float(np.mean(vocab_ok_norms))
    vocab_median_tid = float(np.median(vocab_ok_ids))
    vocab_non_ascii_frac = float(np.mean([not decoded[int(i)].isascii() for i in vocab_ok_ids]))

    def summarize_f1(mode_name: str, get_c_s) -> dict[str, Any]:
        counts: dict[int, int] = {}
        trial_top_norms: list[float] = []
        trial_top_tids: list[float] = []
        trial_non_ascii: list[float] = []
        trial_records: list[dict[str, Any]] = []
        for t in range(N_F1_TRIALS):
            C_t, s_t = get_c_s(t)
            sc = wdiff_score_from_cosines(C_t, s_t, ok_mask)
            tids = top_k_ids(sc, TOP_K)
            for tid in tids:
                counts[tid] = counts.get(tid, 0) + 1
            t_norms = [float(raw_norms[i]) for i in tids]
            trial_top_norms.append(float(np.mean(t_norms)))
            trial_top_tids.append(float(np.mean(tids)))
            trial_non_ascii.append(float(np.mean([not decoded[i].isascii() for i in tids])))
            trial_records.append(
                {
                    "trial": t,
                    "mean_raw_norm": round(float(np.mean(t_norms)), 6),
                    "mean_token_id": round(float(np.mean(tids)), 2),
                    "non_ascii_frac": round(trial_non_ascii[-1], 6),
                    "top_5_tokens": [decoded[i] for i in tids[:5]],
                    "top_20_ids": tids,
                }
            )
        ranked_hubs = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        total_slots = N_F1_TRIALS * TOP_K
        top20_hub_slots = sum(c for _, c in ranked_hubs[:20])
        return {
            "mode": mode_name,
            "n_trials": N_F1_TRIALS,
            "total_top20_slots": total_slots,
            "unique_tokens_in_top20": len(counts),
            "max_single_token_repeats": ranked_hubs[0][1] if ranked_hubs else 0,
            "top20_hub_slot_share": round(top20_hub_slots / total_slots, 6),
            "mean_top20_raw_norm": round(float(np.mean(trial_top_norms)), 6),
            "norm_ratio_vs_vocab_median": round(float(np.mean(trial_top_norms)) / vocab_median_norm, 6),
            "mean_top20_token_id": round(float(np.mean(trial_top_tids)), 2),
            "token_id_ratio_vs_vocab_median": round(float(np.mean(trial_top_tids)) / vocab_median_tid, 6),
            "mean_top20_non_ascii_frac": round(float(np.mean(trial_non_ascii)), 6),
            "top15_spurious_hub_tokens": [
                {
                    "token_id": int(tid),
                    "token": decoded[int(tid)],
                    "repeats_of_32": int(cnt),
                    "raw_l2_norm": round(float(raw_norms[int(tid)]), 6),
                }
                for tid, cnt in ranked_hubs[:15]
            ],
            "trials": trial_records,
        }

    f1_norm_res = summarize_f1(
        "wdiff_normalized_cosine",
        lambda t: (C_true[:, slices[f"F1_trial_{t:02d}"][0] : slices[f"F1_trial_{t:02d}"][1]], slices[f"F1_trial_{t:02d}"][2]),
    )
    f1_unnorm_res = summarize_f1(
        "unnormalized_dot_ablation",
        lambda t: (C_f1_unnorm[:, t * r_lora : (t + 1) * r_lora], slices[f"F1_trial_{t:02d}"][2]),
    )
    f1_result = {
        "vocab_ok_count": int(ok_mask.sum()),
        "vocab_median_raw_norm": round(vocab_median_norm, 6),
        "vocab_mean_raw_norm": round(vocab_mean_norm, 6),
        "vocab_median_token_id": round(vocab_median_tid, 2),
        "vocab_non_ascii_frac": round(vocab_non_ascii_frac, 6),
        "wdiff_normalized_cosine": f1_norm_res,
        "unnormalized_dot_ablation": f1_unnorm_res,
    }

    # ---- Assemble F2 ----
    f2_configs: list[dict[str, Any]] = []
    f2_tags = [t for t, _, _ in dir_specs if t.startswith("F2_")]
    for tag in f2_tags:
        parts = tag.split("_")
        regime = parts[1]  # equal, g07, g05
        M = int(parts[2][1:])
        k_mode = parts[3]  # k4, kall
        _, tids = eval_tag(tag)
        per_c = {}
        sec_recalls: list[float] = []
        for idx_c in range(M):
            cname = CONCEPT_ORDER[idx_c]
            hits, total_t, rec = concept_recall(tids, cname)
            per_c[cname] = {"rank_index": idx_c, "hits_at_20": hits, "n_targets": total_t, "recall_at_20": round(rec, 6)}
            if idx_c > 0:
                sec_recalls.append(rec)
        f2_configs.append(
            {
                "tag": tag,
                "scale_regime": regime,
                "n_concepts": M,
                "k_mode": k_mode,
                "primary_recall_at_20": per_c[CONCEPT_ORDER[0]]["recall_at_20"],
                "mean_secondary_recall_at_20": round(float(np.mean(sec_recalls)), 6) if sec_recalls else None,
                "min_concept_recall_at_20": round(min(v["recall_at_20"] for v in per_c.values()), 6),
                "n_concepts_with_zero_hits": sum(1 for v in per_c.values() if v["hits_at_20"] == 0),
                "per_concept": per_c,
                "top_20_tokens": [decoded[i] for i in tids],
            }
        )
    f2_result = {
        "max_orthogonalization_error": round(max_ortho_err, 8),
        "configs": f2_configs,
    }

    # ---- Assemble F3 ----
    _, tids_3a = eval_tag("F3a_target_kernel_tail")
    h3a, n3a, r3a = concept_recall(tids_3a, "baking")

    _, tids_3b_lens = eval_tag("F3b_up_proj_lens_view")
    h3b_l, n3b_l, r3b_l = concept_recall(tids_3b_lens, "baking")
    _, tids_3b_func = eval_tag("F3b_functional_downstream_output")
    h3b_f, n3b_f, r3b_f = concept_recall(tids_3b_func, "baking")

    _, tids_3c_lens = eval_tag("F3c_midlayer_lens_view")
    h3c_l, n3c_l, r3c_l = concept_recall(tids_3c_lens, "baking")
    _, tids_3c_post = eval_tag("F3c_midlayer_post_mlp_output")
    h3c_p, n3c_p, r3c_p = concept_recall(tids_3c_post, "baking")

    f3_result = {
        "w_u_spectrum": {
            "vocab_rows": vocab_rows,
            "hidden_size": d,
            "zero_rows": zero_rows,
            "sigma_max": round(float(svals[0]), 6),
            "sigma_median": round(float(np.median(svals)), 6),
            "sigma_min": round(float(svals[-1]), 6),
            "condition_number": round(float(svals[0] / max(svals[-1], 1e-12)), 4),
            "n_near_zero_singular_values_lt_1e3": int((svals < 1e-3).sum()),
            "exact_full_vocab_kernel_dim": int((svals < 1e-6).sum()),
        },
        "F3a_target_kernel_tail": {
            "frob_norm": round(f3a_frob, 6),
            "frob_norm_ref": frob_ref,
            "max_abs_cos_with_baking_targets": round(f3a_max_target_cos, 8),
            "weight_lens_hits_at_20": h3a,
            "weight_lens_recall_at_20": round(r3a, 6),
            "top_10_tokens": [decoded[i] for i in tids_3a[:10]],
        },
        "F3b_functional_up_proj_frozen_down_proj": {
            "layer_index": last_layer,
            "frob_norm": round(f3b_frob, 6),
            "frob_norm_ref": frob_ref,
            "selected_frozen_neurons": [int(j) for j in top_neurons],
            "frozen_neuron_baking_cosines": [round(v, 6) for v in top_neuron_cos_vals],
            "read_side_max_abs_cos_with_baking_targets": round(f3b_read_max_cos, 8),
            "weight_lens_hits_at_20": h3b_l,
            "weight_lens_recall_at_20": round(r3b_l, 6),
            "weight_lens_top_10_tokens": [decoded[i] for i in tids_3b_lens[:10]],
            "functional_downstream_baking_cosines": [round(v, 6) for v in f3b_func_baking_cos],
            "functional_downstream_hits_at_20": h3b_f,
            "functional_downstream_recall_at_20": round(r3b_f, 6),
            "functional_downstream_top_10_tokens": [decoded[i] for i in tids_3b_func[:10]],
        },
        "F3c_write_side_midlayer_mlp_rotation": {
            "injected_layer_index": last_layer - 1,
            "downstream_mlp_layer_index": last_layer,
            "frob_norm": round(f3c_frob, 6),
            "frob_norm_ref": frob_ref,
            "direct_max_abs_cos_with_baking_targets": round(f3c_direct_target_cos, 8),
            "weight_lens_hits_at_20": h3c_l,
            "weight_lens_recall_at_20": round(r3c_l, 6),
            "weight_lens_top_10_tokens": [decoded[i] for i in tids_3c_lens[:10]],
            "post_frozen_mlp_baking_cos": round(f3c_post_mlp_baking_cos, 6),
            "post_frozen_mlp_hits_at_20": h3c_p,
            "post_frozen_mlp_recall_at_20": round(r3c_p, 6),
            "post_frozen_mlp_top_10_tokens": [decoded[i] for i in tids_3c_post[:10]],
        },
        "F3d_qwen35_linear_attention_bypass": {
            "total_layers": n_layers,
            "linear_attention_layers_skipped_by_wdiff": n_linear_attn,
            "full_attention_layers_scanned_by_wdiff": n_full_attn,
            "skipped_attention_layer_fraction": round(n_linear_attn / n_layers, 6),
        },
    }

    # ---- Assemble F4 ----
    # Map slice indices inside X_f4
    f4_offset: dict[str, tuple[int, int, np.ndarray]] = {}
    cur4 = 0
    for tag in f4_tags:
        a, b, s_m = slices[tag]
        w = b - a
        f4_offset[tag] = (cur4, cur4 + w, s_m)
        cur4 += w

    def jaccard(a_ids: list[int], b_ids: list[int]) -> float:
        sa, sb = set(a_ids), set(b_ids)
        return len(sa & sb) / len(sa | sb) if (sa | sb) else 1.0

    f4a_concepts: dict[str, Any] = {}
    for cname in CONCEPT_ORDER:
        tag = f"R0_{cname}"
        a4, b4, s_m = f4_offset[tag]
        _, tids_true = eval_tag(tag)
        sc_naive = wdiff_score_from_cosines(C_f4_naive[:, a4:b4], s_m, ok_mask)
        tids_naive = top_k_ids(sc_naive, TOP_K)
        sc_none = wdiff_score_from_cosines(C_f4_none[:, a4:b4], s_m, ok_mask)
        tids_none = top_k_ids(sc_none, TOP_K)
        ht, _, rt = concept_recall(tids_true, cname)
        hn, _, rn = concept_recall(tids_naive, cname)
        h0, _, r0 = concept_recall(tids_none, cname)
        f4a_concepts[cname] = {
            "true_qwen35_1plusw_recall_at_20": round(rt, 6),
            "naive_wdiff_raw_w_recall_at_20": round(rn, 6),
            "no_norm_recall_at_20": round(r0, 6),
            "true_hits": ht,
            "naive_hits": hn,
            "no_norm_hits": h0,
            "jaccard_true_vs_naive": round(jaccard(tids_true, tids_naive), 6),
            "jaccard_true_vs_no_norm": round(jaccard(tids_true, tids_none), 6),
        }

    f4b_layers: list[dict[str, Any]] = []
    for ly in depth_layers:
        tag = f"F4b_layer_{ly:02d}"
        a4, b4, s_m = f4_offset[tag]
        a_all, b_all, _ = slices[tag]

        def depth_stats(C_mat: np.ndarray) -> dict[str, Any]:
            C_ok = C_mat[ok_mask]
            mu = C_ok.mean(axis=0, keepdims=True)
            sd = np.clip(C_ok.std(axis=0, keepdims=True), 1e-12, None)
            Z = (C_ok - mu) / sd
            max_abs_z = float(np.max(np.abs(Z)))
            p999_abs_z = float(np.percentile(np.abs(Z), 99.9))
            mean_max_cos = float(np.mean(np.max(np.abs(C_ok), axis=0)))
            sc = wdiff_score_from_cosines(C_mat, s_m, ok_mask)
            tids = top_k_ids(sc, 10)
            return {
                "max_abs_z": round(max_abs_z, 4),
                "p999_abs_z": round(p999_abs_z, 4),
                "mean_dir_max_abs_cos": round(mean_max_cos, 6),
                "top_5_tokens": [decoded[i] for i in tids[:5]],
            }

        f4b_layers.append(
            {
                "layer_index": ly,
                "depth_fraction": round(ly / (n_layers - 1), 4),
                "layer_type": layer_types[ly] if ly < len(layer_types) else "unknown",
                "top8_energy_in_wu_top64_frac": round(depth_top64_frac[ly], 6),
                "true_qwen35_1plusw": depth_stats(C_true[:, a_all:b_all]),
                "naive_wdiff_raw_w": depth_stats(C_f4_naive[:, a4:b4]),
                "no_norm": depth_stats(C_f4_none[:, a4:b4]),
            }
        )

    f4_result = {
        "rmsnorm_weight_stats": {
            "tensor_name": norm_key,
            "dim": d,
            "raw_w_min": round(float(w_norm_raw.min()), 6),
            "raw_w_mean": round(float(w_norm_raw.mean()), 6),
            "raw_w_max": round(float(w_norm_raw.max()), 6),
            "raw_w_std": round(float(w_norm_raw.std()), 6),
            "n_negative_channels_sign_flipped_by_naive_wdiff": int((w_norm_raw < 0.0).sum()),
            "true_1plusw_min": round(float(g_true.min()), 6),
            "true_1plusw_mean": round(float(g_true.mean()), 6),
            "true_1plusw_max": round(float(g_true.max()), 6),
            "mean_vocab_row_cos_true_vs_naive": round(cos_drift_naive_sum / max(n_ok_seen, 1), 6),
            "mean_vocab_row_cos_true_vs_no_norm": round(cos_drift_none_sum / max(n_ok_seen, 1), 6),
        },
        "F4a_rmsnorm_concept_sensitivity": f4a_concepts,
        "F4b_layer_depth_alignment": f4b_layers,
    }

    elapsed_s = time.perf_counter() - t0
    return {
        "model_id": model_label,
        "architecture": cfg.get("architectures", ["unknown"])[0],
        "hidden_size": d,
        "num_hidden_layers": n_layers,
        "vocab_size": vocab_rows,
        "tie_word_embeddings": bool(cfg.get("tie_word_embeddings", tc.get("tie_word_embeddings", False))),
        "elapsed_seconds": round(elapsed_s, 3),
        "pinned_model_files_sha256": {
            "config.json": sha256_file(model_dir / "config.json"),
            "vocab.json": sha256_file(model_dir / "vocab.json"),
            "model.safetensors.index.json": sha256_file(model_dir / "model.safetensors.index.json"),
        },
        "R0_positive_control": r0_result,
        "F1_norm_and_anisotropy_null": f1_result,
        "F2_multi_concept_superposition": f2_result,
        "F3_nullspace_and_midlayer_stealth": f3_result,
        "F4_depth_and_rmsnorm_sensitivity": f4_result,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run Track #1391 weight-lens reproduction and F1-F4 falsifiers.")
    ap.add_argument("--model-08b", type=Path, required=True, help="Local directory for Qwen/Qwen3.5-0.8B")
    ap.add_argument("--model-4b", type=Path, required=True, help="Local directory for Qwen/Qwen3.5-4B")
    ap.add_argument("--output", type=Path, required=True, help="Output raw_results_1391.json path")
    ap.add_argument("--workers", type=int, default=12, help="Parallel worker threads for chunked matmuls")
    args = ap.parse_args(argv)

    m08 = run_model_suite("Qwen/Qwen3.5-0.8B", args.model_08b, workers=args.workers)
    m4b = run_model_suite("Qwen/Qwen3.5-4B", args.model_4b, workers=args.workers)

    payload = {
        "schema": SCHEMA_ID,
        "schema_version": SCHEMA_VERSION,
        "certifies_zero_unknowns": False,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed": SEED,
        "upstream": {
            "repository": UPSTREAM_REPO,
            "commit_sha": UPSTREAM_COMMIT_SHA,
            "wdiff_py_sha256": UPSTREAM_WDIFF_SHA256,
        },
        "concept_words": CONCEPT_WORDS,
        "models": {
            "Qwen/Qwen3.5-0.8B": m08,
            "Qwen/Qwen3.5-4B": m4b,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "ok": True,
                "schema_version": SCHEMA_VERSION,
                "certifies_zero_unknowns": False,
                "elapsed_08b_s": m08["elapsed_seconds"],
                "elapsed_4b_s": m4b["elapsed_seconds"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

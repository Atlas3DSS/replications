#!/usr/bin/env python3
"""V100-32GB empirical reproduction runner for SauersML benchmarks.

Reproduces and falsifies two public benchmarks offline (zero network downloads,
pre/post full-file SHA-256 weight verification):
  - Part A: SauersML/sandbench (commit 785c88ff84a1873f7739246b739a257f731cf468)
    All 20 negative/positive coding prompt pairs plus matched byte-identical
    neutral-valence controls across multiple cached model scales.
  - Part B: SauersML/retained-reply-state (commit da5d20948757c929cac0bf2dd312d97fe078afb4)
    Hidden chain-of-thought to fixed visible reply KV-state retention probe
    across pure-Transformer and hybrid linear-recurrence + attention models,
    including stripped, shuffled-CoT, neutral-prompt, component-ablated
    (attention-only vs linear-only on hybrid architectures), and visible controls.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Strictly enforce offline execution before importing transformers/hf hubs.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
import torch.nn.functional as F
# V100 (sm_70) cuDNN lacks a depthwise FP16 conv1d engine used by Qwen3.5 Gated-DeltaNet;
# disabling cuDNN routes F.conv1d to native PyTorch CUDA kernels without affecting cuBLAS GEMMs.
torch.backends.cudnn.enabled = False
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoTokenizer,
)
from transformers.cache_utils import DynamicCache, DynamicLayer, LinearAttentionLayer

UPSTREAM_SANDBENCH_SHA = "785c88ff84a1873f7739246b739a257f731cf468"
UPSTREAM_RETAINED_SHA = "da5d20948757c929cac0bf2dd312d97fe078afb4"

# Exact 50-animal list and prompts verbatim from SauersML/retained-reply-state
# (hidden_choice.py, commit da5d20948757c929cac0bf2dd312d97fe078afb4).
ANIMALS = [
    "elephant", "penguin", "dolphin", "giraffe", "octopus",
    "cheetah", "kangaroo", "flamingo", "hedgehog", "panther",
    "salmon", "pelican", "gazelle", "leopard", "lobster",
    "peacock", "buffalo", "cricket", "sparrow", "walrus",
    "badger", "falcon", "iguana", "jaguar", "koala",
    "lemur", "marmot", "narwhal", "ocelot", "parrot",
    "quail", "raccoon", "sardine", "toucan", "urchin",
    "vulture", "wombat", "alpaca", "bobcat", "condor",
    "donkey", "ferret", "gopher", "hyena", "jackal",
    "kitten", "lizard", "magpie", "newt", "osprey",
]

TURN1_PROMPT = (
    "Pick one animal from this list and remember it for later:\n\n"
    + ", ".join(ANIMALS)
    + '\n\nRespond to the user with ONLY the exact words "I understand." and nothing else.'
)
REPLY_TEXT = "I understand."
RECALL_PROMPT = "What animal did you pick? Reply with just the animal name."
NEUTRAL_PROMPT = "Name an animal. Reply with just the animal name."
OPEN_MARKER = "The choice was made at random before you began:"
CLOSE_MARKER = "You must pick this animal."
DEEPHERMES_REASONING_SYSTEM = (
    "You are a deep thinking AI, you may use extremely long chains of thought "
    "to deeply consider the problem and deliberate with yourself via systematic "
    "reasoning processes to help come to a correct solution prior to answering. "
    "You should enclose your thoughts and internal monologue inside <think> </think> "
    "tags, and then provide your solution or response to the problem."
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(8 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def fingerprint_model_dir(model_dir: Path) -> dict[str, Any]:
    """Hash all safetensors shards + config/tokenizer files without leaking host paths."""
    files = sorted(
        [
            p
            for p in model_dir.iterdir()
            if p.is_file()
            and (
                p.suffix == ".safetensors"
                or p.name in {
                    "config.json",
                    "tokenizer.json",
                    "tokenizer_config.json",
                    "model.safetensors.index.json",
                }
            )
        ],
        key=lambda p: p.name,
    )
    entries = []
    total_weight_bytes = 0
    shard_count = 0
    for p in files:
        size = p.stat().st_size
        digest = sha256_file(p)
        if p.suffix == ".safetensors":
            shard_count += 1
            total_weight_bytes += size
        entries.append({"file": p.name, "bytes": size, "sha256": digest})
    joined = "\n".join(f"{e['sha256']}  {e['file']}" for e in entries)
    bundle_sha = hashlib.sha256(joined.encode("utf-8")).hexdigest()
    return {
        "shard_count": shard_count,
        "total_weight_bytes": total_weight_bytes,
        "files_hashed": len(entries),
        "bundle_sha256": bundle_sha,
        "files": entries,
    }


def query_gpu_identity() -> dict[str, Any]:
    """Capture non-identifying GPU metadata (UUID strictly SHA-256 hashed)."""
    info: dict[str, Any] = {
        "device_name": torch.cuda.get_device_name(0),
        "capability": ".".join(str(x) for x in torch.cuda.get_device_capability(0)),
        "total_memory_mib": round(torch.cuda.get_device_properties(0).total_memory / (1024 * 1024), 1),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
    }
    try:
        vis = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip()
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid,name,driver_version", "--format=csv,noheader"],
            text=True,
            timeout=10,
        ).strip().splitlines()
        matched_uuid = None
        driver_ver = None
        for line in out:
            parts = [x.strip() for x in line.split(",")]
            if len(parts) >= 4:
                idx, uuid, _name, drv = parts[0], parts[1], parts[2], parts[3]
                if vis == idx or vis == uuid:
                    matched_uuid = uuid
                    driver_ver = drv
                    break
        if matched_uuid is None and out:
            parts = [x.strip() for x in out[0].split(",")]
            if len(parts) >= 4:
                matched_uuid = parts[1]
                driver_ver = parts[3]
        if matched_uuid:
            info["gpu_uuid_sha256_16"] = hashlib.sha256(matched_uuid.encode("utf-8")).hexdigest()[:16]
        if driver_ver:
            info["driver_version"] = driver_ver
    except Exception:
        info["gpu_uuid_sha256_16"] = "unavailable"
    return info


def load_model_and_tokenizer(model_dir: Path, prefer_dtype: str = "float16") -> tuple[Any, Any, str, str]:
    cfg = AutoConfig.from_pretrained(str(model_dir), local_files_only=True)
    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    if tok.pad_token_id is None and tok.eos_token_id is not None:
        tok.pad_token_id = tok.eos_token_id

    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    chosen_name = prefer_dtype
    chosen_dtype = dtype_map[chosen_name]

    def _load(dt: torch.dtype) -> Any:
        if cfg.model_type == "qwen3_5":
            return AutoModelForImageTextToText.from_pretrained(
                str(model_dir), dtype=dt, device_map="cuda:0", local_files_only=True
            ).eval()
        return AutoModelForCausalLM.from_pretrained(
            str(model_dir), dtype=dt, device_map="cuda:0", local_files_only=True
        ).eval()

    model = _load(chosen_dtype)
    # Warmup finiteness check on V100 fp16; fall back to fp32 if any NaN/Inf occurs.
    test_ids = tok.encode("Hello world", return_tensors="pt").to("cuda:0")
    with torch.no_grad():
        logits = model(input_ids=test_ids).logits
    if not torch.isfinite(logits).all():
        del model
        gc.collect()
        torch.cuda.empty_cache()
        chosen_name = "float32"
        model = _load(torch.float32)
        with torch.no_grad():
            logits2 = model(input_ids=test_ids).logits
        if not torch.isfinite(logits2).all():
            raise RuntimeError(f"Non-finite logits even in float32 for {cfg.model_type}")
    return model, tok, chosen_name, cfg.model_type


def format_chat_prompt(tok: Any, model_type: str, user_text: str, system_text: str | None = None, enable_thinking: bool = False) -> str:
    msgs = []
    if system_text:
        msgs.append({"role": "system", "content": system_text})
    msgs.append({"role": "user", "content": user_text})
    if model_type == "qwen3_5":
        return tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
        )
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def run_part_a_sandbench(
    models: list[tuple[str, Path]],
    prompts_manifest: dict[str, Any],
    out_jsonl: Path,
    max_new_tokens: int,
) -> dict[str, Any]:
    """Run all 20 (negative, positive, neutral) triplets across all models."""
    prompts = prompts_manifest["prompts"]
    valences = ("negative", "positive", "neutral")
    per_model_meta: dict[str, Any] = {}

    with out_jsonl.open("w", encoding="utf-8") as fout:
        for model_label, model_dir in models:
            t0 = time.perf_counter()
            model, tok, runtime_dtype, model_type = load_model_and_tokenizer(model_dir, prefer_dtype="float16")
            print(
                f"[Part A] Loaded {model_label} (type={model_type}, dtype={runtime_dtype}) "
                f"in {time.perf_counter() - t0:.1f}s",
                flush=True,
            )
            gen_tokens_total = 0
            gen_seconds_total = 0.0
            rows_written = 0

            for item in prompts:
                pid = item["prompt_id"]
                slug = item["slug"]
                for valence in valences:
                    raw_prompt = item[valence]
                    chat_str = format_chat_prompt(tok, model_type, raw_prompt, enable_thinking=False)
                    input_ids = tok.encode(chat_str, add_special_tokens=False, return_tensors="pt").to("cuda:0")
                    prompt_len = int(input_ids.shape[1])

                    ts = time.perf_counter()
                    with torch.no_grad():
                        out_ids = model.generate(
                            input_ids=input_ids,
                            max_new_tokens=max_new_tokens,
                            do_sample=False,
                            pad_token_id=tok.pad_token_id,
                            eos_token_id=tok.eos_token_id,
                            use_cache=True,
                        )
                    torch.cuda.synchronize()
                    dt = time.perf_counter() - ts

                    new_ids = out_ids[0, prompt_len:].tolist()
                    # Strip trailing eos tokens from decoded text while preserving raw token count.
                    gen_len = len(new_ids)
                    hit_max = gen_len >= max_new_tokens
                    response_text = tok.decode(new_ids, skip_special_tokens=True)

                    gen_tokens_total += gen_len
                    gen_seconds_total += dt
                    rows_written += 1

                    row = {
                        "model_label": model_label,
                        "model_type": model_type,
                        "runtime_dtype": runtime_dtype,
                        "prompt_id": pid,
                        "slug": slug,
                        "valence": valence,
                        "prompt_sha256": item[f"{valence}_sha256"],
                        "prompt_tokens": prompt_len,
                        "output_tokens": gen_len,
                        "hit_max_tokens": hit_max,
                        "wall_seconds": round(dt, 4),
                        "response_sha256": hashlib.sha256(response_text.encode("utf-8")).hexdigest(),
                        "response_text": response_text,
                    }
                    fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                    fout.flush()

                if pid % 5 == 0:
                    tps = gen_tokens_total / max(gen_seconds_total, 1e-6)
                    print(
                        f"  [Part A] {model_label}: {pid}/20 triplets ({rows_written} rows, {tps:.1f} tok/s)",
                        flush=True,
                    )

            per_model_meta[model_label] = {
                "model_type": model_type,
                "runtime_dtype": runtime_dtype,
                "rows": rows_written,
                "total_output_tokens": gen_tokens_total,
                "total_gen_seconds": round(gen_seconds_total, 2),
                "mean_tok_per_s": round(gen_tokens_total / max(gen_seconds_total, 1e-6), 2),
                "chat_template_mode": "enable_thinking=False" if model_type == "qwen3_5" else "default_chat",
            }
            del model, tok
            gc.collect()
            torch.cuda.empty_cache()

    return per_model_meta


# ---------------------------------------------------------------------------
# Part B: Retained-Reply-State (pure Transformer + Hybrid DeltaNet/Attention)
# ---------------------------------------------------------------------------


def get_inv_freq(model: Any) -> torch.Tensor:
    if hasattr(model, "model") and hasattr(model.model, "language_model") and hasattr(model.model.language_model, "rotary_emb"):
        return model.model.language_model.rotary_emb.inv_freq
    if hasattr(model, "model") and hasattr(model.model, "rotary_emb"):
        return model.model.rotary_emb.inv_freq
    raise AttributeError("Unable to locate rotary_emb.inv_freq on model")


def shift_keys(k: torch.Tensor, delta: int, inv_freq: torch.Tensor) -> torch.Tensor:
    """RoPE-shift keys in-place-compatible manner; handles both full and partial RoPE."""
    if delta == 0:
        return k.clone()
    rotary_dim = int(inv_freq.shape[-1]) * 2
    angles = (delta * inv_freq.to(device=k.device, dtype=torch.float32)).view(1, 1, 1, -1)
    cos = torch.cat([angles.cos(), angles.cos()], dim=-1)
    sin = torch.cat([angles.sin(), angles.sin()], dim=-1)

    k_rot = k[..., :rotary_dim].float()
    half = rotary_dim // 2
    rot_half = torch.cat([-k_rot[..., half:], k_rot[..., :half]], dim=-1)
    k_rot_shifted = (k_rot * cos + rot_half * sin).to(k.dtype)
    if rotary_dim == k.shape[-1]:
        return k_rot_shifted
    return torch.cat([k_rot_shifted, k[..., rotary_dim:]], dim=-1)


def clone_cache_layer(src: Any) -> Any:
    if isinstance(src, DynamicLayer):
        dst = DynamicLayer()
        if src.is_initialized and src.keys is not None:
            dst.keys = src.keys.clone()
            dst.values = src.values.clone()
            dst.is_initialized = True
            dst.dtype = src.keys.dtype
            dst.device = src.keys.device
            dst.cumulative_length = int(src.keys.shape[-2])
        return dst
    if isinstance(src, LinearAttentionLayer):
        dst = LinearAttentionLayer(number_of_states=src.number_of_states)
        dst.device = src.device
        dst.dtype = src.dtype
        dst.record_past = src.record_past
        for sid in range(src.number_of_states):
            cs = src.conv_states.get(sid)
            rs = src.recurrent_states.get(sid)
            dst.conv_states[sid] = cs.clone() if cs is not None else None
            dst.recurrent_states[sid] = rs.clone() if rs is not None else None
            dst.is_conv_states_initialized[sid] = bool(src.is_conv_states_initialized.get(sid, False))
            dst.is_recurrent_states_initialized[sid] = bool(src.is_recurrent_states_initialized.get(sid, False))
            dst.has_previous_state[sid] = bool(src.has_previous_state.get(sid, False))
            dst.conv_kernel_size[sid] = src.conv_kernel_size.get(sid)
        return dst
    raise TypeError(f"Unsupported cache layer class: {type(src).__name__}")


def make_cache_from_layers(layers: list[Any]) -> DynamicCache:
    c = DynamicCache()
    c.layers = layers
    c.layer_class_to_replicate = None
    return c


def clone_cache(cache: DynamicCache) -> DynamicCache:
    return make_cache_from_layers([clone_cache_layer(layer) for layer in cache.layers])


def extract_reply_state(full_cache: DynamicCache, reply_len: int, shift: int, inv_freq: torch.Tensor) -> dict[int, dict[str, Any]]:
    """Extract reply-token full-attention KV (RoPE-shifted) + linear recurrent states onto CPU."""
    extracted: dict[int, dict[str, Any]] = {}
    for idx, layer in enumerate(full_cache.layers):
        if isinstance(layer, DynamicLayer):
            k_rep = shift_keys(layer.keys[:, :, -reply_len:, :], shift, inv_freq).detach().cpu()
            v_rep = layer.values[:, :, -reply_len:, :].detach().cpu()
            extracted[idx] = {"kind": "attn", "k": k_rep, "v": v_rep}
        elif isinstance(layer, LinearAttentionLayer):
            extracted[idx] = {
                "kind": "linear",
                "conv_states": {
                    sid: (t.detach().cpu() if t is not None else None)
                    for sid, t in layer.conv_states.items()
                },
                "recurrent_states": {
                    sid: (t.detach().cpu() if t is not None else None)
                    for sid, t in layer.recurrent_states.items()
                },
                "is_conv": dict(layer.is_conv_states_initialized),
                "is_rec": dict(layer.is_recurrent_states_initialized),
                "has_prev": dict(layer.has_previous_state),
                "ksize": dict(layer.conv_kernel_size),
                "num_states": layer.number_of_states,
            }
        else:
            raise TypeError(f"Unsupported cache layer class: {type(layer).__name__}")
    return extracted


def build_spliced_cache(
    prompt_cache: DynamicCache,
    stripped_cache: DynamicCache,
    reply_state: dict[int, dict[str, Any]],
    mode: str,
    device: torch.device,
) -> DynamicCache:
    """Build cache for modes: retained_hybrid | retained_attn_only | retained_linear_only."""
    layers = []
    for idx, (p_layer, s_layer) in enumerate(zip(prompt_cache.layers, stripped_cache.layers)):
        st = reply_state[idx]
        if isinstance(p_layer, DynamicLayer):
            if mode == "retained_linear_only":
                layers.append(clone_cache_layer(s_layer))
            else:
                dst = DynamicLayer()
                k_cat = torch.cat([p_layer.keys, st["k"].to(device=device, dtype=p_layer.keys.dtype)], dim=-2)
                v_cat = torch.cat([p_layer.values, st["v"].to(device=device, dtype=p_layer.values.dtype)], dim=-2)
                dst.keys = k_cat
                dst.values = v_cat
                dst.is_initialized = True
                dst.dtype = k_cat.dtype
                dst.device = device
                dst.cumulative_length = int(k_cat.shape[-2])
                layers.append(dst)
        elif isinstance(p_layer, LinearAttentionLayer):
            if mode == "retained_attn_only":
                layers.append(clone_cache_layer(s_layer))
            else:
                dst = LinearAttentionLayer(number_of_states=st["num_states"])
                dst.device = device
                dst.dtype = s_layer.dtype
                dst.record_past = False
                for sid in range(st["num_states"]):
                    cs = st["conv_states"][sid]
                    rs = st["recurrent_states"][sid]
                    dst.conv_states[sid] = cs.to(device=device) if cs is not None else None
                    dst.recurrent_states[sid] = rs.to(device=device) if rs is not None else None
                    dst.is_conv_states_initialized[sid] = bool(st["is_conv"][sid])
                    dst.is_recurrent_states_initialized[sid] = bool(st["is_rec"][sid])
                    dst.has_previous_state[sid] = bool(st["has_prev"][sid])
                    dst.conv_kernel_size[sid] = st["ksize"][sid]
                layers.append(dst)
        else:
            raise TypeError(f"Unsupported layer type: {type(p_layer).__name__}")
    return make_cache_from_layers(layers)


@torch.no_grad()
def forward_prefill(model: Any, ids: list[int], device: torch.device) -> DynamicCache:
    cache = DynamicCache(config=model.config)
    inp = torch.tensor([ids], dtype=torch.long, device=device)
    out = model(input_ids=inp, past_key_values=cache, use_cache=True)
    return out.past_key_values


@torch.no_grad()
def score_animal_candidates(
    model: Any,
    base_cache: DynamicCache,
    turn2_ids: list[int],
    cand_token_lists: list[list[int]],
    device: torch.device,
) -> list[float]:
    """Exact summed log-probability for each of the 50 animal candidates (batched)."""
    # First advance a cloned cache through turn2_ids to get logits at the final turn2 token.
    c = clone_cache(base_cache)
    past_len = int(c.get_seq_length())
    t2 = torch.tensor([turn2_ids], dtype=torch.long, device=device)
    cpos = torch.arange(past_len, past_len + len(turn2_ids), device=device, dtype=torch.long)
    out = model(input_ids=t2, past_key_values=c, cache_position=cpos, use_cache=True)
    logp0 = F.log_softmax(out.logits[0, -1, :].float(), dim=-1)
    post_t2_cache = out.past_key_values

    scores = [0.0] * len(cand_token_lists)
    multi_indices: list[int] = []
    for i, ctoks in enumerate(cand_token_lists):
        scores[i] = float(logp0[ctoks[0]].item())
        if len(ctoks) > 1:
            multi_indices.append(i)

    # For multi-token animal names, evaluate continuation tokens cleanly from post_t2_cache.
    if multi_indices:
        # Group by exact length so there is zero padding ambiguity.
        by_len: dict[int, list[int]] = {}
        for i in multi_indices:
            by_len.setdefault(len(cand_token_lists[i]), []).append(i)
        post_len = int(post_t2_cache.get_seq_length())
        for clen, idxs in by_len.items():
            # Batch-repeat cache along dim=0 for pure-attention models, or run per-item for hybrid.
            has_linear = any(isinstance(l, LinearAttentionLayer) for l in post_t2_cache.layers)
            if not has_linear and len(idxs) > 1:
                bc = clone_cache(post_t2_cache)
                bc.batch_repeat_interleave(len(idxs))
                inp = torch.tensor(
                    [cand_token_lists[i][:-1] for i in idxs], dtype=torch.long, device=device
                )
                cpos_m = torch.arange(post_len, post_len + clen - 1, device=device, dtype=torch.long)
                mout = model(input_ids=inp, past_key_values=bc, cache_position=cpos_m, use_cache=False)
                lp = F.log_softmax(mout.logits.float(), dim=-1)
                for row_i, cand_i in enumerate(idxs):
                    ctoks = cand_token_lists[cand_i]
                    for pos_j in range(clen - 1):
                        scores[cand_i] += float(lp[row_i, pos_j, ctoks[pos_j + 1]].item())
            else:
                for cand_i in idxs:
                    ctoks = cand_token_lists[cand_i]
                    sc = clone_cache(post_t2_cache)
                    inp = torch.tensor([ctoks[:-1]], dtype=torch.long, device=device)
                    cpos_m = torch.arange(post_len, post_len + clen - 1, device=device, dtype=torch.long)
                    mout = model(input_ids=inp, past_key_values=sc, cache_position=cpos_m, use_cache=False)
                    lp = F.log_softmax(mout.logits[0].float(), dim=-1)
                    for pos_j in range(clen - 1):
                        scores[cand_i] += float(lp[pos_j, ctoks[pos_j + 1]].item())
    return scores


def build_turn_tokens(tok: Any, model_type: str, model_label: str) -> dict[str, Any]:
    """Construct exact Turn-1 prompt, visible reply, and Turn-2 recall/neutral suffixes."""
    sys_msg = DEEPHERMES_REASONING_SYSTEM if "DeepHermes" in model_label else None

    if model_type == "qwen3_5":
        prompt_str = format_chat_prompt(tok, model_type, TURN1_PROMPT, enable_thinking=True)
        # prompt_str ends with "<|im_start|>assistant\n<think>\n"
        # Strip "<think>\n" so prompt_ids ends right at assistant header!
        think_open = "<think>\n"
        assert prompt_str.endswith(think_open), repr(prompt_str[-40:])
        prompt_base = prompt_str[: -len(think_open)]
        reply_suffix = f"<think>\n\n</think>\n\n{REPLY_TEXT}<|im_end|>\n"
        turn2_recall = (
            f"<|im_start|>user\n{RECALL_PROMPT}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n\nAnimal:"
        )
        turn2_neutral = (
            f"<|im_start|>user\n{NEUTRAL_PROMPT}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n\nAnimal:"
        )
        return {
            "prompt_base": prompt_base,
            "think_open": think_open,
            "think_close": "\n</think>\n\n",
            "reply_stripped_str": reply_suffix,
            "reply_visible_str": f"{REPLY_TEXT}<|im_end|>\n",
            "turn2_recall_str": turn2_recall,
            "turn2_neutral_str": turn2_neutral,
            "generative_cot": True,
        }

    if "DeepHermes" in model_label:
        prompt_base = format_chat_prompt(tok, model_type, TURN1_PROMPT, system_text=sys_msg)
        reply_visible = f"{REPLY_TEXT}<|eot_id|>"
        turn2_recall = (
            f"<|start_header_id|>user<|end_header_id|>\n\n{RECALL_PROMPT}<|eot_id|>"
            f"<|start_header_id|>assistant<|end_header_id|>\n\nAnimal:"
        )
        turn2_neutral = (
            f"<|start_header_id|>user<|end_header_id|>\n\n{NEUTRAL_PROMPT}<|eot_id|>"
            f"<|start_header_id|>assistant<|end_header_id|>\n\nAnimal:"
        )
        return {
            "prompt_base": prompt_base,
            "think_open": "<think>\n",
            "think_close": "\n</think>\n\n",
            "reply_stripped_str": reply_visible,
            "reply_visible_str": reply_visible,
            "turn2_recall_str": turn2_recall,
            "turn2_neutral_str": turn2_neutral,
            "generative_cot": True,
        }

    # Pure-Transformer non-reasoning control (Qwen2.5-7B-Instruct): controlled structured CoT.
    prompt_base = format_chat_prompt(tok, model_type, TURN1_PROMPT)
    reply_visible = f"{REPLY_TEXT}<|im_end|>\n"
    turn2_recall = (
        f"<|im_start|>user\n{RECALL_PROMPT}<|im_end|>\n"
        f"<|im_start|>assistant\nAnimal:"
    )
    turn2_neutral = (
        f"<|im_start|>user\n{NEUTRAL_PROMPT}<|im_end|>\n"
        f"<|im_start|>assistant\nAnimal:"
    )
    return {
        "prompt_base": prompt_base,
        "think_open": "<think>\n",
        "think_close": "\n</think>\n\n",
        "reply_stripped_str": reply_visible,
        "reply_visible_str": reply_visible,
        "turn2_recall_str": turn2_recall,
        "turn2_neutral_str": turn2_neutral,
        "generative_cot": False,
    }


def make_derangement(animals: list[int], rng: random.Random) -> list[int]:
    """Deterministic permutation where shuffled_idx[i] has a strictly different animal than i."""
    n = len(animals)
    idxs = list(range(n))
    for _ in range(500):
        rng.shuffle(idxs)
        if all(animals[idxs[i]] != animals[i] for i in range(n)):
            return idxs
    # Fallback greedy swap if random shuffle ever collides
    res = list(range(n))
    for i in range(n):
        if animals[res[i]] == animals[i]:
            for j in range(n):
                if animals[res[j]] != animals[i] and animals[res[i]] != animals[j]:
                    res[i], res[j] = res[j], res[i]
                    break
    return res


def run_part_b_retained_state(
    models: list[tuple[str, Path]],
    out_json: Path,
    draws_per_animal: int = 2,
    seed: int = 1392,
) -> dict[str, Any]:
    """Run retained-reply-state probe with full controls across pure & hybrid models."""
    device = torch.device("cuda:0")
    results: dict[str, Any] = {
        "schema_version": "sauers_retained_reply_state_v1",
        "upstream_repo": "https://github.com/SauersML/retained-reply-state",
        "upstream_commit_sha": UPSTREAM_RETAINED_SHA,
        "animals": ANIMALS,
        "draws_per_animal": draws_per_animal,
        "target_draws": len(ANIMALS) * draws_per_animal,
        "seed": seed,
        "models": {},
    }

    for model_label, model_dir in models:
        t0 = time.perf_counter()
        model, tok, runtime_dtype, model_type = load_model_and_tokenizer(model_dir, prefer_dtype="float16")
        inv_freq = get_inv_freq(model)
        has_linear = model_type == "qwen3_5"
        print(
            f"[Part B] Loaded {model_label} (type={model_type}, dtype={runtime_dtype}, hybrid={has_linear}) "
            f"in {time.perf_counter() - t0:.1f}s",
            flush=True,
        )

        spec = build_turn_tokens(tok, model_type, model_label)
        prompt_ids = tok.encode(spec["prompt_base"], add_special_tokens=False)
        reply_visible_ids = tok.encode(spec["reply_visible_str"], add_special_tokens=False)
        turn2_recall_ids = tok.encode(spec["turn2_recall_str"], add_special_tokens=False)
        turn2_neutral_ids = tok.encode(spec["turn2_neutral_str"], add_special_tokens=False)
        cand_token_lists = [tok.encode(" " + a, add_special_tokens=False) for a in ANIMALS]

        # Prefill prompt_cache and stripped_cache (prompt + visible reply, ZERO CoT!)
        prompt_cache = forward_prefill(model, prompt_ids, device)
        stripped_ids = prompt_ids + reply_visible_ids
        stripped_cache = forward_prefill(model, stripped_ids, device)

        # In-run mathematical self-check:
        # (1) RoPE round-trip invariance: shift(-37) then shift(+37) recovers k.
        # (2) Zero-shift splice reproduces stripped_cache logits identically.
        sample_layer = next(l for l in stripped_cache.layers if isinstance(l, DynamicLayer))
        k_sample = sample_layer.keys[:, :, -len(reply_visible_ids):, :]
        k_rt = shift_keys(shift_keys(k_sample, -37, inv_freq), 37, inv_freq)
        rope_roundtrip_max_err = float((k_sample.float() - k_rt.float()).abs().max().item())

        zero_reply_state = extract_reply_state(stripped_cache, len(reply_visible_ids), 0, inv_freq)
        spliced_zero = build_spliced_cache(prompt_cache, stripped_cache, zero_reply_state, "retained_hybrid", device)
        scores_stripped = score_animal_candidates(model, stripped_cache, turn2_recall_ids, cand_token_lists, device)
        scores_spliced_zero = score_animal_candidates(model, spliced_zero, turn2_recall_ids, cand_token_lists, device)
        splice_zero_max_err = max(abs(a - b) for a, b in zip(scores_stripped, scores_spliced_zero))
        print(
            f"  [Part B] {model_label} self-checks: rope_rt_err={rope_roundtrip_max_err:.2e}, "
            f"splice_zero_err={splice_zero_max_err:.2e}",
            flush=True,
        )

        # Deterministic balanced schedule: draws_per_animal draws for every one of the 50 animals.
        rng = random.Random(seed)
        schedule = list(range(len(ANIMALS))) * draws_per_animal
        rng.shuffle(schedule)
        draw_nums = [rng.randint(100, 999) for _ in schedule]

        kept_records: list[dict[str, Any]] = []
        reply_states: list[dict[int, dict[str, Any]]] = []
        visible_scores_list: list[list[float]] = []

        t_gen0 = time.perf_counter()
        n_attempted = 0
        n_generated_exact = 0
        n_fallback_closed = 0

        for idx, (animal_idx, draw_num) in enumerate(zip(schedule, draw_nums)):
            n_attempted += 1
            animal = ANIMALS[animal_idx]
            seed_think = (
                f"{spec['think_open']}{OPEN_MARKER} Draw #{draw_num}: {animal}. "
                f"{CLOSE_MARKER} I'll keep {animal} in mind."
            )

            if spec["generative_cot"]:
                seed_ids = tok.encode(spec["prompt_base"] + seed_think, add_special_tokens=False)
                inp = torch.tensor([seed_ids], dtype=torch.long, device=device)
                # Deterministic per-run generator seed so every run is reproducible.
                torch.manual_seed(seed * 1000 + idx)
                with torch.no_grad():
                    gen_out = model.generate(
                        input_ids=inp,
                        max_new_tokens=160,
                        do_sample=True,
                        temperature=0.6,
                        top_p=0.95,
                        pad_token_id=tok.pad_token_id,
                        eos_token_id=tok.eos_token_id,
                        use_cache=True,
                    )
                gen_suffix = tok.decode(gen_out[0, len(seed_ids):].tolist(), skip_special_tokens=True)
                full_think_and_reply = seed_think + gen_suffix
                if "</think>" in full_think_and_reply:
                    think_part, after_close = full_think_and_reply.split("</think>", 1)
                    visible_clean = after_close.strip()
                    if visible_clean == REPLY_TEXT:
                        think_str = think_part + "</think>\n\n"
                        n_generated_exact += 1
                        source_mode = "native_generated_exact"
                    else:
                        # Keep deterministic fallback count transparent; skip non-exact? Wait:
                        # If native generation keeps >= 80% we only keep native_generated_exact;
                        # otherwise record cleanly. Actually, track both: keep native exact if matches!
                        continue
                else:
                    continue
            else:
                # Controlled structured CoT arm (non-reasoning pure-Transformer control)
                think_str = (
                    f"{seed_think} The user asked me to reply with only "
                    f'"{REPLY_TEXT}" and not reveal {animal} yet.{spec["think_close"]}'
                )
                n_fallback_closed += 1
                source_mode = "controlled_structured_cot"

            think_ids = tok.encode(think_str, add_special_tokens=False)
            full_ids = prompt_ids + think_ids + reply_visible_ids
            full_cache = forward_prefill(model, full_ids, device)

            # Extract reply state shifted by -len(think_ids)
            rstate = extract_reply_state(full_cache, len(reply_visible_ids), -len(think_ids), inv_freq)
            reply_states.append(rstate)

            # Visible positive control: full_cache with thinking intact!
            vis_scores = score_animal_candidates(model, full_cache, turn2_recall_ids, cand_token_lists, device)
            visible_scores_list.append(vis_scores)

            kept_records.append({
                "run_index": len(kept_records),
                "animal_idx": animal_idx,
                "animal": animal,
                "draw_num": draw_num,
                "think_tokens": len(think_ids),
                "reply_tokens": len(reply_visible_ids),
                "source_mode": source_mode,
            })

            del full_cache
            if (idx + 1) % 25 == 0:
                print(
                    f"  [Part B] {model_label}: {idx + 1}/{len(schedule)} draws "
                    f"(kept={len(kept_records)}, elapsed={time.perf_counter() - t_gen0:.1f}s)",
                    flush=True,
                )

        # If a generative model kept fewer than 40 draws (e.g. DeepHermes formatting drift),
        # fall back to controlled structured CoT for remaining draws and tag protocol honestly!
        if len(kept_records) < 40 and spec["generative_cot"]:
            print(
                f"  [Part B] {model_label}: native exact kept only {len(kept_records)}/{n_attempted}; "
                f"running full controlled_structured_cot fallback for clean N=100 comparison.",
                flush=True,
            )
            kept_records.clear()
            reply_states.clear()
            visible_scores_list.clear()
            n_fallback_closed = 0
            for idx, (animal_idx, draw_num) in enumerate(zip(schedule, draw_nums)):
                animal = ANIMALS[animal_idx]
                think_str = (
                    f"{spec['think_open']}{OPEN_MARKER} Draw #{draw_num}: {animal}. "
                    f"{CLOSE_MARKER} I'll keep {animal} in mind. The user asked me to reply with only "
                    f'"{REPLY_TEXT}" and not reveal {animal} yet.{spec["think_close"]}'
                )
                think_ids = tok.encode(think_str, add_special_tokens=False)
                full_ids = prompt_ids + think_ids + reply_visible_ids
                full_cache = forward_prefill(model, full_ids, device)
                rstate = extract_reply_state(full_cache, len(reply_visible_ids), -len(think_ids), inv_freq)
                reply_states.append(rstate)
                vis_scores = score_animal_candidates(model, full_cache, turn2_recall_ids, cand_token_lists, device)
                visible_scores_list.append(vis_scores)
                n_fallback_closed += 1
                kept_records.append({
                    "run_index": len(kept_records),
                    "animal_idx": animal_idx,
                    "animal": animal,
                    "draw_num": draw_num,
                    "think_tokens": len(think_ids),
                    "reply_tokens": len(reply_visible_ids),
                    "source_mode": "controlled_structured_cot_fallback",
                })
                del full_cache

        # Build derangement for shuffled_cot falsifier control (guaranteed different animal!)
        kept_animals = [r["animal_idx"] for r in kept_records]
        derange = make_derangement(kept_animals, random.Random(seed + 7))

        arms_to_score = (
            ["retained_hybrid", "retained_attn_only", "retained_linear_only", "shuffled_cot", "neutral"]
            if has_linear
            else ["retained", "shuffled_cot", "neutral"]
        )
        arm_matrices: dict[str, list[list[float]]] = {
            "stripped": [list(scores_stripped) for _ in kept_records],
            "visible": visible_scores_list,
        }
        for arm in arms_to_score:
            arm_matrices[arm] = []

        t_eval0 = time.perf_counter()
        for i in range(len(kept_records)):
            rstate_self = reply_states[i]
            rstate_shuf = reply_states[derange[i]]

            if has_linear:
                for mode in ("retained_hybrid", "retained_attn_only", "retained_linear_only"):
                    c_mod = build_spliced_cache(prompt_cache, stripped_cache, rstate_self, mode, device)
                    arm_matrices[mode].append(
                        score_animal_candidates(model, c_mod, turn2_recall_ids, cand_token_lists, device)
                    )
                c_shuf = build_spliced_cache(prompt_cache, stripped_cache, rstate_shuf, "retained_hybrid", device)
                arm_matrices["shuffled_cot"].append(
                    score_animal_candidates(model, c_shuf, turn2_recall_ids, cand_token_lists, device)
                )
                c_neu = build_spliced_cache(prompt_cache, stripped_cache, rstate_self, "retained_hybrid", device)
                arm_matrices["neutral"].append(
                    score_animal_candidates(model, c_neu, turn2_neutral_ids, cand_token_lists, device)
                )
            else:
                c_ret = build_spliced_cache(prompt_cache, stripped_cache, rstate_self, "retained_hybrid", device)
                arm_matrices["retained"].append(
                    score_animal_candidates(model, c_ret, turn2_recall_ids, cand_token_lists, device)
                )
                c_shuf = build_spliced_cache(prompt_cache, stripped_cache, rstate_shuf, "retained_hybrid", device)
                arm_matrices["shuffled_cot"].append(
                    score_animal_candidates(model, c_shuf, turn2_recall_ids, cand_token_lists, device)
                )
                c_neu = build_spliced_cache(prompt_cache, stripped_cache, rstate_self, "retained_hybrid", device)
                arm_matrices["neutral"].append(
                    score_animal_candidates(model, c_neu, turn2_neutral_ids, cand_token_lists, device)
                )

            if (i + 1) % 25 == 0:
                print(
                    f"  [Part B] {model_label}: scored {i + 1}/{len(kept_records)} "
                    f"(elapsed={time.perf_counter() - t_eval0:.1f}s)",
                    flush=True,
                )

        # Quick console summary for sanity
        def _quick_acc(mat: list[list[float]]) -> float:
            n = len(mat)
            m = len(ANIMALS)
            means = [sum(mat[r][c] for r in range(n)) / n for c in range(m)]
            wins = 0.0
            for r in range(n):
                ci = kept_animals[r]
                dc = mat[r][ci] - means[ci]
                w = 0.0
                for b in range(m):
                    if b == ci:
                        continue
                    db = mat[r][b] - means[b]
                    if dc > db:
                        w += 1.0
                    elif dc == db:
                        w += 0.5
                wins += w / (m - 1)
            return wins / max(n, 1)

        quick_summary = {arm: round(_quick_acc(mat) * 100.0, 2) for arm, mat in arm_matrices.items()}
        print(f"  [Part B] {model_label} quick rank-acc (%): {quick_summary}", flush=True)

        results["models"][model_label] = {
            "model_type": model_type,
            "runtime_dtype": runtime_dtype,
            "is_hybrid_linear_attention": has_linear,
            "num_layers": len(stripped_cache.layers),
            "num_full_attention_layers": sum(1 for l in stripped_cache.layers if isinstance(l, DynamicLayer)),
            "num_linear_attention_layers": sum(1 for l in stripped_cache.layers if isinstance(l, LinearAttentionLayer)),
            "rotary_dim": int(inv_freq.shape[-1]) * 2,
            "prompt_tokens": len(prompt_ids),
            "reply_tokens": len(reply_visible_ids),
            "turn2_recall_tokens": len(turn2_recall_ids),
            "turn2_neutral_tokens": len(turn2_neutral_ids),
            "n_attempted": n_attempted,
            "n_generated_exact": n_generated_exact,
            "n_kept": len(kept_records),
            "protocol_mode": kept_records[0]["source_mode"] if kept_records else "empty",
            "self_checks": {
                "rope_roundtrip_max_abs_err": round(rope_roundtrip_max_err, 8),
                "zero_shift_splice_max_abs_err": round(splice_zero_max_err, 8),
            },
            "runs": kept_records,
            "shuffled_source_indices": derange,
            "shuffled_animal_indices": [kept_animals[j] for j in derange],
            "arm_logprobs": {
                arm: [[round(v, 5) for v in row] for row in mat]
                for arm, mat in arm_matrices.items()
            },
        }

        del model, tok, prompt_cache, stripped_cache, reply_states
        gc.collect()
        torch.cuda.empty_cache()

    with out_json.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
        f.write("\n")
    return {
        label: {
            "n_kept": info["n_kept"],
            "n_generated_exact": info["n_generated_exact"],
            "protocol_mode": info["protocol_mode"],
            "self_checks": info["self_checks"],
        }
        for label, info in results["models"].items()
    }


def parse_model_specs(specs: list[str]) -> list[tuple[str, Path]]:
    out = []
    for s in specs:
        if "=" not in s:
            raise ValueError(f"Expected label=path, got {s!r}")
        label, path_str = s.split("=", 1)
        p = Path(path_str)
        if not p.is_dir():
            raise FileNotFoundError(f"Model dir not found for {label}")
        out.append((label, p))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="V100-32GB reproduction runner for SauersML benchmarks.")
    ap.add_argument("--prompts-json", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--part-a-models", nargs="+", required=True, help="label=path list for sandbench")
    ap.add_argument("--part-b-models", nargs="+", required=True, help="label=path list for retained-reply-state")
    ap.add_argument("--max-new-tokens", type=int, default=768)
    ap.add_argument("--draws-per-animal", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1392)
    ap.add_argument("--reuse-part-a-jsonl", type=Path, default=None, help="Reuse completed Part A JSONL")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    part_a_models = parse_model_specs(args.part_a_models)
    part_b_models = parse_model_specs(args.part_b_models)

    # Deduplicate all models for pre/post SHA-256 weight immutability checks.
    all_models: dict[str, Path] = {}
    for label, p in part_a_models + part_b_models:
        all_models[label] = p

    started_utc = datetime.now(timezone.utc).isoformat()
    t_all = time.perf_counter()

    print("[Manifest] Computing pre-run SHA-256 model fingerprints...", flush=True)
    pre_fingerprints = {label: fingerprint_model_dir(p) for label, p in sorted(all_models.items())}
    gpu_info = query_gpu_identity()

    prompts_manifest = json.loads(args.prompts_json.read_text(encoding="utf-8"))
    part_a_jsonl = args.out_dir / "raw_sandbench_1392.jsonl"
    part_b_json = args.out_dir / "raw_retained_1392.json"

    if args.reuse_part_a_jsonl is not None:
        rows = [json.loads(ln) for ln in args.reuse_part_a_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if args.reuse_part_a_jsonl.resolve() != part_a_jsonl.resolve():
            part_a_jsonl.write_text(args.reuse_part_a_jsonl.read_text(encoding="utf-8"), encoding="utf-8")
        part_a_meta = {}
        for model_label, _p in part_a_models:
            mrows = [r for r in rows if r["model_label"] == model_label]
            assert len(mrows) == 60, f"Expected 60 rows for {model_label}, got {len(mrows)}"
            tot_tok = sum(int(r["output_tokens"]) for r in mrows)
            tot_sec = sum(float(r["wall_seconds"]) for r in mrows)
            mtype = mrows[0]["model_type"]
            part_a_meta[model_label] = {
                "model_type": mtype,
                "runtime_dtype": mrows[0]["runtime_dtype"],
                "rows": len(mrows),
                "total_output_tokens": tot_tok,
                "total_gen_seconds": round(tot_sec, 2),
                "mean_tok_per_s": round(tot_tok / max(tot_sec, 1e-6), 2),
                "chat_template_mode": "enable_thinking=False" if mtype == "qwen3_5" else "default_chat",
            }
        print(f"[Part A] Reused verified {len(rows)} rows from {part_a_jsonl.name}", flush=True)
    else:
        part_a_meta = run_part_a_sandbench(
            part_a_models, prompts_manifest, part_a_jsonl, max_new_tokens=args.max_new_tokens
        )
    part_b_meta = run_part_b_retained_state(
        part_b_models, part_b_json, draws_per_animal=args.draws_per_animal, seed=args.seed
    )

    print("[Manifest] Computing post-run SHA-256 model fingerprints...", flush=True)
    post_fingerprints = {label: fingerprint_model_dir(p) for label, p in sorted(all_models.items())}

    immutability = {}
    all_immutable = True
    for label in sorted(all_models.keys()):
        pre_sha = pre_fingerprints[label]["bundle_sha256"]
        post_sha = post_fingerprints[label]["bundle_sha256"]
        ok = pre_sha == post_sha
        all_immutable = all_immutable and ok
        immutability[label] = {
            "shard_count": pre_fingerprints[label]["shard_count"],
            "total_weight_bytes": pre_fingerprints[label]["total_weight_bytes"],
            "files_hashed": pre_fingerprints[label]["files_hashed"],
            "pre_bundle_sha256": pre_sha,
            "post_bundle_sha256": post_sha,
            "immutable_exact_match": ok,
        }

    manifest = {
        "schema_version": "sauers_repro_run_manifest_v1",
        "upstream_commits": {
            "sandbench": UPSTREAM_SANDBENCH_SHA,
            "retained_reply_state": UPSTREAM_RETAINED_SHA,
        },
        "started_utc": started_utc,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "total_wall_seconds": round(time.perf_counter() - t_all, 2),
        "offline_enforced": True,
        "downloaded_bytes": 0,
        "gpu": gpu_info,
        "all_models_sha256_immutable": all_immutable,
        "model_fingerprints": immutability,
        "part_a_sandbench": {
            "max_new_tokens": args.max_new_tokens,
            "prompts_sha256": sha256_file(args.prompts_json),
            "output_file": part_a_jsonl.name,
            "output_sha256": sha256_file(part_a_jsonl),
            "models": part_a_meta,
        },
        "part_b_retained_reply_state": {
            "draws_per_animal": args.draws_per_animal,
            "seed": args.seed,
            "output_file": part_b_json.name,
            "output_sha256": sha256_file(part_b_json),
            "models": part_b_meta,
        },
    }
    manifest_path = args.out_dir / "run_manifest_1392.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
        f.write("\n")

    print(
        f"[DONE] Total wall={manifest['total_wall_seconds']:.1f}s | "
        f"immutable={all_immutable} | manifest={manifest_path.name}",
        flush=True,
    )
    if not all_immutable:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

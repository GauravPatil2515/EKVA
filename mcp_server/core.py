"""Deterministic, dependency-light computations exposed by the EKVA MCP server.

Design rules:
  1. No MCP import here, so every tool is unit-testable on CPU without a client.
  2. No benchmark number is ever invented. ``get_verified_benchmark`` reads only
     from ``output/real_eval_<model>.json`` and returns ``verified: false`` when
     that file is absent. The legacy table in README.md is deliberately not a
     fallback.
  3. Analytical estimates say so in their output; they are never labelled measured.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from ekva.models import list_models as _list_models
from ekva.models import get_model_spec
from ekva.retention.routing_signature import RoutingSignature
from ekva.retention.saliency import (
    ExpertProfile,
    combined_token_saliency,
    compute_routing_conditioned_score,
)

KV_BYTES_PER_ELEMENT = 2  # fp16 K and V tensors
REPO_ROOT = Path(__file__).resolve().parent.parent
REAL_EVAL_DIR = REPO_ROOT / "output"

CITATION_BIBTEX = """@inproceedings{patil2026routing,
  title     = {Routing-Aware Token Retention for Key-Value Cache Compression in Sparse Mixture-of-Experts Inference},
  author    = {Patil, Gaurav and Gupta, Shilpa and Shaikh, Suhail and Sawant, Saachi},
  booktitle = {Proceedings of the International Conference on Optimization and Robust Technology (ICORT 2026)},
  year      = {2026},
  publisher = {IEEE}
}"""

POLICIES: Dict[str, Dict[str, Any]] = {
    "fullkv": {
        "name": "FullKV",
        "description": "No eviction. Upper bound on quality and memory use.",
        "formula": "retain all tokens",
        "status": "reference",
    },
    "uniform": {
        "name": "Uniform",
        "description": "Keep the same fraction of every layer's KV cache.",
        "formula": "budget_i = B / L",
        "status": "baseline",
    },
    "snapkv": {
        "name": "SnapKV",
        "description": "Attention-mass based token eviction with sink and recency protection.",
        "formula": "S(x_t) = A_hat(x_t)",
        "status": "baseline",
    },
    "h2o": {
        "name": "H2O",
        "description": "Heavy-hitter plus recent tokens; attention mass over a streaming window.",
        "formula": "S(x_t) = accumulated attention mass",
        "status": "baseline",
    },
    "cake": {
        "name": "CAKE",
        "description": "Layer-aggregated budget allocation. Included as the granularity control.",
        "formula": "budget_l proportional to layer attention entropy",
        "status": "baseline",
    },
    "r-only": {
        "name": "R-only",
        "description": "Routing signature alone, with sinks and recency. The ablation that isolates R.",
        "formula": "S(x_t) = R(x_t) + Sink + Recency",
        "status": "ablation",
    },
    "a+r": {
        "name": "A+R (EKVA v2)",
        "description": "Attention mass plus cross-layer routing signature, with sink and recency protection.",
        "formula": "S(x_t) = 0.60*A_hat + 0.30*R + 0.05*Sink + 0.05*Recency",
        "status": "proposed",
    },
    "ekva": {
        "name": "A+R (EKVA v2)",
        "description": "Alias for a+r.",
        "formula": "S(x_t) = 0.60*A_hat + 0.30*R + 0.05*Sink + 0.05*Recency",
        "status": "proposed",
    },
}


def _check_model(model: str):
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must be a non-empty registry key")
    return get_model_spec(model.strip().lower())


def _check_ratio(ratio: float) -> float:
    value = float(ratio)
    if not math.isfinite(value) or not (0.0 < value <= 1.0):
        raise ValueError("budget_ratio must be in (0, 1]")
    return value


def _kv_bytes(num_layers: int, num_heads: int, head_dim: int, seq_len: int,
              batch_size: int, bytes_per_element: int) -> int:
    return int(2 * batch_size * seq_len * num_layers * num_heads * head_dim * bytes_per_element)


def list_supported_models() -> Dict[str, Any]:
    """Models available in the checked-in registry, with config-derived specs."""
    return {
        "models": [
            {
                "key": key,
                "hf_id": spec.hf_id,
                "num_experts": spec.num_experts,
                "num_layers": spec.num_layers,
                "num_attention_heads": spec.num_attention_heads,
                "head_dim": spec.head_dim,
                "approx_vram_gb_fp16": spec.approx_vram_gb_fp16,
                "recommended_hw": spec.recommended_hw,
            }
            for key, spec in ((k, get_model_spec(k)) for k in _list_models())
        ]
    }


def estimate_kv_savings(model: str, seq_len: int, budget_ratio: float = 0.40,
                        batch_size: int = 1, bytes_per_element: int = KV_BYTES_PER_ELEMENT) -> Dict[str, Any]:
    """Exact KV-cache arithmetic from model config. No weights, no measurement."""
    spec = _check_model(model)
    ratio = _check_ratio(budget_ratio)
    if int(seq_len) <= 0 or int(batch_size) <= 0 or int(bytes_per_element) <= 0:
        raise ValueError("seq_len, batch_size and bytes_per_element must be positive")
    full = _kv_bytes(spec.num_layers, spec.num_attention_heads, spec.head_dim,
                     int(seq_len), int(batch_size), int(bytes_per_element))
    kept = int(full * ratio)
    return {
        "model": spec.key,
        "seq_len": int(seq_len),
        "batch_size": int(batch_size),
        "budget_ratio": ratio,
        "bytes_per_element": int(bytes_per_element),
        "full_kv_bytes": full,
        "kept_kv_bytes": kept,
        "saved_bytes": full - kept,
        "saved_mib": round((full - kept) / (1024 ** 2), 2),
        "saved_fraction": round(1.0 - ratio, 4),
        "basis": "analytical: 2 * batch * seq_len * layers * heads * head_dim * bytes; fp16 K and V",
    }


def recommend_budget(model: str, vram_gb: float, ctx_len: int,
                     task: str = "general", batch_size: int = 1,
                     safety_fraction: float = 0.15) -> Dict[str, Any]:
    """Analytical budget suggestion from an fp16 weight estimate and free VRAM.

    This is a sizing heuristic, not a measured quality result. It cannot know
    the true attention distribution or the 4-bit footprint actually loaded.
    """
    spec = _check_model(model)
    if float(vram_gb) <= 0 or int(ctx_len) <= 0 or int(batch_size) <= 0:
        raise ValueError("vram_gb, ctx_len and batch_size must be positive")
    if not (0.0 <= float(safety_fraction) < 1.0):
        raise ValueError("safety_fraction must be in [0, 1)")
    usable = float(vram_gb) * (1.0 - float(safety_fraction))
    free = usable - spec.approx_vram_gb_fp16
    if free <= 0:
        return {
            "feasible": False,
            "model": spec.key,
            "reason": "fp16 weight estimate exceeds usable VRAM; use 4-bit quantization or a smaller model",
            "approx_weight_vram_gb_fp16": spec.approx_vram_gb_fp16,
            "usable_vram_gb": round(usable, 2),
            "basis": "analytical",
        }
    full = _kv_bytes(spec.num_layers, spec.num_attention_heads, spec.head_dim,
                     int(ctx_len), int(batch_size), KV_BYTES_PER_ELEMENT)
    ratio = min(1.0, max(0.10, free * (1024 ** 3) / full))
    return {
        "feasible": True,
        "model": spec.key,
        "task": task,
        "ctx_len": int(ctx_len),
        "recommended_budget_ratio": round(ratio, 3),
        "approx_full_kv_gib": round(full / (1024 ** 3), 3),
        "approx_weight_vram_gb_fp16": spec.approx_vram_gb_fp16,
        "basis": "analytical sizing from fp16 weights; verify quality with the real evaluation suite",
    }


def _source_path(path: Path) -> str:
    """Display path relative to the repo when possible, absolute otherwise."""
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def _budget_matches(key: Any, budget_ratio: float) -> bool:
    try:
        value = float(key)
    except (TypeError, ValueError):
        return False
    if value > 1.0:
        value /= 100.0  # accept 40 as a synonym for 0.40
    return abs(value - budget_ratio) < 1e-6


def get_verified_benchmark(model: str, task: str, budget_ratio: float) -> Dict[str, Any]:
    """Return a benchmark cell only from real per-example evaluation output.

    Returns ``verified: false`` when the JSON has not been produced. The legacy
    README table is intentionally not consulted.
    """
    spec = _check_model(model)
    ratio = _check_ratio(budget_ratio)
    wanted_task = str(task).strip().lower()
    path = REAL_EVAL_DIR / f"real_eval_{spec.key}.json"
    if not path.is_file():
        return {
            "verified": False,
            "model": spec.key,
            "task": task,
            "budget_ratio": ratio,
            "reason": "no real-evaluation output for this model; run scripts/run_real_evaluation_suite.py",
            "checked_path": _source_path(path),
        }
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {"verified": False, "reason": f"could not read evaluation output: {exc}"}

    results = data.get("results", data) if isinstance(data, dict) else {}
    task_key = next((k for k in results if str(k).lower() == wanted_task), None)
    if task_key is None:
        return {
            "verified": False,
            "model": spec.key,
            "task": task,
            "reason": "task not present in real evaluation output",
            "available_tasks": sorted(str(k) for k in results if not str(k).startswith("protocol")),
        }
    cells = results[task_key]
    if not isinstance(cells, dict):
        return {"verified": False, "reason": "unexpected evaluation output format"}
    cell_key = next((k for k in cells if _budget_matches(k, ratio)), None)
    if cell_key is None:
        return {
            "verified": False,
            "model": spec.key,
            "task": task,
            "reason": "budget not present in real evaluation output",
            "available_budgets": sorted(str(k) for k in cells),
        }
    cell = cells[cell_key]
    if not isinstance(cell, dict) or "raw_scores" not in cell:
        return {
            "verified": False,
            "reason": "cell has no raw per-example scores; point estimate is not traceable",
        }
    return {
        "verified": True,
        "model": spec.key,
        "task": str(task_key),
        "budget_ratio": ratio,
        "mean": cell.get("mean"),
        "ci_95": cell.get("ci_95"),
        "n": cell.get("n", len(cell["raw_scores"])),
        "significance": cell.get("significance"),
        "protocol": data.get("protocol"),
        "source": _source_path(path),
    }


def explain_policy(policy: str) -> Dict[str, Any]:
    key = str(policy).strip().lower().replace(" ", "").replace("_", "-")
    if key in POLICIES:
        return {"requested": policy, **POLICIES[key]}
    return {
        "requested": policy,
        "error": "unknown policy",
        "available": sorted(POLICIES),
    }


def simulate_retention(expert_indices: List[List[List[int]]],
                       attention_scores: List[float],
                       budget_ratio: float = 0.40,
                       protected_prefix: int = 4,
                       num_sink_tokens: int = 4) -> Dict[str, Any]:
    """CPU-only, deterministic retention simulation from a supplied routing trace.

    ``expert_indices`` has shape [tokens][layers][top_k]. Expert profiles are
    derived from the trace itself (not from calibrated model weights), so this
    is a mechanism demonstration, not a quality measurement.
    """
    ratio = _check_ratio(budget_ratio)
    if not expert_indices or not attention_scores:
        raise ValueError("expert_indices and attention_scores must be non-empty")
    tokens = len(expert_indices)
    if tokens != len(attention_scores):
        raise ValueError("one attention score per token is required")
    layers = len(expert_indices[0])
    if layers == 0 or not expert_indices[0][0]:
        raise ValueError("each token needs at least one layer and one expert")
    top_k = len(expert_indices[0][0])
    flat: List[int] = []
    for token_row in expert_indices:
        if len(token_row) != layers or any(len(x) != top_k for x in token_row):
            raise ValueError("expert_indices must have a uniform [tokens][layers][top_k] shape")
        for layer_row in token_row:
            flat.extend(int(e) for e in layer_row)
    num_experts = max(flat) + 1
    if min(flat) < 0:
        raise ValueError("expert ids must be non-negative")
    counts = [flat.count(e) for e in range(num_experts)]
    total = len(flat)
    profiles = {
        e: ExpertProfile(
            entropy=1.0,
            routing_freq=float(counts[e]),
            specialization=min(1.0, counts[e] / total),
        )
        for e in range(num_experts)
    }
    signature = RoutingSignature(
        expert_indices=torch.tensor(expert_indices, dtype=torch.long).unsqueeze(0),
        routing_weights=None,
    )
    routing_scores = compute_routing_conditioned_score(signature, profiles, num_experts)
    attention = torch.tensor([attention_scores], dtype=torch.float32)
    saliency = combined_token_saliency(
        attention,
        routing_scores,
        num_sink_tokens=int(num_sink_tokens),
        protected_prefix_len=int(protected_prefix),
    )[0]
    keep = max(1, min(tokens, int(round(tokens * ratio))))
    # torch.topk breaks ties arbitrarily, which would let sink/prefix tokens
    # (all set to +inf) lose to each other. Tie-break on lower index instead.
    values = saliency.detach().cpu().tolist()
    ranked = sorted(range(tokens), key=lambda i: (-float(values[i]), i))
    retained = sorted(ranked[:keep])
    return {
        "tokens": tokens,
        "budget_ratio": ratio,
        "retained_count": keep,
        "retained_indices": retained,
        "num_experts": num_experts,
        "num_layers": layers,
        "top_k": top_k,
        "basis": "deterministic CPU simulation from supplied routing trace; not a measured quality result",
    }


def get_citation() -> Dict[str, str]:
    return {
        "bibtex": CITATION_BIBTEX,
        "repository": "https://github.com/GauravPatil2515/EKVA",
        "note": "Cite the published version; see CITATION.cff for machine-readable metadata.",
    }

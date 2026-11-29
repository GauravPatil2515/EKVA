"""Tests for the MCP bridge: pure core functions, no MCP client required."""
from __future__ import annotations

import json

import pytest

from mcp_server import core


def test_estimate_kv_savings_matches_formula():
    out = core.estimate_kv_savings("qwen1.5-moe-a2.7b", 1024, 0.40)
    assert out["full_kv_bytes"] == 2 * 1 * 1024 * 24 * 16 * 128 * 2
    assert out["kept_kv_bytes"] == int(out["full_kv_bytes"] * 0.40)
    assert out["saved_bytes"] == out["full_kv_bytes"] - out["kept_kv_bytes"]
    assert out["basis"].startswith("analytical")


def test_estimate_rejects_bad_ratio():
    with pytest.raises(ValueError):
        core.estimate_kv_savings("qwen1.5-moe-a2.7b", 1024, 0.0)
    with pytest.raises(ValueError):
        core.estimate_kv_savings("qwen1.5-moe-a2.7b", 1024, 1.5)


def test_estimate_rejects_unknown_model():
    with pytest.raises(KeyError):
        core.estimate_kv_savings("not-a-model", 1024)


def test_recommend_budget_infeasible_when_weights_exceed_vram():
    out = core.recommend_budget("deepseek-moe-16b", 8.0, 2048)
    assert out["feasible"] is False
    assert "4-bit" in out["reason"]


def test_recommend_budget_feasible_ratio_in_range():
    out = core.recommend_budget("qwen1.5-moe-a2.7b", 16.0, 2048)
    assert out["feasible"] is True
    assert 0.10 <= out["recommended_budget_ratio"] <= 1.0
    assert out["basis"].startswith("analytical")


def test_verified_benchmark_is_false_without_real_eval(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "REAL_EVAL_DIR", tmp_path)
    out = core.get_verified_benchmark("qwen1.5-moe-a2.7b", "gsm8k", 0.40)
    assert out["verified"] is False
    assert "run_real_evaluation_suite.py" in out["reason"]


def test_verified_benchmark_reads_real_logs_and_rejects_traceable_gap(tmp_path, monkeypatch):
    key = "qwen1.5-moe-a2.7b"
    payload = {
        "protocol": {"split": "test", "n_gsm8k": 2},
        "results": {
            "gsm8k": {
                "0.4": {
                    "mean": 57.4, "ci_95": [50.0, 64.0], "n": 2,
                    "raw_scores": [1.0, 0.0],
                },
                "0.2": {"mean": 40.0, "n": 2},  # no raw_scores: must be rejected
            }
        },
    }
    (tmp_path / f"real_eval_{key}.json").write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setattr(core, "REAL_EVAL_DIR", tmp_path)
    good = core.get_verified_benchmark(key, "GSM8K", 0.40)
    assert good["verified"] is True
    assert good["n"] == 2
    assert good["source"].endswith(f"real_eval_{key}.json")
    bad = core.get_verified_benchmark(key, "gsm8k", 0.20)
    assert bad["verified"] is False
    assert "raw per-example" in bad["reason"]


def test_explain_policy_known_and_unknown():
    assert core.explain_policy("A+R")["status"] == "proposed"
    assert core.explain_policy("R-only")["status"] == "ablation"
    assert core.explain_policy("bogus")["error"] == "unknown policy"


def test_simulate_retention_is_deterministic_and_pin_safe():
    indices = [[[0, 1], [1, 2]], [[2, 3], [3, 0]], [[0, 2], [1, 3]], [[3, 1], [2, 0]]]
    attention = [0.1, 0.2, 0.7, 0.4]
    first = core.simulate_retention(indices, attention, 0.50, protected_prefix=2)
    second = core.simulate_retention(indices, attention, 0.50, protected_prefix=2)
    assert first == second
    assert first["retained_count"] == 2
    assert 0 in first["retained_indices"]  # protected prefix must survive
    assert first["num_experts"] == 4
    assert first["basis"].startswith("deterministic")


def test_simulate_retention_validates_shape():
    with pytest.raises(ValueError):
        core.simulate_retention([[[0]]], [0.1, 0.2])


def test_citation_is_stable():
    out = core.get_citation()
    assert "patil2026routing" in out["bibtex"]
    assert out["repository"].startswith("https://github.com/")

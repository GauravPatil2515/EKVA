"""Regression tests for the real-evaluation suite's statistics."""
from types import SimpleNamespace

import numpy as np
import torch

import scripts.run_real_evaluation_suite as suite


def test_bootstrap_ci_preserves_fractional_accuracy():
    mean, low, high = suite.bootstrap_ci([0.125] * 8, n_boot=100, seed=3)
    assert (mean, low, high) == (0.125, 0.125, 0.125)


def test_paired_bootstrap_p_value_is_never_zero():
    res = suite.paired_bootstrap_test(
        [1.0] * 8, [0.5] * 8, n_boot=100, seed=3,
    )
    assert res["diff_mean"] == 0.5
    assert 0.0 < res["p_value"] < 0.05
    assert res["significant_at_0.05"] is True


def test_calibration_keeps_text_and_attention_aligned(monkeypatch):
    """Skipped calibration texts must not shift A_hat onto another text's R.

    Regression: the second pass zipped `calib_texts` with a shorter list of
    attention arrays, so after any skipped text every R/A pair was mismatched.
    """
    current = {"text": None}
    codes = {"skip": 0, "up": 1, "down": 2}
    ramps = {
        1: np.linspace(0.0, 1.0, 4),
        2: np.linspace(1.0, 0.0, 4),
    }

    class Tokenizer:
        def __call__(self, text, **kwargs):
            current["text"] = text
            n = 2 if text == "skip" else 4
            return SimpleNamespace(
                input_ids=torch.full((1, n), codes[text], dtype=torch.long)
            )

    class Model:
        config = SimpleNamespace(num_experts=2)

        def __call__(self, input_ids, **kwargs):
            code = int(input_ids[0, 0].item())
            ramp = torch.from_numpy(ramps[code]).float() if code in ramps else torch.ones(4)
            # (1, 1, T_q, T_k) with identical rows -> column means == ramp
            attn = ramp.view(1, 4).repeat(4, 1).view(1, 1, 4, 4)
            return SimpleNamespace(attentions=(attn,))

    class FakeHook:
        def __init__(self, model):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get_signature(self):
            code = codes[current["text"]]
            return SimpleNamespace(
                expert_indices=torch.full((1, 4, 1, 1), code, dtype=torch.long)
            )

    def fake_score(signature, profiles, num_experts=None):
        code = int(signature.expert_indices[0, 0, 0, 0].item())
        return torch.from_numpy(ramps[code]).float().unsqueeze(0)

    monkeypatch.setattr(suite, "MoERoutingHook", FakeHook)
    monkeypatch.setattr(suite, "compute_routing_conditioned_score", fake_score)

    _, corr, _ = suite.build_real_calibration(
        Model(), Tokenizer(), "cpu", ["skip", "up", "down"]
    )
    assert corr > 0.99  # both accepted texts have R increasing with A_hat

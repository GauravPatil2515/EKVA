"""Regression tests for the drop-in HF patcher."""
from types import SimpleNamespace

import torch
import torch.nn as nn

from ekva.patch import EKVAPatchedModel


class _Cache:
    """Minimal DynamicCache-shaped object."""

    def __init__(self, b, h, t, d):
        self.key_cache = [torch.randn(b, h, t, d)]
        self.value_cache = [torch.randn(b, h, t, d)]


class _Router(nn.Module):
    def forward(self, x):
        return torch.randn(x.shape[0], x.shape[1], 4)


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = _Router()

    def forward(self, x):
        return self.gate(x)


class _DummyMoE(nn.Module):
    def __init__(self):
        super().__init__()
        self.block = _Block()

    def forward(self, x, **kwargs):
        self.block(x)
        return SimpleNamespace(past_key_values=None)


def test_compact_cache_uses_routing_signature_api():
    """Compaction must not call the (nonexistent) get_routing_signatures method."""
    torch.manual_seed(7)
    model = EKVAPatchedModel(_DummyMoE(), budget_ratio=0.5, protected_prefix_len=2)
    model.hook.captured_routing = {0: torch.randint(0, 4, (1, 16, 4))}
    cache = _Cache(1, 2, 16, 8)
    out = model.compact_cache(cache)
    assert out.key_cache[0].shape == (1, 2, 8, 8)
    assert out.value_cache[0].shape == (1, 2, 8, 8)


class _DummyMoEWithAttn(_DummyMoE):
    def forward(self, x, **kwargs):
        self.block(x)
        return SimpleNamespace(
            past_key_values=_Cache(1, 2, 16, 8),
            attentions=(torch.rand(1, 2, 16, 16),),
        )


def test_forward_installs_routing_hook():
    """The patcher must capture router decisions during the wrapped forward."""
    model = EKVAPatchedModel(_DummyMoE(), budget_ratio=1.0)
    model(torch.randn(1, 8, 4))
    assert 0 in model.hook.captured_routing
    assert model.hook.captured_routing[0].shape == (1, 8, 4)
    assert model.hook.hooks == []  # context manager cleaned up


def test_prefill_compaction_reduces_attention_to_per_token_scores():
    """HF (B,H,T,T) attention tensors must be pooled before saliency scoring."""
    torch.manual_seed(11)
    model = EKVAPatchedModel(
        _DummyMoEWithAttn(), budget_ratio=0.5, protected_prefix_len=2,
    )
    out = model(torch.randn(1, 16, 4))
    assert out.past_key_values.key_cache[0].shape == (1, 2, 8, 8)

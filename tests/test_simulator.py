"""Unit tests for the Phase 2 software simulator (buffer + eviction + hook API)."""
import torch

from ekva.simulator.kv_buffer import ExpertKVBuffer
from ekva.simulator.eviction import EVICTION_REGISTRY, get_eviction, validate_eviction
from ekva.simulator.hook import EKVACacheHook


def test_kv_buffer_fill_below_capacity():
    buf = ExpertKVBuffer(budget=8, head_dim=4, num_heads=2, eviction="recency", dtype=torch.float32)
    k = torch.randn(4, 2, 4)
    v = torch.randn(4, 2, 4)
    buf.update(k, v)
    assert buf.size == 4
    ko, vo = buf.get()
    assert ko.shape == (4, 2, 4)


def test_kv_buffer_eviction_recency():
    buf = ExpertKVBuffer(budget=4, head_dim=2, num_heads=1, eviction="recency", dtype=torch.float32)
    for i in range(6):
        buf.update(torch.full((1, 1, 2), float(i)), torch.full((1, 1, 2), float(i)))
    assert buf.size == 4


def test_kv_buffer_eviction_random():
    buf = ExpertKVBuffer(budget=4, head_dim=2, num_heads=1, eviction="random", dtype=torch.float32)
    buf.update(torch.randn(6, 1, 2), torch.randn(6, 1, 2))
    assert buf.size == 4


def test_kv_buffer_eviction_hybrid():
    buf = ExpertKVBuffer(budget=4, head_dim=2, num_heads=2, eviction="hybrid", dtype=torch.float32)
    for i in range(6):
        buf.update(torch.randn(1, 2, 2), torch.randn(1, 2, 2), attn_weights=torch.rand(1, 2, max(min(i, 4), 1)))
    assert buf.size == 4


def test_hybrid_eviction_advances_age():
    """Hybrid scoring must account for token age, not attention alone.

    Regression: `_age` was allocated but never incremented, making the age
    term of the hybrid cost constant and the policy identical to pure
    attention eviction.
    """
    buf = ExpertKVBuffer(
        budget=2, head_dim=1, num_heads=1, eviction="hybrid",
        hybrid_attn_weight=0.5, dtype=torch.float32,
    )

    def token(value):
        return torch.full((1, 1, 1), float(value))

    # Token 1 is the oldest; cumulative attention scores end at [0.9, 0.8].
    buf.update(token(1), token(1), attn_weights=torch.tensor([[[0.1, 0.9]]]))
    buf.update(token(2), token(2), attn_weights=torch.tensor([[[0.4, 0.6]]]))
    assert buf._age[:2].tolist() == [1.0, 0.0]
    buf.update(token(3), token(3), attn_weights=torch.tensor([[[0.5, 0.8]]]))

    k, _ = buf.get()
    # Oldest slot is evicted because its age term dominates; without age the
    # lower-attention slot 1 would have been evicted instead.
    assert sorted(k.flatten().tolist()) == [2.0, 3.0]


def test_kv_buffer_reset():
    buf = ExpertKVBuffer(budget=4, head_dim=2, num_heads=1, eviction="recency", dtype=torch.float32)
    buf.update(torch.randn(4, 1, 2), torch.randn(4, 1, 2))
    buf.reset()
    assert buf.size == 0 and buf.get() == (None, None)


def test_eviction_registry():
    assert set(EVICTION_REGISTRY) == {"recency", "attention", "random", "hybrid"}
    assert get_eviction("attention") == "attention"
    assert validate_eviction("nope") is False


def test_hook_infers_head_dim_from_config_heads():
    """head_dim must divide hidden_size by the resolved number of heads."""
    from types import SimpleNamespace

    class Stub(torch.nn.Module):
        config = SimpleNamespace(hidden_size=512, num_attention_heads=4)

        def __init__(self):
            super().__init__()
            self.dummy = torch.nn.Parameter(torch.zeros(1))

    hook = EKVACacheHook(Stub(), {0: 8}, num_experts=1)
    assert hook.num_heads == 4
    assert hook.head_dim == 128
    assert hook.buffers[0].head_dim == 128


def test_hook_api_no_model():
    # EKVACacheHook needs a nn.Module; just check it constructs buffers for a stub.
    class Stub(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.dummy = torch.nn.Parameter(torch.zeros(1))
    hook = EKVACacheHook(Stub(), {0: 64, 1: 128}, num_experts=2, eviction="attention")
    assert set(hook.buffers) == {0, 1}
    assert hook.buffers[0].budget == 64 and hook.buffers[1].budget == 128


def test_dynamic_recalibration_manager():
    from ekva.simulator.dynamic_recalibration import DynamicKVRecalibrationManager

    mgr = DynamicKVRecalibrationManager(
        num_experts=4,
        total_budget=512,
        min_per_expert=64,
        recalibration_interval=10,
        head_dim=16,
        num_heads=1,
        eviction="recency",
    )
    assert len(mgr.buffers) == 4
    assert sum(mgr.current_budgets.values()) == 512

    # Stream 25 tokens
    for t in range(25):
        expert_id = t % 4
        k = torch.randn(1, 1, 16)
        v = torch.randn(1, 1, 16)
        attn = torch.softmax(torch.randn(1, 1, 4), dim=-1)
        kb, vb = mgr.record_step(expert_id, k, v, attn_probs=attn)
        assert kb is not None and vb is not None

    summary = mgr.get_summary()
    assert summary["total_tokens_processed"] == 25
    assert summary["recalibrations_performed"] == 2  # at t=10 and t=20
    assert sum(summary["final_budgets"].values()) == 512


"""KV budget allocation policies — the full policy axis of the experiment matrix.

Policies (all return Dict[expert_id -> int] KV token budgets):
  UniformPolicy        — every expert gets total_budget // num_experts
  EKVAPolicy           — entropy-only proportional (Phase 1-6 baseline)
  EKVAMultiSignalPolicy— entropy * routing * specialization (Week 7 upgrade)
  RandomPolicy         — random weights (ablation / sanity baseline)
  SnapKVStylePolicy    — uniform budget + attention-score eviction downstream
  PyramidKVStylePolicy — layer-wise pyramid curve (shallow layers larger)
  DynamicKVStylePolicy — per-head adaptive budget (placeholder for reference impl)
"""
from typing import Dict, Optional

import torch

from ekva.budget.derive import derive_kv_budget, _enforce_total


def _uniform_budgets(num_experts: int, total_budget: int, min_per_expert: int) -> Dict[int, int]:
    budgets = _enforce_total(
        torch.full((num_experts,), total_budget // num_experts, dtype=torch.int64),
        total_budget, min_per_expert,
    )
    return {i: int(budgets[i].item()) for i in range(num_experts)}


class BasePolicy:
    name: str = "base"

    def allocate(
        self,
        num_experts: int,
        total_budget: int,
        entropy_map: Optional[Dict[int, Dict[str, torch.Tensor]]] = None,
        min_per_expert: int = 64,
        **kwargs,
    ) -> Dict[int, int]:
        raise NotImplementedError


class UniformPolicy(BasePolicy):
    """Baseline: every expert receives the same KV token budget."""
    name = "uniform"

    def allocate(self, num_experts, total_budget, entropy_map=None, min_per_expert=64, **kwargs):
        return _uniform_budgets(num_experts, total_budget, min_per_expert)


class EKVAPolicy(BasePolicy):
    """EKVA: proportional allocation based on per-expert attention entropy + routing."""
    name = "ekva"

    def allocate(self, num_experts, total_budget, entropy_map=None, min_per_expert=64, **kwargs):
        if entropy_map is None:
            raise ValueError("EKVAPolicy requires entropy_map from Phase 1 calibration.")
        budget_tensor = derive_kv_budget(
            entropy_map=entropy_map, total_budget=total_budget,
            min_per_expert=min_per_expert, strategy="proportional",
        )
        return {i: int(budget_tensor[i].item()) for i in range(num_experts)}


class EKVAMultiSignalPolicy(BasePolicy):
    """EKVA multi-signal: entropy + routing frequency + specialization (Week 7)."""
    name = "ekva_multi_signal"

    def allocate(
        self, num_experts, total_budget, entropy_map=None, min_per_expert=64,
        specialization: Optional[torch.Tensor] = None, **kwargs,
    ):
        if entropy_map is None:
            raise ValueError("EKVAMultiSignalPolicy requires entropy_map.")
        budget_tensor = derive_kv_budget(
            entropy_map=entropy_map, total_budget=total_budget,
            min_per_expert=min_per_expert, strategy="multi_signal",
            specialization=specialization,
        )
        return {i: int(budget_tensor[i].item()) for i in range(num_experts)}


class RandomPolicy(BasePolicy):
    """Random budget allocation (ablation / sanity-check baseline)."""
    name = "random"

    def allocate(self, num_experts, total_budget, entropy_map=None, min_per_expert=64, seed: int = 0, **kwargs):
        g = torch.Generator().manual_seed(seed)
        weights = torch.rand(num_experts, generator=g)
        weights = weights / weights.sum()
        budgets = (weights * total_budget).long().clamp(min=min_per_expert)
        _enforce_total(budgets, total_budget, min_per_expert)
        return {i: int(budgets[i].item()) for i in range(num_experts)}


class SnapKVStylePolicy(BasePolicy):
    """Uniform budget but select top-B tokens by accumulated attention downstream.

    Software reimplementation of SnapKV's key idea (important-token selection)
    applied at the expert level. Eviction (not budget shape) is where it differs.
    """
    name = "snapkv_style"

    def allocate(self, num_experts, total_budget, entropy_map=None, min_per_expert=64, **kwargs):
        return _uniform_budgets(num_experts, total_budget, min_per_expert)


class PyramidKVStylePolicy(BasePolicy):
    """Layer-wise pyramid: shallow layers get larger budgets, deep layers smaller.

    Approximates PyramidKV's "pyramidal information funneling" at the expert
    budget level (one budget per expert, shared across its layer position).
    """
    name = "pyramidkv_style"

    def allocate(self, num_experts, total_budget, entropy_map=None, min_per_expert=64, **kwargs):
        # Entropy map keys encode experts; layer position is derived from
        # avg_entropy length when available, else a flat pyramid over experts.
        num_layers = 1
        if entropy_map:
            num_layers = max(e["avg_entropy"].shape[0] for e in entropy_map.values())
        # Pyramid weight: peak at layer 0, decaying toward deeper layers.
        if num_layers > 1:
            w = torch.linspace(1.0, 0.4, num_layers)
        else:
            w = torch.ones(num_experts)
        # Tile across experts (one weight per layer position).
        layer_w = w.repeat_interleave(max(1, num_experts // num_layers))[:num_experts]
        if layer_w.sum() == 0:
            layer_w = torch.ones(num_experts)
        budgets = (layer_w / layer_w.sum() * total_budget).round().long().clamp(min=min_per_expert)
        _enforce_total(budgets, total_budget, min_per_expert)
        return {i: int(budgets[i].item()) for i in range(num_experts)}


class DynamicKVStylePolicy(BasePolicy):
    """Per-head adaptive budget placeholder (reference impl to be wired in Week 5-6).

    Falls back to uniform until a reference DynamicKV implementation is attached.
    """
    name = "dynamickv_style"

    def allocate(self, num_experts, total_budget, entropy_map=None, min_per_expert=64, **kwargs):
        return _uniform_budgets(num_experts, total_budget, min_per_expert)


class EKVAEntropyOnlyPolicy(BasePolicy):
    """Ablation: allocate budget using only attention entropy (ignoring routing & specialization)."""
    name = "ekva_entropy_only"

    def allocate(self, num_experts, total_budget, entropy_map=None, min_per_expert=64, **kwargs):
        if entropy_map is None:
            raise ValueError("EKVAEntropyOnlyPolicy requires entropy_map.")
        budget_tensor = derive_kv_budget(
            entropy_map=entropy_map, total_budget=total_budget,
            min_per_expert=min_per_expert, strategy="entropy_only",
        )
        return {i: int(budget_tensor[i].item()) for i in range(num_experts)}


class EKVARoutingOnlyPolicy(BasePolicy):
    """Ablation: allocate budget using only routing frequency (ignoring entropy & specialization)."""
    name = "ekva_routing_only"

    def allocate(self, num_experts, total_budget, entropy_map=None, min_per_expert=64, **kwargs):
        if entropy_map is None:
            raise ValueError("EKVARoutingOnlyPolicy requires entropy_map.")
        budget_tensor = derive_kv_budget(
            entropy_map=entropy_map, total_budget=total_budget,
            min_per_expert=min_per_expert, strategy="routing_only",
        )
        return {i: int(budget_tensor[i].item()) for i in range(num_experts)}


class EKVASpecializationOnlyPolicy(BasePolicy):
    """Ablation: allocate budget using only specialization score."""
    name = "ekva_specialization_only"

    def allocate(
        self, num_experts, total_budget, entropy_map=None, min_per_expert=64,
        specialization: Optional[torch.Tensor] = None, **kwargs,
    ):
        if entropy_map is None:
            raise ValueError("EKVASpecializationOnlyPolicy requires entropy_map.")
        budget_tensor = derive_kv_budget(
            entropy_map=entropy_map, total_budget=total_budget,
            min_per_expert=min_per_expert, strategy="specialization_only",
            specialization=specialization,
        )
        return {i: int(budget_tensor[i].item()) for i in range(num_experts)}


class CakeLayerAggregatedPolicy(BasePolicy):
    """CAKE-style Layer-Aggregated baseline (RQ1):
    Averages attention entropy across experts within each layer,
    allocates budget per layer proportional to layer entropy,
    and then distributes each layer's budget equally across its experts.
    """
    name = "cake_layer_aggregated"

    def allocate(self, num_experts, total_budget, entropy_map=None, min_per_expert=64, **kwargs):
        if entropy_map is None:
            raise ValueError("CakeLayerAggregatedPolicy requires entropy_map.")

        num_layers = max(e["avg_entropy"].shape[0] for e in entropy_map.values())
        layer_entropy = torch.zeros(num_layers, dtype=torch.float64)
        for eid, stats in entropy_map.items():
            layer_entropy += stats["avg_entropy"].double()
        layer_entropy /= max(1, len(entropy_map))
        layer_entropy = layer_entropy.clamp_min(1e-6)

        norm = layer_entropy / layer_entropy.sum()
        layer_budgets = (norm * float(total_budget)).round().long().clamp(min=min_per_expert)
        _enforce_total(layer_budgets, total_budget, min_per_expert)

        experts_per_layer = max(1, num_experts // num_layers)
        expert_budgets_tensor = torch.tensor(
            [
                max(min_per_expert, int(layer_budgets[eid % num_layers].item() // experts_per_layer))
                for eid in range(num_experts)
            ],
            dtype=torch.int64,
        )
        _enforce_total(expert_budgets_tensor, total_budget, min_per_expert)
        return {eid: int(expert_budgets_tensor[eid].item()) for eid in range(num_experts)}


POLICY_REGISTRY: Dict[str, type] = {
    p.name: p
    for p in (
        UniformPolicy,
        EKVAPolicy,
        EKVAMultiSignalPolicy,
        EKVAEntropyOnlyPolicy,
        EKVARoutingOnlyPolicy,
        EKVASpecializationOnlyPolicy,
        CakeLayerAggregatedPolicy,
        RandomPolicy,
        SnapKVStylePolicy,
        PyramidKVStylePolicy,
        DynamicKVStylePolicy,
    )
}


def get_policy(name: str) -> BasePolicy:
    if name not in POLICY_REGISTRY:
        raise KeyError(f"Unknown policy '{name}'. Available: {list(POLICY_REGISTRY)}")
    return POLICY_REGISTRY[name]()

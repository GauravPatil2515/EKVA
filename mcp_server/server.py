"""MCP protocol adapter for EKVA v2 (stdio transport).

Install: ``pip install -e '.[mcp]'`` (pins mcp>=1.2,<2 for the v1 FastMCP API).
Run: ``ekva-mcp`` or ``python -m mcp_server.server``.

All tool bodies delegate to :mod:`mcp_server.core`; the protocol layer contains
no research logic and no benchmark constants.
"""
from __future__ import annotations

import json
from typing import Any

from mcp_server import core


def _dump(result: Any) -> str:
    return json.dumps(result, indent=2, sort_keys=False)


def build_server():
    """Construct the FastMCP app. Imported lazily so core stays testable without MCP."""
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        raise SystemExit(
            "EKVA MCP requires the 'mcp' extra: pip install -e '.[mcp]' "
            "(mcp>=1.2,<2; mcp 2.x renamed FastMCP to MCPServer)"
        ) from exc

    app = FastMCP("ekva")

    @app.tool(name="list_supported_models")
    def list_supported_models_tool() -> str:
        """List MoE models in the checked-in config registry."""
        return _dump(core.list_supported_models())

    @app.tool(name="estimate_kv_savings")
    def estimate_kv_savings_tool(model: str, seq_len: int, budget_ratio: float = 0.40,
                                 batch_size: int = 1, bytes_per_element: int = 2) -> str:
        """Analytical KV-cache bytes saved at a given budget ratio. No weights needed."""
        return _dump(core.estimate_kv_savings(
            model, seq_len, budget_ratio, batch_size, bytes_per_element))

    @app.tool(name="recommend_budget")
    def recommend_budget_tool(model: str, vram_gb: float, ctx_len: int,
                              task: str = "general", batch_size: int = 1) -> str:
        """Analytical starting budget for a VRAM envelope. Verify quality with real eval."""
        return _dump(core.recommend_budget(model, vram_gb, ctx_len, task, batch_size))

    @app.tool(name="get_verified_benchmark")
    def get_verified_benchmark_tool(model: str, task: str, budget_ratio: float) -> str:
        """Return a benchmark cell only from real per-example logs, or verified:false."""
        return _dump(core.get_verified_benchmark(model, task, budget_ratio))

    @app.tool(name="explain_policy")
    def explain_policy_tool(policy: str) -> str:
        """Describe an eviction/allocation policy and its formula."""
        return _dump(core.explain_policy(policy))

    @app.tool(name="simulate_retention")
    def simulate_retention_tool(expert_indices: list, attention_scores: list,
                                budget_ratio: float = 0.40,
                                protected_prefix: int = 4,
                                num_sink_tokens: int = 4) -> str:
        """Deterministic CPU simulation on a supplied [tokens][layers][top_k] trace."""
        return _dump(core.simulate_retention(
            expert_indices, attention_scores, budget_ratio,
            protected_prefix, num_sink_tokens))

    @app.tool(name="get_citation")
    def get_citation_tool() -> str:
        """Return the BibTeX entry and canonical repository URL."""
        return _dump(core.get_citation())

    return app


def main() -> None:
    build_server().run()


if __name__ == "__main__":
    main()

---
name: ekva
description: Use when the user asks about KV-cache compression, sparse MoE inference VRAM, long-context OOM, or choosing an eviction policy for Mixtral/Qwen-MoE/DeepSeek-MoE. Routes every quantitative claim through the EKVA MCP bridge and refuses unverified benchmark numbers.
---

# EKVA — routing-aware KV cache compression

EKVA v2 keeps reasoning-critical tokens in a sparse MoE KV cache by combining
attention mass with a cross-layer routing signature. Use this skill to size a
cache, pick a policy, or explain the method — not to invent results.

## Hard rules

1. Every number comes from an MCP tool call. Never quote a benchmark value from
   memory, from the README table, or from a blog post.
2. `get_verified_benchmark` may return `verified: false`. In that case say the
   result is pending regeneration and give the command to produce it. Do not
   substitute an estimate, and do not describe an analytical bound as measured.
3. Distinguish three kinds of claim out loud: exact arithmetic (KV bytes),
   analytical projection (roofline, VRAM sizing), and measured (only what is in
   `EVIDENCE.md` under "Verified").
4. Cite the paper when describing the method; link to `EVIDENCE.md` whenever a
   benchmark is discussed.

## Tool map

| User question | Tool |
|---|---|
| "How much VRAM will 40% KV save?" | `estimate_kv_savings` |
| "What budget fits in 24 GB?" | `recommend_budget` |
| "How does EKVA compare on GSM8K?" | `get_verified_benchmark` (then report verified/pending) |
| "What is R-only / SnapKV / CAKE?" | `explain_policy` |
| "Show me which tokens survive" | `simulate_retention` (supply routing trace) |
| "How do I cite this?" | `get_citation` |

## Decision guidance

- Dense model, not MoE: EKVA's routing signal does not exist. Say so; suggest
  SnapKV/H2O and do not force the tool.
- Sparse MoE, reasoning-heavy task: prefer `a+r`; the `r-only` row is the
  ablation that isolates the routing contribution.
- Very tight VRAM: use `recommend_budget` first, then `estimate_kv_savings` to
  show the exact byte saving at that ratio.
- Any request for a "2x speedup": check `EVIDENCE.md`; the only measured kernel
  number is 1.04–1.32x with hardware not logged. The A100 2x figure is analytical.

## Reproduction

If the user wants real numbers, give the exact command:

`python3 scripts/run_real_evaluation_suite.py --model qwen1.5-moe-a2.7b --gsm8k-samples 200 --humaneval-samples 80 --pg19-docs 30 --niah-samples 40`

The output must contain `raw_scores` per cell before any table is rebuilt.

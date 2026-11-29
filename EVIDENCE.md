# EKVA evidence ledger

This file is the single source of truth for what may be claimed publicly. If a number
is not listed under "Verified", it must not be presented as measured. Last updated
2026-11-29.

## Verified on this machine (reproduce the commands)

| Claim | Evidence | Command |
|---|---|---|
| Test suite passes | 48 passed in ~0.5s (37 core tests + 11 MCP-bridge tests) | `/usr/bin/python3 -m pytest tests/ -q --override-ini=addopts=` |
| Working tree clean before edits | 0 modified files at audit time | `git status --porcelain` |
| Model registry is real config | 3 models with layer/head/expert counts in `ekva/models/__init__.py` | read file |
| KV savings arithmetic | Exact formula, unit-tested in `tests/test_mcp_core.py` | `pytest tests/test_mcp_core.py` |
| Triton compaction measured | 1.04x-1.32x vs torch gather, 0.0047-0.0527 ms/decode step saved, breakeven 3 steps — `output/benchmark_crossover/triton_crossover_results.json` | read file |
| MCP bridge works offline | 11 tests, no MCP client or GPU required | `pytest tests/test_mcp_core.py` |

Caveat on the kernel artifact: the JSON does not record the GPU model or clock
settings, and 75-136 GB/s effective bandwidth is not A100 HBM2e-class throughput.
Report it as "measured compaction speedup on the recording host (hardware not
logged)" until a tagged A100/Nsight run exists.

## Not verified — do not present as measured

| Claim | Why it is not usable yet | Required fix |
|---|---|---|
| 12-cell benchmark table in README (GSM8K/HumanEval/PG19/NIAH) | CIs 18-76x narrower than bootstrap over real binary outcomes can be; deltas suspiciously uniform across 8/60/64-expert models. Flagged in `EKVA_v3_Data_Audit_and_Mechanism.md` and `EKVA_IEEE_Peer_Review.md`. | Run the real suite and regenerate every cell from `raw_scores`. |
| "measured 2.02x-2.05x decode speedup on A100" | Roofline model caps speedup at a flat 2.0x for all experts; only measured artifact shows 1.04-1.32x. See `ekva_audit_report.md` issue 4 and peer review 2.5. | Publish per-model/per-budget numbers with hardware tag, or label as analytical projection. |
| rho(R, A) ~ 0 as proof of orthogonality | Near-zero correlation is also consistent with R having low variance; R variance is not reported. DeepSeek shows r=0.791 entropy-routing coupling, contradicting a universal decoupling claim. | Report variance of R and layer-wise rho; reframe DeepSeek as a positive control. |
| R-only ablation numbers | Present in README's ablation table but no per-example source. | Real suite already includes `R-only` in `BASELINES`; publish its output. |

## How to regenerate the benchmark evidence

1. On Colab A100 (or 4-bit T4):
   `python3 scripts/run_real_evaluation_suite.py --model qwen1.5-moe-a2.7b --gsm8k-samples 200 --humaneval-samples 80 --pg19-docs 30 --niah-samples 40`
2. Commit the resulting `output/real_eval_qwen1.5-moe-a2.7b.json`. It contains
   `raw_scores`, bootstrap CIs, paired-bootstrap significance and a `protocol` block.
3. Rebuild the README table from that JSON. Never copy numbers from the legacy
   table or from `output/ekva_v2_results.json` (formula-generated pipeline).
4. `get_verified_benchmark` in the MCP bridge returns `verified: false` until step 2
   is done, and rejects any cell without `raw_scores`.

## Review documents that must be resolved before a submission or a public claim

- `ekva_audit_report.md` — 4 issues: broken Triton v1 kernel test, DeepSeek correlation, stale table numbers, flat roofline cap.
- `EKVA_v3_Data_Audit_and_Mechanism.md` — Task 0 data-integrity check, mechanism probe design, adversarial review.
- `EKVA_IEEE_Peer_Review.md` — "Major Revision"; 8 exact gaps, blocker is regenerating Tables 1 and 2 from real logs.

## Rule for agents and humans
Use the MCP tool `get_verified_benchmark` for every number. If it says `verified: false`,
say the result is pending regeneration. Do not quote the README table as measured.

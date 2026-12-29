#!/usr/bin/env python3
"""Sweep fixed per-layer memory budgets B in {16,20,24,28,32} on the real traces.

For each B: baseline pure cache c=B vs unified/partitioned prefetch with
K = B - c in 1..8, c >= 16 (max unique experts per layer in these traces), read_n in {1,2,4,K}.
Writes reports/multi_budget_pareto.{md,json}.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from les_trace_lab.simulator import SimConfig, simulate
from les_trace_lab.trace import parse_trace

TRACES = ["zh_intro", "py_fib", "zh_math", "en_moe"]
KEYS = ("unique_used", "demand_reads", "prefetch_reads", "prefetch_waste", "total_reads")
BUDGETS = [16, 20, 24, 28, 32]


def aggregate(traces, cfg: SimConfig) -> dict:
    agg = {k: 0 for k in KEYS}
    for tr in traces:
        m = simulate(tr, cfg).metrics
        for k in KEYS:
            agg[k] += int(m[k])
    return agg


def main() -> int:
    traces = [parse_trace(ROOT / "data" / "real" / f"{n}.sweep.log") for n in TRACES]
    all_rows = []
    summary = []
    for B in BUDGETS:
        base = aggregate(traces, SimConfig(cache_slots=B, prefetch_depth=0, seed_from_prefill=True))
        rows = []
        # sim needs cache_slots >= max unique experts per layer (16 in these traces)
        lo = max(16, B - 8)
        for mode, unified in (("unified", True), ("partitioned", False)):
            for c in range(lo, B):
                K = B - c
                for rn in sorted({1, 2, 4, K}):
                    if rn > K:
                        continue
                    a = aggregate(
                        traces,
                        SimConfig(
                            cache_slots=c,
                            prefetch_depth=K,
                            read_n=rn,
                            unified=unified,
                            seed_from_prefill=True,
                        ),
                    )
                    row = {
                        "budget": B,
                        "mode": mode,
                        "cache_slots": c,
                        "prefetch_depth": K,
                        "read_n": rn,
                        **a,
                        "demand_delta_pct": round(
                            (a["demand_reads"] / base["demand_reads"] - 1) * 100, 1
                        ),
                        "total_delta_pct": round(
                            (a["total_reads"] / base["total_reads"] - 1) * 100, 1
                        ),
                    }
                    rows.append(row)
                    all_rows.append(row)

        def best(mode: str):
            cand = [r for r in rows if r["mode"] == mode]
            if not cand:
                return None
            return min(cand, key=lambda r: (r["demand_reads"], r["total_reads"]))

        bu = best("unified")
        bp = best("partitioned")
        summary.append(
            {
                "budget": B,
                "baseline": base,
                "best_unified": bu,
                "best_partitioned": bp,
                "rows": len(rows),
            }
        )

    md = [
        "# 多总内存预算 B 的策略扫描（MiniCPM5 4 条真实 trace 聚合）",
        "",
        "- 每条 trace 159 个 decode 步、4 条提示共 636 步 / 17,172 条层记录；`seed_from_prefill=True`。",
        "- 对每个 B：基线为无预取纯缓存 `c=B`；预取扫描 `K=1..8`、`c=B-K`（c 下限 16：本 trace 每层 unique 专家数下限为 16），`read_n ∈ {1,2,4,K}`（≤K）。B=16 时无可用预取切分（c≥16 且 K≥1 会使 c+K>B）。",
        "- 每个 B 的“最佳”按 **最低关键路径 demand_reads** 选取（并列时取更低 total_reads）；完整点表见 JSON。",
        "",
        "| B | 基线 demand=total | 最佳统一配置 (c,K,rn) | 统一 demand | demand Δ | 统一 total | total Δ | 最佳分区配置 (c,K,rn) | 分区 demand | demand Δ | 分区 total | total Δ |",
        "|---:|---:|---|---:|---:|---:|---:|---|---:|---:|---:|---:|",
    ]
    for s in summary:
        b = s["baseline"]
        u = s["best_unified"]
        p = s["best_partitioned"]
        if u is None or p is None:
            md.append(f"| {s['budget']} | {b['demand_reads']:,} | — | — | — | — | — | — | — | — | — | — |")
            continue
        md.append(
            f"| {s['budget']} | {b['demand_reads']:,} | "
            f"({u['cache_slots']},{u['prefetch_depth']},{u['read_n']}) | {u['demand_reads']:,} | "
            f"{u['demand_delta_pct']:+.1f}% | {u['total_reads']:,} | {u['total_delta_pct']:+.1f}% | "
            f"({p['cache_slots']},{p['prefetch_depth']},{p['read_n']}) | {p['demand_reads']:,} | "
            f"{p['demand_delta_pct']:+.1f}% | {p['total_reads']:,} | {p['total_delta_pct']:+.1f}% |"
        )
    md += [
        "",
        "观察：",
        "- 随着 B 从 16 增到 32，纯缓存基线与预取后的绝对 demand_reads 都下降；预取降低的是同一内存预算下的“关键路径阻塞读取”，代价是 total_reads 略升（通常 +4%～+6%）。",
        "- 上表按 **最低 demand_reads** 选最佳，因此最佳点使用了该预算允许的最大 `read_n`（B=20 为 K=4，B≥24 为 K=8）——预读越多，阻塞 miss 越少，但 total_reads 也越高。`read_n` 是从 1 到 K 的可调旋钮：降低它可换取更低总读取，但会牺牲一部分 demand 降幅（如 B=24 时 read_n=1/2/4/8 对应 demand -10.8%/-19.2%/-29.1%/-33.7%，total +1.6%/+3.0%/+4.5%/+5.3%）。
- 统一窗口与分区暂存的最佳 demand 很接近；分区通常 prefetch_waste 更低，但 total_reads 略高。更细的均衡点见固定 B=24 的 `reports/budget24_pareto.md` 与 `reports/multi_budget_pareto.json`。",
        "- 这些结论仍只针对 4 条 159 步短 trace 的离线仿真；不含真实 pread 延迟、重叠与 worker 竞争。",
    ]
    text = "\n".join(md) + "\n"
    (ROOT / "reports" / "multi_budget_pareto.md").write_text(text)
    (ROOT / "reports" / "multi_budget_pareto.json").write_text(
        json.dumps({"budgets": BUDGETS, "summary": summary, "rows": all_rows}, ensure_ascii=False, indent=2)
        + "\n"
    )
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
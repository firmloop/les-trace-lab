#!/usr/bin/env python3
"""按层自适应 per-layer read_n 的离线评估（同总读取预算）。

固定统一窗口 c=16、K=8（总窗口 24）、seed_from_prefill=True。对每个 MoE 层的
read_n∈0..8 分别离线仿真（层间互不影响），再用贪心边际收益把“总读取次数预算”
分给各层。预算取同批训练 trace 上均匀 read_n 的总读取；留一提示验证泛化。

输出 reports/adaptive_read_n.{md,json}。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from les_trace_lab.simulator import SimConfig, simulate
from les_trace_lab.trace import Trace, parse_trace

TRACES = ["zh_intro", "py_fib", "zh_math", "en_moe"]


def main() -> int:
    traces = {n: parse_trace(ROOT / "data" / "real" / f"{n}.sweep.log") for n in TRACES}
    layers = sorted(traces[TRACES[0]].layers)
    layer_traces = {}
    for n, tr in traces.items():
        for l in layers:
            steps = [[r for r in step if r.layer == l] for step in tr.steps]
            steps = [s for s in steps if s]
            pf = [p for p in tr.prefill if p.layer == l]
            layer_traces[(n, l)] = Trace(steps=steps, prefill=pf)

    # (l, n, rn) -> (demand, total)
    table = {}
    for l in layers:
        for rn in range(9):
            cfg = SimConfig(cache_slots=16, prefetch_depth=8, read_n=rn, unified=True,
                            seed_from_prefill=True)
            for n in TRACES:
                m = simulate(layer_traces[(n, l)], cfg).layers[str(l)]
                table[(l, n, rn)] = (int(m["demand_reads"]),
                                     int(m["demand_reads"] + m["prefetch_reads"]))

    def uniform_totals(names, base_rn):
        demand = sum(table[(l, n, base_rn)][0] for l in layers for n in names)
        total = sum(table[(l, n, base_rn)][1] for l in layers for n in names)
        return demand, total

    def optimize(train, base_rn):
        target = uniform_totals(train, base_rn)[1]
        alloc = {l: 0 for l in layers}
        current = sum(table[(l, n, 0)][1] for l in layers for n in train)
        while current < target:
            best = None
            best_score = 0.0
            best_cost = 0
            for l in layers:
                r = alloc[l]
                if r >= 8:
                    continue
                cost = sum(table[(l, n, r + 1)][1] - table[(l, n, r)][1] for n in train)
                gain = sum(table[(l, n, r)][0] - table[(l, n, r + 1)][0] for n in train)
                if cost <= 0 or current + cost > target:
                    continue
                score = gain / cost
                if score > best_score:
                    best_score = score
                    best = l
                    best_cost = cost
            if best is None:
                break
            alloc[best] += 1
            current += best_cost
        return alloc, current, target

    results = {}
    for base_rn in (1, 2, 4):
        ud, ut = uniform_totals(TRACES, base_rn)
        alloc, used, target = optimize(TRACES, base_rn)
        ad = sum(table[(l, n, alloc[l])][0] for l in layers for n in TRACES)
        loo = []
        for held in TRACES:
            train = [n for n in TRACES if n != held]
            a, _, _ = optimize(train, base_rn)
            hd = sum(table[(l, held, a[l])][0] for l in layers)
            hd_u, _ = uniform_totals([held], base_rn)
            loo.append({
                "held_out": held,
                "adaptive_demand": hd,
                "uniform_demand": hd_u,
                "delta_pct": round((hd / hd_u - 1) * 100, 2),
                "alloc": {str(l): a[l] for l in layers},
            })
        results[str(base_rn)] = {
            "uniform_demand": ud,
            "uniform_total": ut,
            "adaptive_demand": ad,
            "adaptive_total": used,
            "budget_target_total": target,
            "demand_delta_pct": round((ad / ud - 1) * 100, 2),
            "loo_mean_demand_delta_pct": round(sum(x["delta_pct"] for x in loo) / len(loo), 2),
            "loo": loo,
            "alloc": {str(l): alloc[l] for l in layers},
        }

    out = {"note": "固定 c=16,K=8,unified,seed_from_prefill=True；仅改每层 read_n 上限。",
           "layers": layers, "results": results}
    (ROOT / "reports" / "adaptive_read_n.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n")

    md = [
        "# 按层自适应 read_n（同总读取预算，离线仿真）",
        "",
        "- 数据：4 条训练预测头真实 trace（各 159 步）；固定统一窗口 `c=16, K=8`（总窗口 24），`seed_from_prefill=True`。",
        "- 只改每层 `read_n` 上限（0～8）：层间独立仿真，按“同总读取次数预算”贪心分配，比较均匀 `read_n`。",
        "",
        "| 预算口径（均匀 read_n） | 均匀 demand | 均匀 total | 自适应 demand | 自适应 total | 自适应 demand Δ | 留一提示 LOO demand Δ 均值 |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for base_rn in (1, 2, 4):
        r = results[str(base_rn)]
        md.append(f"| {base_rn} | {r['uniform_demand']:,} | {r['uniform_total']:,} | "
                  f"{r['adaptive_demand']:,} | {r['adaptive_total']:,} | "
                  f"**{r['demand_delta_pct']:+.2f}%** | **{r['loo_mean_demand_delta_pct']:+.2f}%** |")
    md += [
        "",
        "说明：",
        "- 在 **相同总读取次数** 下，按层分配 `read_n` 把 demand_reads 降低约 2%～3.5%；"
        "留一提示验证仍有约 2% 左右改善（不是只拟合 4 条 trace 的偶然结果）。",
        "- 该策略需要运行时把全局 `LLAMA_MOE_PREFETCH_READ` 扩展为按层上限；本次仅完成离线评估，"
        "运行时扩展与端到端验证仍待补（不要把它当成已在线生效的结论）。",
        "- 均匀 `read_n=8` 已是每层读满 8 个候选，没有额外余量，所以不在此表中。",
    ]
    (ROOT / "reports" / "adaptive_read_n.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

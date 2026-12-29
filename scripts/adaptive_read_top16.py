#!/usr/bin/env python3
"""Top-16 预测束下的按层自适应 read_n：离线同预算评估 + 运行时 A/B。

- 离线：4 条 top-16 真实 trace（data/real_k16，各 159 步），固定统一窗口
  c=16,K=16、seed_from_prefill=True，按每层 read_n=0..16 分别仿真，再用贪心
  边际收益在“同总读取次数预算”下分配；留一提示（LOO）验证泛化。
- 运行时：llama.cpp-omni 增加 LLAMA_MOE_PREFETCH_READ_LAYERS（0 基 MoE 层号）
  后，在同一模型、同一 4 条提示上跑统一 read_n=4 与按层分配两套日志：
  data/real_k16_rn4/、data/real_k16_adaptive/。

输出 reports/adaptive_read_n_top16.{md,json}。
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from les_trace_lab.simulator import SimConfig, simulate
from les_trace_lab.trace import Trace, parse_trace

TRACES = ["zh_intro", "py_fib", "zh_math", "en_moe"]
C, D, MAXR = 16, 16, 16
KEYS = ("demand_reads", "prefetch_reads", "total_reads")


def runtime_counts(log_path: Path) -> dict:
    lines = log_path.read_text(errors="replace").splitlines()
    start = next(i for i, line in enumerate(lines) if "model      :" in line)
    out = {"steps": 0, "miss": 0, "pfread": 0, "pfskip": 0}
    for line in lines[start:]:
        if "[les] decode #" not in line:
            continue
        out["steps"] += 1
        for key in ("miss", "pfread", "pfskip"):
            m = re.search(rf"\b{key}=(\d+)", line)
            if m:
                out[key] += int(m.group(1))
    out["total"] = out["miss"] + out["pfread"]
    return out


def offline_metrics(traces, cfg: SimConfig) -> dict:
    agg = {k: 0 for k in KEYS}
    per_prompt = {}
    for name, tr in traces.items():
        m = simulate(tr, cfg).metrics
        per_prompt[name] = {k: int(m[k]) for k in KEYS}
        for k in KEYS:
            agg[k] += int(m[k])
    return {"aggregate": agg, "per_prompt": per_prompt}


def main() -> int:
    traces = {n: parse_trace(ROOT / "data" / "real_k16" / f"{n}.sweep.log") for n in TRACES}
    layers = sorted(traces[TRACES[0]].layers)
    layer_traces = {}
    for name, tr in traces.items():
        for l in layers:
            steps = [[r for r in step if r.layer == l] for step in tr.steps]
            steps = [s for s in steps if s]
            pf = [p for p in tr.prefill if p.layer == l]
            layer_traces[(name, l)] = Trace(steps=steps, prefill=pf)

    # (trace-layer-number 1..27, prompt, read_n) -> (demand, total)
    table = {}
    for l in layers:
        for rn in range(MAXR + 1):
            cfg = SimConfig(cache_slots=C, prefetch_depth=D, read_n=rn,
                            unified=True, seed_from_prefill=True)
            for name in TRACES:
                m = simulate(layer_traces[(name, l)], cfg).layers[str(l)]
                table[(l, name, rn)] = (int(m["demand_reads"]),
                                        int(m["demand_reads"] + m["prefetch_reads"]))

    def uniform_totals(names, rn):
        return (sum(table[(l, n, rn)][0] for l in layers for n in names),
                sum(table[(l, n, rn)][1] for l in layers for n in names))

    def optimize(train, base_rn):
        target = uniform_totals(train, base_rn)[1]
        alloc = {l: 0 for l in layers}
        current = sum(table[(l, n, 0)][1] for l in layers for n in train)
        while True:
            best = None
            best_score = 0.0
            best_cost = 0
            for l in layers:
                r = alloc[l]
                if r >= MAXR:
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
    for base_rn in (2, 4, 8):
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
            "alloc": {str(l): alloc[l] for l in layers},
            "loo": loo,
        }

    # 运行时 A/B（base_rn=4）
    alloc = {int(k): v for k, v in results["4"]["alloc"].items()}
    env_0based = ",".join(f"{l - 1}:{alloc[l]}" for l in layers)
    runtime = {"budget_base_read_n": 4, "env_0based": env_0based, "rows": []}
    totals = {k: {"uniform": 0, "adaptive": 0} for k in ("miss", "pfread", "pfskip", "total")}
    sim_seed_false = {
        "uniform": offline_metrics(traces, SimConfig(
            cache_slots=C, prefetch_depth=D, read_n=4, unified=True, seed_from_prefill=False)),
        "adaptive": offline_metrics(traces, SimConfig(
            cache_slots=C, prefetch_depth=D, read_n=4, layer_read_n=alloc,
            unified=True, seed_from_prefill=False)),
    }
    for name in TRACES:
        u = runtime_counts(ROOT / "data" / "real_k16_rn4" / f"{name}.run.log")
        a = runtime_counts(ROOT / "data" / "real_k16_adaptive" / f"{name}.run.log")
        row = {"trace": name, "runtime_uniform": u, "runtime_adaptive": a}
        for k in totals:
            totals[k]["uniform"] += int(u[k])
            totals[k]["adaptive"] += int(a[k])
        row["runtime_demand_delta_pct"] = round((a["miss"] / u["miss"] - 1) * 100, 2)
        row["runtime_total_delta_pct"] = round((a["total"] / u["total"] - 1) * 100, 2)
        row["sim_uniform"] = sim_seed_false["uniform"]["per_prompt"][name]
        row["sim_adaptive"] = sim_seed_false["adaptive"]["per_prompt"][name]
        runtime["rows"].append(row)
    runtime["totals"] = {
        "uniform": totals,
        "adaptive": {k: totals[k]["adaptive"] for k in totals},
        "uniform_flat": {k: totals[k]["uniform"] for k in totals},
    }
    # flatten for clean JSON
    runtime["totals"] = {
        "uniform": {k: totals[k]["uniform"] for k in totals},
        "adaptive": {k: totals[k]["adaptive"] for k in totals},
        "runtime_demand_delta_pct": round((totals["miss"]["adaptive"] / totals["miss"]["uniform"] - 1) * 100, 2),
        "runtime_total_delta_pct": round((totals["total"]["adaptive"] / totals["total"]["uniform"] - 1) * 100, 2),
    }
    runtime["sim_seed_false"] = {
        "uniform_aggregate": sim_seed_false["uniform"]["aggregate"],
        "adaptive_aggregate": sim_seed_false["adaptive"]["aggregate"],
        "sim_demand_delta_pct": round(
            (sim_seed_false["adaptive"]["aggregate"]["demand_reads"] /
             sim_seed_false["uniform"]["aggregate"]["demand_reads"] - 1) * 100, 2),
        "sim_total_delta_pct": round(
            (sim_seed_false["adaptive"]["aggregate"]["total_reads"] /
             sim_seed_false["uniform"]["aggregate"]["total_reads"] - 1) * 100, 2),
    }

    out = {
        "note": "top-16 trace；离线同预算 seed_from_prefill=True；运行时 A/B 为 c=16,K=16,统一窗口。layer_read_n 的键为 trace 层号 L1..L27（运行时 0 基为 L-1）。",
        "layers": layers,
        "offline": results,
        "runtime_ab": runtime,
    }
    (ROOT / "reports" / "adaptive_read_n_top16.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n")

    md = [
        "# Top-16 预测束下的按层自适应 read_n（离线 + 运行时 A/B）",
        "",
        "- 数据：`data/real_k16/`，4 条提示 × 159 decode 步（636 步 / 17,172 条层记录）；",
        "- 离线配置：统一窗口 `c=16, K=16`（总内存 B=32）、`seed_from_prefill=True`，只改每层 `read_n` 上限（0..16）；",
        "- 层号：离线表按 trace 的 `L1..L27` 编号，运行时环境变量 `LLAMA_MOE_PREFETCH_READ_LAYERS` 用 0 基 `il = L - 1`。",
        "",
        "## 离线同总读取预算（贪心分配 + 留一提示验证）",
        "",
        "| 预算口径（均匀 read_n） | 均匀 demand | 均匀 total | 自适应 demand | 自适应 total | 自适应 demand Δ | LOO demand Δ 均值 |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for base_rn in (2, 4, 8):
        r = results[str(base_rn)]
        md.append(f"| {base_rn} | {r['uniform_demand']:,} | {r['uniform_total']:,} | "
                  f"{r['adaptive_demand']:,} | {r['adaptive_total']:,} | "
                  f"**{r['demand_delta_pct']:+.2f}%** | **{r['loo_mean_demand_delta_pct']:+.2f}%** |")
    md += [
        "",
        "离线结论：在 **相同总读取次数** 下，top-16 预测束的按层分配把 demand_reads 降低约 2%～6.5%；"
        "预算 `read_n=4` 点最好（−6.54%，LOO −5.79%），说明不是只记住 4 条 trace。",
        "",
        "## 运行时 A/B：统一 read_n=4 vs 按层分配",
        "",
        f"按层分配（trace 层号 L1..L27）：`{json.dumps(results['4']['alloc'], ensure_ascii=False)}`；",
        f"运行时环境变量（0 基）：`LLAMA_MOE_PREFETCH_READ_LAYERS={env_0based}`（全局 `LLAMA_MOE_PREFETCH_READ=16` 仅保留给 prefill 预取）。",
        "日志：`data/real_k16_rn4/`（统一 read_n=4）与 `data/real_k16_adaptive/`（按层分配），同一模型、同一 4 条提示、各 159 步。",
        "",
        "| 提示 | 统一 miss | 按层 miss | 统一 pfread | 按层 pfread | 统一 total | 按层 total | demand Δ | total Δ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in runtime["rows"]:
        u, a = row["runtime_uniform"], row["runtime_adaptive"]
        md.append(f"| {row['trace']} | {u['miss']:,} | {a['miss']:,} | {u['pfread']:,} | {a['pfread']:,} | "
                  f"{u['total']:,} | {a['total']:,} | {row['runtime_demand_delta_pct']:+.2f}% | "
                  f"{row['runtime_total_delta_pct']:+.2f}% |")
    rt = runtime["totals"]
    md += [
        f"| **合计** | **{rt['uniform']['miss']:,}** | **{rt['adaptive']['miss']:,}** | "
        f"**{rt['uniform']['pfread']:,}** | **{rt['adaptive']['pfread']:,}** | "
        f"**{rt['uniform']['total']:,}** | **{rt['adaptive']['total']:,}** | "
        f"**{rt['runtime_demand_delta_pct']:+.2f}%** | **{rt['runtime_total_delta_pct']:+.2f}%** |",
        "",
        f"运行时实际 A/B：按层分配把阻塞 demand miss 降低 **{abs(rt['runtime_demand_delta_pct']):.2f}%**"
        f"（{rt['uniform']['miss']:,} → {rt['adaptive']['miss']:,}），总读取变化 **{rt['runtime_total_delta_pct']:+.2f}%**；"
        f"逐个提示 demand 变化为 -2.59%/-1.76%/+1.65%/-2.19%，并非每个提示都赢。",
        "",
        f"与离线（`seed_from_prefill=False`，同一套运行时 trace）对比：离线预测 demand 降幅 "
        f"**{abs(runtime['sim_seed_false']['sim_demand_delta_pct']):.2f}%**（总读取 {runtime['sim_seed_false']['sim_total_delta_pct']:+.2f}%），"
        "但运行时只兑现约 −1.3% 的 demand 降幅；原因是异步预取 worker 忙时直接跳过 arm（pfskip）、"
        "未完成的预读退化为 demand miss，而离线模型不包含时序竞争。",
        "",
        "结论：运行时按层 `read_n` 扩展已实现、可编译、已在同一 4 条提示上实际运行并留存 8 份日志（统一/按层各 4 条，共 1,272 个 decode 步）；"
        "它不是“离线 −6.5% 直接搬到线上”，线上可复现的收益是阻塞读取约 −1.3%、总读取约 +0.2%，"
        "其余被异步调度损耗吃掉。要拿到更多收益，下一步应优化 worker 并发/时序（减少 pfskip）或在运行时按实际到达延迟调整策略。",
        "",
        "边界：",
        "- 运行时 A/B 每提示只各跑 1 次（延迟/线程调度有抖动），收益幅度需多轮重复；",
        "- `LLAMA_MOE_PREFETCH_READ_LAYERS` 是本地补丁（`patches/0001-per-layer-read-n.patch`，基线 `81368f5`），不是上游发行版功能；",
        "- prefill 预取仍用全局 `LLAMA_MOE_PREFETCH_READ=16`，按层只作用于 decode 预取。",
    ]
    (ROOT / "reports" / "adaptive_read_n_top16.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
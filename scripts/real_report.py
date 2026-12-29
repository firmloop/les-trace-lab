#!/usr/bin/env python3
"""聚合真实 MiniCPM5 trace 的预测统计与缓存/预取策略对比。

用法（在 les-trace-lab/ 根目录）:
    python3 scripts/real_report.py \
        data/real/zh_intro.sweep.log data/real/py_fib.sweep.log \
        data/real/zh_math.sweep.log data/real/en_moe.sweep.log

输出 reports/real_trace_results.json 与 reports/real_trace_results.md。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from les_trace_lab.simulator import SimConfig, simulate
from les_trace_lab.trace import parse_trace, prediction_stats

BYTES = 1_351_680  # MiniCPM5-15B-A2.5B Q3_gud-LCO GGUF: les.moe.layout expert_stride
CONFIGS = {
    "unified_c16_k8": SimConfig(cache_slots=16, prefetch_depth=8, unified=True, seed_from_prefill=True, bytes_per_expert=BYTES),
    "baseline_c24": SimConfig(cache_slots=24, prefetch_depth=0, unified=True, seed_from_prefill=True, bytes_per_expert=BYTES),
    "partitioned_c16_k8": SimConfig(cache_slots=16, prefetch_depth=8, unified=False, seed_from_prefill=True, bytes_per_expert=BYTES),
    "partitioned_base_c16": SimConfig(cache_slots=16, prefetch_depth=0, unified=False, seed_from_prefill=True, bytes_per_expert=BYTES),
    "partitioned_c24_k4": SimConfig(cache_slots=24, prefetch_depth=4, unified=False, seed_from_prefill=True, bytes_per_expert=BYTES),
    "unified_c24_k4": SimConfig(cache_slots=24, prefetch_depth=4, unified=True, seed_from_prefill=True, bytes_per_expert=BYTES),
    "baseline_c28": SimConfig(cache_slots=28, prefetch_depth=0, unified=True, seed_from_prefill=True, bytes_per_expert=BYTES),
}
FIELDS = ["unique_used", "cache_hits", "prefetch_hits", "demand_reads", "prefetch_reads", "prefetch_waste", "total_reads"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("traces", nargs="+", type=Path)
    ap.add_argument("--out-json", type=Path, default=Path("reports/real_trace_results.json"))
    ap.add_argument("--out-md", type=Path, default=Path("reports/real_trace_results.md"))
    args = ap.parse_args()

    per_trace = []
    agg_pred = {"records": 0, "used": 0, "predicted": 0, "hits": 0, "steps": 0}
    agg_sim = {name: {k: 0 for k in FIELDS} for name in CONFIGS}
    for path in args.traces:
        tr = parse_trace(path)
        st = prediction_stats(tr)
        used = sum(len(r.used) for step in tr.steps for r in step)
        pred = sum(len(r.predicted) for step in tr.steps for r in step)
        hits = sum(len(set(r.used) & set(r.predicted)) for step in tr.steps for r in step)
        agg_pred["records"] += int(st["records"])
        agg_pred["used"] += used
        agg_pred["predicted"] += pred
        agg_pred["hits"] += hits
        agg_pred["steps"] += len(tr.steps)
        row = {
            "trace": str(path),
            "decode_steps": len(tr.steps),
            "decode_records": int(st["records"]),
            "prefill_records": tr.prefill_records,
            "recall": st["recall"],
            "precision": st["precision"],
            "hit": hits,
            "used": used,
            "sims": {},
        }
        for name, cfg in CONFIGS.items():
            m = simulate(tr, cfg).metrics
            row["sims"][name] = {k: m[k] for k in FIELDS}
            for k in FIELDS:
                agg_sim[name][k] += m[k]
        per_trace.append(row)

    summary = {
        "traces": per_trace,
        "aggregate_prediction": {
            "decode_steps": agg_pred["steps"],
            "decode_records": agg_pred["records"],
            "used": agg_pred["used"],
            "predicted": agg_pred["predicted"],
            "hits": agg_pred["hits"],
            "recall": agg_pred["hits"] / agg_pred["used"] if agg_pred["used"] else 0.0,
            "precision": agg_pred["hits"] / agg_pred["predicted"] if agg_pred["predicted"] else 0.0,
        },
        "aggregate_simulations": agg_sim,
        "bytes_per_expert": BYTES,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = ["# 真实 MiniCPM5 trace 聚合结果", ""]
    ap = summary["aggregate_prediction"]
    lines += [
        f"- 真实轨迹 {len(per_trace)} 条，decode {ap['decode_steps']} 步 / {ap['decode_records']} 条层记录",
        f"- 预测加权 recall = {ap['recall']:.4f}，precision = {ap['precision']:.4f}（命中 {ap['hits']}/{ap['used']}）",
        f"- 单专家字节数 {BYTES:,} B（来自 GGUF `les.moe.layout` 的 `expert_stride`）",
        "",
        "| 轨迹 | decode 步 | recall | precision |",
        "|---|---:|---:|---:|",
    ]
    for row in per_trace:
        lines.append(f"| {Path(row['trace']).name} | {row['decode_steps']} | {row['recall']:.4f} | {row['precision']:.4f} |")
    lines += [
        "",
        "| 配置（每层） | unique_used | demand_reads | prefetch_reads | prefetch_waste | total_reads | 读取变化 vs 同容量无预取 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    # 按“同总内存容量”比较：分区模式 c+K 也占内存，基线必须取 c+K 的纯缓存。
    baseline_map = {
        "unified_c16_k8": "baseline_c24",
        "partitioned_c16_k8": "baseline_c24",
        "partitioned_c24_k4": "baseline_c28",
        "unified_c24_k4": "baseline_c28",
    }
    for name, s in agg_sim.items():
        base = baseline_map.get(name)
        delta = f"{s['total_reads'] - agg_sim[base]['total_reads']:+d}" if base else "-"
        lines.append(
            f"| {name} | {s['unique_used']} | {s['demand_reads']} | {s['prefetch_reads']} | "
            f"{s['prefetch_waste']} | {s['total_reads']} | {delta} |"
        )
    lines += [
        "",
        "说明：以上是已用实机计数器校准的离线仿真（见 runtime_calibration.md），不含真实 pread 延迟、计算/I/O 重叠和共享 slot bank 行为；"
        "`total_reads` 含推测预读；同总内存下它通常高于纯缓存，但 `demand_reads`（关键路径阻断 miss）更低，见 budget24_pareto.md。",
    ]
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

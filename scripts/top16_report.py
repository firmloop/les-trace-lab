#!/usr/bin/env python3
"""Top-16 lookahead 预测候选的真实 trace 报告。

原有 4 条 trace 在 `LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH=8` 下采集，预测列表只有
8 个候选；本组 trace 用同一模型/提示、depth=16（bank=40、decode window c=16）
采集，预测列表含 16 个候选，可离线评估 read_n=2/4/8/12/16 与同总内存对比。

输出 reports/top16_lookahead.{md,json}。
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from les_trace_lab.simulator import SimConfig, simulate
from les_trace_lab.trace import parse_trace

TRACES = ["zh_intro", "py_fib", "zh_math", "en_moe"]
KEYS = ("unique_used", "demand_reads", "prefetch_reads", "total_reads", "prefetch_hits", "prefetch_waste")


def prediction_quality(traces, k: int) -> dict:
    tu = tp = th = 0
    for tr in traces:
        for step in tr.steps:
            for rec in step:
                u = set(rec.used)
                p = set(rec.predicted[:k])
                tu += len(u)
                tp += len(p)
                th += len(u & p)
    return {"top_k": k, "recall": round(th / tu, 4) if tu else 0.0,
            "precision": round(th / tp, 4) if tp else 0.0, "pred_total": tp}


def aggregate(traces, cfg: SimConfig) -> dict:
    agg = {k: 0 for k in KEYS}
    for tr in traces:
        m = simulate(tr, cfg).metrics
        for k in KEYS:
            agg[k] += int(m[k])
    return agg


def runtime_counts(log_path: Path) -> dict:
    lines = log_path.read_text(errors="replace").splitlines()
    start = next(i for i, line in enumerate(lines) if "model      :" in line)
    out = {"steps": 0, "miss": 0, "pfread": 0, "hit": 0, "pfskip": 0}
    for line in lines[start:]:
        if "[les] decode #" not in line:
            continue
        out["steps"] += 1
        for key in ("miss", "pfread", "hit", "pfskip"):
            m = re.search(rf"\b{key}=(\d+)", line)
            if m:
                out[key] += int(m.group(1))
    out["total"] = out["miss"] + out["pfread"]
    return out


def main() -> int:
    new_traces = [parse_trace(ROOT / "data" / "real_k16" / f"{n}.sweep.log") for n in TRACES]
    old_traces = [parse_trace(ROOT / "data" / "real" / f"{n}.sweep.log") for n in TRACES]

    quality = [prediction_quality(new_traces, k) for k in (8, 12, 16)]
    base32 = aggregate(new_traces, SimConfig(cache_slots=32, prefetch_depth=0, seed_from_prefill=True))
    old_base32 = aggregate(old_traces, SimConfig(cache_slots=32, prefetch_depth=0, seed_from_prefill=True))

    new_rows = {}
    for rn in (2, 4, 8, 12, 16):
        cfg = SimConfig(cache_slots=16, prefetch_depth=16, read_n=rn, unified=True, seed_from_prefill=True)
        new_rows[f"top16_c16_k16_rn{rn}"] = {"config": {**cfg.__dict__, "read_n_effective": rn},
                                            **aggregate(new_traces, cfg)}
    old_rows = {}
    for rn in (1, 2, 4, 8):
        cfg = SimConfig(cache_slots=24, prefetch_depth=8, read_n=rn, unified=True, seed_from_prefill=True)
        old_rows[f"top8_c24_k8_rn{rn}"] = {"config": {**cfg.__dict__, "read_n_effective": rn},
                                          **aggregate(old_traces, cfg)}

    # 运行时计数 vs 离线同配置（c=16,K=16,read_n=16, seed_from_prefill=False）
    cal_cfg = SimConfig(cache_slots=16, prefetch_depth=16, read_n=16, unified=True, seed_from_prefill=False)
    cal_rows = []
    for trace_name, tr in zip(TRACES, new_traces):
        rt = runtime_counts(ROOT / "data" / "real_k16" / f"{trace_name}.run.log")
        m = simulate(tr, cal_cfg).metrics
        sim = {"demand_reads": int(m["demand_reads"]), "prefetch_reads": int(m["prefetch_reads"]),
               "total_reads": int(m["total_reads"])}
        cal_rows.append({"trace": trace_name, "runtime": rt, "sim": sim,
                         "total_diff_pct": round((sim["total_reads"] - rt["total"]) / rt["total"] * 100, 2)})
    rt_tot = {k: sum(r["runtime"][k] for r in cal_rows) for k in ("steps", "miss", "pfread", "total", "hit", "pfskip")}
    sim_tot = {k: sum(r["sim"][k] for r in cal_rows) for k in ("demand_reads", "prefetch_reads", "total_reads")}
    total_diff = round((sim_tot["total_reads"] - rt_tot["total"]) / rt_tot["total"] * 100, 2)


    # 本机 CPU 端到端速度对比（同一中文提示、n=80、4 线程、顺序运行；单次探索性测量）
    speed_specs = [
        ("old_top8_c16k8_rn8", "旧 top-8, c=16, K=8, read_n=8", "data/speed_top16/old_top8_c16k8_rn8.log"),
        ("new_top16_c16k16_rn4", "新 top-16, c=16, K=16, read_n=4", "data/speed_top16/new_top16_c16k16_rn4.log"),
        ("new_top16_c16k16_rn8", "新 top-16, c=16, K=16, read_n=8", "data/speed_top16/new_top16_c16k16_rn8.log"),
        ("new_top16_c16k16_rn16", "新 top-16, c=16, K=16, read_n=16", "data/speed_top16/new_top16_c16k16_rn16.log"),
    ]
    speed_rows = []
    for key, label, rel in speed_specs:
        path = ROOT / rel
        gen = None
        if path.exists():
            for line in path.read_text(errors="replace").splitlines():
                m = re.search(r"Generation:\s*([0-9.]+)\s*t/s", line)
                if m:
                    gen = float(m.group(1))
        speed_rows.append({"key": key, "label": label, "log": rel, "generation_tps": gen})
    out = {
        "traces": TRACES,
        "prediction_quality": quality,
        "old_base32": old_base32,
        "new_base32": base32,
        "old_top8_b32": old_rows,
        "new_top16_b32": new_rows,
        "runtime_calibration": {"rows": cal_rows, "runtime_total": rt_tot, "sim_total": sim_tot,
                                "total_diff_pct": total_diff},
        "speed": speed_rows,
    }
    (ROOT / "reports" / "top16_lookahead.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n")

    old_best = old_rows["top8_c24_k8_rn8"]
    md = [
        "# Top-16 lookahead 预测束：真实 trace 与同总内存对比（MiniCPM5）",
        "",
        "- 新数据：`data/real_k16/`，4 条提示、各 159 个 decode 步（636 步 / 17,172 层记录）；",
        "  采集命令在 `data/real_k16/README.md`，运行时 `LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH=16`、",
        "  `--moe-slot-bank 40 --moe-decode-window 16 --moe-predictor`。",
        "- 同一批模型的预测头本来就会输出 logits；depth=8 只是取 `argsort_top_k` 前 8，depth=16 取前 16，**不需要改模型/预测头**。",
        "- 重要口径：新 trace 的预测集包含 16 个候选，运行时 K=16 时统一窗口是 `c+16`（下面固定等总内存 B=32，比较 c16K16 与旧 trace 的 c24K8）；不要用旧 `c=16,K=8` 口径套新 trace。",
        "",
        "## 预测质量（同一批新 trace）",
        "",
        "| 取前 k 个候选 | recall | precision | 预测总数 |",
        "|---:|---:|---:|---:|",
    ]
    for q in quality:
        md.append(f"| {q['top_k']} | {q['recall']:.4f} | {q['precision']:.4f} | {q['pred_total']:,} |")
    md += [
        "",
        f"对比旧 depth=8 trace（表见 README）：top-8 的 recall=0.4915 / precision=0.9832，与新 trace 前 8 个一致；"
        "扩到 16 后 recall 提升到 0.8468，precision 降到 0.8470。",
        "",
        "## 同总内存 B=32 slot/层（seed_from_prefill=True）",
        "",
        "| 预测束配置 | demand_reads | total_reads | 相对纯缓存 c=32 demand | total |",
        "|---|---:|---:|---:|---:|",
        f"| 纯缓存 c=32, K=0 | {base32['demand_reads']:,} | {base32['total_reads']:,} | — | — |",
    ]
    for rn in (1, 2, 4, 8):
        r = old_rows[f"top8_c24_k8_rn{rn}"]
        md.append(f"| 旧 top-8, c=24, K=8, read_n={rn} | {r['demand_reads']:,} | {r['total_reads']:,} | "
                  f"{(r['demand_reads']/base32['demand_reads']-1)*100:+.1f}% | {(r['total_reads']/base32['total_reads']-1)*100:+.1f}% |")
    for rn in (2, 4, 8, 12, 16):
        r = new_rows[f"top16_c16_k16_rn{rn}"]
        md.append(f"| 新 top-16, c=16, K=16, read_n={rn} | {r['demand_reads']:,} | {r['total_reads']:,} | "
                  f"{(r['demand_reads']/base32['demand_reads']-1)*100:+.1f}% | {(r['total_reads']/base32['total_reads']-1)*100:+.1f}% |")
    md += [
        "",
        "关键对比（与旧 top-8 的同内存 B=32 最优 c24K8 rn8："
        f"demand={old_best['demand_reads']:,}，total={old_best['total_reads']:,}）：",
        "",
        f"- 新 top-16, read_n=4：demand={new_rows['top16_c16_k16_rn4']['demand_reads']:,} "
        f"（**{(new_rows['top16_c16_k16_rn4']['demand_reads']/old_best['demand_reads']-1)*100:+.1f}%**），"
        f"total={new_rows['top16_c16_k16_rn4']['total_reads']:,} "
        f"（{(new_rows['top16_c16_k16_rn4']['total_reads']/old_best['total_reads']-1)*100:+.1f}%）；",
        f"- 新 top-16, read_n=16：demand={new_rows['top16_c16_k16_rn16']['demand_reads']:,} "
        f"（**{(new_rows['top16_c16_k16_rn16']['demand_reads']/old_best['demand_reads']-1)*100:+.1f}%**），"
        f"total={new_rows['top16_c16_k16_rn16']['total_reads']:,} "
        f"（{(new_rows['top16_c16_k16_rn16']['total_reads']/old_best['total_reads']-1)*100:+.1f}%）。",
        "",
        "解读：预测束翻倍后不要“全都读”——`read_n=4/8` 在 `demand_reads` 与 `total_reads` 之间形成新的帕累托点；"
        "`read_n=16` 把关键路径 demand 压到旧配置的约 42%，但总读取增加约 17%，在 CPU 本地盘上是否更快需看实测速度。",
        "",
        "## 运行时计数校准（新 trace 采集时的真实运行）",
        "",
        "每个提示 159 个 decode 步，配置 c=16,K=16,read_n=16,seed_from_prefill=False（与新跑的 decode 窗口对应）：",
        "",
        "| 提示 | 运行时 miss | 运行时 pfread | 运行时 total | 仿真 demand | 仿真 pfread | 仿真 total | total 偏差 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in cal_rows:
        rt, sm = r["runtime"], r["sim"]
        md.append(f"| {r['trace']} | {rt['miss']:,} | {rt['pfread']:,} | {rt['total']:,} | "
                  f"{sm['demand_reads']:,} | {sm['prefetch_reads']:,} | {sm['total_reads']:,} | {r['total_diff_pct']:+.2f}% |")
    md.append(f"| **合计** | **{rt_tot['miss']:,}** | **{rt_tot['pfread']:,}** | **{rt_tot['total']:,}** | "
              f"**{sim_tot['demand_reads']:,}** | **{sim_tot['prefetch_reads']:,}** | **{sim_tot['total_reads']:,}** | **{total_diff:+.2f}%** |")
    md += [
        "",
        f"校准结果：总读取偏差 **{total_diff:+.2f}%**（各提示 -1.22%～+0.19%），说明离线仿真对“总 I/O 量”的建模在 top-16 下仍成立。",
        f"但 **分项会偏**：运行时 demand miss={rt_tot['miss']:,}，明显高于仿真 demand={sim_tot['demand_reads']:,}，"
        f"同时 pfread 更低（运行时 `pfskip={rt_tot['pfskip']:,}`、预取 worker 来不及时会退化为 demand miss）。"
        "也就是说，离线模型预测的是**I/O 总量**，不能直接当作关键路径等待时间；端到端收益还需异步时序模型/端侧实测。",
        "",
        "## 本机 CPU 端到端速度（探索性单次，同一提示，n=80，4 线程）",
        "",
        "同一中文提示、`--moe-decode-window 16 --moe-predictor`，按旧 top-8 → 新 top-16 read_n=4/8/16 的顺序在同一时段单次测量（非端侧设备）：",
        "",
        "| 配置 | Generation t/s |",
        "|---|---:|",
    ]
    for row in speed_rows:
        md.append(f"| {row['label']} | {row['generation_tps'] if row['generation_tps'] is not None else '—'} |")
    md += [
        "",
        "单次测量下新 top-16 read_n=8/16 约 5.7～5.8 t/s，高于旧 top-8 c16K8 rn8 的 5.1 t/s；"
        "但 CPU 本地盘/线程调度波动大（历史同日另一轮旧 top-8 为 6.2 t/s），这里只说明“总读取增高不等于端到端一定变慢”，"
        "不能替代端侧存储/带宽实测。对应运行日志在 `data/speed_top16/`。",
        "",
        "## 边界",
        "",
        "- 只测了 4 条 159 步短 trace，仍是 smoke 级样本；需要更多提示/更长生成复验。",
        "- 运行时每步的 `pfread` 随 worker 调度抖动；top-16 的 `pfskip` 明显高于旧 top-8，意味着更深预取需要配合并发/时序调优。",
    ]
    (ROOT / "reports" / "top16_lookahead.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

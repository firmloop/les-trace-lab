#!/usr/bin/env python3
"""Summarize exploratory end-to-end generation-speed reruns (CPU host, not edge device)."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPEED_DIR = ROOT / "data" / "speed"
SPEED_RE = re.compile(r"\[ Prompt: ([0-9.]+) t/s \| Generation: ([0-9.]+) t/s \]")
FINAL_RE = re.compile(r"\[les\] total\[final\]: miss=(\d+) bytes=([0-9.]+) MiB pread=(\d+)ms")

LABELS = {
    "b24": "无预取 · c=24（同总内存基线）",
    "u16k8": "统一窗口 · c=16 K=8 · read_n=8",
    "p16k8": "分区暂存 · c=16 K=8 · read_n=8",
    "u16r2": "统一窗口 · c=16 K=8 · read_n=2",
    "u16r4": "统一窗口 · c=16 K=8 · read_n=4",
}


def main() -> None:
    rows = []
    for path in sorted(SPEED_DIR.glob("*_r*.run.log")):
        config = path.name.split("_r", 1)[0]
        text = path.read_text(errors="ignore")
        m = SPEED_RE.search(text)
        if not m:
            continue
        prompt_tps, gen_tps = map(float, m.groups())
        f = FINAL_RE.search(text)
        rows.append(
            {
                "config": config,
                "run": path.name,
                "prompt_tps": prompt_tps,
                "generation_tps": gen_tps,
                "final_miss": int(f.group(1)) if f else None,
                "final_pread_ms": int(f.group(3)) if f else None,
            }
        )

    summary = []
    for config in ["b24", "u16k8", "p16k8", "u16r2", "u16r4"]:
        runs = [r["generation_tps"] for r in rows if r["config"] == config]
        if not runs:
            continue
        summary.append(
            {
                "config": config,
                "label": LABELS[config],
                "runs": runs,
                "n": len(runs),
                "mean_generation_tps": round(sum(runs) / len(runs), 3),
                "min_generation_tps": min(runs),
                "max_generation_tps": max(runs),
            }
        )

    base = next(x for x in summary if x["config"] == "b24")
    for x in summary:
        x["delta_vs_b24_pct"] = round(
            (x["mean_generation_tps"] / base["mean_generation_tps"] - 1) * 100, 1
        )

    payload = {
        "conditions": {
            "device": "VM CPU host (Linux, 4 threads, -t 4), not an edge device",
            "command": "llama-cli -m MiniCPM5-15B-A2.5B-Q3_gud-LCO.gguf -p <同一中文提示> -n 80 -c 1024 -b 256 -t 4 --seed 1 --temp 0 --moe-slot-bank 32 -st --simple-io --no-warmup",
            "runs": "顺序运行，无并发重负载；b24 / u16k8 各 3 次，其余各 1 次",
            "note": "单机探索性复测，不是端侧延迟/带宽实测；生成速度来自 llama-cli 的 Generation t/s 汇总行",
        },
        "rows": rows,
        "summary": summary,
    }
    (ROOT / "reports" / "end_to_end_speed.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    lines = [
        "# 端到端生成速度探索性复测（本机 CPU，非端侧设备）",
        "",
        "条件：同一台 Linux VM，CPU 4 线程，同一中文提示、`-n 80`、`-c 1024`、`-b 256`、`--seed 1 --temp 0`、`--moe-slot-bank 32`；顺序运行，无并发重负载。b24 与 u16k8 各跑 3 次，其余各跑 1 次。速度取自 llama-cli 汇总行的 `Generation t/s`。",
        "",
        "| 配置 | 次数 | Generation t/s（各次） | 均值 | 相对 b24 |",
        "|---|---:|---|---:|---:|",
    ]
    for x in summary:
        runs = ", ".join(f"{v:.1f}" for v in x["runs"])
        sign = f"{x['delta_vs_b24_pct']:+.1f}%" if x["config"] != "b24" else "—"
        lines.append(
            f"| {x['label']} | {x['n']} | {runs} | {x['mean_generation_tps']:.2f} | {sign} |"
        )
    lines += [
        "",
        "结论：在这台 CPU 主机上，减少离线 `demand_reads` 并没有转成端到端加速；b24 纯缓存三次为 6.8–7.0 t/s，u16k8 预取三次为 6.1–6.4 t/s（均值低约 10%）。很可能是预取额外 I/O、同步与线程竞争抵消了 demand 阻塞减少的收益。",
        "",
        "边界：仅为同机顺序运行的探索性复测（其余配置只跑 1 次），不是端侧设备上的延迟/带宽实测，也不替代多提示、多设备、多次统计的正式 benchmark。结论只用于说明“离线读取次数”与“端到端速度”不能直接画等号。",
    ]
    (ROOT / "reports" / "end_to_end_speed.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
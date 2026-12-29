#!/usr/bin/env python3
"""对齐运行时 [les] decode 计数器与离线 les_trace_lab 仿真器。

读取 data/calibration/ 下四组 79 步真实运行日志和同场 trace，输出 Markdown/JSON。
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

CONFIGS = {
    "cal_b16": dict(cache_slots=16, prefetch_depth=0, unified=True),
    "cal_b24": dict(cache_slots=24, prefetch_depth=0, unified=True),
    "cal_u16k8": dict(cache_slots=16, prefetch_depth=8, unified=True),
    "cal_p16k8": dict(cache_slots=16, prefetch_depth=8, unified=False),
    "cal_u16r2": dict(cache_slots=16, prefetch_depth=8, read_n=2, unified=True),
    "cal_u16r4": dict(cache_slots=16, prefetch_depth=8, read_n=4, unified=True),
}
FIELD = lambda name: re.compile(rf"{name}=(\d+)")


def runtime_counts(run_log: Path) -> dict:
    lines = run_log.read_text(errors="replace").splitlines()
    start = next(i for i, l in enumerate(lines) if "model      :" in l)
    miss = pfread = hit = 0
    steps = 0
    for line in lines[start:]:
        if "[les] decode #" not in line:
            continue
        steps += 1
        miss += int(FIELD("miss").search(line).group(1))
        pfread += int(FIELD("pfread").search(line).group(1))
        hit += int(FIELD("hit").search(line).group(1))
    return {"steps": steps, "miss": miss, "pfread": pfread, "hit": hit,
            "total": miss + pfread}


def main() -> int:
    cal_dir = ROOT / "data" / "calibration"
    rows = []
    for name, cfg in CONFIGS.items():
        rt = runtime_counts(cal_dir / f"{name}.run.log")
        tr = parse_trace(cal_dir / f"{name}.sweep.log")
        m = simulate(tr, SimConfig(**cfg, seed_from_prefill=False)).metrics
        sim = {"miss": m["demand_reads"], "pfread": m["prefetch_reads"],
               "hit": m["cache_hits"] + m["prefetch_hits"], "total": m["total_reads"]}
        diff = (sim["total"] - rt["total"]) / rt["total"] * 100
        rows.append({"name": name, "config": cfg, "runtime": rt, "sim": sim,
                     "total_diff_pct": round(diff, 2)})
        print(f"{name:10s} runtime miss={rt['miss']:6d} pf={rt['pfread']:5d} total={rt['total']:6d} | "
              f"sim miss={sim['miss']:6d} pf={sim['pfread']:5d} total={sim['total']:6d} | diff={diff:+.2f}%")

    out = {"steps": rows[0]["runtime"]["steps"], "rows": rows}
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "runtime_calibration.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n")
    md = ["# 运行时计数 vs 离线仿真对齐（MiniCPM5 真实短跑）", "",
          f"- 同一中文提示，`--moe-slot-bank 32`，n=80；取 `model      :` banner 后正式 {rows[0]['runtime']['steps']} 个 decode 步。",
          "- 运行时 `total = miss + pfread`；仿真使用 `seed_from_prefill=False`（默认不启用 prefill 播种）。", "",
          "| 配置 | 运行时 miss | 运行时 pfread | 运行时 total | 仿真 miss | 仿真 pfread | 仿真 total | total 偏差 |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        rt, sm = r["runtime"], r["sim"]
        md.append(f"| `{r['name']}` | {rt['miss']:,} | {rt['pfread']:,} | {rt['total']:,} | "
                  f"{sm['miss']:,} | {sm['pfread']:,} | {sm['total']:,} | {r['total_diff_pct']:+.2f}% |")
    md += ["", "说明：校准后仿真器按运行时源码建模了以下几点：", "",
           "1. **LRU 刷新**：每层结束对所有被用到的槽位刷新 `slot_age`（含命中），窗口替换是严格 LRU；",
           "2. **分区暂存区持久**：预读暂存 `[c, c+K)` 不每步清空，命中用后不搬进缓存区，只在下次预读发布时按年龄淘汰（受 `keep` 保护）；",
           "3. **统一窗口预读发布**：有空格用空格，否则淘汰最老且不在 `keep` 预测集里的条目，全是 `keep` 时发布失败、不读盘；",
           "4. **预读前过滤再截断**：预读前先去掉目标层窗口里已有的预测专家，再对剩余 `need_read` 取前 `read_n` 个（不是先截断 `pred` 再跳过已有）。", ""]
    (ROOT / "reports" / "runtime_calibration.md").write_text("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

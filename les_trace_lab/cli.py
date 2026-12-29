"""命令行入口：python3 -m les_trace_lab.cli <summary|simulate|sweep> ..."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from .simulator import SimConfig, simulate
from .trace import parse_trace, prediction_stats


def _int_list(raw: str) -> list[int]:
    out = []
    for part in raw.split(","):
        part = part.strip()
        if part:
            out.append(int(part))
    if not out:
        raise argparse.ArgumentTypeError("expected comma-separated integers")
    return out


def _cmd_summary(args: argparse.Namespace) -> int:
    trace = parse_trace(args.trace)
    print(trace.describe())
    if trace.warnings:
        print("warnings (first 5):")
        for w in trace.warnings[:5]:
            print("  " + w)
    stats = prediction_stats(trace)
    print("prediction:")
    print(f"  records={int(stats['records'])} with_prediction={int(stats['with_prediction'])} "
          f"with_used={int(stats['with_used'])}")
    print(f"  recall={stats['recall']:.4f} precision={stats['precision']:.4f} "
          f"record_recall={stats['record_recall']:.4f}")
    print(f"  pred_len_mean={stats['pred_len_mean']:.2f} "
          f"used_len_mean={stats['used_len_mean']:.2f} "
          f"hit_len_mean={stats['hit_len_mean']:.2f}")
    if args.json:
        print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


def _build_config(args: argparse.Namespace) -> SimConfig:
    return SimConfig(
        cache_slots=args.cache_slots,
        prefetch_depth=args.prefetch_depth,
        read_n=None if args.read_n is None or args.read_n < 0 else args.read_n,
        unified=not args.partitioned,
        protect_pred=not args.no_protect_pred,
        seed_from_prefill=args.seed_prefill,
        bytes_per_expert=args.bytes_per_expert,
        read_us_per_expert=args.read_us,
    )


def _cmd_simulate(args: argparse.Namespace) -> int:
    trace = parse_trace(args.trace)
    cfg = _build_config(args)
    try:
        result = simulate(trace, cfg)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps({"trace": trace.describe(), **result.to_dict()}, ensure_ascii=False, indent=2))
        return 0
    print(trace.describe())
    print("config:")
    for k, v in result.config.items():
        print(f"  {k}={v}")
    print("metrics:")
    for line in result.summary_lines():
        print(f"  {line}")
    if args.per_layer:
        print("per-layer:")
        for layer, d in result.layers.items():
            print(
                f"  L{layer}: used={d['unique_used']} cache_hits={d['cache_hits']} "
                f"pf_hits={d['prefetch_hits']} demand_reads={d['demand_reads']} "
                f"pf_reads={d['prefetch_reads']} pf_waste={d['prefetch_wasted']}"
            )
    return 0


def _cmd_sweep(args: argparse.Namespace) -> int:
    trace = parse_trace(args.trace)
    cache_slots = args.cache_slots
    depths = args.prefetch_depths
    writer = csv.writer(sys.stdout)
    writer.writerow([
        "mode", "cache_slots", "prefetch_depth", "capacity", "unique_used",
        "demand_reads", "prefetch_reads", "prefetch_hits", "prefetch_waste",
        "cache_hits", "total_reads", "hit_rate", "prefetch_hit_rate",
        "saved_demand_vs_no_prefetch", "saved_total_reads_vs_no_prefetch",
        "read_amplification_vs_no_prefetch",
    ])
    for unified in ([False, True] if args.both_modes else [not args.partitioned]):
        for c in cache_slots:
            if c <= 0:
                continue
            for k in depths:
                if k < 0:
                    continue
                cfg = SimConfig(
                    cache_slots=c,
                    prefetch_depth=k,
                    unified=unified,
                    protect_pred=not args.no_protect_pred,
                    seed_from_prefill=args.seed_prefill,
                )
                try:
                    res = simulate(trace, cfg)
                except ValueError as exc:
                    writer.writerow([
                        "unified" if unified else "partitioned", c, k,
                        cfg.window_capacity, "", "", "", "", "", "", "", "", "", "", "", f"ERR: {exc}",
                    ])
                    continue
                m = res.metrics
                writer.writerow([
                    "unified" if unified else "partitioned",
                    c, k, cfg.window_capacity, m["unique_used"],
                    m["demand_reads"], m["prefetch_reads"], m["prefetch_hits"],
                    m["prefetch_waste"], m["cache_hits"], m["total_reads"],
                    f"{m['cache_hit_rate']:.4f}", f"{m['prefetch_hit_rate']:.4f}",
                    m["saved_demand_reads_vs_no_prefetch"],
                    m["saved_total_reads_vs_no_prefetch"],
                    f"{m['read_amplification_vs_no_prefetch']:.3f}",
                ])
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="les_trace_lab",
        description="离线解析 llama.cpp-omni LLAMA_MOE_SWEEP trace，并仿真每层专家缓存/预取策略。",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("summary", help="解析 trace 并计算上一层预测的 recall/precision")
    s.add_argument("trace", type=Path)
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=_cmd_summary)

    sim = sub.add_parser("simulate", help="在单组 cache/K 参数下仿真")
    sim.add_argument("trace", type=Path)
    sim.add_argument("--cache-slots", type=int, default=16)
    sim.add_argument("--prefetch-depth", type=int, default=8)
    sim.add_argument("--read-n", type=int, default=None,
                     help="实际预取读入的预测专家数；省略等于 prefetch-depth")
    sim.add_argument("--partitioned", action="store_true", help="用分区暂存区代替默认统一窗口")
    sim.add_argument("--no-protect-pred", action="store_true")
    sim.add_argument("--seed-prefill", action="store_true", help="用 prefill 最后一 token 的专家播种")
    sim.add_argument("--bytes-per-expert", type=int, default=1_351_680,
                     help="单专家权重字节数；仅用于换算读取字节数，默认 1,351,680 来自 MiniCPM5-15B-A2.5B 的公开几何推导，发布前请按实际量化文件核对")
    sim.add_argument("--read-us", type=float, default=0.0, help="单专家串行读取微秒，用于估算等待时间")
    sim.add_argument("--per-layer", action="store_true")
    sim.add_argument("--json", action="store_true")
    sim.set_defaults(func=_cmd_simulate)

    sw = sub.add_parser("sweep", help="扫 cache/K 网格并输出 CSV")
    sw.add_argument("trace", type=Path)
    sw.add_argument("--cache-slots", type=_int_list, default=[8, 16, 24, 32])
    sw.add_argument("--prefetch-depths", type=_int_list, default=[0, 4, 8, 16])
    sw.add_argument("--both-modes", action="store_true")
    sw.add_argument("--partitioned", action="store_true", help="仅分区模式（单独使用；--both-modes 覆盖）")
    sw.add_argument("--no-protect-pred", action="store_true")
    sw.add_argument("--seed-prefill", action="store_true")
    sw.set_defaults(func=_cmd_sweep)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
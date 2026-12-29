"""LES sweep trace 解析与预测命中率统计。

Trace 生成端：OpenBMB/llama.cpp-omni 的 `LLAMA_MOE_SWEEP=<path>`。
源码输出格式（src/llama-moe-slot.cpp）：

    # layer real_experts | predicted_experts(desc)
    P<layer> E:<ids>                       # prefill 最后一个 token
    L<layer> E:<used_ids> P:<pred_ids>     # decode，每步每层一行

本模块只依赖标准库，不依赖 llama.cpp，便于在任何 CPU 机器上离线分析。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

__all__ = [
    "DecodeRecord",
    "PrefillRecord",
    "Trace",
    "parse_trace",
    "prediction_stats",
]


@dataclass(frozen=True)
class PrefillRecord:
    """prefill 阶段最后一 token 使用的专家（用于判断能否给 decode 做种子缓存）。"""

    layer: int
    used: tuple[int, ...]


@dataclass(frozen=True)
class DecodeRecord:
    """解码步内某一层的记录。

    `predicted` 是上一层给这一层的预测专家，按预测分数降序；层 0 通常为空。
    """

    layer: int
    used: tuple[int, ...]
    predicted: tuple[int, ...] = ()


@dataclass
class Trace:
    """一份解析后的 sweep trace。

    steps 中每个元素是一个 decode 步，内部按 layer 出现顺序保存记录。
    """

    steps: list[list[DecodeRecord]] = field(default_factory=list)
    prefill: list[PrefillRecord] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    path: str | None = None

    @property
    def layers(self) -> tuple[int, ...]:
        """按首次出现顺序返回所有见过的层号。"""
        seen: dict[int, None] = {}
        for step in self.steps:
            for rec in step:
                seen.setdefault(rec.layer, None)
        if not seen:
            for rec in self.prefill:
                seen.setdefault(rec.layer, None)
        return tuple(seen)

    @property
    def decode_records(self) -> int:
        return sum(len(step) for step in self.steps)

    @property
    def prefill_records(self) -> int:
        return len(self.prefill)

    def describe(self) -> str:
        layers = self.layers
        return (
            f"trace: {self.path or '<memory>'}\n"
            f"  layers: {len(layers)} {list(layers[:8])}"
            f"{'...' if len(layers) > 8 else ''}\n"
            f"  decode_steps: {len(self.steps)}\n"
            f"  decode_records: {self.decode_records}\n"
            f"  prefill_records: {self.prefill_records}\n"
            f"  warnings: {len(self.warnings)}"
        )


def _parse_ids(raw: str) -> tuple[int, ...]:
    raw = raw.strip()
    if not raw:
        return ()
    out: list[int] = []
    seen: set[int] = set()
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        value = int(part)
        if value < 0:
            raise ValueError(f"negative expert id: {value}")
        if value not in seen:
            seen.add(value)
            out.append(value)
    return tuple(out)


def parse_trace(path: str | Path) -> Trace:
    """读取 `LLAMA_MOE_SWEEP` 输出文件。

    容忍注释行、空行、行首空白；无法识别的行记录到 `warnings` 并跳过，
    不让单行脏数据毁掉整份长 trace。
    """
    path = Path(path)
    trace = Trace(path=str(path))
    current_step: list[DecodeRecord] = []
    seen_in_step: set[int] = set()
    # 真实 llama-cli 在进入正式 decode 前会对同一 prompt 做多次模板/前导评估，
    # 每次都会写一轮 P<layer>；对 decode 播种有意义的只是最后一次 prefill。
    # 以层号为键保留最后一条，顺序按层首次出现。
    prefill_by_layer: dict[int, PrefillRecord] = {}

    def flush_step() -> None:
        nonlocal current_step, seen_in_step
        if current_step:
            trace.steps.append(current_step)
        current_step = []
        seen_in_step = set()

    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for lineno, raw_line in enumerate(fh, 1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            head = parts[0]
            try:
                if head.startswith("L") and len(head) > 1 and len(parts) >= 2 and parts[1].startswith("E:"):
                    layer = int(head[1:])
                    used = _parse_ids(parts[1][2:])
                    pred: tuple[int, ...] = ()
                    for token in parts[2:]:
                        if token.startswith("P:"):
                            pred = _parse_ids(token[2:])
                            break
                    rec = DecodeRecord(layer=layer, used=used, predicted=pred)
                    # 一层在同一个 decode 步里只出现一次；再次看到同层号或小于
                    # 当前步最小层号，说明进入了下一步（层号可以不连续）。
                    if layer in seen_in_step:
                        flush_step()
                    elif current_step and layer < min(r.layer for r in current_step):
                        flush_step()
                    current_step.append(rec)
                    seen_in_step.add(layer)
                elif head.startswith("P") and len(head) > 1 and len(parts) >= 2 and parts[1].startswith("E:"):
                    layer = int(head[1:])
                    used = _parse_ids(parts[1][2:])
                    prefill_by_layer[layer] = PrefillRecord(layer=layer, used=used)
                else:
                    trace.warnings.append(f"line {lineno}: unrecognized: {line[:120]}")
            except (ValueError, IndexError) as exc:
                trace.warnings.append(f"line {lineno}: {exc}: {line[:120]}")

    flush_step()
    trace.prefill = list(prefill_by_layer.values())
    return trace


def _mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def prediction_stats(trace: Trace) -> dict[str, float]:
    """计算上一层预测对当前层真实专家的覆盖率（不含任何缓存/硬件假设）。

    返回：
      - records: decode 层记录数
      - with_prediction / with_used: 有预测/有真实专家的记录数
      - recall: sum(|P∩E|) / sum(|E|)，预测覆盖真实专家的比例
      - precision: sum(|P∩E|) / sum(|P|)，预测里命中真实专家的比例
      - record_recall: 每条有真实专家记录的 recall 的平均值
      - pred_len_mean / used_len_mean / hit_len_mean
    """
    total_used = total_pred = total_hit = 0
    n_records = n_with_pred = n_with_used = 0
    recalls: list[float] = []
    pred_lens: list[int] = []
    used_lens: list[int] = []
    hit_lens: list[int] = []

    for step in trace.steps:
        for rec in step:
            n_records += 1
            pred = set(rec.predicted)
            used = set(rec.used)
            hit = len(pred & used)
            total_used += len(used)
            total_pred += len(pred)
            total_hit += hit
            pred_lens.append(len(pred))
            used_lens.append(len(used))
            hit_lens.append(hit)
            if pred:
                n_with_pred += 1
            if used:
                n_with_used += 1
                recalls.append(hit / len(used))

    return {
        "records": float(n_records),
        "with_prediction": float(n_with_pred),
        "with_used": float(n_with_used),
        "recall": total_hit / total_used if total_used else 0.0,
        "precision": total_hit / total_pred if total_pred else 0.0,
        "record_recall": _mean(recalls),
        "pred_len_mean": _mean(pred_lens),
        "used_len_mean": _mean(used_lens),
        "hit_len_mean": _mean(hit_lens),
    }
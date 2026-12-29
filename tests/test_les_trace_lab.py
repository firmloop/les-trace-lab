from pathlib import Path

import pytest

from les_trace_lab.simulator import SimConfig, simulate
from les_trace_lab.trace import parse_trace, prediction_stats

SAMPLE = """\
# layer real_experts | predicted_experts(desc)
P0 E:0,1,1
L0 E:0,1 P:
L1 E:2,3 P:2,3
L0 E:1,4 P:
L1 E:2,5 P:4,5
"""


def write(tmp_path: Path, text: str) -> Path:
    p = tmp_path / "sweep.log"
    p.write_text(text, encoding="utf-8")
    return p


def test_parse_groups_steps_and_predictions(tmp_path):
    tr = parse_trace(write(tmp_path, SAMPLE))
    assert tr.layers == (0, 1)
    assert len(tr.steps) == 2
    assert [r.layer for r in tr.steps[0]] == [0, 1]
    assert tr.steps[0][0].predicted == ()
    assert tr.steps[0][1].predicted == (2, 3)
    assert tr.steps[1][0].used == (1, 4)
    assert tr.steps[1][1].predicted == (4, 5)
    assert len(tr.prefill) == 1
    assert tr.prefill[0].layer == 0 and tr.prefill[0].used == (0, 1)
    assert tr.warnings == []


def test_parse_tolerates_bad_lines(tmp_path):
    tr = parse_trace(write(tmp_path, SAMPLE + "garbage\nLx E:1\n"))
    assert len(tr.steps) == 2
    assert len(tr.warnings) == 2


def test_prediction_stats_by_hand(tmp_path):
    tr = parse_trace(write(tmp_path, SAMPLE))
    s = prediction_stats(tr)
    assert s["records"] == 4
    assert s["with_prediction"] == 2
    assert s["with_used"] == 4
    # used total 2+2+2+2=8; pred total 0+2+0+2=4; hit total 0+2+0+1=3
    assert s["recall"] == pytest.approx(3 / 8)
    assert s["precision"] == pytest.approx(3 / 4)
    # 含层 0（无预测）等 4 条记录：0、1.0、0、0.5 的平均值
    assert s["record_recall"] == pytest.approx(0.375)
    assert s["hit_len_mean"] == pytest.approx(3 / 4)


def test_unified_prefetch_hits_next_layer(tmp_path):
    tr = parse_trace(write(tmp_path, "L0 E:0,1 P:\nL1 E:2,3 P:2,3\n"))
    cfg = SimConfig(cache_slots=2, prefetch_depth=2, unified=True)
    res = simulate(tr, cfg)
    m = res.metrics
    assert m["unique_used"] == 4
    assert m["cache_hits"] == 0
    assert m["prefetch_hits"] == 2
    assert m["demand_reads"] == 2
    assert m["prefetch_reads"] == 2
    assert m["prefetch_waste"] == 0
    assert m["total_reads"] == 4
    assert m["cache_hit_rate"] == pytest.approx(0.5)
    assert m["prefetch_hit_rate"] == pytest.approx(1.0)
    assert m["saved_demand_reads_vs_no_prefetch"] == 2
    # 不变量：unique_used = demand_reads + cache_hits + prefetch_hits
    assert m["unique_used"] == m["demand_reads"] + m["cache_hits"] + m["prefetch_hits"]


def test_partitioned_prefetch_uses_staging(tmp_path):
    tr = parse_trace(write(tmp_path, "L0 E:0,1 P:\nL1 E:2,3 P:2,3\n"))
    cfg = SimConfig(cache_slots=2, prefetch_depth=2, unified=False)
    m = simulate(tr, cfg).metrics
    assert m["demand_reads"] == 2
    assert m["prefetch_hits"] == 2
    assert m["cache_hits"] == 0
    assert m["prefetch_waste"] == 0
    assert m["unique_used"] == m["demand_reads"] + m["cache_hits"] + m["prefetch_hits"]


def test_prefetch_waste_and_partial_hit(tmp_path):
    tr = parse_trace(write(tmp_path, "L0 E:0,1 P:\nL1 E:2,3 P:2,4\n"))
    cfg = SimConfig(cache_slots=4, prefetch_depth=2, unified=True)
    m = simulate(tr, cfg).metrics
    assert m["prefetch_reads"] == 2
    assert m["prefetch_hits"] == 1
    assert m["prefetch_waste"] == 1
    assert m["demand_reads"] == 3
    assert m["unique_used"] == 4
    assert m["prefetch_hit_rate"] == pytest.approx(0.5)


def test_read_n_limits_prefetched_experts(tmp_path):
    tr = parse_trace(write(tmp_path, "L0 E:0,1 P:\nL1 E:2,3 P:2,3\n"))
    cfg = SimConfig(cache_slots=2, prefetch_depth=2, read_n=1, unified=True)
    m = simulate(tr, cfg).metrics
    assert m["prefetch_reads"] == 1
    assert m["prefetch_hits"] == 1
    assert m["demand_reads"] == 3


def test_eviction_is_lru_hit_refreshes_age(tmp_path):
    # 与 tc-mb/llama.cpp-omni 的 llama-moe-slot.cpp 一致：每层结束会对所有用到的
    # 槽位刷新 slot_age（含命中），所以窗口替换是严格 LRU。
    # cache=2: step1 装 0,1 -> step2 命中 0 刷新年龄 -> step3 miss 2 淘汰更老的 1
    # -> step4 再访问 0 命中（旧 FIFO 口径会在这里 miss）。
    tr = parse_trace(write(tmp_path, "L0 E:0,1 P:\nL0 E:0 P:\nL0 E:2 P:\nL0 E:0 P:\n"))
    m = simulate(tr, SimConfig(cache_slots=2, prefetch_depth=0)).metrics
    assert m["unique_used"] == 5
    assert m["demand_reads"] == 3
    assert m["cache_hits"] == 2


def test_protect_prediction_avoids_evicting_keep_set(tmp_path):
    # 分区模式 cache=3，K=2 但 read_n=0（只启用预测保护，不实际读盘）。
    tr = parse_trace(write(tmp_path, "L0 E:0,1,2 P:\nL0 E:3 P:0\nL0 E:0 P:\n"))
    protected = simulate(tr, SimConfig(cache_slots=3, prefetch_depth=2, read_n=0,
                                       unified=False, protect_pred=True)).metrics
    plain = simulate(tr, SimConfig(cache_slots=3, prefetch_depth=2, read_n=0,
                                   unified=False, protect_pred=False)).metrics
    # step1 装 0,1,2；step2 淘汰非预测的 1（保护 0），step3 命中 0。
    assert protected["demand_reads"] == 4
    assert protected["cache_hits"] == 1
    # 不保护时 step2 淘汰最老的 0，step3 再 miss。
    assert plain["demand_reads"] == 5


def test_seed_from_prefill(tmp_path):
    tr = parse_trace(write(tmp_path, "P0 E:0,1\nL0 E:0,2 P:\n"))
    off = simulate(tr, SimConfig(cache_slots=2, prefetch_depth=0, seed_from_prefill=False)).metrics
    on = simulate(tr, SimConfig(cache_slots=2, prefetch_depth=0, seed_from_prefill=True)).metrics
    assert off["demand_reads"] == 2
    assert on["demand_reads"] == 1
    assert on["cache_hits"] == 1


def test_too_many_unique_experts_raises(tmp_path):
    tr = parse_trace(write(tmp_path, "L0 E:0,1,2 P:\n"))
    with pytest.raises(ValueError):
        simulate(tr, SimConfig(cache_slots=2, prefetch_depth=0))


def test_all_metrics_invariants_on_sample(tmp_path):
    tr = parse_trace(write(tmp_path, SAMPLE))
    for unified in (True, False):
        for cache, depth in ((2, 0), (3, 2), (4, 4)):
            res = simulate(tr, SimConfig(cache_slots=cache, prefetch_depth=depth, unified=unified,
                                         bytes_per_expert=1_351_680))
            m = res.metrics
            assert m["unique_used"] == m["demand_reads"] + m["cache_hits"] + m["prefetch_hits"]
            assert m["prefetch_waste"] >= 0
            assert m["prefetch_hits"] <= m["prefetch_reads"]
            assert m["total_reads"] == m["demand_reads"] + m["prefetch_reads"]
            assert m["total_bytes"] == m["total_reads"] * 1_351_680
            assert m["saved_total_reads_vs_no_prefetch"] == m["baseline_total_reads"] - m["total_reads"]
            assert sum(d["unique_used"] for d in res.layers.values()) == m["unique_used"]
            assert sum(d["demand_reads"] for d in res.layers.values()) == m["demand_reads"]

def test_repeated_prefill_blocks_keep_last_per_layer(tmp_path):
    # 真实 CLI 在正式 decode 前可能多次评估同一 prompt；只保留每层最后一次 prefill。
    tr = parse_trace(write(tmp_path, "P0 E:0,1\nP0 E:2,3\nL0 E:2,4 P:\n"))
    assert len(tr.prefill) == 1
    assert tr.prefill[0].used == (2, 3)
    on = simulate(tr, SimConfig(cache_slots=2, prefetch_depth=0, seed_from_prefill=True)).metrics
    assert on["cache_hits"] == 1 and on["demand_reads"] == 1

def test_zero_depth_simulation_is_its_own_baseline(tmp_path):
    # 关闭预取时不能偷偷开预测保护，否则 K=0 行与“同容量无预取基线”会不一致。
    tr = parse_trace(write(tmp_path, "L0 E:0,1,2 P:0\nL0 E:0,3 P:\nL0 E:0,1 P:\n"))
    res = simulate(tr, SimConfig(cache_slots=3, prefetch_depth=0, protect_pred=True))
    assert res.metrics["saved_demand_reads_vs_no_prefetch"] == 0
    assert res.metrics["saved_total_reads_vs_no_prefetch"] == 0

def test_no_prefetch_baseline_matches_lru_zero_depth_simulation(tmp_path):
    # 基线也必须按严格 LRU 刷新命中年龄，不能退回旧的 FIFO 安装年龄口径。
    tr = parse_trace(write(tmp_path, "L0 E:0,1 P:\nL0 E:0 P:\nL0 E:2 P:\nL0 E:0 P:\n"))
    m = simulate(tr, SimConfig(cache_slots=2, prefetch_depth=0)).metrics
    assert m["total_reads"] == 3
    assert m["baseline_demand_reads"] == 3
    assert m["saved_total_reads_vs_no_prefetch"] == 0

def test_read_n_applies_after_filtering_cached_predictions(tmp_path):
    # 运行时 arm_lookahead(): 先去掉目标层窗口已有的预测，再取 need_read[:read_n]。
    # 若先对 pred 截断再跳过已有，这里的第一个预测 0 已缓存会导致完全不预读。
    tr = parse_trace(write(tmp_path, "L0 E:0,1 P:\nL0 E:2 P:0,2,4\n"))
    m = simulate(tr, SimConfig(cache_slots=3, prefetch_depth=1, read_n=1,
                               unified=True)).metrics
    assert m["prefetch_reads"] == 1
    assert m["prefetch_hits"] == 1
    assert m["demand_reads"] == 2
    assert m["prefetch_cached_skips"] == 1



def test_layer_cache_slots_override_changes_that_layer_only(tmp_path):
    # 3 个专家循环访问：容量 2 会反复淘汰，容量 4 能装下全部 3 个。
    tr = parse_trace(write(tmp_path, "L0 E:0,1 P:\nL0 E:2 P:\nL0 E:0,1 P:\n"))
    small = simulate(tr, SimConfig(cache_slots=2, prefetch_depth=0)).metrics
    big = simulate(tr, SimConfig(cache_slots=2, prefetch_depth=0,
                                  layer_cache_slots={0: 4})).metrics
    assert small["demand_reads"] == 4
    assert big["demand_reads"] == 3
    # 无预取时同配置按层窗口基线与自身一致
    assert big["saved_demand_reads_vs_no_prefetch"] == 0
    assert big["baseline_demand_reads"] == 3


def test_layer_read_n_override_and_baseline_window(tmp_path):
    tr = parse_trace(write(tmp_path, "L0 E:0,1 P:\nL1 E:2,3 P:2,3\n"))
    cfg = SimConfig(cache_slots=2, prefetch_depth=2, read_n=2, unified=True,
                    layer_read_n={1: 1})
    m = simulate(tr, cfg).metrics
    assert m["prefetch_reads"] == 1
    assert m["prefetch_hits"] == 1
    assert m["demand_reads"] == 3
    # 按层总窗口容量仍是 c+K=4，两层各 2 个独立专家，所以同容量基线需要读 4 次
    assert m["baseline_demand_reads"] == 4

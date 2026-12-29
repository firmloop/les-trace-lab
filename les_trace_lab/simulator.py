"""LES 每层专家缓存的离线近似仿真器。

依据 tc-mb/llama.cpp-omni `src/llama-moe-slot.cpp`（并已用实机计数器校准）：

- decode 窗口按层独立：每层有独立缓存状态；
- 统一模式（默认 `LLAMA_MOE_PREFETCH_UNIFIED=1`）：预取与缓存共用 c+K 个
  slot；预读发布优先用空槽，否则淘汰最老且不在本层预测集 keep 中的条目；
  所有被真实用到的槽位（含命中）在层末刷新年龄，替换为严格 LRU；
- 分区模式：缓存用 c 个 slot，另留 K 个**持久**预取暂存 slot `[c, c+K)`；
  主路径只从缓存区分配，暂存命中只算预取命中、不搬进缓存区，但会刷新年龄；
  新预读只在暂存区内按年龄淘汰不在 keep 中的条目，暂存不会每步清空；
- 预测只负责调度，不影响真实计算：真实专家仍以 trace 的 E 行为准；
- 真实 miss 淘汰时先避开本层实际使用的专家，再优先避开本层预测集 keep。

这是**离线模型**，不包含真实 pread 延迟、计算与 I/O 重叠、异步预取 worker
竞争、pending 槽位与投机解码批宽。它用于在同一份 trace 上快速扫
cache/K/read_n/统一或分区策略；实机结论仍需用 `LLAMA_MOE_SWEEP` 与
`LLAMA_MOE_LOG_EVERY_STEP=1` 的真实计数器校准。
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Iterable

from .trace import Trace

__all__ = ["SimConfig", "SimResult", "simulate"]


@dataclass(frozen=True)
class SimConfig:
    cache_slots: int = 16
    prefetch_depth: int = 8
    read_n: int | None = None          # None => 等于 prefetch_depth
    unified: bool = True               # True: 共用 c+K 的严格 LRU 窗口；False: 分区缓存+暂存
    protect_pred: bool = True          # 淘汰时先跳过预测集
    seed_from_prefill: bool = False    # 用 prefill 最后一 token 的专家做初始种子
    bytes_per_expert: int = 0          # 每个专家权重字节数（用于折算读取量）
    read_us_per_expert: float = 0.0    # 单专家读取耗时（用于折算串行等待估算）
    # 按层缓存配额：覆盖 cache_slots；未列出的层沿用 cache_slots。
    # 统一模式下每层窗口 = layer_cache_slots[il] + prefetch_depth；
    # 分区模式下每层缓存区 = layer_cache_slots[il]，另加统一宽度的 prefetch_depth 暂存区。
    # 这对应运行时 LLAMA_MOE_LAYER_WINDOWS="i:c_i,..."（i 为 MoE 层序号，0 起）。
    layer_cache_slots: dict[int, int] | None = None
    # 按层预取读入上限：覆盖 effective_read_n；未列出的层沿用 read_n。
    # 对应运行时扩展 LLAMA_MOE_PREFETCH_READ_LAYERS="i:n,..."（i 为 MoE 层号，0 起）。
    layer_read_n: dict[int, int] | None = None

    @property
    def effective_read_n(self) -> int:
        if self.prefetch_depth <= 0:
            return 0
        if self.read_n is None:
            return self.prefetch_depth
        return max(0, min(self.read_n, self.prefetch_depth))

    @property
    def window_capacity(self) -> int:
        if self.cache_slots < 0 or self.prefetch_depth < 0:
            raise ValueError("cache_slots and prefetch_depth must be >= 0")
        if self.unified:
            return self.cache_slots + self.prefetch_depth
        return self.cache_slots

    def layer_cache_slots_for(self, layer: int) -> int:
        if self.layer_cache_slots is not None and layer in self.layer_cache_slots:
            value = int(self.layer_cache_slots[layer])
            if value < 0:
                raise ValueError(f"layer {layer}: cache_slots must be >= 0")
            return value
        return self.cache_slots

    def read_n_for(self, layer: int) -> int:
        rn = self.effective_read_n
        if self.layer_read_n is not None and layer in self.layer_read_n and self.prefetch_depth > 0:
            return max(0, min(int(self.layer_read_n[layer]), self.prefetch_depth))
        return rn

    def capacity_for(self, layer: int) -> int:
        if self.cache_slots < 0 or self.prefetch_depth < 0:
            raise ValueError("cache_slots and prefetch_depth must be >= 0")
        c = self.layer_cache_slots_for(layer)
        return c + self.prefetch_depth if self.unified else c


@dataclass
class _LayerState:
    cache: dict[int, int]              # expert -> install age
    pf_buffer: dict[int, int]          # partitioned prefetch staging: expert -> age
    age: int = 0
    prefetched_this_layer: set[int] | None = None

    @classmethod
    def empty(cls) -> "_LayerState":
        return cls(cache={}, pf_buffer={}, age=0, prefetched_this_layer=set())


class _LayerCounters:
    def __init__(self) -> None:
        self.unique_used = 0
        self.cache_hits = 0
        self.prefetch_hits = 0
        self.demand_reads = 0
        self.prefetch_reads = 0
        self.prefetch_published = 0
        self.prefetch_cached_skips = 0
        self.prefetch_wasted = 0
        self.evictions = 0
        self.protected_keep_skips = 0

    def as_dict(self) -> dict[str, int]:
        return dict(vars(self))


@dataclass
class SimResult:
    config: dict
    metrics: dict[str, float | int]
    layers: dict[str, dict[str, float | int]]

    def to_dict(self) -> dict:
        return {"config": self.config, "metrics": self.metrics, "layers": self.layers}

    def summary_lines(self) -> list[str]:
        m = self.metrics
        return [
            f"decode_steps={m['decode_steps']} layer_steps={m['layer_steps']} "
            f"unique_used={m['unique_used']}",
            f"demand_reads={m['demand_reads']} cache_hits={m['cache_hits']} "
            f"cache_hit_rate={m['cache_hit_rate']:.2%}",
            f"prefetch_reads={m['prefetch_reads']} prefetch_hits={m['prefetch_hits']} "
            f"prefetch_waste={m['prefetch_waste']} prefetch_hit_rate={m['prefetch_hit_rate']:.2%}",
            f"total_reads={m['total_reads']} total_bytes={m['total_bytes']} "
            f"read_time_est_ms={m['read_time_est_ms']:.2f}",
            f"vs_no_prefetch_saved_demand_reads={m['saved_demand_reads_vs_no_prefetch']} "
            f"saved_total_reads={m['saved_total_reads_vs_no_prefetch']} "
            f"read_amplification={m['read_amplification_vs_no_prefetch']:.2f}x",
        ]


def _evict(cache: dict[int, int], used: set[int], keep: set[int], counters: _LayerCounters,
           protect_pred: bool) -> None:
    """从缓存挑一个最老的可淘汰项；按源码的两轮策略保护预测集。"""
    candidates = [e for e in cache if e not in used]
    if not candidates:
        raise ValueError(f"cache capacity {len(cache)} cannot hold {len(used)} unique experts in one layer")
    non_keep = [e for e in candidates if not (protect_pred and e in keep)]
    if non_keep:
        if protect_pred and keep and len(non_keep) < len(candidates):
            counters.protected_keep_skips += 1
        victim = min(non_keep, key=lambda e: cache[e])
    else:
        victim = min(candidates, key=lambda e: cache[e])
    del cache[victim]
    counters.evictions += 1


def _insert_cache(st: _LayerState, expert: int, used: set[int], keep: set[int],
                  capacity: int, counters: _LayerCounters, protect_pred: bool) -> None:
    if expert in st.cache:
        return
    if capacity <= 0:
        raise ValueError("cache capacity is 0 but an expert needs to be installed")
    if len(st.cache) >= capacity:
        _evict(st.cache, used, keep, counters, protect_pred)
    st.age += 1
    st.cache[expert] = st.age


def _publish_prefetch_unified(st: _LayerState, expert: int, keep: set[int], capacity: int) -> bool:
    """统一窗口预取发布：有空格则用空格，否则淘汰最老且不在预测保护集里的条目。

    对齐运行时 `claim_slot_in_window()`：预读 worker 也接收上一层预测集 keep，
    预测目标本身不会被预读淘汰；若窗口里除 keep 外没有可淘汰项则发布失败（不读盘）。
    """
    if expert in st.cache:
        return False
    if capacity <= 0:
        return False
    if len(st.cache) >= capacity:
        candidates = [e for e in st.cache if e not in keep]
        if not candidates:
            return False
        victim = min(candidates, key=lambda e: st.cache[e])
        del st.cache[victim]
    st.age += 1
    st.cache[expert] = st.age
    return True


def _unique_preserve(ids: Iterable[int]) -> tuple[int, ...]:
    seen: set[int] = set()
    out: list[int] = []
    for e in ids:
        if e not in seen:
            seen.add(e)
            out.append(e)
    return tuple(out)


def simulate(trace: Trace, config: SimConfig | None = None) -> SimResult:
    cfg = config or SimConfig()
    capacity = cfg.window_capacity
    read_n = cfg.effective_read_n
    # 按层配额存在时，上面的 uniform capacity 仅作默认值；实际逐层取 capacity_for(il)。
    layers_seen = list(trace.layers)
    states: dict[int, _LayerState] = {il: _LayerState.empty() for il in layers_seen}
    counters: dict[int, _LayerCounters] = {il: _LayerCounters() for il in layers_seen}
    global_counters = _LayerCounters()

    # 用 prefill 最后一 token 的专家给每层 cache 播种；不额外计读取（prefill 已发生）。
    if cfg.seed_from_prefill:
        for rec in trace.prefill:
            st = states.setdefault(rec.layer, _LayerState.empty())
            counters.setdefault(rec.layer, _LayerCounters())
            layer_capacity = cfg.capacity_for(rec.layer)
            seed = _unique_preserve(rec.used)[:max(0, layer_capacity)]
            for e in seed:
                if e not in st.cache and len(st.cache) < layer_capacity:
                    st.age += 1
                    st.cache[e] = st.age

    steps = 0
    layer_steps = 0
    for step in trace.steps:
        steps += 1
        for rec in step:
            layer_steps += 1
            il = rec.layer
            st = states.setdefault(il, _LayerState.empty())
            c = counters.setdefault(il, _LayerCounters())
            used = _unique_preserve(rec.used)
            pred = _unique_preserve(rec.predicted)
            used_set = set(used)
            # 只有开启预取（lookahead）时窗口模式才有预测集保护，与源码一致。
            keep = set(pred) if (cfg.protect_pred and cfg.prefetch_depth > 0) else set()

            layer_c = cfg.layer_cache_slots_for(il)
            layer_capacity = cfg.capacity_for(il)
            c.unique_used += len(used)
            global_counters.unique_used += len(used)
            if len(used) > layer_c and not cfg.unified:
                raise ValueError(
                    f"layer {il}: {len(used)} unique experts exceed cache_slots={layer_c}"
                )
            if len(used) > layer_capacity:
                raise ValueError(
                    f"layer {il}: {len(used)} unique experts exceed window capacity={layer_capacity}"
                )

            # 1) 预取（由上一层对当前层的预测驱动）。
            st.prefetched_this_layer = set()
            keep_pred = set(pred) if (cfg.protect_pred and cfg.prefetch_depth > 0) else set()
            layer_read_n = cfg.read_n_for(il)
            if cfg.prefetch_depth > 0 and layer_read_n > 0 and pred:
                # 对齐运行时 arm_lookahead()：先在目标层窗口里去掉已有预测，
                # 再对剩余 need_read 取前 read_n 个（不是对 pred 截断后再跳过已有）。
                if cfg.unified:
                    need_read = [e for e in pred if e not in st.cache]
                else:
                    need_read = [e for e in pred if e not in st.cache and e not in st.pf_buffer]
                skipped_cached = len(pred) - len(need_read)
                c.prefetch_cached_skips += skipped_cached
                global_counters.prefetch_cached_skips += skipped_cached
                targets = need_read[:layer_read_n]
                for e in targets:
                    if cfg.unified:
                        if _publish_prefetch_unified(st, e, keep_pred, layer_capacity):
                            c.prefetch_reads += 1
                            global_counters.prefetch_reads += 1
                            c.prefetch_published += 1
                            global_counters.prefetch_published += 1
                            st.prefetched_this_layer.add(e)
                    else:
                        # 分区暂存区容量 = prefetch_depth；运行时暂存条目不会每步清空，
                        # 新预读只淘汰暂存区里最老且不在预测保护集 keep 中的条目。
                        if len(st.pf_buffer) >= cfg.prefetch_depth:
                            candidates = [x for x in st.pf_buffer if x not in keep_pred]
                            if not candidates:
                                continue  # 全是受保护预测，运行时 claim 失败、不读盘
                            victim = min(candidates, key=lambda x: st.pf_buffer[x])
                            del st.pf_buffer[victim]
                            c.evictions += 1
                        st.age += 1
                        st.pf_buffer[e] = st.age
                        c.prefetch_reads += 1
                        global_counters.prefetch_reads += 1
                        c.prefetch_published += 1
                        global_counters.prefetch_published += 1
                        st.prefetched_this_layer.add(e)

            # 2) 真实专家访问：命中缓存 / 命中分区暂存 / 真 miss。
            # cache_hits 与 prefetch_hits 互斥：本层刚预取成功的算 prefetch_hits。
            pf_hit_now = 0
            for e in used:
                if e in st.cache:
                    if e in (st.prefetched_this_layer or set()):
                        pf_hit_now += 1
                    else:
                        c.cache_hits += 1
                        global_counters.cache_hits += 1
                    # 运行时在每层结束时对所有用到的槽位刷新 slot_age（含命中），
                    # 因此窗口替换是严格 LRU，而不是仅按安装年龄。
                    st.age += 1
                    st.cache[e] = st.age
                elif (not cfg.unified) and e in st.pf_buffer:
                    # 分区暂存命中：只算预取命中，不从暂存搬进缓存区。
                    # 运行时主路径只从缓存区分配（alloc_hi = c），暂存区条目用完不搬；
                    # 但主路径会刷新它的 slot_age，且暂存区不每步清空，下次可继续命中/被淘汰。
                    pf_hit_now += 1
                    st.age += 1
                    st.pf_buffer[e] = st.age
                else:
                    c.demand_reads += 1
                    global_counters.demand_reads += 1
                    _insert_cache(st, e, used_set, keep, layer_capacity, c, cfg.protect_pred)

            c.prefetch_hits += pf_hit_now
            global_counters.prefetch_hits += pf_hit_now
            wasted = max(0, len(st.prefetched_this_layer or set()) - pf_hit_now)
            c.prefetch_wasted += wasted
            global_counters.prefetch_wasted += wasted
            st.prefetched_this_layer = set()

    # 汇总（global 与各层相加应一致）
    unique_used = global_counters.unique_used
    hit_experts = global_counters.cache_hits + global_counters.prefetch_hits
    demand_reads = global_counters.demand_reads
    prefetch_reads = global_counters.prefetch_reads
    prefetch_hits = global_counters.prefetch_hits
    total_reads = demand_reads + prefetch_reads

    # 与同“总窗口容量”（含按层配额）、关闭预取的基线对比
    if cfg.layer_cache_slots is not None:
        baseline_layers = {
            il: cfg.capacity_for(il) for il in set(trace.layers) | set(cfg.layer_cache_slots)
        }
        baseline_capacity = cfg.cache_slots
    else:
        baseline_layers = None
        baseline_capacity = capacity if cfg.unified else cfg.cache_slots
    base_cfg = SimConfig(
        cache_slots=baseline_capacity,
        prefetch_depth=0,
        read_n=0,
        unified=True,
        protect_pred=True,
        seed_from_prefill=cfg.seed_from_prefill,
        bytes_per_expert=cfg.bytes_per_expert,
        layer_cache_slots=baseline_layers,
    )
    # 避免 seed_from_prefill 时重复计算基线（只在需要时调用）
    baseline = _simulate_no_prefetch(trace, base_cfg)
    saved_demand = int(baseline["demand_reads"] - demand_reads)

    bytes_total = total_reads * cfg.bytes_per_expert
    demand_bytes = demand_reads * cfg.bytes_per_expert
    prefetch_bytes = prefetch_reads * cfg.bytes_per_expert

    baseline_demand = int(baseline["demand_reads"])
    metrics: dict[str, float | int] = {
        "decode_steps": steps,
        "layer_steps": layer_steps,
        "unique_used": unique_used,
        "cache_hits": global_counters.cache_hits,
        "prefetch_hits": prefetch_hits,
        "served_hits": hit_experts,
        "cache_hit_rate": hit_experts / unique_used if unique_used else 0.0,
        "demand_reads": demand_reads,
        "prefetch_reads": prefetch_reads,
        "prefetch_published": global_counters.prefetch_published,
        "prefetch_waste": global_counters.prefetch_wasted,
        "prefetch_hit_rate": prefetch_hits / prefetch_reads if prefetch_reads else 0.0,
        "prefetch_cached_skips": global_counters.prefetch_cached_skips,
        "total_reads": total_reads,
        "demand_bytes": demand_bytes,
        "prefetch_bytes": prefetch_bytes,
        "total_bytes": bytes_total,
        "read_time_est_ms": total_reads * cfg.read_us_per_expert / 1000.0,
        "demand_time_est_ms": demand_reads * cfg.read_us_per_expert / 1000.0,
        "evictions": sum(c.evictions for c in counters.values()),
        "protected_keep_skips": sum(c.protected_keep_skips for c in counters.values()),
        "baseline_demand_reads": baseline_demand,
        "baseline_total_reads": baseline_demand,
        "saved_demand_reads_vs_no_prefetch": saved_demand,
        "saved_total_reads_vs_no_prefetch": baseline_demand - total_reads,
        "read_amplification_vs_no_prefetch": (total_reads / baseline_demand) if baseline_demand else 0.0,
    }
    layers_out: dict[str, dict[str, float | int]] = {}
    for il in sorted(counters):
        d = counters[il].as_dict()
        d["cache_hit_rate"] = (
            (d["cache_hits"] + d["prefetch_hits"]) / d["unique_used"]
            if d["unique_used"] else 0.0
        )
        layers_out[str(il)] = d

    return SimResult(
        config={**asdict(cfg), "read_n_effective": read_n, "capacity": capacity},
        metrics=metrics,
        layers=layers_out,
    )


def _simulate_no_prefetch(trace: Trace, cfg: SimConfig) -> dict[str, float | int]:
    """内部轻量基线：同逐层窗口容量、无预取。"""
    states: dict[int, dict[int, int]] = {il: {} for il in trace.layers}
    ages: dict[int, int] = {il: 0 for il in trace.layers}
    demand = 0
    if cfg.seed_from_prefill:
        for rec in trace.prefill:
            cache = states.setdefault(rec.layer, {})
            capacity = cfg.capacity_for(rec.layer)
            seed = _unique_preserve(rec.used)[:max(0, capacity)]
            for e in seed:
                if e not in cache and len(cache) < capacity:
                    ages[rec.layer] = ages.get(rec.layer, 0) + 1
                    cache[e] = ages[rec.layer]
    for step in trace.steps:
        for rec in step:
            il = rec.layer
            cache = states.setdefault(il, {})
            used = _unique_preserve(rec.used)
            used_set = set(used)
            capacity = cfg.capacity_for(il)
            if len(used) > capacity:
                raise ValueError(
                    f"layer {il}: {len(used)} unique experts exceed baseline cache capacity={capacity}"
                )
            # 与主仿真一致：只有开启预取（K > 0）时才应用预测集保护。
            keep = set(rec.predicted) if (cfg.protect_pred and cfg.prefetch_depth > 0) else set()
            for e in used:
                if e in cache:
                    # 与主仿真一致：命中刷新年龄，窗口替换是严格 LRU。
                    ages[il] = ages.get(il, 0) + 1
                    cache[e] = ages[il]
                    continue
                if capacity <= 0:
                    demand += 1
                    continue
                if len(cache) >= capacity:
                    candidates = [x for x in cache if x not in used_set]
                    if not candidates:
                        demand += 1
                        continue
                    non_keep = [x for x in candidates if x not in keep]
                    victim = min(non_keep or candidates, key=lambda x: cache[x])
                    del cache[victim]
                ages[il] = ages.get(il, 0) + 1
                cache[e] = ages[il]
                demand += 1
    return {"demand_reads": demand}
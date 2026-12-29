# les-trace-lab：MoE 专家流式调度的离线仿真与真实 trace 起点

[![GitHub](https://img.shields.io/badge/GitHub-firmloop%2Fles--trace--lab-181717?logo=github)](https://github.com/firmloop/les-trace-lab)
[![ModelScope](https://img.shields.io/badge/ModelScope-技术文章-624aff)](https://modelscope.cn/posts/441972)
[![ModelScope Studio](https://img.shields.io/badge/ModelScope-在线创空间-22c55e)](https://www.modelscope.cn/studios/firmloop/les-trace-lab)

- GitHub 仓库：https://github.com/firmloop/les-trace-lab
- 魔搭社区文章（含实验总结与复现入口）：https://modelscope.cn/posts/441972
- 魔搭创空间（在线交互 Demo：固定 B=24 的 Pareto 探索、校准与 trace 明细）：https://www.modelscope.cn/studios/firmloop/les-trace-lab
- 魔搭创空间代码镜像仓库：https://www.modelscope.cn/studios/firmloop/les-trace-lab/files

这是为 **魔搭 AI 公开赛 2027 主选课题 7.3「端侧 MoE 专家流式推理软硬协同优化」** 建的可复现代码。当前已完成：

- 离线解析与近似仿真工具（合成 trace 验证）；
- **真实 MiniCPM5-15B-A2.5B Q3_gud-LCO 推理 trace**（4 条训练预测头轨迹 + 1 条块路由器对照）与聚合报告；
- 预测质量统计、同容量无预取基线、统一/分区缓存与预取策略对比；
- **实机计数器校准**：6 组配置 × 79 个 decode 步，总读取偏差 **≤2.2%**；另采集 4 条 **top-16 lookahead** 真实 trace（636 步），总读取偏差 **≤1.22%**（见下）。
- **top-16 预测束**扩展：同一预测头取前 16 个候选（recall 0.4916→0.8468），同总内存 B=32 下 `demand_reads` 比 top-8 最低点再降 24.6%～57.8%；并给出 `predict_only` 同预算消融与按层自适应 `read_n` 离线分析。
- **按层 `read_n` 运行时扩展 + 实测 A/B**：本地补丁实现 `LLAMA_MOE_PREFETCH_READ_LAYERS`，同一 4 条提示上实际跑完统一 `read_n=4` vs 按层分配（1,272 个 decode 步）；线上阻塞 demand miss 降 1.34%、总读取 +0.21%，离线同预算预测 −6.54%，差距来自异步预取 worker 时序损耗。

已公开 GitHub、魔搭文章与创空间并互链；端侧实机延迟/带宽对照与最终赛题提交尚未完成，见文末「边界」。

## 已实现并实测

- 解析 `llama.cpp-omni` 的 `LLAMA_MOE_SWEEP=<path>` 输出：`L<layer> E:<真实专家> P:<上一层预测>` 与 `P<layer> E:<prefill 最后 token>`；真实 CLI 的多次前导 prefill 会按层只保留最后一次。
- 统计预测覆盖率：recall / precision / 每条记录 recall / 平均预测长度与真实长度。
- 仿真每层专家缓存与预取：统一窗口、分区暂存、`read_n` 截断、淘汰时保护预测集、prefill 种子缓存、同容量无预取基线。
- CLI：`summary`、`simulate`、`sweep`（CSV 扫 cache/K 网格）。
- 聚合脚本：`scripts/real_report.py` 输出真实 trace 的 JSON 与 Markdown 报告；`scripts/calibration_report.py` 对齐运行时计数器。
- 扩展实验：`scripts/top16_report.py`（top-16 lookahead、同内存对比、运行时校准、本机速度）、`scripts/predict_only_report.py`（预测保护同预算消融）、`scripts/adaptive_read_policy.py`（top-8 按层 `read_n` 离线预算分配）、`scripts/adaptive_read_top16.py`（top-16 按层自适应离线 + 运行时 A/B）。
- 本地运行时补丁：`patches/0001-per-layer-read-n.patch`（`llama.cpp-omni@81368f5` 的 `src/llama-moe-slot.cpp`，新增按层 `read_n` 环境变量 `LLAMA_MOE_PREFETCH_READ_LAYERS`）。
- 18 个单元测试全部通过（2026-12-29，`python3 -m pytest -q`：`18 passed`）。

## 目录

```
les-trace-lab/
├── les_trace_lab/
│   ├── trace.py       # trace 解析 + 预测统计
│   ├── simulator.py   # 每层缓存/预取近似仿真
│   └── cli.py         # summary / simulate / sweep
├── data/real/         # 真实 MiniCPM5 top-8 预测束 trace、运行日志与说明
├── data/real_k16/     # 同批提示的 top-16 预测束 trace 与运行日志
├── data/real_k16_rn4/ # top-16 统一 read_n=4 运行时对照日志（4 条提示）
├── data/real_k16_adaptive/ # top-16 按层 read_n 运行时日志（4 条提示）
├── data/calibration/  # 6 组实机计数器校准 trace 与运行日志
├── data/speed/        # 本机 CPU 端到端速度探索性复测日志（旧 top-8 9 次运行）
├── data/speed_top16/  # 同一提示下旧 top-8 vs top-16 read_n=4/8/16 的速度日志
├── scripts/
│   ├── run_real_trace.sh    # 真实 trace 采集命令（模型需自备）
│   ├── run_calibration.sh   # 实机计数器校准采集命令
│   ├── real_report.py       # 4 条真实 trace 聚合报告
│   ├── calibration_report.py # 运行时 vs 离线仿真对齐报告
│   ├── budget_sweep.py      # 固定总内存 B 的策略帕累托扫描
│   ├── multi_budget_sweep.py # B=16/20/24/28/32 多预算策略扫描
│   ├── top16_report.py      # top-16 预测束真实 trace、校准与速度报告
│   ├── predict_only_report.py # read_n=0 预测保护的同预算消融
│   ├── adaptive_read_policy.py # top-8 按层 read_n 同总 I/O 预算离线评估
│   ├── adaptive_read_top16.py # top-16 按层 read_n 离线 + 运行时 A/B
│   └── speed_report.py      # 旧 top-8 本机 CPU 端到端 Generation t/s 复测汇总
├── patches/          # 本地 llama.cpp-omni 运行时补丁
├── reports/
│   ├── real_trace_results.md
│   ├── real_trace_results.json
│   ├── runtime_calibration.md
│   ├── runtime_calibration.json
│   ├── budget24_pareto.md
│   ├── budget24_pareto.json
│   ├── end_to_end_speed.md
│   ├── end_to_end_speed.json
│   ├── multi_budget_pareto.md
│   ├── multi_budget_pareto.json
│   ├── top16_lookahead.md / .json
│   ├── predict_only_ablation.md / .json
│   ├── adaptive_read_n.md / .json
│   └── adaptive_read_n_top16.md / .json
├── studio/           # 魔搭创空间静态交互页（index.html 与构建脚本）
├── tests/test_les_trace_lab.py
├── examples/demo_sweep.log   # 合成演示 trace，非真实模型结果
└── README.md
```

## 用法

在 `les-trace-lab/` 目录执行，只依赖 Python 3.10+ 标准库；跑测试需要 pytest。

```bash
python3 -m les_trace_lab.cli summary examples/demo_sweep.log
python3 -m les_trace_lab.cli simulate examples/demo_sweep.log \
  --cache-slots 2 --prefetch-depth 2 --per-layer
python3 -m les_trace_lab.cli sweep examples/demo_sweep.log \
  --cache-slots 2,4,8,16 --prefetch-depths 0,4,8,16 --both-modes
python3 -m pytest -q

# 真实 trace 聚合（默认四组训练预测头轨迹）
python3 scripts/real_report.py \
  data/real/zh_intro.sweep.log data/real/py_fib.sweep.log \
  data/real/zh_math.sweep.log data/real/en_moe.sweep.log
```

`simulate` 常用参数：

| 参数 | 含义 |
|---|---|
| `--cache-slots c` | 每层缓存 slot 数 `c` |
| `--prefetch-depth K` | 预取深度 / 预留 slot 数 `K` |
| `--read-n n` | 实际读入的预测专家数，省略等于 `K`；`0` 表示只看预测保护、不读盘 |
| `--partitioned` | 分区暂存模式；默认是统一窗口 |
| `--no-protect-pred` | 关闭淘汰时对预测集的保护 |
| `--seed-prefill` | 用 prefill 最后一 token 的专家播种 |
| `--bytes-per-expert` | 单专家权重字节数，默认 `1351680` **已按真实 GGUF 元数据核对**（`les.moe.layout` 的 `expert_stride`） |
| `--read-us` | 单专家串行读取微秒，仅用于折算等待时间估算 |

## 真实 trace 实测（2026-12-29）

模型：`MiniCPM5-15B-A2_5B-Q3_gud-LCO.gguf`（6,819,610,624 B，`minicpm5_moe`，LES1.0）；28 层（1 层 dense + 27 层 MoE），160 专家/层，top-16，单专家 = 3 × 450,560 B = **1,351,680 B**。运行程序：`tc-mb/llama.cpp-omni@81368f5`（本地给 `F_NOCACHE` 加 Linux 宏保护，并修掉 `src/llama-model-loader.cpp` 的一个 GCC 重复显式模板实例化）。采集参数与复现命令见 `data/real/README.md` 和 `scripts/run_real_trace.sh`。

四组提示（中文 CANN 介绍、Python 斐波那契、中文算术题、英文 mmap/MoE 解释）各跑 159 个 decode 步，使用文件内置训练预测头（`--moe-predictor`，`--moe-slot-bank 32`）：

| 指标 | 聚合结果 |
|---|---:|
| decode 步 / 层记录 | 636 / 17,172 |
| 预测加权 recall | **0.4916** |
| 预测加权 precision | **0.9832** |
| 命中 / 真实专家总数 | 135,071 / 274,752 |
| 单条轨迹 recall 范围 | 0.4887–0.4932 |

同一中文提示下，**训练预测头 vs 块自身路由器**对照：

| 预测来源 | recall | precision | 统一 c=16 K=8 总读取 | 同容量 c=24 无预取基线 |
|---|---:|---:|---:|---:|
| 训练预测头 | 0.4932 | 0.9863 | 27,200 | 25,838 |
| 块路由器（无 `--moe-predictor`） | 0.4728 | 0.9456 | 28,439 | 25,838 |

四条训练预测头轨迹的聚合策略对比（离线仿真，`seed_from_prefill=True`、`bytes_per_expert=1,351,680`；**所有基线均按相同总 slot 内存 `c+K` 公平比较**）：

| 配置（每层） | demand_reads | prefetch_reads | prefetch_waste | total_reads | 相对同总内存纯缓存基线 |
|---|---:|---:|---:|---:|---:|
| 统一 c=16 K=8（总内存 24） | 78,046 | 45,801 | 1,004 | 123,847 | 比 c=24 纯缓存多 6,181（+5.3%） |
| 同内存基线 c=24 K=0 | 117,666 | 0 | 0 | 117,666 | — |
| 分区 c=16 K=8（总内存 24） | 78,628 | 46,067 | 229 | 124,695 | 比 c=24 纯缓存多 7,029（+6.0%） |
| 分区 c=24 K=4（总内存 28） | 77,680 | 33,501 | 231 | 111,181 | 比 c=28 纯缓存多 5,320（+5.0%） |
| 统一 c=24 K=4（总内存 28） | 74,216 | 35,991 | 661 | 110,207 | 比 c=28 纯缓存多 4,346（+4.1%） |
| 同内存基线 c=28 K=0 | 105,861 | 0 | 0 | 105,861 | — |

固定总内存 `B=24 slot/层` 的帕累托扫描（`reports/budget24_pareto.md`，统一窗口，同一总容量 24）：

| read_n | demand_reads（关键路径阻断 miss） | 相对 c=24 纯缓存 | total_reads（含推测预读） | 相对 c=24 纯缓存 |
|---:|---:|---:|---:|---:|
| 0（纯缓存 c=24） | 117,666 | — | 117,666 | — |
| 1 | 104,927 | **-10.8%** | 119,548 | +1.6% |
| 2 | 95,089 | **-19.2%** | 121,146 | +3.0% |
| 4 | 83,374 | **-29.1%** | 123,013 | +4.5% |
| 8（K） | 78,046 | **-33.7%** | 123,847 | +5.3% |

结论（只针对当前 trace 与仿真口径）：

1. 训练预测头非常准（precision 98.3%、recall 49.2%；8 个预测中约 7.9 个落在真实 16 个专家里），但**同总内存下任何预取配置的 total_reads 都高于纯缓存**（+1.6%～+6.0%），因为约一半预测不会在当前层被立即用到。
2. 预取的收益在**关键路径阻断读取**：同总内存 24 下，把 `read_n` 从 8 降到 1/2/4，可让 `demand_reads` 下降 10.8%/19.2%/29.1%，而总读取只增加 1.6%/3.0%/4.5%——`read_n` 是比切分缓存/暂存更精细的调节旋钮。统一窗口在当前 trace 上整体略优于分区暂存（总读取更低或持平、prefetch_waste 稍高但需求读取更低）。
3. 分区模式把缓存与暂存分开可减少预取污染和 waste，但在同总内存下并没有降低 total_reads；是否值得仍取决于端侧 I/O 并发与延迟隐藏，当前仿真不含 `pread` 延迟和计算/I/O 重叠，不能仅据 total_reads 判定端到端快慢。


### 多总内存预算扫描（B=16/20/24/28/32）

`scripts/multi_budget_sweep.py` 对 B=16/20/24/28/32 做同一套扫描（4 条真实 trace 聚合；B=16 时因每层至少 16 个唯一专家，无可行预取切分）。每个 B 的“最佳”按最低 demand_reads 取，完整点表见 `reports/multi_budget_pareto.json`：

| B | 纯缓存基线 demand=total | 最佳统一配置 (c,K,read_n) | 统一 demand | demand Δ | 统一 total | total Δ | 分区最佳 demand / total |
|---:|---:|---|---:|---:|---:|---:|---:|
| 16 | 145,728 | — | — | — | — | — | — |
| 20 | 131,335 | (16,4,4) | 93,970 | -28.5% | 137,571 | +4.7% | 100,289 / 137,755 |
| 24 | 117,666 | (16,8,8) | 78,046 | -33.7% | 123,847 | +5.3% | 78,628 / 124,695 |
| 28 | 105,861 | (20,8,8) | 69,982 | -33.9% | 110,880 | +4.7% | 70,334 / 111,963 |
| 32 | 95,364 | (24,8,8) | 63,163 | -33.8% | 99,559 | +4.4% | 63,195 / 100,790 |

注意：按最低 demand 选出的最佳点自然使用最大 `read_n`（预读越多阻塞越少，但 total_reads 越高）；`read_n` 的真正价值是作为连续旋钮在 demand 与 total 之间取平衡，固定 B=24 的 read_n 扫描表已给出完整曲线。

### Top-16 lookahead 预测束（同一模型/提示，636 个 decode 步）

同一预测头在运行时按 `LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH` 取 `argsort_top_k` 前 K 个候选；把 depth 从 8 扩到 16 不需要改模型（只需 `--moe-slot-bank 40 --moe-decode-window 16`）。新 trace 见 `data/real_k16/`，完整报告见 `reports/top16_lookahead.md`：

| 取前 k 个预测候选 | recall | precision |
|---:|---:|---:|
| 8 | 0.4915 | 0.9832 |
| 12 | 0.7028 | 0.9373 |
| 16 | 0.8468 | 0.8470 |

同总内存 **B=32 slot/层**（`seed_from_prefill=True`、统一窗口）下：

| 配置 | demand_reads | total_reads | 相对纯缓存 c=32 demand | total |
|---|---:|---:|---:|---:|
| 纯缓存 c=32, K=0 | 95,364 | 95,364 | — | — |
| 旧 top-8, c=24, K=8, read_n=8 | 63,163 | 99,559 | -33.8% | +4.4% |
| 新 top-16, c=16, K=16, read_n=4 | 47,646 | 104,806 | -50.0% | +9.9% |
| 新 top-16, c=16, K=16, read_n=8 | 30,502 | 113,305 | -68.0% | +18.8% |
| 新 top-16, c=16, K=16, read_n=16 | 26,668 | 116,867 | -72.0% | +22.5% |

与旧 top-8 同内存最低 demand 点（c24K8 rn8）相比：top-16 `read_n=4` 的 `demand_reads` 再降 **24.6%**、总读取仅 +5.3%；`read_n=16` 再降 **57.8%**、总读取 +17.4%。运行时计数校准（4 条 ×159 步，c16K16 rn16）：总读取 118,789 vs 仿真 118,389，合计偏差 **-0.34%**（各提示 -1.22%～+0.19%）。但分项会偏：运行时 demand miss=37,467，明显高于仿真 26,862（`pfskip=2,045`，预取来不及时退化为 demand miss）——离线模型对齐的是 **总 I/O 量**，不能直接当作关键路径时间。

本机 CPU 探索性单次速度（同一提示、n=80、4 线程）：旧 top-8 c16K8 rn8 5.1 t/s；新 top-16 rn4/8/16 为 5.2/5.8/5.7 t/s。波动较大（同日早先一轮旧 top-8 报 6.2 t/s），只能说明“总读取增加不等于端到端一定变慢”，不能替代端侧实测。日志在 `data/speed_top16/`。

### predict_only 同预算消融（`read_n=0`，只预测不读盘）

`reports/predict_only_ablation.md` 给出严格同总容量对照：统一窗口容量是 `c+K`，`c=16,K=8,read_n=0` 的真实容量是 24，必须与 `c=24,K=0` 纯缓存比较，而不是与 `c=16,K=0` 比较：

| 配置 | 容量/层 | demand_reads | total_reads |
|---|---:|---:|---:|
| c=16, K=0 纯缓存 | 16 | 145,728 | 145,728 |
| c=24, K=0 纯缓存（同容量基线） | 24 | 117,666 | 117,666 |
| c=16, K=8, read_n=0，保护预测集 | 24 | 117,590 | 117,590 |
| c=16, K=8, read_n=0，关闭保护 | 24 | 117,666 | 117,666 |

结论：看似“比 c=16 降 19.3%”的收益几乎全部来自 K=8 把窗口扩到 24；**同容量下纯预测淘汰保护只省 76 次 demand_reads（-0.06%）**。当前 trace 上它只是零 I/O 的免费小开关，不足以作为主要创新点。

### 按层自适应 `read_n`（top-16：离线预算分配 + 运行时 A/B）

`reports/adaptive_read_n.md` 是旧 top-8 离线结果：固定 c=16、K=8、统一窗口，在同总读取次数下把 `read_n`（0～8）按层分配，`demand_reads` 相对均匀 `read_n=1/2/4` 下降 2.59%/3.73%/2.45%，留一提示（LOO）仍改善约 2%～3%。

`reports/adaptive_read_n_top16.md` 把同一预算分配推广到 top-16（c=16、K=16、统一窗口、B=32）：

| 预算口径（均匀 read_n） | 均匀 demand | 均匀 total | 按层自适应 demand | 按层 total | demand Δ | LOO demand Δ 均值 |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 67,031 | 99,070 | 63,286 | 99,067 | **-5.59%** | **-4.93%** |
| 4 | 47,646 | 104,806 | 44,529 | 104,802 | **-6.54%** | **-5.79%** |
| 8 | 30,502 | 113,305 | 29,842 | 113,300 | **-2.16%** | **-1.23%** |

运行时扩展（`patches/0001-per-layer-read-n.patch`）给 `llama.cpp-omni@81368f5` 增加 `LLAMA_MOE_PREFETCH_READ_LAYERS="il:n,..."`（0 基 MoE 层号；trace `L1` 对应 `il=0`），按层只作用于 decode 预取，prefill 仍用全局 `LLAMA_MOE_PREFETCH_READ=16`。取 `read_n=4` 的分配在真实模型同 4 条提示上跑 A/B（`data/real_k16_rn4/` vs `data/real_k16_adaptive/`，各 4×159 步）：

| 指标（4 条提示合计） | 统一 read_n=4 | 按层分配 | Δ |
|---|---:|---:|---:|
| 运行时阻塞 demand miss | 53,949 | 53,228 | **-1.34%** |
| 运行时 pfread | 53,578 | 54,525 | +1.77% |
| 运行时 total（miss+pfread） | 107,527 | 107,753 | +0.21% |
| 离线预测 demand（`seed_from_prefill=False`） | — | — | -6.41% |

结论要分清：离线同预算预测 demand 可降 **6.5%**（LOO 5.79%），但线上 A/B 只兑现 **1.34%** 的阻塞 demand 降幅、总读取 +0.21%（个别提示如 zh_math 的 demand 反而 +1.65%）。原因还是异步预取 worker 来不及时跳过 arm（pfskip）并退化为 demand miss，离线模型没有建模这段时序竞争。补丁、离线脚本、8 份运行日志和报告都已入仓；这证明运行时按层机制可用且方向一致，但还不能声称线上拿到 6.5%。

### 实机计数器校准（2026-12-29）

同一中文提示、`--moe-slot-bank 32`、n=80，取 `model      :` banner 后正式 79 个 decode 步，对比运行时 `[les] decode` 的 `miss + pfread` 与离线仿真（`seed_from_prefill=False`，与短跑无 prefill 播种对应）：

| 配置 | 运行时 miss | 运行时 pfread | 运行时 total | 仿真 miss | 仿真 pfread | 仿真 total | total 偏差 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cal_b16` 无预取 c=16 | 16,964 | 0 | 16,964 | 16,964 | 0 | 16,964 | **+0.00%** |
| `cal_b24` 无预取 c=24 | 13,259 | 0 | 13,259 | 13,105 | 0 | 13,105 | -1.16% |
| `cal_u16k8` 统一 c=16 K=8 | 9,202 | 4,825 | 14,027 | 8,969 | 4,816 | 13,785 | -1.73% |
| `cal_p16k8` 分区 c=16 K=8 | 9,090 | 4,951 | 14,041 | 9,047 | 4,813 | 13,860 | -1.29% |
| `cal_u16r2` 统一 c=16 K=8 read_n=2 | 11,004 | 2,766 | 13,770 | 10,696 | 2,818 | 13,514 | -1.86% |
| `cal_u16r4` 统一 c=16 K=8 read_n=4 | 10,012 | 3,991 | 14,003 | 9,590 | 4,109 | 13,699 | -2.17% |

短跑实机结论与离线结果一致：同总内存 24 下，c=24 纯缓存 total=13,259；预取全部 `K=8` 的 total=14,027（+5.8%）但阻断 miss 降到 9,202（-30.6%）；把 `read_n` 降到 2/4 后 total 为 13,770（+3.9%）/14,003（+5.6%），阻断 miss 为 11,004（-17.0%）/10,012（-24.5%）。完整数据在 `data/calibration/`，报告由 `scripts/calibration_report.py` 生成。


### 端到端生成速度探索性复测（本机 CPU，非端侧设备，2026-12-29）

为了确认离线读取次数改善是否能落到端到端速度，在同一台 Linux 主机上按 `b24` → `u16k8` → `p16k8` → `u16r2` → `u16r4` 顺序复测（4 线程 CPU、同一提示、`-n 80`、`--seed 1 --temp 0`、`--moe-slot-bank 32`，无并发重负载）；b24/u16k8 各 3 次，其余各 1 次：

| 配置 | 次数 | Generation t/s（各次） | 均值 | 相对 b24 |
|---|---:|---|---:|---:|
| 无预取 c=24（同总内存基线） | 3 | 7.0, 6.9, 6.8 | 6.90 | — |
| 统一窗口 c=16 K=8 read_n=8 | 3 | 6.1, 6.4, 6.1 | 6.20 | -10.1% |
| 分区暂存 c=16 K=8 read_n=8 | 1 | 6.3 | 6.30 | -8.7% |
| 统一窗口 c=16 K=8 read_n=2 | 1 | 6.4 | 6.40 | -7.2% |
| 统一窗口 c=16 K=8 read_n=4 | 1 | 6.2 | 6.20 | -10.1% |

**结论**：在这台 CPU 主机上，减少离线 `demand_reads` 没有转成端到端加速——b24 三次 6.8–7.0 t/s 高于统一预取三次 6.1–6.4 t/s（均值低约 10%）。很可能是预取额外 I/O、同步与线程竞争抵消了 demand 阻塞减少。它只说明“离线读取次数”与“端到端速度”不能直接画等号，不是端侧设备 benchmark；完整日志在 `data/speed/`，报告由 `scripts/speed_report.py` 生成到 `reports/end_to_end_speed.{md,json}`。

## 合成示例的实测输出（只验证工具，不代表真实模型）

`examples/demo_sweep.log` 是 4 层、6 个 decode 步、24 条 decode 记录、4 条 prefill 记录的合成 trace，预测故意做得很差：

```
summary: recall=0.1458 precision=0.1944
unified c=2 K=2: unique_used=48, demand_reads=12, cache_hits=35,
  prefetch_reads=10, prefetch_hits=1, prefetch_waste=9,
  total_reads=22, baseline_demand_reads(同容量4)=13,
  saved_demand_reads=1, saved_total_reads=-9, read_amplification=1.69x
```

结论：这份合成 trace 上预取虽然少了一次需求 miss，但多读了 9 次、总读取反而变差。这正好说明工具必须同时看 `total_reads`，不能只看“少了几次 miss”。

## 仿真口径与源码依据

依据 `https://github.com/OpenBMB/llama.cpp-omni` main 分支（2026-10-19 最后 push）和 `https://github.com/tc-mb/llama.cpp-omni`（`81368f5`，MiniCPM5 支持分支）的：

- `docs/les/lookahead-expert-scheduling.zh.md`
- `docs/les/les-gguf-format.md`
- `src/llama-moe-slot.cpp`、`src/models/minicpm5-moe.cpp`

当前仿真器的关键规则：

1. **每层独立窗口**：层间缓存互不挤占；decode 才进入窗口，trace 的每个 `L` 行是一条层记录。真实 `--moe-slot-bank N` 是跨层共享 bank，离线模型不模拟这一步。
2. **统一模式**：容量 `c + K`；预取发布有空槽用空槽，否则淘汰最老且不在预测 `keep` 集里的条目，全是 `keep` 时发布失败、不读盘；真实 miss 时先跳过本层 `used` 集合，再优先跳过 `keep` 集合。
3. **分区模式**：缓存容量 `c`，另有 `K` 个持久暂存 slot（`[c, c+K)`）。预读 worker 只在暂存区 claim 槽位（跳过 `keep` 里受保护的条目）；主路径只从缓存区分配 `alloc_lo..c`，暂存命中只计预取命中、**不搬进缓存区**，但会刷新该暂存条目的年龄且不每步清空；新预读到来时按年龄淘汰暂存区里不在 `keep` 的条目。
4. **严格 LRU**：源码在每层结束对**所有被用到的槽位**刷新 `slot_age`（包括缓存命中与暂存命中），所以窗口替换是“最久未用优先”。`test_eviction_is_lru_hit_refreshes_age` 明确锁定这一点。
5. **预测保护**：只有开启预取（`K > 0` 或 `read_n > 0`）时才应用 `keep` 保护；`K=0` 的行与同容量无预取基线逐项一致（有回归测试锁定）。
6. **基线**：同“总窗口容量”但预取深度为 0 的仿真。统一模式 `c+K` 的基线容量就是 `c+K`；因此 `saved_total_reads` 为正才说明同一内存预算下预取降低了总读取。
7. **prefill 播种**：同一层出现多条 `P<layer>` 时只保留最后一条（真实 CLI 正式 decode 前的前导 prefill 不参与播种）。

指标定义：

| 指标 | 口径 |
|---|---|
| `unique_used` | 每个 decode 步每层去重后的真实专家总数 |
| `demand_reads` | 真实访问时不在缓存且不在分区暂存的次数 |
| `cache_hits` | 真实访问时已在缓存、且不是本层刚预取进来的次数 |
| `prefetch_reads` | 预取实际发起的读取次数（缓存已有则跳过） |
| `prefetch_hits` | 本层刚预取进来且在本层立刻被真实用到的次数 |
| `prefetch_waste` | 本轮预取成功但本层未立刻用到的次数；**不是严格字节浪费**：统一模式下条目可能留到后续 token 复用 |
| `total_reads` | `demand_reads + prefetch_reads`；省不省 I/O 看它 |
| `total_bytes` | `total_reads × bytes_per_expert` |
| `saved_demand_reads_vs_no_prefetch` | 同容量无预取基线的需求 miss − 当前需求 miss |
| `saved_total_reads_vs_no_prefetch` | 同容量无预取基线的需求 miss − 当前总读取；负数表示预取做亏了 |
| `read_amplification_vs_no_prefetch` | `total_reads / 基线需求 miss`，>1 表示总读取放大 |

## 边界（现在还不能声称的）

- 仿真是**近似**：不含真实 `pread` 延迟、计算/I/O 重叠、预取 worker 与主线程竞争、`kSlotPending`、投机解码批宽、prefill 共享 bank 切换细节。
- `prefetch_waste` 只按当前层当前步是否立刻用到统计，没跟踪统一窗口里跨 token 复用的收益。
- 已跑通真实模型 trace（top-8 4+1 条、top-16 4 条，同一批 4 个提示、各 159 步），属于小样本 smoke 级证据，不足以代表全部任务分布。
- 已按 GGUF 元数据核对 `bytes_per_expert = 1,351,680 B`；尚未对文件做哈希写入文档。
- 实机运行仍只是 trace 采集、计数校准与本机 CPU 探索性速度复测；旧 top-8 在 6 组配置 × 79 步上总读取偏差 ≤2.2%，新 top-16 在 4×159 步上总读取偏差 ≤1.22%。但 top-16 的 `demand miss / pfread` 分项与仿真偏差明显（预取 worker 来不及时退化），且还没做端侧延迟/带宽实测、更长序列和更多提示验证。
- 校准 trace 只有同一提示的 79 个 decode 步、n=80 短跑（top-8）；top-16 校准有 4 个提示各 159 步，覆盖 c=16/K=16/read_n=16 以及统一 read_n=4 vs 按层分配 A/B（各 4 条，均单次）；`hit` 字段的分项（缓存命中 vs 预取命中）运行时未单独拆分，当前按合计对比。按层运行时 A/B 的单次结果只说明方向与量级，需要重复实验确认。
- 已发布公开 GitHub 仓库、魔搭社区文章与在线创空间 Demo并互相挂链；尚未制作视频或最终赛题提交记录。

## 下一步

1. 在更多提示、更长生成（n=160/320）上复验 top-16 与 top-8 的计数对齐，并把「预取 worker 来不及 -> 退化为 demand miss」的异步时序建模补进仿真器；按层 `read_n` 运行时扩展已落地，下一步做重复 A/B 并减少 pfskip/调度损耗以缩小离线 6.5% 与线上 1.34% 的落差。
2. 做端侧实机对照（内存占用、端到端延迟、读取字节/带宽）并记录设备与存储条件；在边缘慢存储上验证 top-16 read_n=4/8 是否能把 demand 降幅转成端到端收益；把结果写入魔搭社区文章与 GitHub 仓库，互相挂链。
3. 整理最终交付物：有效代码、测试、数据/模型出处、复现脚本、实验结果与 README，并完成赛题最终提交。
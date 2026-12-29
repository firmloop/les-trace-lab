# 真实 MiniCPM5 专家路由 trace

这些文件是 **真实模型实跑** 产生，不是合成样例。采集时间：2026-12-29（UTC+8），云 VM 4 vCPU / 8 GB RAM / 无 GPU。

## 模型与运行环境

- 模型：`MiniCPM5-15B-A2_5B-Q3_gud-LCO.gguf`（6,819,610,624 B），架构 `minicpm5_moe`，LES pipeline `LES1.0`
- 元数据：28 层（1 层 dense + 27 层 MoE），160 专家/层，top-16 路由，单专家 3 个 Q3_K 张量 × 450,560 B = **1,351,680 B**（来自 GGUF `les.moe.layout` 的 `expert_stride`）
- 推理程序：`tc-mb/llama.cpp-omni`（`81368f5`），本地需打两处 Linux/GCC 编译补丁：
  1. `src/llama-moe-slot.cpp` 对 macOS 专用 `F_NOCACHE` 加 `#ifdef F_NOCACHE` 保护；
  2. `src/llama-model-loader.cpp` 删除 `std::array<uint32_t, 512>` 的重复显式模板实例化（与 `LLAMA_MAX_LAYERS` 实例化重复）。
- 命令模板见 `scripts/run_real_trace.sh`；核心参数：`LLAMA_MOE_SWEEP=...`、`--moe-slot-bank 32`、`--moe-predictor`、`-n 160 -c 1024 -t 4 --seed 1 --temp 0`。

## 文件

| 文件 | 说明 |
|---|---|
| `zh_intro.sweep.log` | 中文介绍 CANN，训练预测头，159 decode 步 |
| `py_fib.sweep.log` | Python 斐波那契解释，训练预测头，159 步 |
| `zh_math.sweep.log` | 中文算术应用题，训练预测头，159 步 |
| `en_moe.sweep.log` | 英文 mmap/MoE 解释，训练预测头，159 步 |
| `zh_intro_router.sweep.log` | 同一中文提示、**不启用**训练预测头（块自身路由器预测）对照，159 步 |
| `*.run.log` | llama-cli 原始运行日志；含 `[les] decode #...` 实机计数与速度 |
| `*.sweep.csv` | 用 `les_trace_lab.cli sweep` 扫出的离线策略网格 |

## 解析注意

真实 `llama-cli` 在正式 decode 前会对同一提示做多次前导 prefill，每次写一轮 `P<layer> E:...`；解析器现在对每层只保留最后一次 prefill（对 decode 播种有意义的是正式 prefill）。decode 记录 `L<layer> E:... P:...` 每层每步一行。

## 实跑实测

- 4 条训练预测头轨迹：636 decode 步 / 17,172 条层记录；预测加权 recall **0.4916**、precision **0.9832**（命中 135,071 / 274,752 个真实专家）。
- 每条 159 步的 `Generation` 速度 5.8–6.8 token/s（4 CPU 线程，专家读来自存储/页缓存，仅作 smoke 验证）。
- 对照：同提示下训练预测头 recall 0.4932 / precision 0.9863；块路由器 recall 0.4728 / precision 0.9456；统一 c=16 K=8 离线仿真（LRU 校准口径、`--seed-prefill`）总读取 27,200 vs 28,439（同容量 c=24 无预取基线均为 25,838）。

聚合与策略仿真见 `reports/real_trace_results.md` 和 `reports/real_trace_results.json`。

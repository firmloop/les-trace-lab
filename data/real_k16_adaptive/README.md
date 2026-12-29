# Top-16 按层 read_n 运行时 A/B（统一 read_n=4 vs 按层分配）

同一模型 `MiniCPM5-15B-A2_5B-Q3_gud-LCO.gguf`、同 `data/real_k16/` 的 4 条提示、各 159 个 decode 步，
用于验证本地补丁 `patches/0001-per-layer-read-n.patch` 新增的
`LLAMA_MOE_PREFETCH_READ_LAYERS="il:n,..."`（0 基 MoE 层号，`trace L1 = il 0`）。

## 公共配置

- `LLAMA_MOE_LOOKAHEAD_PREFETCH=1`
- `LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH=16`
- `LLAMA_MOE_PREFETCH_READ=16`（全局只保留给 prefill 预取）
- `LLAMA_MOE_LOG_EVERY_STEP=1`
- `--moe-slot-bank 40 --moe-decode-window 16 --moe-predictor -n 160 -c 1024 -b 256 -t 4 --seed 1 --temp 0 -st --simple-io --no-warmup`

## 两个目录

- `../real_k16_rn4/`：统一 `LLAMA_MOE_PREFETCH_READ=4`，不设按层变量（4 份运行日志）。
- `../real_k16_adaptive/`：全局仍 `LLAMA_MOE_PREFETCH_READ=16`，并设
  `LLAMA_MOE_PREFETCH_READ_LAYERS=0:7,1:5,2:4,3:3,4:0,5:2,6:2,7:4,8:3,9:6,10:4,11:3,12:3,13:4,14:4,15:5,16:6,17:6,18:8,19:4,20:3,21:3,22:4,23:5,24:6,25:8,26:8`
  （分配来自 `scripts/adaptive_read_top16.py` 的离线同预算贪心，trace 层号 L1..L27 对应运行时 il=L-1）。

## 4 条提示合计（运行时日志实测）

| 指标 | 统一 read_n=4 | 按层分配 | Δ |
|---|---:|---:|---:|
| 阻塞 demand miss | 53,949 | 53,228 | -1.34% |
| pfread | 53,578 | 54,525 | +1.77% |
| total (miss+pfread) | 107,527 | 107,753 | +0.21% |
| pfskip | 1,188 | 1,234 | +3.87% |

离线同预算预测 demand −6.54%（`seed_from_prefill=True`）/ −6.41%（`seed_from_prefill=False`），线上只兑现 −1.34%；
解释与完整表见 `reports/adaptive_read_n_top16.md`。每个提示只跑 1 次，属于方向性验证，不是稳定端到端收益结论。

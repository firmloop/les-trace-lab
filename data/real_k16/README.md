# Top-16 lookahead 真实 trace（MiniCPM5-15B-A2.5B Q3_gud-LCO）

与 `data/real/`（depth=8）同一模型、同一批 4 条提示、各 159 个 decode 步；
唯一区别是把运行时预测束从 top-8 扩到 top-16（预测头不变，仍用文件内置 `--moe-predictor`）。

采集配置：`LLAMA_MOE_LOOKAHEAD_PREFETCH=1 LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH=16`、
`--moe-slot-bank 40 --moe-decode-window 16 --moe-predictor -n 160`、`LLAMA_MOE_SWEEP`；
运行命令（在 `les-trace-lab/` 目录下）：

```bash
BIN=/path/to/llama-cli MODEL=/path/to/MiniCPM5-15B-A2_5B-Q3_gud-LCO.gguf
LLAMA_MOE_LOOKAHEAD_PREFETCH=1 LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH=16 \
  LLAMA_MOE_SWEEP=data/real_k16/zh_intro.sweep.log \
  "$BIN" -m "$MODEL" -p "用三句话介绍一下华为昇腾 CANN 的基本概念。" \
  -n 160 -c 1024 -b 256 -t 4 --seed 1 --temp 0 \
  --moe-slot-bank 40 --moe-decode-window 16 --moe-predictor \
  -st --simple-io --no-warmup < /dev/null > data/real_k16/zh_intro.run.log 2>&1
```

其余 3 条提示同 `scripts/run_real_trace.sh`。分析见 `scripts/top16_report.py` 与 `reports/top16_lookahead.{md,json}`。

#!/usr/bin/env bash
# 复现真实 MiniCPM5 trace 采集。
# 用法:
#   BIN=/path/to/llama-cli MODEL=/path/to/MiniCPM5-15B-A2_5B-Q3_gud-LCO.gguf \
#     OUT_DIR=data/real ./scripts/run_real_trace.sh
set -euo pipefail
BIN="${BIN:?set BIN=/path/to/llama-cli (tc-mb/llama.cpp-omni)}"
MODEL="${MODEL:?set MODEL=/path/to/MiniCPM5-15B-A2_5B-Q3_gud-LCO.gguf}"
OUT_DIR="${OUT_DIR:-data/real}"
mkdir -p "$OUT_DIR"

run_one() {
  local name="$1" prompt="$2" predictor_flag="${3:-}"
  echo "=== $name ==="
  # 不同 trace 文件分开；-st --simple-io 避免无 TTY 时交互循环；--moe-predictor 使用文件内置预测头。
  LLAMA_MOE_SWEEP="$OUT_DIR/${name}.sweep.log" timeout 420 "$BIN" \
    -m "$MODEL" -p "$prompt" -n 160 -c 1024 -b 256 -t 4 --seed 1 --temp 0 \
    --moe-slot-bank 32 $predictor_flag -st --simple-io --no-warmup \
    < /dev/null > "$OUT_DIR/${name}.run.log" 2>&1
}

run_one zh_intro "用三句话介绍一下华为昇腾 CANN 的基本概念。" "--moe-predictor"
run_one py_fib "Write a Python function to compute the nth Fibonacci number using iteration. Explain it briefly." "--moe-predictor"
run_one zh_math "小明有5个苹果，又买了3个，分给朋友2个，他还剩几个？请给出步骤。" "--moe-predictor"
run_one en_moe "Explain why memory-mapped I/O can reduce resident memory for Mixture-of-Experts models, in plain English." "--moe-predictor"
# 对照：不启用训练预测头，退回块自身路由器做跨层预测。
run_one zh_intro_router "用三句话介绍一下华为昇腾 CANN 的基本概念。" ""

#!/bin/bash
# 采集运行时计数器校准 trace：同一提示、n=80、--moe-slot-bank 32，
# 覆盖 c16/c24 无预取、统一 c16 K8、分区 c16 K8 四种配置。
# 需要自备 MiniCPM5 GGUF 与支持 minicpm5_moe 的 tc-mb/llama.cpp-omni 构建。
set -u
BIN="${BIN:-/tmp/llama-omni-m5/build/bin/llama-cli}"
MODEL="${MODEL:-/home/user/models/MiniCPM5-15B-A2_5B-Q3_gud-LCO.gguf}"
OUT_DIR="${OUT_DIR:-data/calibration}"
PROMPT="${PROMPT:-用三句话介绍一下华为昇腾 CANN 的基本概念。}"
mkdir -p "$OUT_DIR"

run() {
  name=$1; envstr=$2; shift 2
  env $envstr LLAMA_MOE_LOG_EVERY_STEP=1 LLAMA_MOE_SWEEP="$OUT_DIR/${name}.sweep.log" \
    timeout 420 "$BIN" -m "$MODEL" -p "$PROMPT" -n 80 -c 1024 -b 256 -t 4 \
    --seed 1 --temp 0 --moe-slot-bank 32 "$@" -st --simple-io --no-warmup \
    < /dev/null > "$OUT_DIR/${name}.run.log" 2>&1
}

run cal_b16  "LLAMA_MOE_LOOKAHEAD_PREFETCH=0" --moe-decode-window 16
run cal_b24  "LLAMA_MOE_LOOKAHEAD_PREFETCH=0" --moe-decode-window 24
run cal_u16k8 "LLAMA_MOE_LOOKAHEAD_PREFETCH=1 LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH=8" \
  --moe-decode-window 16 --moe-predictor
run cal_p16k8 "LLAMA_MOE_PREFETCH_UNIFIED=0 LLAMA_MOE_LOOKAHEAD_PREFETCH=1 LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH=8" \
  --moe-decode-window 16 --moe-predictor
run cal_u16r2 "LLAMA_MOE_LOOKAHEAD_PREFETCH=1 LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH=8 LLAMA_MOE_PREFETCH_READ=2" \
  --moe-decode-window 16 --moe-predictor
run cal_u16r4 "LLAMA_MOE_LOOKAHEAD_PREFETCH=1 LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH=8 LLAMA_MOE_PREFETCH_READ=4" \
  --moe-decode-window 16 --moe-predictor

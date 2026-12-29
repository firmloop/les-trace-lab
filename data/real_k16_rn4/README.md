# Top-16 统一 read_n=4 运行时对照日志

与 `../real_k16_adaptive/` 配对的 A/B 对照组：同一模型、同 4 条提示、各 159 个 decode 步；
运行时只设全局 `LLAMA_MOE_PREFETCH_READ=4`，不设 `LLAMA_MOE_PREFETCH_READ_LAYERS`。
完整公共配置与合计结果见 `../real_k16_adaptive/README.md` 和 `reports/adaptive_read_n_top16.md`。

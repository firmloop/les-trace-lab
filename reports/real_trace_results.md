# 真实 MiniCPM5 trace 聚合结果

- 真实轨迹 4 条，decode 636 步 / 17172 条层记录
- 预测加权 recall = 0.4916，precision = 0.9832（命中 135071/274752）
- 单专家字节数 1,351,680 B（来自 GGUF `les.moe.layout` 的 `expert_stride`）

| 轨迹 | decode 步 | recall | precision |
|---|---:|---:|---:|
| zh_intro.sweep.log | 159 | 0.4932 | 0.9863 |
| py_fib.sweep.log | 159 | 0.4918 | 0.9837 |
| zh_math.sweep.log | 159 | 0.4928 | 0.9855 |
| en_moe.sweep.log | 159 | 0.4887 | 0.9773 |

| 配置（每层） | unique_used | demand_reads | prefetch_reads | prefetch_waste | total_reads | 读取变化 vs 同容量无预取 |
|---|---:|---:|---:|---:|---:|---:|
| unified_c16_k8 | 274752 | 78046 | 45801 | 1004 | 123847 | +6181 |
| baseline_c24 | 274752 | 117666 | 0 | 0 | 117666 | - |
| partitioned_c16_k8 | 274752 | 78628 | 46067 | 229 | 124695 | +7029 |
| partitioned_base_c16 | 274752 | 145728 | 0 | 0 | 145728 | - |
| partitioned_c24_k4 | 274752 | 77680 | 33501 | 231 | 111181 | +5320 |
| unified_c24_k4 | 274752 | 74216 | 35991 | 661 | 110207 | +4346 |
| baseline_c28 | 274752 | 105861 | 0 | 0 | 105861 | - |

说明：以上是已用实机计数器校准的离线仿真（见 runtime_calibration.md），不含真实 pread 延迟、计算/I/O 重叠和共享 slot bank 行为；`total_reads` 含推测预读；同总内存下它通常高于纯缓存，但 `demand_reads`（关键路径阻断 miss）更低，见 budget24_pareto.md。

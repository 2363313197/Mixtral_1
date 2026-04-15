# Week3 Summary

## Policy Compare
- none: token_latency_mean_ms=474.62, cache_hit_rate=0.5833, load_per_token=27.9688, prefetch_precision=NA, prefetch_recall=0.0000
- prev_active: token_latency_mean_ms=522.77, cache_hit_rate=0.5835, load_per_token=27.9009, prefetch_precision=0.2447, prefetch_recall=0.1567
- hotk: token_latency_mean_ms=635.64, cache_hit_rate=0.5926, load_per_token=27.3014, prefetch_precision=0.2599, prefetch_recall=0.1778
- prev_active_gated: token_latency_mean_ms=480.50, cache_hit_rate=0.5840, load_per_token=27.8920, prefetch_precision=0.2714, prefetch_recall=0.0151

## By Workload
- short: gated_latency=477.90 ms, baseline_latency=464.34 ms, week2_prev_active_latency=566.35 ms
- mid: gated_latency=473.08 ms, baseline_latency=459.70 ms, week2_prev_active_latency=492.40 ms
- long: gated_latency=490.51 ms, baseline_latency=499.81 ms, week2_prev_active_latency=509.58 ms

## Quick Conclusion
- `prev_active_gated` 将 week2 `prev_active` 的平均 token latency 从 522.77 ms 拉回到 480.50 ms，相对 week2 `prev_active` 改善 42.28 ms。
- 相比 baseline `none`，gated 版本只高 5.88 ms，但仍保持略高的 cache_hit_rate (0.5840 vs 0.5833) 和更低的 load/token (27.8920 vs 27.9688)。
- `prefetch_precision` 从 week2 `prev_active` 的 0.2447 提升到 0.2714，说明 layer gating 过滤掉了一部分低价值预取。
- `prefetch_recall` 降到 0.0151，说明当前 week3 更像“保守预取”方案：覆盖范围小，但副作用也显著减轻。
- `long` workload 上 gated 版本达到 490.51 ms，已经优于 baseline `none` 的 499.81 ms。

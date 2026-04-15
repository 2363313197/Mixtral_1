# Week4 Summary

## Policy Compare
- none: token_latency_mean_ms=474.62, cache_hit_rate=0.5833, load_per_token=27.9688, prefetch_precision=NA, prefetch_recall=0.0000
- prev_active: token_latency_mean_ms=522.77, cache_hit_rate=0.5835, load_per_token=27.9009, prefetch_precision=0.2447, prefetch_recall=0.1567
- hotk: token_latency_mean_ms=635.64, cache_hit_rate=0.5926, load_per_token=27.3014, prefetch_precision=0.2599, prefetch_recall=0.1778
- prev_active_gated: token_latency_mean_ms=480.50, cache_hit_rate=0.5840, load_per_token=27.8920, prefetch_precision=0.2714, prefetch_recall=0.0151
- prev_active_evictaware: token_latency_mean_ms=498.99, cache_hit_rate=0.5832, load_per_token=27.9597, prefetch_precision=0.2727, prefetch_recall=0.0151

## By Workload
- short: week4_evictaware=501.90 ms, week3_gated=477.90 ms, baseline=464.34 ms
- mid: week4_evictaware=504.77 ms, week3_gated=473.08 ms, baseline=459.70 ms
- long: week4_evictaware=490.30 ms, week3_gated=490.51 ms, baseline=499.81 ms

## Quick Conclusion
- week4 `prev_active_evictaware` 的平均 token latency 为 498.99 ms，相比 week3 `prev_active_gated` 的 480.50 ms 变化为 18.49 ms。
- 相比 baseline `none`，week4 的 latency 差值为 24.37 ms；相比 week2 `prev_active` 的 522.77 ms，week4 变化为 -23.79 ms。
- week4 的 cache_hit_rate=0.5832，load/token=27.9597，prefetch_precision=0.2727，prefetch_recall=0.0151。
- 重点需要对比 week3 与 week4：如果 latency 继续下降且 cache/load 指标没有恶化，说明最小版 prediction-aware eviction 起到了正作用；反之则说明当前保护策略还不足以兑现收益。

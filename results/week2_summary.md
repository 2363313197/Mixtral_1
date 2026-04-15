# Week2 Summary

## Policy Compare
- none: token_latency_mean_ms=474.62, cache_hit_rate=0.5833, load_per_token=27.9688, prefetch_precision=NA, prefetch_recall=0.0000
- prev_active: token_latency_mean_ms=522.77, cache_hit_rate=0.5835, load_per_token=27.9009, prefetch_precision=0.2447, prefetch_recall=0.1567
- hotk: token_latency_mean_ms=635.64, cache_hit_rate=0.5926, load_per_token=27.3014, prefetch_precision=0.2599, prefetch_recall=0.1778

## Quick Conclusion
- Best latency policy: none
- Best cache hit policy: hotk

##none 延迟最好：474.62 ms
hotk 命中率最好：0.5926，load/token 也最低（27.30）
但 hotk 和 prev_active 都把 token latency 拉高了（尤其 hotk 到 635.64 ms）
说明：当前预取策略在你的实现里有命中收益，但预取开销/干扰更大，整体时延没赚到
# Week4 Root-Cause Analysis And Week5 Plan

## 1. 现在要回答的核心问题

week4 不是简单地“没有提升”，而是出现了一个更值得分析的现象：

- `long` workload 基本没有变差，甚至略优于 baseline。
- `short / mid` workload 却明显变慢。

所以我们下一步真正要回答的问题不是“prediction-aware eviction 要不要做”，而是：

`为什么硬保护策略只在部分场景下可能有益，而在短中请求上反而拖慢系统？`

## 2. 当前最可能的原因假设

### 假设 A：保护集合过硬，导致真正高复用 expert 被错误挤出

week4 的保护逻辑是：

- 只要 expert 刚被预取，就尽量不让它被 eviction。

问题在于：

- 被预测到，不代表它马上就会被用到。
- 如果 cache 容量紧张，保护这些“可能会用”的 expert，就可能把“马上一定会用”的 resident expert 挤掉。

你可以把这个问题理解成：

- week4 不是在做“更聪明的替换”。
- 而是在做“先验偏置很强的替换”。

这在短请求里尤其危险，因为：

- 请求短，未来 token 很少。
- 一次错误保护，几乎没有后续轮次来摊平损失。

### 假设 B：保护窗口太长

当前保护策略是离散轮次级别的：

- 当前一轮预取的 expert 会一直被保护，直到被用到或被下一轮替换。

这可能导致：

- 某些 expert 的“预测价值”其实只在下一小步内有效。
- 但系统给了它更长的保护时间。

于是就会出现：

- expert 没及时被用到。
- 但它已经占住 cache 位置。

### 假设 C：当前 gated 预取本来就非常保守，额外 eviction-aware 空间不大

week3 的一个重要现象是：

- `prefetch_precision` 提高了。
- `prefetch_recall` 已经降到很低，约 `0.0151`。

这意味着：

- week3 本来就只预取非常少的一部分 expert。
- 在这种非常保守的预取设置下，再对这些少量 prefetch 对象做保护，可能收益有限。
- 但一旦保护错了，副作用就直接体现在 latency 上。

换句话说：

- week4 可能不是方向错了。
- 而是“保护粒度太硬 + 预取规模太小”，导致收益不足以覆盖副作用。

## 3. 下一步必须补的日志

如果要把 week4 归因讲清楚，下一轮日志一定要围绕“被保护的 expert 后来到底有没有值回票价”来设计。

建议新增以下指标。

### 3.1 Protected-then-used rate

定义：

- 一个 expert 被 week4 保护之后，是否在保护窗口内真的被 active 路由使用。

记录内容：

- `protected_count`
- `protected_then_used_count`
- `protected_then_never_used_count`

意义：

- 如果 `protected_then_never_used_count` 很高，就说明当前保护策略浪费了 cache 空间。

### 3.2 Protected-blocked-eviction count

定义：

- eviction 原本会淘汰某个 protected expert，但因为保护规则没淘汰它，转而淘汰了其他 expert。

记录内容：

- `blocked_eviction_events`
- `fallback_evicted_uid`
- `blocked_protected_uid`

意义：

- 这是“保护机制是否真的改变了替换结果”的直接证据。
- 如果 protection 很少真正挡住 eviction，那 week4 的机制影响就很弱。
- 如果挡住了很多 eviction，但 latency 还是变差，说明被替代淘汰的对象更有价值。

### 3.3 Evicted-then-immediate-reused rate

定义：

- 某 expert 被 eviction 之后，在接下来很短窗口内又被 active 使用。

记录内容：

- `evicted_then_reused_within_n_steps`

意义：

- 这是 replacement 是否“踢错人”的核心指标。
- 如果 week4 让这个指标升高，说明保护策略确实伤害了 cache 决策。

### 3.4 Prefetched-but-evicted-before-use rate

定义：

- 某 expert 被预取进来，但在真正被 active 使用前就被踢掉。

意义：

- 这是 week4 最初想解决的问题。
- 如果 week3 里这个指标本来就不高，那 week4 的收益空间就本来很小。

### 3.5 Per-layer replacement stress

定义：

- 每一层的 eviction 次数、保护命中次数、miss 次数。

意义：

- 有助于判断问题是不是集中在少数层。
- 如果只有某几层 cache 压力大，可以考虑做 layer-specific eviction policy，而不是全局统一保护。

## 4. Week5 最值得做的策略

### 方案 A：分数式 prediction-aware eviction

这是最推荐的主线。

基本思想：

- 不再对预取专家做“绝对保护”。
- 改成给每个 resident expert 一个 eviction score。
- eviction 时踢掉分数最低者。

最小可实现版本建议：

`score = alpha * recency + beta * predicted_reuse + gamma * was_prefetched_recently`

其中：

- `recency`：最近是否被使用，或者距离上次使用的时间。
- `predicted_reuse`：是否出现在下一轮预测集合中。
- `was_prefetched_recently`：最近一两轮是否刚被预取。

这个版本比 week4 更好的地方在于：

- 不是二值保护。
- 可以在“值得保”和“应该淘汰”之间做软权衡。

### 方案 B：只保护“高置信”预取对象

如果你想先做一个过渡版，可以在 week4 的基础上收缩保护范围。

例如只保护：

- 当前轮 top-1 预测 expert
- 或者只保护连续两轮都被预测到的 expert
- 或者只保护历史上 `prefetch->used` 转化率高的 expert

这个版本实现成本更低，但论文说服力不如分数式方案强。

### 方案 C：缩短保护窗口

可以只保护到“下一次 eviction 决策”或“下一 decode step”，而不是一直保护到下轮预取覆盖。

这适合验证“是不是保护时间过长导致副作用”。

如果这个改动就能显著改善 short/mid latency，就说明问题确实主要来自过长保护窗口。

## 5. 推荐的 Week5 实验顺序

### Step 1：先补日志，不改主策略

先在当前 week4 框架上补日志，目的不是提升性能，而是回答：

- protection 到底保护了谁
- 保护之后是否真的被用到
- 保护是否导致别的高价值 expert 被踢掉

这一步是后面写论文时最值钱的证据层。

### Step 2：做一个最小分数式 eviction

建议先不要上复杂学习模型，先做启发式打分：

- `score = recency_score + lambda * predicted_next`

最小实现可以非常简单：

- 在 eviction 候选中，优先淘汰“不在下一轮预测集合中”的 expert。
- 如果都不在预测集合中，再按 LRU 处理。
- 如果都在预测集合中，也按 LRU 处理。

这个版本比 week4 多出来的关键点是：

- 没有“绝对保护”
- 只是把 prediction 当成 tie-breaker 或 bias

### Step 3：只跑小规模 smoke compare

不要一上来就跑完整 `50x3`。

先跑：

- `short/mid/long`
- 每类 `5` 到 `10` 条
- 对比 `week3 gated`、`week4 hard protection`、`week5 score-based`

先看趋势对不对，再决定是否跑全量。

### Step 4：再跑正式对比

如果 smoke 结果显示：

- short/mid 不再明显恶化
- long 至少不退化
- `evicted-then-reused` 指标下降

再上完整 `50x3`。

## 6. 每一步要记录什么

week5 建议强制记录以下内容：

- `token_latency_mean_ms`
- `token_latency_p50_ms`
- `token_latency_p95_ms`
- `cache_hit_rate`
- `load_per_token`
- `eviction_count`
- `evicted_then_reused_within_n_steps`
- `prefetched_but_evicted_before_use`
- `protected_then_used_count`
- `protected_then_never_used_count`
- `blocked_eviction_events`
- 按 layer 统计的 hit/miss/eviction/protection

## 7. 现在的明确建议

当前最稳妥的路线不是继续扩大 week4 的“硬保护”规则，而是：

1. 保留 week4 作为一个完整 checkpoint。
2. 补齐归因日志，把 week4 为什么失败讲清楚。
3. 基于日志结果，进入 week5 的“分数式 prediction-aware eviction”。

如果你后面要做汇报，可以把 week4 定位成：

- 一次必要的中间实验。
- 它验证了“prediction 与 eviction 联动”这个方向值得研究。
- 同时也证明了“二值保护过硬，不足以成为最终方案”。

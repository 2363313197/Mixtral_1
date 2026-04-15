# Week4 Checkpoint

## 1. Week4 做了什么

week4 的目标是基于 week3 的 `prev_active_gated`，继续验证一个最小可实现的 `prediction-aware eviction` 思路。

week3 的改进重点在于：

- 只在部分层启用预取，减少无效 prefetch 干扰。
- 将预取 budget 收紧到更保守的设置，提升 precision，压低 latency 副作用。

在这个基础上，week4 新增的核心机制是：

- 当某一轮预取决定把某些 expert 拉入 cache 后，不再立即把这些 expert 当成普通 cache 项处理。
- 在随后的 eviction 选择里，优先避免把“刚刚被预测并预取进来”的 expert 立刻踢出。
- 当这些 expert 真正被使用，或者进入下一轮新的预取保护集合时，再取消旧保护。

这个版本可以理解为一个“最小版 prediction-aware eviction”：

- 不是完整打分式替换策略。
- 不是 learned replacement policy。
- 只是先验证一个最直接的问题：
  如果我们已经为某些 expert 付出了预取开销，那能不能至少避免它们在真正使用前就被 LRU 很快淘汰。

## 2. 实现范围

本周修改主要集中在以下位置：

- `src/expert_cache.py`
  实现 protected expert 集合，并在 eviction 时尽量跳过这些专家。
- `src/custom_layers.py`
  将 eviction-aware 开关接入 Sparse MoE wrapper，并传递到 prefetch 路径。
- `src/build_model.py`
  在 `PrefetchConfig` 中加入 `eviction_aware` 配置。
- `run_local.py`
  新增 `--prefetch-eviction-aware` 命令行开关。
- `scripts/run_week1_workload.py`
  将 eviction-aware 选项透传到 workload 批量脚本。
- `scripts/run_week4_eviction_aware_workload.sh`
  新增 week4 的批量实验脚本。

这一版的实现特点是：

- 对主推理路径侵入较小。
- 不改 router，不改 active expert 选择逻辑。
- 只改“预取进 cache 之后，cache 如何对待这些候选 expert”。

## 3. 实验配置

week4 与 week3 保持同一组 workload 设置，保证可比性：

- workload：`short / mid / long`
- 每组样本数：`50`
- 重复次数：`3`
- 预测策略：`prev_active`
- 预取层：`7,8,9,12,16,18`
- 预算：`budget=1`
- 新增开关：`--prefetch-eviction-aware`

对比对象包括：

- `none`
- `prev_active`
- `hotk`
- `prev_active_gated`
- `prev_active_evictaware`

## 4. 关键结果

整体平均结果如下：

- `none`：`token_latency_mean_ms=474.62`，`cache_hit_rate=0.5833`，`load_per_token=27.9688`
- `prev_active`：`token_latency_mean_ms=522.77`，`cache_hit_rate=0.5835`，`load_per_token=27.9009`
- `hotk`：`token_latency_mean_ms=635.64`，`cache_hit_rate=0.5926`，`load_per_token=27.3014`
- `prev_active_gated`：`token_latency_mean_ms=480.50`，`cache_hit_rate=0.5840`，`load_per_token=27.8920`
- `prev_active_evictaware`：`token_latency_mean_ms=498.99`，`cache_hit_rate=0.5832`，`load_per_token=27.9597`

按 workload 看：

- `short`：week4 `501.90 ms`，week3 `477.90 ms`，baseline `464.34 ms`
- `mid`：week4 `504.77 ms`，week3 `473.08 ms`，baseline `459.70 ms`
- `long`：week4 `490.30 ms`，week3 `490.51 ms`，baseline `499.81 ms`

可以直接提炼成三点：

- 相比 week3，week4 平均 latency 增加了 `18.49 ms/token`。
- 相比 baseline，week4 仍然慢了 `24.37 ms/token`。
- 只有在 `long` workload 上，week4 与 week3 基本持平，并略好于 baseline。

## 5. 本周结论

week4 的结论不是“机制无效”，而是更准确地说：

- 当前这版“硬保护式 eviction-aware”没有兑现整体性能收益。
- 它在 `short / mid` workload 上带来了更明显的副作用。
- 说明“被预测到”并不等于“值得被强保护”。

更具体地说，week4 说明了一个很重要的系统事实：

- 预测信息可以用于 replacement。
- 但如果 replacement 规则过硬，只靠“保护/不保护”二值决策，反而会破坏 cache 的灵活性。

这对后续论文其实是有帮助的，因为你现在已经有了一个清晰的研究递进：

1. week2 说明“直接预取”会带来命中收益，但时延代价过大。
2. week3 说明“layer gating + 保守预算”能明显缓解副作用。
3. week4 说明“最小版 eviction-aware”方向是合理的，但二值保护策略不够细，仍需更柔和的 prediction-aware replacement。

## 6. 对论文叙事的意义

week4 是一个很有价值的 checkpoint，即使它不是正结果。

它可以支撑论文里的这样一条技术叙事：

- 仅靠预测并不够，还需要预测结果与 cache replacement 的协同设计。
- 但 replacement 设计不能简单做“预测命中就保护”，否则会在短上下文和中等长度请求中引入新的干扰。
- 因此下一步应该从“硬保护”升级到“分数式 prediction-aware eviction”。

这会让你的论文结构更完整，因为你不是拍脑袋提出更复杂的方法，而是已经通过 week4 证明：

- 简单方法试过了。
- 有实现。
- 有完整实验。
- 它为什么不够好，也有证据支撑。

## 7. 建议作为 GitHub checkpoint 保存的内容

建议将以下内容一起保存为 week4 checkpoint：

- week4 代码改动
- `results/week4_summary.md`
- `results/week4_policy_compare.csv`
- `results/week4_vs_baselines_compare.csv`
- `results/week4_layer_compare.csv`
- 本文件 `results/week4_checkpoint.md`
- 下一步归因与实验计划文件

建议的 commit message 可以是：

`week4 minimal prediction-aware eviction checkpoint`

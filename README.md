<p align="center">
  <picture>
    <source media="(max-width: 560px)" srcset="docs/assets/toolwoz-mobile.svg">
    <img src="docs/assets/toolwoz.svg" width="100%" alt="ToolWOZ · Qwen3-0.6B 多轮旅行客服智能体 · SFT 与在线 LoRA-GRPO">
  </picture>
</p>

<p align="center">
  <strong>中文</strong> · <a href="README.en.md">English</a>
  &nbsp; / &nbsp;
  <a href="docs/reproduce.md">复现指南</a> · <a href="src/grpo_three.py">训练代码</a>
</p>

我们在 ToolWOZ 多轮旅行客服任务上，用 SFT 与在线 LoRA-GRPO 训练了一个 **0.6B** 助手。在 450 道官方测试题上：

- **超过官方 8B**：同条件下整题成功率达 **63.11%**，高于官方 Qwen3-8B（**58.22%**），无效调用率不到其 1/5。
- **RL 提升显著**：在线 GRPO 将成功率从 SFT 的 **25.56% 提至 62.44%**（多完成 166 题）。
- **换客户依然稳定**：模拟旅客切换为未参与训练的 LongCat-2.5，成功率仍达 **62.00%**。

## 测评结果

<p align="center">
  <picture>
    <source media="(max-width: 640px)" srcset="docs/assets/results-mobile.svg">
    <img src="docs/assets/results.svg" width="100%" alt="同一组 450 题，原始 Qwen3-0.6B 完成 10 题（2.22%），全参数 SFT 完成 115 题（25.56%），LoRA-GRPO 完成 281 题（62.44%）">
  </picture>
</p>

在线 LoRA-GRPO 比全参数 SFT **多完成 166 题**，平均目标完成率从 51.26% 提至 **78.63%**。

评测使用同一组 450 道官方测试题、Qwen3-8B 模拟旅客与每轮 128 token 上限；全部工具目标达成才计成功。

<details>
<summary><strong>查看各阶段成绩与检查点选择</strong></summary>

| 0.6B 助手 | 成功题数 | 目标完成率 |
| :-- | --: | --: |
| 原始模型 | 10 | 12.74% |
| 全参数 SFT | 115 | 51.26% |
| 原奖励 B95 | 235 | 71.81% |
| 严格版 B100 | 254 | 74.31% |
| 整题权重 40% B151 | 244 | 73.15% |
| 纠错版 B151 | 256 | 75.33% |
| 纠错版 B191 | 263 | 76.33% |
| **纠错版 B247** | **281** | **78.63%** |

B247 表示第 247 个训练批次。目标完成率先按每题达成的目标占比计算，再对所有题取平均。测试题取自 ToolWOZ 官方测试集，按 ID 排序取前 450 题。

初轮实验根据 64 道固定验证题选出整题权重 40% 的 B151。后续纠错版的 B247 和 B263 都在验证集完成 49 题，目标完成率均为 87.63%，其中 B247 的平均输出更短。后续评测沿用同一组 450 题。

全参数 SFT 的 3,231 次工具调用中有 182 次无效，纠错版 B247 的 2,956 次调用中有 107 次无效。

[完整成绩与配对统计](results/benchmark.json) · [各阶段对照图](results/benchmark.png) · [评测代码](src/blind.py)

</details>

## 对比官方 Qwen3-8B 与跨客户评测

<p align="center">
  <picture>
    <source media="(max-width: 640px)" srcset="docs/assets/compare-mobile.svg">
    <img src="docs/assets/compare.svg" width="100%" alt="450 道官方测试题对比：256 token 上限下 Qwen3-0.6B LoRA-GRPO 达到 63.11%，LongCat-2.5 客户下达到 62.00%，均高于官方 Qwen3-8B（58.22%）；官方 Qwen3-0.6B（128 token 上限）为 2.22%">
  </picture>
</p>

- **对比官方 8B（256 token/轮）**：0.6B 多完成 **22 题**，输出更短（447 vs 575 tok），显存仅 **2.54 vs 17.68 GiB**。
- **换用 LongCat-2.5 旅客**：仍完成 **279/450 题（62.00%）**，面对旅客临时改时间也能顺利完成预订（如 `MUL0370`）。

[跨客户案例](docs/cross-customer-analysis.zh-CN.md) · [450 题逐题结果](results/cross-customer.json) · [输出上限对照](results/output-limit.png)

<details>
<summary><strong>查看 256 token 续训分支对比与评测配置</strong></summary>

| 助手 | 成功题数 | 目标完成率 |
| :-- | --: | --: |
| 原版 Qwen3-8B | 262 | 73.17% |
| 纠错版 B247 | **284** | 79.04% |
| 纠错版 B303 | **284** | 78.61% |
| 整题权重 40% B247 | 278 | 78.63% |
| 整题权重 40% B303 | 281 | **79.56%** |
| 纠错版 B247，LongCat 客户 | 279 | 77.17% |

两条 0.6B 分支都从 B135 续训。整题权重 40% 的分支用 60% 目标完成率和 40% 整题成功计算对话奖励，沿用严格版的动作处罚。该分支在 B303 平均每题输出 419.4 个 token，2,707 次工具调用中有 53 次无效，无效调用率为 **1.96%**。

前五行由 Qwen3-8B 模拟旅客，客户单次输出上限为 256 个 token，使用 3 个助手进程。最后一行使用 LongCat-2.5，客户上限为 1,024 个 token（含推理），使用 2 个助手进程。图中 `Official Qwen3-0.6B*` 仅测了 128 token 单轮上限（135 题触及截断）。

[分支对照图](results/benchmark-256.zh-CN.png) · [完整统计与耗时](results/reward-continuation.json) · [输出上限与批量配置](results/output-limit.json)

</details>

## 从找民宿到订车票

验证题 `PMUL4870` 要求先查免费停车的中档民宿，再订三张周二早 9:45 前到诺里奇的火车票。

<p align="center">
  <picture>
    <source media="(max-width: 640px)" srcset="docs/assets/itinerary-mobile.svg">
    <img src="docs/assets/itinerary.svg" width="100%" alt="验证题 PMUL4870 的三个工具目标依次为查询住宿、查询车次和预订车票">
  </picture>
</p>

- **改进前**：只看目标完成率的对照组，用相同参数连查 8 次民宿直到触顶，仅完成 1/3 目标。
- **改进后**：加入整题奖励与重复调用惩罚，查一次民宿便衔接查车次、订票，完成 **全部 3 个目标**。

同起点（B24）训练 312 题的 A/B 对照中，64 题验证成功数从 **30 题提至 36 题**，重复调用占比从 **41.6% 降至 14.3%**。

## 训练方法

1. **示范打底（全参 SFT）**：630 个防泄漏筛查后的 JOSH 示范场景，在真实 ToolWOZ 环境中重放并只对助手输出算损失。
2. **在线交互（LoRA-GRPO）**：1 张 V100 运行 Qwen3-8B 模拟旅客，3 张训练助手；每批 8 题 × 4 段对话，只更新 `q_proj` / `v_proj` 的 LoRA（`r=16`）。
3. **动作级纠错奖励**：终局按 80% 目标完成率 + 20% 整题成功打分，组内标准化后对无插话的重复调用和拒后原样重发单独扣分，对经工具验证的有效修正给额外奖励。

[示范](src/demonstrations.py) · [采样](src/rollout.py) · [奖励](src/rewards.py) · [纠错](src/repair_reward.py) · [GRPO 损失](src/objective.py)

## 训练曲线

在固定 64 道验证题上，整题成功数从 SFT 的 **24 题**稳步升至 B247 的 **49 题（平均目标完成率 87.63%）**。

<details>
<summary><strong>查看固定验证集与在线采样曲线</strong></summary>

![固定 64 题的整题成功数、平均目标完成率和助手输出长度](results/training-validation.zh-CN.png)

每批采样 32 段对话。下图展示最近 5 批的滑动平均，每次切换奖励时重新计算。

![训练采样的成功率、目标完成率、输出长度、重复调用、策略熵和 KL](results/training-rollouts.zh-CN.png)

</details>

[曲线数据](results/training-curves.json) · [绘图代码](scripts/plot_training_curves_zh.py)

## 复现

按[复现指南](docs/reproduce.md)准备上游数据和模型权重，依次运行数据筛查、SFT、模拟旅客服务、在线 GRPO 和评测。

[数据筛查](src/leakage.py) · [配置](configs/online.json) · [SFT 入口](src/sft.py) · [GRPO 入口](src/grpo_three.py) · [逐题分析](src/analyze_final_benchmark.py)

数据与工具环境来自 [ToolWOZ 官方仓库](https://github.com/asappresearch/josh-llm-simulation-training) 和论文 [Sparse Rewards Can Self-Train Dialogue Agents](https://aclanthology.org/2025.findings-acl.1302/)。

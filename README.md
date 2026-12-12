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

**查到车次后，助手该追问乘车人数，还是直接订票？** 我们在 ToolWOZ 上训练 Qwen3-0.6B 旅行助手。它先从多轮对话示范中学习调用工具，再与模拟旅客在线交流，根据新消息和工具返回的结果决定下一步行动。

## 测评结果

<p align="center">
  <picture>
    <source media="(max-width: 640px)" srcset="docs/assets/results-mobile.svg">
    <img src="docs/assets/results.svg" width="100%" alt="同一组 450 题，原始 Qwen3-0.6B 完成 10 题（2.22%），全参数 SFT 完成 115 题（25.56%），LoRA-GRPO 完成 281 题（62.44%）">
  </picture>
</p>

从全参数 SFT 到在线 LoRA-GRPO，助手**多完成了 166 题**，整题成功率从 **25.56% 提至 62.44%**。三组使用相同的 450 道测试题，由 Qwen3-8B 模拟旅客，助手每次最多输出 128 个 token。一道题的工具目标全部达成才算成功。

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

## 从找民宿到订车票

验证题 `PMUL4870` 中，旅客要找能免费停车的中档民宿，还要订三张剑桥到诺里奇的火车票，周二上午 9:45 前到达。

<p align="center">
  <picture>
    <source media="(max-width: 640px)" srcset="docs/assets/itinerary-mobile.svg">
    <img src="docs/assets/itinerary.svg" width="100%" alt="验证题 PMUL4870 的三个工具目标依次为查询住宿、查询车次和预订车票">
  </picture>
</p>

助手查了一次住宿，回复旅客后接着查车次、订票，完成了**全部 3 个工具目标**。模型怎么学会在合适的时候转向下一个任务？

两组实验从第 24 批的同一份权重出发，分别重置优化器，按相同顺序训练 312 道题。对照组只看目标完成率。另一组额外奖励整题成功，并惩罚重复调用。如果助手连续两次调用同一工具，参数和结果都相同，期间旅客也没有插话，就计为重复。

在第 63 批的 64 道固定验证题上，加入两项改动后，成功数从 **30 题增至 36 题**，重复调用占比从 **41.6% 降至 14.3%**。

## 训练方法

1. **从示范中学会调用工具**　筛选 630 个公开 JOSH 示范场景，在 ToolWOZ 环境中重放工具调用。全参数 SFT 只对助手回复、工具调用和结束符计算损失，用另外 48 条示范选择训练轮次。
2. **每题采样四段对话**　用一张 V100 运行 Qwen3-8B 模拟旅客，另外三张训练助手。每批 8 道题，GRPO 比较同一题下四段对话的得分，只更新助手的 LoRA 参数。
3. **奖励有效纠错**　纠错版将目标完成率和整题成功按 80% 与 20% 加权，在同题组内标准化后，再调整具体动作的优势值。工具拒绝请求后，原样重发会受罚，保留旅客要求并经工具验证有效的修正会获得额外奖励。

[示范](src/demonstrations.py) · [采样](src/rollout.py) · [奖励](src/rewards.py) · [纠错](src/repair_reward.py) · [GRPO 损失](src/objective.py)

## 同题对照与跨客户评测

**和 8B 助手做同一组题，表现如何？** 由 Qwen3-8B 模拟旅客，两位助手的单次输出上限均为 256 个 token，上下文均为 4,096 个 token。0.6B 纠错版 B247 完成 **284/450 题（63.11%）**，原版 Qwen3-8B 助手完成 **262/450 题（58.22%）**。这次对照中，0.6B 多完成 22 题，每题平均输出 447 个 token，8B 为 575 个。

**换一位模拟旅客呢？** 保持 0.6B 助手和工具环境不变，改用 LongCat-2.5 模拟旅客，助手完成 **279/450 题（62.00%）**。例如在 `MUL0370` 中，旅客在首选时间无法预订后给出备选时间，助手按新时间提交，完成了这道题的全部工具目标。

[跨客户案例](docs/cross-customer-analysis.zh-CN.md) · [450 题逐题结果](results/cross-customer.json) · [输出上限对照](results/output-limit.png)

<details>
<summary><strong>查看 256 token 续训奖励对比与评测配置</strong></summary>

| 助手 | 成功题数 | 目标完成率 |
| :-- | --: | --: |
| 原版 Qwen3-8B | 262 | 73.17% |
| 纠错版 B247 | **284** | 79.04% |
| 纠错版 B303 | **284** | 78.61% |
| 整题权重 40% B247 | 278 | 78.63% |
| 整题权重 40% B303 | 281 | **79.56%** |
| 纠错版 B247，LongCat 客户 | 279 | 77.17% |

两条 0.6B 分支都从 B135 续训。整题权重 40% 的分支用 60% 目标完成率和 40% 整题成功计算对话奖励，沿用严格版的动作处罚。该分支在 B303 平均每题输出 419.4 个 token，2,707 次工具调用中有 53 次无效，无效调用率为 **1.96%**。

前五行由 Qwen3-8B 模拟旅客，客户单次输出上限为 256 个 token，使用 3 个助手进程。最后一行使用 LongCat-2.5，客户上限为 1,024 个 token（含推理），使用 2 个助手进程。每题输出长度统计整段对话中助手生成的 token。

[分支对照图](results/benchmark-256.zh-CN.png) · [完整统计与耗时](results/reward-continuation.json) · [输出上限与批量配置](results/output-limit.json)

</details>

## 训练曲线

在同一组 64 道验证题上，SFT 起点完成 24 题。两条奖励分支在 B247 都完成了 **49 题**。

<details>
<summary><strong>查看固定验证集与在线采样曲线</strong></summary>

![固定 64 题的整题成功数、平均目标完成率和助手输出长度](results/training-validation.zh-CN.png)

每批采样 32 段对话。下图展示最近 5 批的滑动平均，每次切换奖励时重新计算。

![训练采样的成功率、目标完成率、输出长度、重复调用、策略熵和 KL](results/training-rollouts.zh-CN.png)

</details>

[曲线数据](results/training-curves.json) · [绘图代码](scripts/plot_training_curves_zh.py)

## 复现

按[复现指南](docs/reproduce.md)准备上游数据和模型权重，依次运行数据筛查、SFT、模拟旅客服务、在线 GRPO 和评测。仓库提供从头训练所需的代码、配置和评测统计，复测历史检查点需另行准备对应权重。

[数据筛查](src/leakage.py) · [配置](configs/online.json) · [SFT 入口](src/sft.py) · [GRPO 入口](src/grpo_three.py) · [逐题分析](src/analyze_final_benchmark.py)

数据与工具环境来自 [ToolWOZ 官方仓库](https://github.com/asappresearch/josh-llm-simulation-training) 和论文 [Sparse Rewards Can Self-Train Dialogue Agents](https://aclanthology.org/2025.findings-acl.1302/)。

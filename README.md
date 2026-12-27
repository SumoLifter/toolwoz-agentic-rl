<p align="center">
  <picture>
    <source media="(max-width: 560px)" srcset="docs/assets/toolwoz-mobile.svg">
    <img src="docs/assets/toolwoz.svg" width="100%" alt="ToolWOZ · Qwen3-0.6B 多轮旅行客服智能体 · SFT 与在线 LoRA-GRPO">
  </picture>
</p>

<p align="center">
  <strong>中文</strong> · <a href="README.en.md">English</a>
  &nbsp; / &nbsp;
  <a href="docs/reproduce.md">复现指南</a> · <a href="src/grpo_three.py">训练代码</a> · <a href="results/benchmark.json">评测数据</a>
</p>

在 ToolWOZ 多轮旅行客服任务上，我们对 **Qwen3-0.6B** 完成全参 SFT 与在线多轮 **LoRA-GRPO**（450 道官方测试题）：

- **反超官方 8B**：整题成功率 **63.11%**，比同条件官方 Qwen3-8B（58.22%）**多完成 22 题**，无效调用率不到其 1/5，显存仅 **2.54 vs 17.68 GiB**。
- **大幅消除死循环**：在线 GRPO 将 128 tok 上限成功率从 SFT 的 **25.56% 提至 62.44%**（+166 题），死循环失败由 **221 降至 29 题**。
- **跨未见旅客稳定**：换用未参与训练的 **LongCat-2.5** 模拟旅客，成功率仍达 **62.00%**（279/450）。

## 核心评测结果

<p align="center">
  <picture>
    <source media="(max-width: 640px)" srcset="docs/assets/results-mobile.svg">
    <img src="docs/assets/results.svg" width="100%" alt="450 题整题成功率：原始 0.6B 2.22%，全参 SFT 25.56%，LoRA-GRPO 62.44%">
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(max-width: 640px)" srcset="docs/assets/compare-mobile.svg">
    <img src="docs/assets/compare.svg" width="100%" alt="256 tok 上限对比：0.6B LoRA-GRPO 63.11%、LongCat-2.5 旅客 62.00%，均高于官方 Qwen3-8B（58.22%）">
  </picture>
</p>

[跨客户案例](docs/cross-customer-analysis.zh-CN.md) · [450 题逐题结果](results/cross-customer.json) · [输出上限对照](results/output-limit.png)

## 死循环根因与单步负优势

<p align="center">
  <picture>
    <source media="(max-width: 640px)" srcset="docs/assets/loop-fix-zh-mobile.svg">
    <img src="docs/assets/loop-fix-zh.svg" width="100%" alt="标准 GRPO 中 27.3% 的重复调用获得正优势；改为出错步骤单步负优势后，64 题 A/B 重复调用由 195 降至 56，450 题死循环由 221 降至 29，留出验证通过数升至 49/64。">
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(max-width: 640px)" srcset="docs/assets/itinerary-mobile.svg">
    <img src="docs/assets/itinerary.svg" width="100%" alt="验证题 PMUL4870 的三个工具目标：查询住宿、查询车次、预订车票">
  </picture>
</p>

仅按整段得分更新时，27.3% 的重复调用会随高分对话搭便车获正优势；对重复与报错步骤单独覆写为负优势、并给有效纠错设奖励上限后，模型不再反复查库（如 `PMUL4870` 从连查 8 次民宿转为一气完成查房、查车次与订票）。

## 明细、曲线与复现

<details>
<summary><strong>查看检查点明细表、64 题验证曲线与训练入口</strong></summary>

| 评测条件与模型 | 成功题数（/450） | 目标完成率 |
| :--- | ---: | ---: |
| 128 tok · 原始 0.6B / 全参 SFT / LoRA-GRPO（B247） | 10 / 115 / **281** | 12.74% / 51.26% / **78.63%** |
| 256 tok · 官方 Qwen3-8B / LoRA-GRPO（B247） | 262 / **284** | 73.17% / **79.04%** |
| 256 tok · LoRA-GRPO + LongCat-2.5 旅客 | 279 | 77.17% |

![固定 64 题验证集曲线](results/training-validation.zh-CN.png)

![在线采样训练动态](results/training-rollouts.zh-CN.png)

- **流程**：630 条防泄漏筛查 JOSH 对话全参 SFT → 1 卡 Qwen3-8B 旅客 + 3 卡在线 LoRA-GRPO（`q_proj/v_proj`, `r=16`）。
- **入口**：[复现指南](docs/reproduce.md) · [配置](configs/online.json) · [SFT](src/sft.py) · [GRPO](src/grpo_three.py) · [奖励与纠错](src/repair_reward.py) · [评测](src/blind.py) · [曲线数据](results/training-curves.json)

</details>

数据与工具环境来自 [ToolWOZ 官方仓库](https://github.com/asappresearch/josh-llm-simulation-training) 与论文 [Sparse Rewards Can Self-Train Dialogue Agents](https://aclanthology.org/2025.findings-acl.1302/)。

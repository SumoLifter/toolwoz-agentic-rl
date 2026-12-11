# ToolWOZ Agentic RL

[简体中文](README.md) · [Reproduction guide](docs/reproduce.md) · [Evaluation](#evaluation) · [Training](#training)

We train a **Qwen3-0.6B** travel assistant on ToolWOZ. The assistant decides whether to ask a question, search, book, or reply after each customer message or tool response. We first apply full-parameter SFT on public multi-turn demonstrations, then train with online LoRA-GRPO using a simulated customer and tool feedback.

- **Training gain.** On the same 450 tasks with a Qwen3-8B customer and a 128-token action cap, success went from **2.22%** for the original model to **25.56%** after SFT and **62.44%** after GRPO.
- **8B comparison.** At a 256-token action cap, the trained 0.6B repair checkpoint at batch 247 solved **284/450** and the official Qwen3-8B assistant solved **262/450**.
- **Customer transfer.** The same 0.6B checkpoint solved **279/450 (62.00%)** with a LongCat-2.5 customer.

## Evaluation

All results use the same 450 official ToolWOZ test tasks. A task succeeds when every tool goal matches. Mean goal completion averages the fraction of matched goals across tasks. Assistant output length sums generated tokens across each dialogue.

### Training gain under one protocol

The customer is Qwen3-8B and each assistant action is capped at 128 tokens.

| Assistant or checkpoint | Tasks solved | Mean goal completion | Invalid / all calls |
| --- | ---: | ---: | ---: |
| Official Qwen3-0.6B | 10/450 (2.22%) | 12.74% | 551/1,476 |
| Full-parameter SFT | 115/450 (25.56%) | 51.26% | 182/3,231 |
| **LoRA-GRPO · Repair B247** | 281/450 (62.44%) | 78.63% | 107/2,956 |

<details>
<summary>Earlier checkpoints and 128-token results</summary>

| Assistant or checkpoint | Tasks solved | Mean goal completion | Invalid / all calls |
| --- | ---: | ---: | ---: |
| Original reward · B95 | 235/450 (52.22%) | 71.81% | 229/2,936 |
| Strict penalties · B100 | 254/450 (56.44%) | 74.31% | 174/2,741 |
| Repair · B151 | 256/450 (56.89%) | 75.33% | 136/2,817 |
| 40% whole-task reward · B151 | 244/450 (54.22%) | 73.15% | 118/2,843 |
| Repair · B191 | 263/450 (58.44%) | 76.33% | 119/2,700 |

![Task success and goal completion at 128 tokens](results/benchmark.png)

The initial development-selected checkpoint was the 40% whole-task branch at B151. The later repair branch reached 49/64 on development at B247, with 87.63% mean goal completion. B263 tied on both metrics, and B247 produced shorter responses on development. On the 450 test tasks, repair B247 gained 59 and lost 34 relative to repair B151, and gained 52 and lost 34 relative to repair B191. [Full 128-token results](results/benchmark.json)

</details>

### Reward continuation

The assistant has a 256-token action cap and a 4,096-token context. The customer is listed per row. Times include policy loading, interaction and result writing.

| Assistant or checkpoint | Simulated customer | Tasks solved | Mean goal completion | Mean output tokens | Invalid / all calls | Time (min) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **20% repair · B247** | Qwen3-8B | 284/450 (63.11%) | 79.04% | 447.3 | 96/2,891 (3.32%) | 57.0 |
| **20% repair · B247** | LongCat-2.5 | 279/450 (62.00%) | 77.17% | 507.1 | 74/3,030 (2.44%) | 149.1 |
| 20% repair · B303 | Qwen3-8B | 284/450 (63.11%) | 78.61% | 451.2 | 91/2,971 (3.06%) | 58.2 |
| 40% whole-task reward · B247 | Qwen3-8B | 278/450 (61.78%) | 78.63% | 420.3 | 75/2,623 (2.86%) | 54.9 |
| 40% whole-task reward · B303 | Qwen3-8B | 281/450 (62.44%) | 79.56% | 419.4 | 53/2,707 (1.96%) | 58.4 |
| Official Qwen3-8B | Qwen3-8B | 262/450 (58.22%) | 73.17% | 575.1 | 472/2,640 (17.88%) | 85.4 |

- **Repair continuation.** B247 and B303 both solved 284 tasks. B303 gained and lost 37 tasks each relative to B247.
- **40% whole-task reward.** Success rose from 278 at B247 to 281 at B303. B303 averaged 419.4 assistant tokens per task and a 1.96% invalid-call rate. This branch used strict action penalties.
- **Customer transfer.** The same repair B247 solved 284 tasks with Qwen3-8B and 279 with LongCat-2.5. Switching customers gained 88 tasks and lost 93. The traces show cases where different wording changed search arguments and cases where repeated searches left later goals unfinished. [Paired trace analysis (Chinese)](docs/cross-customer-analysis.zh-CN.md) · [Per-task outcomes](results/cross-customer.json)

[256-token aggregate results and paired counts](results/reward-continuation.json)

<details>
<summary>128- versus 256-token output limit</summary>

The official 8B assistant improved from 232/450 to 262/450, while output-limit endings fell from 132 to zero. Repair B247 improved from 281/450 to 284/450, and output-limit endings fell from one to zero. [Full results, timing and batching settings](results/output-limit.json)

![Success and truncation at both output limits](results/output-limit.png)

</details>

## Training

| Stage | Data and training |
| --- | --- |
| Full-parameter SFT | Replay tool calls from 630 screened public JOSH demonstrations. Each example is a complete dialogue, with loss on assistant replies, tool calls and end tokens. Select the epoch on 48 separate demonstrations. |
| Online LoRA-GRPO | Three V100s update the assistant and one serves the Qwen3-8B customer. Each batch contains eight tasks and four dialogues per task. Group-relative advantages update assistant output. |
| Development and test | Screen training data for leakage. Select checkpoints on 64 fixed development tasks and report performance on the 450 test tasks. |

**Reward.** Score each finished dialogue by tool-goal completion and whole-task success. The repair branch uses 80% goal completion and 20% whole-task success, with action-level feedback that distinguishes repeating a rejected call from a tool-verified repair. The 40% branch uses 60% goal completion and 40% whole-task success with the strict action penalties. [Demonstrations](src/demonstrations.py) · [Rollouts](src/rollout.py) · [Rewards](src/rewards.py) · [GRPO loss](src/objective.py)

### Reward iterations

1. **Repeated tool calls.** Both arms started from the same B24 weights with the same task order and reset optimizers. Adding a whole-task reward and a penalty for adjacent duplicate calls raised B63 development success from 30/64 to 36/64 and reduced the repeat rate from 41.6% to 14.3%.
2. **Invalid calls and repairs.** Penalizing invalid calls alone reduced training invalid calls from 736 to 666. Development still had eight invalid calls and whole-task success fell from 43 to 40. Later reward variants covered stalled searches, repeated booking failures, and successful repairs after rejection.

## Training curves

The development curves start at the SFT checkpoint and use the same 64 tasks throughout. Both reward branches resume from B135. They each solve **49/64** at B247 and **46/64** at B303.

[Fixed development curves (Chinese)](results/training-validation.zh-CN.png) · [GRPO rollout diagnostics (Chinese)](results/training-rollouts.zh-CN.png) · [Curve data](results/training-curves.json)

## Reproduce

The [reproduction guide](docs/reproduce.md) lists the pinned upstream revision, data checks, SFT, customer serving, GRPO and evaluation commands. This repository provides the code, configuration and evaluation data. Retrieve original data and model weights upstream and supply historical branch checkpoints separately.

The data and tool environment come from the [official ToolWOZ repository](https://github.com/asappresearch/josh-llm-simulation-training) and [Sparse Rewards Can Self-Train Dialogue Agents](https://aclanthology.org/2025.findings-acl.1302/).

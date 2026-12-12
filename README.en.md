<p align="center">
  <picture>
    <source media="(max-width: 560px)" srcset="docs/assets/toolwoz-mobile.svg">
    <img src="docs/assets/toolwoz.svg" width="100%" alt="ToolWOZ · Qwen3-0.6B travel assistant · SFT and online LoRA-GRPO">
  </picture>
</p>

<p align="center">
  <a href="README.md">中文</a> · <strong>English</strong>
  &nbsp; / &nbsp;
  <a href="docs/reproduce.md">Guide</a> · <a href="src/grpo_three.py">Training</a>
</p>

**Ask for the passenger count or book the tickets?** We train Qwen3-0.6B on ToolWOZ to make that choice across multiple turns. The assistant learns from demonstrations, then interacts with a simulated traveler and uses tool results to decide what to do next.

## Evaluation

<p align="center">
  <picture>
    <source media="(max-width: 640px)" srcset="docs/assets/results-mobile.svg">
    <img src="docs/assets/results.svg" width="100%" alt="On the same 450 tasks, Qwen3-0.6B solved 10 (2.22%), full SFT solved 115 (25.56%) and LoRA-GRPO solved 281 (62.44%).">
  </picture>
</p>

After online LoRA-GRPO, the assistant solved **166 more tasks** than after full-parameter SFT. Task success rose **from 25.56% to 62.44%**. All three runs used the same 450 tasks, a Qwen3-8B customer and a 128-token limit per assistant action. Success requires matching every tool goal in a task.

<details>
<summary><strong>Results by checkpoint and selection procedure</strong></summary>

| 0.6B stage | Solved | Goals |
| :-- | --: | --: |
| Original | 10 | 12.74% |
| Full SFT | 115 | 51.26% |
| Original reward B95 | 235 | 71.81% |
| Strict B100 | 254 | 74.31% |
| 40% task reward B151 | 244 | 73.15% |
| Repair B151 | 256 | 75.33% |
| Repair B191 | 263 | 76.33% |
| **Repair B247** | **281** | **78.63%** |

B247 denotes training batch 247. The Goals column shows the mean fraction of goals matched per task. We sorted the official ToolWOZ test split by ID and used the first 450 tasks.

The initial run selected B151 from the 40% task reward branch on 64 fixed development tasks. In later training, repair B247 and B263 both solved 49 development tasks with 87.63% mean goal completion. B247 produced shorter responses on average. Subsequent evaluations reused the same 450 test tasks.

Invalid tool calls fell from 182 out of 3,231 after SFT to 107 out of 2,956 at repair B247.

[Results and paired counts](results/benchmark.json) · [Checkpoint chart](results/benchmark.png) · [Evaluator](src/blind.py)

</details>

## One trip, three tools

In development task `PMUL4870`, the traveler wants a moderately priced guesthouse with free parking and three train tickets from Cambridge to Norwich, arriving by 9:45 am on Tuesday.

<p align="center">
  <picture>
    <source media="(max-width: 640px)" srcset="docs/assets/itinerary-mobile.svg">
    <img src="docs/assets/itinerary.svg" width="100%" alt="The three tool goals in PMUL4870 are to find accommodation, look up a train and book tickets.">
  </picture>
</p>

The assistant searched for accommodation once, replied to the traveler, then found a train and booked tickets. It met **all three tool goals**. How can we teach it when to move on to the next request?

We started two runs from the same B24 weights, reset both optimizers and trained on 312 tasks in the same order. The control used goal completion alone. The second run added a reward for solving the entire task and penalized consecutive calls to the same tool with identical arguments and results when no customer message intervened.

At B63, the second run solved **36 of 64** fixed development tasks, up from **30** in the control. The share of repeated calls fell **from 41.6% to 14.3%**.

## Training

1. **Learn tool use from demonstrations.** We selected 630 scenarios from public JOSH demonstrations and replayed tool calls in ToolWOZ. Full-parameter SFT applied loss only to assistant replies, tool calls and end tokens. We selected the epoch on 48 separate demonstrations.
2. **Sample four dialogues per task.** One V100 served the Qwen3-8B customer and three trained the assistant. Each batch contained eight tasks. GRPO compared the four dialogues for each task and updated only the assistant’s LoRA parameters.
3. **Reward verified repairs.** The repair branch weighted goal completion at 80% and whole-task success at 20%. After normalizing scores within each group, we adjusted the advantage of individual actions. Repeating a rejected request incurred a penalty. A correction that preserved the traveler’s constraints and made verifiable progress earned a bonus.

[Demonstrations](src/demonstrations.py) · [Rollouts](src/rollout.py) · [Rewards](src/rewards.py) · [Repairs](src/repair_reward.py) · [GRPO loss](src/objective.py)

## Comparing assistants and customers

**How does the trained assistant compare with Qwen3-8B?** We gave both assistants a 256-token action limit, a 4,096-token context and the same Qwen3-8B customer model. The trained 0.6B repair checkpoint at B247 solved **284/450 tasks (63.11%)** and the original Qwen3-8B assistant solved **262/450 (58.22%)**. In this run, the smaller model solved 22 more tasks and averaged 447 output tokens per dialogue, compared with 575 for the 8B assistant.

**What happens with a different customer?** We kept the same 0.6B assistant and tools and used LongCat-2.5 as the customer. The assistant solved **279/450 tasks (62.00%)**. In `MUL0370`, the traveler suggested a second time when the first choice was unavailable. The assistant used that time to book and met every tool goal.

[Case studies in Chinese](docs/cross-customer-analysis.zh-CN.md) · [All 450 paired outcomes](results/cross-customer.json) · [Output limits](results/output-limit.png)

<details>
<summary><strong>Reward branches and evaluation settings at 256 tokens</strong></summary>

| Assistant | Solved | Goals |
| :-- | --: | --: |
| Original Qwen3-8B | 262 | 73.17% |
| Repair B247 | **284** | 79.04% |
| Repair B303 | **284** | 78.61% |
| 40% task reward B247 | 278 | 78.63% |
| 40% task reward B303 | 281 | **79.56%** |
| Repair B247 with LongCat | 279 | 77.17% |

Both 0.6B branches resumed from B135. The 40% branch combined 60% goal completion with 40% whole-task success and retained the strict action penalties. At B303 it averaged 419.4 output tokens per task and made 53 invalid calls out of 2,707 **(1.96%)**.

The first five runs used a Qwen3-8B customer with a 256-token limit and three assistant workers. The last used LongCat-2.5 with a 1,024-token customer limit including reasoning and two assistant workers. Output length counts all assistant tokens generated in a dialogue.

[Branch comparison in Chinese](results/benchmark-256.zh-CN.png) · [Full results and timing](results/reward-continuation.json) · [Output limits and batching](results/output-limit.json)

</details>

## Training curves

The SFT checkpoint solved 24 of the 64 fixed development tasks. Both reward branches solved **49 tasks** at B247.

<details>
<summary><strong>Development and rollout curves with Chinese labels</strong></summary>

![Task success, mean goal completion and assistant output length on the 64 development tasks](results/training-validation.zh-CN.png)

Each batch contains 32 dialogues. The plots below show five-batch moving averages, reset at each reward change.

![Rollout success, goal completion, output length, repeated calls, policy entropy and KL](results/training-rollouts.zh-CN.png)

</details>

[Curve data](results/training-curves.json) · [Plotting code](scripts/plot_training_curves_zh.py)

## Reproduce

The [reproduction guide](docs/reproduce.md) covers upstream data and weights, screening, SFT, customer serving, online GRPO and evaluation. The repository provides code, configuration and evaluation statistics for a fresh run. Evaluating a historical checkpoint requires its weights separately.

[Data screening](src/leakage.py) · [Configuration](configs/online.json) · [SFT](src/sft.py) · [GRPO](src/grpo_three.py) · [Paired analysis](src/analyze_final_benchmark.py)

The data and tool environment come from the [official ToolWOZ repository](https://github.com/asappresearch/josh-llm-simulation-training) and [Sparse Rewards Can Self-Train Dialogue Agents](https://aclanthology.org/2025.findings-acl.1302/).

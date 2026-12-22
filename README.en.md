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

We train a **0.6B** multi-turn travel assistant on ToolWOZ with full-parameter SFT and online LoRA-GRPO. On the 450 official test tasks:

- **Outperforms official 8B**: reaches **63.11%** whole-task success under matched settings, ahead of official Qwen3-8B (**58.22%**) with less than 1/5 the invalid calls.
- **Large RL gain**: online GRPO lifts task success from **25.56% (SFT) to 62.44%** (+166 tasks solved).
- **Generalizes across customers**: switching to an unseen LongCat-2.5 customer simulator still achieves **62.00%**.

## Evaluation

<p align="center">
  <picture>
    <source media="(max-width: 640px)" srcset="docs/assets/results-mobile.svg">
    <img src="docs/assets/results.svg" width="100%" alt="On the same 450 tasks, Qwen3-0.6B solved 10 (2.22%), full SFT solved 115 (25.56%) and LoRA-GRPO solved 281 (62.44%).">
  </picture>
</p>

Online LoRA-GRPO solved **166 more tasks** than full-parameter SFT, lifting mean goal completion from 51.26% to **78.63%**.

All three runs used the same 450 official test tasks, a Qwen3-8B customer and a 128-token action cap; success requires matching every tool goal.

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

## Comparing Assistants and Customers

<p align="center">
  <picture>
    <source media="(max-width: 640px)" srcset="docs/assets/compare-mobile.svg">
    <img src="docs/assets/compare.svg" width="100%" alt="ToolWOZ 450-task comparison: at 256 tokens per turn, Qwen3-0.6B LoRA-GRPO reaches 63.11% (62.00% with LongCat-2.5 customer) vs. 58.22% for Official Qwen3-8B; Official Qwen3-0.6B at 128 tokens per turn is 2.22%.">
  </picture>
</p>

- **vs. Official Qwen3-8B (256 tok/turn)**: 0.6B solved **22 more tasks**, generated shorter replies (447 vs. 575 tok) and used **2.54 vs. 17.68 GiB** peak GPU memory.
- **With LongCat-2.5 customer**: still solved **279/450 tasks (62.00%)**, adapting cleanly when the traveler changed plans mid-dialogue (e.g., `MUL0370`).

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

The first five runs used a Qwen3-8B customer with a 256-token limit and three assistant workers. The last used LongCat-2.5 with a 1,024-token customer limit including reasoning and two assistant workers. In the chart above, `Official Qwen3-0.6B*` was evaluated at a 128-token per-turn cap (135/450 tasks hit the output limit).

[Branch comparison in Chinese](results/benchmark-256.zh-CN.png) · [Full results and timing](results/reward-continuation.json) · [Output limits and batching](results/output-limit.json)

</details>

## One trip, three tools

In development task `PMUL4870`, the traveler wants a moderately priced guesthouse with free parking and three train tickets from Cambridge to Norwich, arriving by 9:45 am on Tuesday.

<p align="center">
  <picture>
    <source media="(max-width: 640px)" srcset="docs/assets/itinerary-mobile.svg">
    <img src="docs/assets/itinerary.svg" width="100%" alt="The three tool goals in PMUL4870 are to find accommodation, look up a train and book tickets.">
  </picture>
</p>

- **Before**: the control policy trained on goal completion alone repeated the same hotel search 8 times until hitting the loop cap, meeting only 1 of 3 goals.
- **After**: adding whole-task reward and repeated-call penalties taught it to search once, then find and book the train—meeting **all 3 goals**.

In a same-start (B24), 312-task A/B run, fixed 64-task development success rose from **30 to 36 tasks**, and repeated tool calls dropped from **41.6% to 14.3%**.

## Training

1. **Full-parameter SFT**: replay 630 leakage-screened public JOSH demonstrations in ToolWOZ, computing loss only on assistant replies, tool calls and end tokens.
2. **Online LoRA-GRPO**: serve the Qwen3-8B customer on one V100 and train on three; sample 8 tasks × 4 dialogues per batch and update only `q_proj` / `v_proj` LoRA (`r=16`).
3. **Action-level repair rewards**: weight goal completion (80%) and whole-task success (20%), then adjust action advantages after group normalization—penalizing unprompted repeats and unchanged retries after rejection while rewarding verified corrections.

[Demonstrations](src/demonstrations.py) · [Rollouts](src/rollout.py) · [Rewards](src/rewards.py) · [Repairs](src/repair_reward.py) · [GRPO loss](src/objective.py)

## Training curves

On the 64 fixed development tasks, whole-task success rose from **24 (SFT)** to **49 at B247 (87.63% mean goal completion)** across both reward branches.

<details>
<summary><strong>Development and rollout curves with Chinese labels</strong></summary>

![Task success, mean goal completion and assistant output length on the 64 development tasks](results/training-validation.zh-CN.png)

Each batch contains 32 dialogues. The plots below show five-batch moving averages, reset at each reward change.

![Rollout success, goal completion, output length, repeated calls, policy entropy and KL](results/training-rollouts.zh-CN.png)

</details>

[Curve data](results/training-curves.json) · [Plotting code](scripts/plot_training_curves_zh.py)

## Reproduce

Follow the [reproduction guide](docs/reproduce.md) to prepare upstream data and model weights, then run leakage screening, SFT, customer serving, online GRPO and evaluation.

[Data screening](src/leakage.py) · [Configuration](configs/online.json) · [SFT](src/sft.py) · [GRPO](src/grpo_three.py) · [Paired analysis](src/analyze_final_benchmark.py)

The data and tool environment come from the [official ToolWOZ repository](https://github.com/asappresearch/josh-llm-simulation-training) and [Sparse Rewards Can Self-Train Dialogue Agents](https://aclanthology.org/2025.findings-acl.1302/).

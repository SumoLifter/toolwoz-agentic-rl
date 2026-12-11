# ToolWOZ Agentic RL

[简体中文](README.zh-CN.md) · [Reproduction guide](docs/reproduce.md) · [Aggregate results](results/benchmark.json)

A **Qwen3-0.6B** travel customer-service agent trained with full-parameter SFT and online LoRA-GRPO. A separate **Qwen3-8B** plays the customer. It responds to the assistant, clarifies missing details and can change the request as bookings progress. The assistant updates its plan after both customer messages and tool responses.

On the same 450 official ToolWOZ test tasks, whole-task success was **2.22% → 25.56% → 54.22%** across the original model, SFT and the original development-selected GRPO checkpoint. Mean goal completion was **12.74% → 51.26% → 73.15%**. After continued training, a separately development-selected repair-reward checkpoint at batch 247 achieved **62.44%** success and **78.63%** mean goal completion.

In a later matched retest with the per-action output cap raised from 128 to **256 tokens**, repair B247 solved **284/450 (63.11%)** and the official Qwen3-8B solved **262/450 (58.22%)**. The detailed comparison is [below](#output-limit-retest) and in [aggregate data](results/output-limit.json).

The same repair B247 checkpoint solved **279/450 (62.00%)** with a LongCat-2.5 customer on the same tasks. [Cross-customer evaluation](#different-customer-simulator)

![Whole-task success and mean goal completion for the original model, SFT, dev-selected GRPO and later repair checkpoints on 450 ToolWOZ tasks](results/benchmark.png)

## What was trained

- **SFT.** Replay the released demonstration tool calls against the simulator. Train on assistant tokens from 630 scenarios and select the epoch on a separate set of 48.
- **Online GRPO.** Place one policy replica on each of three V100s and the customer server on a fourth. Each batch contains eight tasks and four independently sampled dialogues per task. The selected checkpoint's training lineage used 1,208 distinct tasks and 4,832 rollouts.
- **Reward.** Normalize task outcomes within each four-dialogue group. Mask the customer and tool observations out of the policy loss. Apply local advantage adjustments to failed or repetitive actions. The selected reward uses 60% goal completion and 40% whole-task success, with the strict action penalties.

The rollout loop, GRPO objective and rewards are in [rollout.py](src/rollout.py), [objective.py](src/objective.py) and [rewards.py](src/rewards.py).

## What changed during the experiment

1. **A good overall score could reinforce a bad tool call.** A successful dialogue can still contain repeated calls. At batch 24, two arms started from the same adapter with the same task order and reset AdamW. The new arm added a whole-task bonus and penalized adjacent calls with identical arguments and results. At batch 63, success on 64 fixed development tasks went from **30/64 to 36/64** and duplicate calls from **195/469 (41.6%) to 56/391 (14.3%)**. Both changes were tested together. The paired success comparison had 10 gains and 4 losses (exact McNemar p=0.180).
2. **Fewer training errors did not guarantee better development results.** Adding invalid-call penalties alone reduced training invalid calls from 736 to 666, while the same 64-task development set still recorded eight invalid calls and success fell from 43 to 40. The strict branch also penalized selected stalled searches and bookings. A further branch distinguished resending a rejected action from repairs verified by the tool response.
3. **The final choice came from development.** The 60/40 completion-weight checkpoint solved 45/64 development tasks with 83.98% mean goal completion. It was selected before the official test. The repair and strict branches later differed by two test successes (256 vs. 254, paired p=0.910).

## Official ToolWOZ test · 128-token action cap

| Checkpoint | Tasks solved | Success | Mean goal completion | Invalid calls / all calls |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | 10/450 | 2.22% | 12.74% | 551/1,476 |
| Full-parameter SFT | 115/450 | 25.56% | 51.26% | 182/3,231 |
| GRPO · Original reward, batch 95 | 235/450 | 52.22% | 71.81% | 229/2,936 |
| GRPO · Strict penalties, batch 100 | 254/450 | 56.44% | 74.31% | 174/2,741 |
| GRPO · Repair reward, batch 151 | 256/450 | 56.89% | 75.33% | 136/2,817 |
| **GRPO · 40% whole-task reward, batch 151** | **244/450** | **54.22%** | **73.15%** | **118/2,843** |
| GRPO · Repair reward, batch 191 (later test) | 263/450 | 58.44% | 76.33% | 119/2,700 |
| GRPO · Repair reward, batch 247 (later test) | **281/450** | **62.44%** | **78.63%** | **107/2,956** |

Whole-task success means the upstream evaluator matched every tool goal. Goal completion averages the fraction of matched goals by task. All runs in this table used the same Qwen3-8B customer, greedy decoding and the same budgets. The original model hit the 128-token single-action limit on 135 tasks. Each listed checkpoint was run once under this configuration. Scores depend on the simulator and decoding budget, and tool-goal success covers only part of customer-facing answer quality.

The later repair B191 test used the same 450 task IDs, evaluator, decoding settings and task batches, but ran those batches sequentially on one GPU; the earlier tests used three GPUs concurrently. Compared with repair B151, it gained 39 tasks and lost 32 (net +7; exact McNemar p=0.477). Customer openings matched in 428/450 tasks, but later customer messages can change with the assistant's actions. This is an observed result, not evidence that the gain is statistically reliable or caused solely by continued training. B191 was tested later at the user's request; the original development-selected checkpoint remains completion40 B151, and test results are not used for checkpoint selection.

The later repair B247 checkpoint was chosen from the continued run using the fixed 64-task development set: 49/64 tasks succeeded, with 87.63% mean goal completion. B263 tied on both metrics; B247 used fewer output tokens on development (402 vs. 425 per dialogue). B247 was then tested at the user's request on the same official 450 tasks, using three concurrent GPUs as in the B151 test. Compared with B151, it gained 59 tasks and lost 34 (net +25; unadjusted exact McNemar p=0.012); compared with B191 it gained 52 and lost 34 (net +18; p=0.066). B191's single-GPU execution and changing simulated customer messages limit the comparison. The original test set had already been used for earlier evaluations, so B247 is a later evaluation on a reused test set, not a fresh blind test. Do not use test scores to select further checkpoints or tune training.

## Output-limit retest

![Success and output-limit endings for B247 and official 8B at 128 and 256 tokens](results/output-limit.png)

| Policy | Max tokens per action | Tasks solved | Mean goal completion | Mean assistant tokens per task | Invalid / all calls | Tasks ending at output limit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Repair B247 | 128 | 281/450 (62.44%) | 78.63% | 455.8 | 107/2,956 | 1 |
| **Repair B247** | **256** | **284/450 (63.11%)** | **79.04%** | **447.3** | **96/2,891** | **0** |
| Official Qwen3-8B | 128 | 232/450 (51.56%) | 68.87% | 489.2 | 425/2,400 | 132 |
| Official Qwen3-8B | 256 | 262/450 (58.22%) | 73.17% | 575.1 | 472/2,640 | 0 |

At the 256-token cap, the two policies used the same 450 tasks, Qwen3-8B customer, prompt template, tool scorer, 4,096-token context, greedy decoding and policy generation batch limits (4, or 2 for long prompts). B247 gained 95 tasks and lost 73 relative to official 8B (unadjusted exact McNemar p=0.105; 428/450 initial customer messages matched). Official 8B improved by 31 gains and 1 loss versus its 128-token run; 64 of its 132 output-limit endings at 128 tokens had unmet goals. Assistant token counts sum all assistant output across the dialogue; an output-limit ending concerns one action, not the overall context.

The 256-token runs took 57.0 minutes for B247 and 85.4 minutes for official 8B, including model loading, customer interaction and result writing across three V100 policy workers, excluding customer-service startup. The earlier 128-token B247 run used larger policy generation batches (32/16), so changes across its 128 and 256 runs also include a batching change. Each checkpoint/configuration was run once on a reused test set; customer follow-ups can change with assistant actions. These numbers describe this local simulator and scoring protocol.

## Reward continuation

The 20% whole-task reward with repair penalties reached **284/450 (63.11%)** at both B247 and B303. The 40% whole-task reward branch reached **281/450 (62.44%)** at B303, with the shortest mean assistant output and the lowest invalid-call rate in this comparison.

| Policy checkpoint | Customer | Tasks solved | Mean goal completion | Mean assistant tokens per task | Invalid / all calls | Evaluation time |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 20% reward with repair · B247 | Qwen3-8B | 284/450 (63.11%) | 79.04% | 447.3 | 96/2,891 (3.32%) | 57.0 min |
| 20% reward with repair · B303 | Qwen3-8B | 284/450 (63.11%) | 78.61% | 451.2 | 91/2,971 (3.06%) | 58.2 min |
| 40% whole-task reward · B247 | Qwen3-8B | 278/450 (61.78%) | 78.63% | 420.3 | 75/2,623 (2.86%) | 54.9 min |
| 40% whole-task reward · B303 | Qwen3-8B | 281/450 (62.44%) | 79.56% | 419.4 | 53/2,707 (1.96%) | 58.4 min |
| 20% reward with repair · B247 | LongCat-2.5 | 279/450 (62.00%) | 77.17% | 507.1 | 74/3,030 (2.44%) | 149.1 min |
| Official Qwen3-8B | Qwen3-8B | 262/450 (58.22%) | 73.17% | 575.1 | 472/2,640 (17.88%) | 85.4 min |

All rows use the same 450 tasks, 256-token assistant action cap and tool scorer. The paired customer comparison is below. Evaluation times include policy loading, customer interaction and result writing. From B247 to B303, the repair branch gained 37 tasks and lost 37. The 40% branch gained 41 and lost 38. The branches also use different action penalties. [Metrics and paired counts](results/reward-continuation.json).

## Different customer simulator

The same repair B247 policy solved **279/450 tasks (62.00%)** with a LongCat-2.5 API customer and **284/450 (63.11%)** with the local Qwen3-8B customer. LongCat gained 88 tasks and lost 93 relative to Qwen (exact McNemar p=0.766). Mean assistant output was 507.1 and 447.3 tokens per task, respectively. Customer messages, customer output budgets and worker counts differed, and the test set had been used before. See the [paired analysis in Chinese](docs/cross-customer-analysis.zh-CN.md) and [per-task outcomes](results/cross-customer.json).

## Run it

The [reproduction guide](docs/reproduce.md) covers the pinned upstream download, leakage checks, training, customer serving and evaluation. The release contains training and evaluation code and aggregate results. Retrieve the dataset and model weights from their upstream sources.

ToolWOZ and its simulator are from [Sparse Rewards Can Self-Train Dialogue Agents](https://aclanthology.org/2025.findings-acl.1302/) and the [official ToolWOZ repository](https://github.com/asappresearch/josh-llm-simulation-training).

<p align="center">
  <picture>
    <source media="(max-width: 560px)" srcset="docs/assets/toolwoz-mobile.svg">
    <img src="docs/assets/toolwoz.svg" width="100%" alt="ToolWOZ · Qwen3-0.6B travel assistant · SFT and online LoRA-GRPO">
  </picture>
</p>

<p align="center">
  <a href="README.md">中文</a> · <strong>English</strong>
  &nbsp; / &nbsp;
  <a href="docs/reproduce.md">Guide</a> · <a href="src/grpo_three.py">Training</a> · <a href="results/benchmark.json">Results</a>
</p>

A **Qwen3-0.6B** multi-turn travel booking agent trained on ToolWOZ via full-parameter SFT and online **LoRA-GRPO** (450 official test tasks):

- **Beats official 8B**: reaches **63.11%** whole-task success—**+22 tasks** over official Qwen3-8B (58.22%) with <1/5 the invalid calls and **2.54 vs. 17.68 GiB** GPU memory.
- **Eliminates tool loops**: online GRPO lifts 128-tok success from **25.56% (SFT) to 62.44%** (+166 tasks), cutting loop failures from **221 to 29**.
- **Cross-user generalization**: holds **62.00%** (279/450) with an unseen **LongCat-2.5** user simulator.

## Benchmark Results

<p align="center">
  <picture>
    <source media="(max-width: 640px)" srcset="docs/assets/results-mobile.svg">
    <img src="docs/assets/results.svg" width="100%" alt="On 450 tasks: Qwen3-0.6B 2.22%, Full SFT 25.56%, LoRA-GRPO 62.44%.">
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(max-width: 640px)" srcset="docs/assets/compare-mobile.svg">
    <img src="docs/assets/compare.svg" width="100%" alt="At 256 tok/turn: 0.6B LoRA-GRPO 63.11% and LongCat-2.5 user 62.00%, both ahead of Official Qwen3-8B (58.22%).">
  </picture>
</p>

[Case studies (ZH)](docs/cross-customer-analysis.zh-CN.md) · [Paired 450-task outcomes](results/cross-customer.json) · [Output limits](results/output-limit.png)

## Loop Diagnosis and Per-Step Negative Advantage

<p align="center">
  <picture>
    <source media="(max-width: 640px)" srcset="docs/assets/loop-fix-mobile.svg">
    <img src="docs/assets/loop-fix.svg" width="100%" alt="27.3% of repeated calls rode positive advantage under standard GRPO; per-step negative overrides cut repeated calls 195 to 56, loop failures 221 to 29, and lifted held-out success to 49/64.">
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(max-width: 640px)" srcset="docs/assets/itinerary-mobile.svg">
    <img src="docs/assets/itinerary.svg" width="100%" alt="Three tool goals in PMUL4870: find accommodation, look up a train, and book tickets.">
  </picture>
</p>

Under dialogue-level GRPO, 27.3% of repeated tool calls rode positive advantages in high-scoring turns. Overwriting repeated/invalid steps to negative advantages with bounded repair bonuses breaks looping—turning 8 repeated hotel lookups in `PMUL4870` into a clean 3-tool itinerary.

## Tables, Curves, and Reproduction

<details>
<summary><strong>Checkpoint tables, 64-task validation curves, and code links</strong></summary>

| Setup & Model | Solved (/450) | Goal Completion |
| :--- | ---: | ---: |
| 128 tok · Base 0.6B / Full SFT / LoRA-GRPO (B247) | 10 / 115 / **281** | 12.74% / 51.26% / **78.63%** |
| 256 tok · Official Qwen3-8B / LoRA-GRPO (B247) | 262 / **284** | 73.17% / **79.04%** |
| 256 tok · LoRA-GRPO + LongCat-2.5 customer | 279 | 77.17% |

![Held-out 64-task validation curve](results/training-validation.zh-CN.png)

![Online rollout training dynamics](results/training-rollouts.zh-CN.png)

- **Pipeline**: full-parameter SFT on 630 leakage-screened JOSH replays → 1-GPU Qwen3-8B customer + 3-GPU online LoRA-GRPO (`q_proj/v_proj`, `r=16`).
- **Links**: [Guide](docs/reproduce.md) · [Config](configs/online.json) · [SFT](src/sft.py) · [GRPO](src/grpo_three.py) · [Repair overrides](src/repair_reward.py) · [Evaluator](src/blind.py) · [Curves](results/training-curves.json)

</details>

Dataset and environment from the [official ToolWOZ repository](https://github.com/asappresearch/josh-llm-simulation-training) and [Sparse Rewards Can Self-Train Dialogue Agents](https://aclanthology.org/2025.findings-acl.1302/).

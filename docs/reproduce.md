# Reproduce the ToolWOZ pipeline

[English README](../README.md) · [中文 README](../README.zh-CN.md)

The release runs a fresh experiment from SFT with a selectable GRPO reward. The reported checkpoints came from several branches, including one paired fork from batch 24. The download instructions retrieve the public upstream inputs. Historical model weights and optimizer states are outside the release.

## 1. Environment and checkpoints

The training run used Linux, four V100 32 GB GPUs, PyTorch 2.6.0+cu124, FP16/SDPA, Transformers 4.51.3 and PEFT 0.21.2. Use Python 3.11 or newer with a CUDA-enabled PyTorch build. Install policy dependencies with `python -m pip install -r requirements.txt`. For the customer, use a separate CUDA environment with vLLM. The experiment used vLLM 0.8.5 with its V0/XFormers path on Volta. Install a build compatible with your CUDA driver and GPU.

Download the instruction-tuned [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) and [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) to local directories. From the repository root:

```bash
export TOOLWOZ_ROOT="$PWD/runs/main"
export TOOLWOZ_POLICY_MODEL=/path/to/Qwen3-0.6B
export TOOLWOZ_CUSTOMER_MODEL=/path/to/Qwen3-8B
mkdir -p "$TOOLWOZ_ROOT"
git clone https://github.com/asappresearch/josh-llm-simulation-training.git "$TOOLWOZ_ROOT/upstream"
git -C "$TOOLWOZ_ROOT/upstream" checkout --detach 9c3a6076751ca3ac07e20a01fe5da780e42d23b0
cp configs/online.json "$TOOLWOZ_ROOT/online_config.json"
```

To share an existing checkout, set `TOOLWOZ_UPSTREAM` to its absolute path. The prepare command writes two extracted files to that checkout's `data/` directory.

## 2. Prepare data and train

```bash
python scripts/prepare_data.py
python src/official.py
python src/leakage.py
python src/demonstrations.py
python src/screen_pool.py
CUDA_VISIBLE_DEVICES=0 python src/sft.py --full
```

`screen_pool.py` runs a simulator solvability check by replaying reference tool goals. The distributed configuration uses the resulting candidate list in its seeded order. SFT trains on assistant actions, uses two epochs, and saves the checkpoint with the lowest loss on 48 separate demonstrations.

Serve the simulated customer in a second terminal with the same `TOOLWOZ_CUSTOMER_MODEL`:

```bash
CUDA_VISIBLE_DEVICES=1 CUSTOMER_PYTHON=/path/to/vllm-env/bin/python bash scripts/serve_customer.sh
```

Then train the policy with the other three GPUs:

```bash
CUDA_VISIBLE_DEVICES=0,2,3 python -m torch.distributed.run \
  --standalone --nproc_per_node=3 src/grpo_three.py --reward completion40 --max-batches 151
```

To check launch and checkpoint creation with a short run, use a separate run directory and set `--max-batches 1`. Available modes are `coverage`, `original`, `invalid`, `loop`, `strict`, `repair`, and `completion40`. Start each comparison in its own run directory with matching data and SFT weights. The trainer writes full resume state to `grpo/training-state.pt` and saves adapter checkpoints for validation. Use the same command and reward mode to resume a run interrupted before finalization. The batch limit is absolute, and each batch has two optimizer updates. See [rewards.py](../src/rewards.py) for the exact action-level adjustments.

## 3. Evaluate a frozen model list

Choose checkpoints using the 64 development tasks. Build a JSON file of labels and absolute model directories. For example, after a completed run:

```bash
python - <<'PY'
import json
import os
from pathlib import Path

root = Path(os.environ["TOOLWOZ_ROOT"])
sft = json.loads((root / "sft-full/selected.json").read_text())["path"]
rl = json.loads((root / "grpo/final.json").read_text())["rl_path"]
(root / "eval-models.json").write_text(json.dumps({
    "official": os.environ["TOOLWOZ_POLICY_MODEL"], "sft": sft, "grpo": rl
}))
PY
CUDA_VISIBLE_DEVICES=0,2,3 python -m torch.distributed.run \
  --standalone --nproc_per_node=3 src/blind.py --models "$TOOLWOZ_ROOT/eval-models.json"
```

The evaluator freezes the model files and benchmark inputs, then runs the sorted 450-task official slice. It writes traces and `summary.json` under `$TOOLWOZ_ROOT/blind`. Use a new `--output` directory when changing the model list. Run `python src/analyze_final_benchmark.py "$TOOLWOZ_ROOT/blind" --reference sft` to compare success by task ID. Adapter directories must resolve their base model via `base_model_name_or_path` in `adapter_config.json`. Policy and customer prompts use greedy decoding. The policy window is 4,096 tokens with a 128-token cap per action. The customer window is 6,144 with a 256-token cap. The evaluator batches up to 32 policy prompts, reducing the batch to 16 when any prompt in the proposed batch exceeds 2,500 tokens.

The later repair B247 result came from the historical strict-repair branch, which forked at B135 and resumed with optimizer state through B247. Its 49/64 development score was measured before its own test run; B263 had the same success and goal-completion scores. Earlier checkpoints had already been evaluated on the same official test set, so this is a later evaluation on a reused test set. B247 and B151 used three concurrent GPU workers; B191 used the same task partitions sequentially on one GPU. Simulated customer follow-up messages can differ between runs. Historical branch weights and optimizer states are not included in this repository.

The later [output-limit retest](../results/output-limit.json) fixed B247 and the official Qwen3-8B as policy models and changed the per-action policy cap to 256 tokens while retaining a 4,096-token context. Both 256-token runs used generation batches of 4, reduced to 2 for prompts over 2,500 tokens, with an out-of-memory split fallback; task batches remained 32 per worker. The earlier B247 128-token run used 32/16 policy generation batching, so the change in cap is not the only change across its two runs. Each model was timed from synchronized three-worker model loading through completion and result writing, excluding the customer server startup. The published evaluator's default remains 128; reproducing this later retest requires applying the stated output cap and batching configuration.

## 运行说明

先按固定提交下载上游 ToolWOZ 文件，准备本地 Qwen3-0.6B 和 Qwen3-8B 权重。依次执行数据核验、去重与切分、SFT、模拟客户服务、三卡 GRPO 和固定评测。GRPO 使用独立的 64 题验证集选点，选完才运行 450 题测试。每个新奖励建议使用独立运行目录，从同一 SFT 检查点开始，便于核对题序和训练规模。公开入口可从头训练指定奖励版本，历史实验的分支权重需要另行准备。

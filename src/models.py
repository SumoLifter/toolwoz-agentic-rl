import json
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from dialogue import MODEL


def load_policy(adapter=None, train=False):
    full = adapter is not None and (Path(adapter)/"config.json").exists() and not (Path(adapter)/"adapter_config.json").exists()
    base = str(adapter) if full else MODEL
    if adapter and not full:
        base = json.loads((Path(adapter)/"adapter_config.json").read_bytes())["base_model_name_or_path"]
    net = AutoModelForCausalLM.from_pretrained(base, local_files_only=True, torch_dtype=torch.float16,
                                               attn_implementation="sdpa").cuda()
    if full and train:
        net = get_peft_model(net,LoraConfig(r=16,lora_alpha=32,lora_dropout=0.,
                             target_modules=["q_proj","v_proj"],task_type="CAUSAL_LM"))
    elif adapter and not full:
        net = PeftModel.from_pretrained(net, str(adapter), is_trainable=train)
    return net


def tokenizer():
    return AutoTokenizer.from_pretrained(MODEL, local_files_only=True, padding_side="left")


def emit(path, data):
    with path.open("a") as f:
        f.write(json.dumps(data, allow_nan=False) + "\n")


def save_adapter(model, folder):
    partial = folder.with_name(folder.name + ".partial")
    model.save_pretrained(partial, save_embedding_layers=False)
    partial.rename(folder)


def memory():
    return {"allocated_mib": round(torch.cuda.max_memory_allocated()/2**20),
            "reserved_mib": round(torch.cuda.max_memory_reserved()/2**20)}


def selective_logits(net, ids, mask, positions):
    # Keep the large vocabulary projection on assistant tokens only.
    base = net.get_base_model() if isinstance(net, PeftModel) else net
    hidden = base.model(input_ids=ids, attention_mask=mask,
                        position_ids=(mask.long().cumsum(-1)-1).clamp_min(0),
                        use_cache=False).last_hidden_state
    return base.lm_head(hidden[positions]).float()

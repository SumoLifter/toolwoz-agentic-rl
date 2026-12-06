import torch
from peft import PeftModel
from torch.utils.checkpoint import checkpoint


def hidden(model, ids, pos):
    base=model.get_base_model() if isinstance(model,PeftModel) else model
    return base.model(input_ids=ids[None],use_cache=False).last_hidden_state[0,pos]


def episode_loss(model,ref,e,old,adv,beta):
    if not e["positions"]:
        raise ValueError("empty policy trajectory")
    # An observation may end an episode by exceeding the next-turn window.
    # Forward exactly the tokens used to sample the last assistant action.
    ids = torch.as_tensor(e["ids"][:e["positions"][-1]+2],device="cuda")
    pos = torch.as_tensor(e["positions"],device="cuda")
    assert len(ids)<=4096
    targets=ids[pos+1]
    h=hidden(model,ids,pos)
    with torch.no_grad():
        qh=hidden(ref,ids,pos)
    head=model.get_base_model().lm_head
    refhead=(ref.get_base_model() if isinstance(ref,PeftModel) else ref).lm_head
    def segment(x,y,t,behavior,local_adv):
        lp=(head(x).float()/.85).log_softmax(-1)
        chosen=lp.gather(1,t[:,None]).squeeze(1)
        with torch.no_grad():
            lq=(refhead(y).float()/.85).log_softmax(-1)
        prob=lp.exp()
        kl=(prob*(lp-lq)).sum(-1)
        baseline=chosen.detach() if behavior.numel()==0 else behavior
        ratio=(chosen-baseline).exp()
        obj=torch.minimum(ratio*local_adv, ratio.clamp(.8,1.2)*local_adv)
        return ((beta*kl-obj).sum(),kl.detach().sum(),-(prob*lp).detach().sum(),
                ((ratio.detach()-1).abs()>.2).sum(),chosen.detach())
    loss=0.
    stats=torch.zeros(3,device="cuda")
    pieces=[]
    for j in range(0,len(pos),48):
        prev=h.new_empty((0,)) if old is None else old[j:j+48].cuda()
        local_adv=adv[j:j+48].to(h.device) if isinstance(adv,torch.Tensor) else adv
        out=checkpoint(segment,h[j:j+48],qh[j:j+48],targets[j:j+48],prev,local_adv,use_reentrant=False)
        loss=loss+out[0]
        stats+=torch.stack(out[1:4])
        pieces.append(out[4].cpu())
    return loss/len(pos),stats.cpu(),torch.cat(pieces)


@torch.no_grad()
def base_norm(model):
    total=0.
    for name,p in model.named_parameters():
        if "lora_" not in name:
            for block in p.detach().reshape(-1).split(1048576):
                total+=float(block.float().square().sum())
    return total**.5


@torch.no_grad()
def drift(model,ref,norm):
    other=dict(ref.named_modules())
    sq=0.
    for name,layer in model.named_modules():
        if not hasattr(layer,"lora_A") or "default" not in layer.lora_A:
            continue
        a,b=layer.lora_A.default.weight.float(),layer.lora_B.default.weight.float()
        if isinstance(ref,PeftModel):
            prev=other[name]
            a=torch.cat((a,prev.lora_A.default.weight.float()))
            b=torch.cat((b,-prev.lora_B.default.weight.float()),dim=1)
        sq+=float(((b.T@b)*(a@a.T)).sum())*layer.scaling["default"]**2
    return max(0,sq)**.5/norm

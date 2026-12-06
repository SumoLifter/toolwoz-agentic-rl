"""Compare train/validation/test without exporting held-out text or annotations."""
from collections import Counter, defaultdict
from hashlib import sha256
import html
import json
import math
import re
import unicodedata
import zipfile

import numpy as np
from scipy.sparse import csr_matrix
from official import ROOT, UP, dump


def norm(s):
    s = re.sub("<[^>]+>", " ", html.unescape(s))
    return " ".join(re.findall(r"[a-z0-9]+", unicodedata.normalize("NFKC", s).casefold()))


def canonical(item):
    if isinstance(item, dict):
        return {k:canonical(v) for k,v in sorted(item.items()) if v}
    if isinstance(item, list):
        return sorted(canonical(v) for v in item)
    return norm(str(item))


def digest(s):
    return sha256(s.encode()).hexdigest()


def vectors(texts):
    counts = []
    frequency = Counter()
    for text in texts:
        words = text.split()
        terms = Counter(words + [" ".join(p) for p in zip(words,words[1:])])
        counts.append(terms)
        frequency.update(terms.keys())
    vocab = {w:i for i,w in enumerate(frequency)}
    indices, values, offsets = [], [], [0]
    for terms in counts:
        weights = [(vocab[w], (1+math.log(n)) * (1+math.log((1+len(texts))/(1+frequency[w]))))
                   for w,n in terms.items()]
        scale = math.sqrt(sum(v*v for _,v in weights))
        for i,w in weights:
            indices.append(i)
            values.append(w/scale)
        offsets.append(len(values))
    return csr_matrix((np.asarray(values,dtype=np.float32),indices,offsets),shape=(len(texts),len(vocab)))


def main():
    split = json.loads((ROOT / "data/splits.json").read_bytes())
    train, val, test = [set(split[k]) for k in ("train","validation","test")]
    assert not (train & val or train & test or val & test)
    official450 = set(sorted(test)[:450])
    archive = UP / "data/llama3-josh-toolwoz-for-KTO.zip"
    with zipfile.ZipFile(archive) as z:
        demos = {n.rsplit("/",1)[-1].removeprefix("sim_") for n in z.namelist()
                 if n.endswith(".json") and json.load(z.open(n))["100_percent_reached"]}
    raw = json.loads((UP / "data/data.json").read_bytes())
    ids = sorted(train | val | test)
    features, text = {}, []
    for key in ids:
        row = raw[key]
        user = [norm(turn["text"]) for turn in row["log"] if not turn["metadata"]]
        domains = {k: v for k,v in row["goal"].items() if k not in ("message","topic") and v}
        text.append(" nextturn ".join(user))
        features[key] = dict(user_dialogue=digest(text[-1]),
                             structured_goal=digest(json.dumps(canonical(domains),sort_keys=True)),
                             goal_message=digest(norm(" ".join(row["goal"]["message"]))))
    mat = vectors(text)
    idx = {key:i for i,key in enumerate(ids)}
    groups = [("test450",official450), ("remaining_test",test-official450), ("validation",val)]
    matches = defaultdict(list)
    for group, targets in groups:
        by = defaultdict(lambda: defaultdict(list))
        ordered = sorted(targets)
        for k in ordered:
            for field,valhash in features[k].items():
                by[field][valhash].append(k)
        sources = sorted(train if group=="validation" else train | val)
        ref = mat[[idx[k] for k in ordered]].T
        for i in range(0,len(sources),128):
            batch = sources[i:i+128]
            sim = (mat[[idx[k] for k in batch]] @ ref).toarray()
            for j,k in enumerate(batch):
                for field,h in features[k].items():
                    for target in by[field].get(h,[]):
                        matches[k].append([group,field,target])
                for jj in (sim[j]>=.85).nonzero()[0]:
                    matches[k].append([group,"near_user_dialogue",ordered[jj],round(float(sim[j,jj]),4)])
    def breakdown(subset):
        return {g:{kind:sum(any(m[:2]==[g,kind] for m in matches.get(k,[])) for k in subset)
                   for kind in ("user_dialogue","structured_goal","goal_message","near_user_dialogue")} for g,_ in groups}
    clean_train = sorted(train-set(matches))
    clean_val = sorted(val-set(matches))
    clear = sorted(demos & set(clean_train))
    demo_features = {field:{features[key][field] for key in clear} for field in features[clear[0]]}
    candidates = sorted(set(clean_train)-demos)
    cross = set()
    dupe = set()
    seen = {f:set() for f in demo_features}
    demo_matrix = mat[[idx[k] for k in clear]].T
    for start in range(0,len(candidates),128):
        batch = candidates[start:start+128]
        sim = (mat[[idx[k] for k in batch]] @ demo_matrix).toarray()
        for j,k in enumerate(batch):
            if any(h in demo_features[f] for f,h in features[k].items()) or sim[j].max()>=.85:
                cross.add(k)
            elif any(h in seen[f] for f,h in features[k].items()):
                dupe.add(k)
            else:
                for f,h in features[k].items():
                    seen[f].add(h)
    rl = sorted(set(candidates)-cross-dupe)
    dump(ROOT / "data/grpo_static.json",dict(ids=rl, initial=len(train), heldout_collisions=len(train)-len(clean_train),
         sft_ids=len(clear), extra_sft_collisions=sorted(cross), internal_duplicates=sorted(dupe)))
    result = dict(candidate=len(demos), id_overlap_test=len(demos & test), id_overlap_validation=len(demos & val),
                  all_candidates_in_train=demos<=train, candidate_matches=breakdown(demos),
                  excluded_demo=len(demos)-len(clear), safe_demos=len(clear),
                  safe_train=len(clean_train), safe_validation=len(clean_val),
                  grpo_after_static=len(rl), extra_sft_collisions=len(cross), internal_rl_duplicates=len(dupe),
                  splits={k:len(v) for k,v in split.items()}, official_test450=450, cosine_threshold=.85,
                  source_revision="9c3a6076751ca3ac07e20a01fe5da780e42d23b0")
    assert len(demos)==631 and demos<=train
    dump(ROOT / "data/leakage_matches.json",dict(matches))
    dump(ROOT / "data/eligible.json",dict(sft=clear,train=clean_train,validation=clean_val))
    dump(ROOT / "data/leakage_summary.json",result)
    print(json.dumps(result),flush=True)


if __name__ == "__main__":
    main()

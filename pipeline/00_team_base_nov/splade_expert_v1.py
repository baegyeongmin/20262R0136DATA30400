"""SPLADE++ expert (2026-12-11): zero-shot learned-sparse retrieval, same outputs as qwen_embed_expert_v1.py.

rep(text) = max over tokens of log(1 + relu(MLM logits)) (padding masked); score = dot product over the 30522-term vocab.
Model: naver/splade-cocondenser-ensembledistil (MS MARCO only; init Luyu/co-condenser-marco <- BERT-base).
Outputs: metrics.json (dev_r10_zeroshot on the last 1000 train queries), team_dev_pool_scores.npz, test_pool_scores.npz.
Usage: python splade_expert_v1.py --data DIR --out DIR --pool parent_pool.npy --team_dev team_dev.npz
"""
import argparse, json, os, random, time
import numpy as np
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer
from qwen_embed_expert_v1 import DEV, clean, doc_text, recall10  # doc_text has no prefix while E5 is False


def query_text(r):
    return "\n".join(clean(v["text"]) for v in r["reviews"])


@torch.no_grad()
def encode(model, tok, texts, maxlen, bs):
    order = np.argsort([-len(t) for t in texts], kind="stable"); t0 = time.time()
    out = torch.zeros((len(texts), model.config.vocab_size), dtype=torch.float16, device="cuda")
    for s in range(0, len(texts), bs):
        idx = order[s:s + bs]
        b = tok([texts[i] for i in idx], padding=True, truncation=True, max_length=maxlen, return_tensors="pt").to("cuda")
        with torch.autocast("cuda", dtype=torch.float16):
            lg = model(**b).logits
        out[torch.from_numpy(idx).cuda()] = (torch.log1p(torch.relu(lg.float())) * b["attention_mask"].unsqueeze(-1)).amax(1).half()
        if (s // bs) % 200 == 0: print(f"  encode {s + len(idx)}/{len(texts)}  {time.time() - t0:.0f}s", flush=True)
    assert torch.isfinite(out).all()
    return out


def pool_scores(Q, D, pool):
    S = np.zeros(pool.shape, np.float16)
    for s in range(0, len(Q), 512):
        p = torch.from_numpy(pool[s:s + 512]).cuda().long()
        S[s:s + 512] = torch.gather((Q[s:s + 512] @ D.T).float(), 1, p.clamp(min=0)).masked_fill(p < 0, float("nan")).cpu().numpy()
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="naver/splade-cocondenser-ensembledistil")
    ap.add_argument("--pool", required=True); ap.add_argument("--team_dev", required=True)
    ap.add_argument("--len", type=int, default=512); ap.add_argument("--ebs", type=int, default=16)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); P = lambda f: os.path.join(a.out, f)
    random.seed(42); np.random.seed(42); torch.manual_seed(42); torch.cuda.manual_seed_all(42)
    L = lambda f: json.load(open(os.path.join(a.data, f), encoding="utf-8"))
    cat, train, test = L("catalog.json"), L("train_gold.json"), L("test_queries.json")
    gold = np.array([int(r["item_id"][1:]) for r in train]); dv_idx = np.arange(len(train) - DEV, len(train))
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForMaskedLM.from_pretrained(a.model, torch_dtype=torch.float16).cuda().eval()
    print(f"model {a.model} gpu {torch.cuda.get_device_name()} catalog {len(cat)} train {len(train)} test {len(test)}", flush=True)
    t0 = time.time()
    if os.path.exists(P("docs.pt")): D = torch.load(P("docs.pt")).cuda()  # 50000 x 30522 f16 (3 GB), cached across restarts
    else: D = encode(model, tok, [doc_text(x) for x in cat], a.len, a.ebs); torch.save(D.cpu(), P("docs.pt"))
    nnz = sum(int(torch.count_nonzero(D[i:i + 2000])) for i in range(0, len(D), 2000))  # chunked: a full-matrix bool sum upcasts to 12 GB
    print(f"docs ready {time.time() - t0:.0f}s, mean nonzero terms {nnz / len(D):.0f}", flush=True)
    log = {"model": a.model}
    Qd = encode(model, tok, [query_text(train[i]) for i in dv_idx], a.len, a.ebs)
    log["dev_r10_zeroshot"] = recall10(Qd, D, gold[dv_idx]); print("dev R@10 zero-shot", log["dev_r10_zeroshot"], flush=True); del Qd
    team = np.load(a.team_dev)
    Qt = encode(model, tok, [query_text(train[i]) for i in team["rows"]], a.len, a.ebs)
    np.savez(P("team_dev_pool_scores.npz"), pool_scores=pool_scores(Qt, D, team["pool"]), rows=team["rows"]); del Qt
    print("team dev pool scores saved", flush=True)
    Q = encode(model, tok, [query_text(r) for r in test], a.len, a.ebs)
    np.savez(P("test_pool_scores.npz"), pool_scores=pool_scores(Q, D, np.load(a.pool)))
    log["seconds"] = time.time() - t0; json.dump(log, open(P("metrics.json"), "w"), indent=1); print("done", log, flush=True)


if __name__ == "__main__":
    main()

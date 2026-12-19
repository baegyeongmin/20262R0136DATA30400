"""SPLADE++ query-side fine-tuning (2026-12-11): the Qwen-8B / e5 recipe applied to SPLADE.

Catalog vectors stay frozen (zero-shot SPLADE, docs.pt from splade_expert_v1.py). The whole query encoder is trained with a
softmax over all 50,000 catalog items (score = SPLADE dot product / tau). Train rows = train minus the last 1000 (dev)
minus the team dev rows, so team dev scores can feed the fusion. Outputs match splade_expert_v1.py.
Usage: python splade_ft_v1.py --data DIR --docs docs.pt --out DIR --pool parent_pool.npy --team_dev team_dev.npz
"""
import argparse, json, os, random, time
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForMaskedLM, AutoTokenizer
from qwen_embed_expert_v1 import DEV, recall10
from splade_expert_v1 import encode, pool_scores, query_text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--docs", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--pool", required=True); ap.add_argument("--team_dev", required=True)
    ap.add_argument("--model", default="naver/splade-cocondenser-ensembledistil")
    ap.add_argument("--bs", type=int, default=16); ap.add_argument("--micro", type=int, default=4); ap.add_argument("--lr", type=float, default=2e-5); ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--tau", type=float, default=1.0); ap.add_argument("--len", type=int, default=512)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); P = lambda f: os.path.join(a.out, f)
    random.seed(42); np.random.seed(42); torch.manual_seed(42); torch.cuda.manual_seed_all(42)
    L = lambda f: json.load(open(os.path.join(a.data, f), encoding="utf-8"))
    train, test = L("train_gold.json"), L("test_queries.json")
    gold = np.array([int(r["item_id"][1:]) for r in train]); dv_idx = np.arange(len(train) - DEV, len(train))
    team = np.load(a.team_dev); tr_idx = np.setdiff1d(np.arange(len(train) - DEV), team["rows"])
    tok = AutoTokenizer.from_pretrained(a.model); model = AutoModelForMaskedLM.from_pretrained(a.model).cuda()
    D = torch.load(a.docs).cuda()  # 50000 x 30522 f16, frozen
    print(f"train rows {len(tr_idx)} docs {tuple(D.shape)} gpu {torch.cuda.get_device_name()}", flush=True)
    log = {"model": a.model, "tau": a.tau, "lr": a.lr, "bs": a.bs}
    model.eval(); log["dev_r10_zeroshot"] = recall10(encode(model, tok, [query_text(train[i]) for i in dv_idx], a.len, 16), D, gold[dv_idx])
    print("dev R@10 zero-shot", log["dev_r10_zeroshot"], flush=True)

    rng = np.random.default_rng(0); order = np.concatenate([rng.permutation(tr_idx) for _ in range(int(np.ceil(a.epochs)))])
    steps = int(len(tr_idx) * a.epochs) // a.bs
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 50) * max(0.0, 1 - s / steps))
    scaler = torch.amp.GradScaler(); model.train(); t0 = time.time(); run = 0.0
    for s in range(steps):
        b = order[s * a.bs:(s + 1) * a.bs]; opt.zero_grad(set_to_none=True); loss = 0.0
        for mb in np.array_split(b, a.bs // a.micro):  # the softmax is over the whole catalog, so accumulating micro-batches is exact
            x = tok([query_text(train[i]) for i in mb], padding=True, truncation=True, max_length=a.len, return_tensors="pt").to("cuda")
            with torch.autocast("cuda", dtype=torch.float16):
                lg = model(**x).logits  # micro x len x 30522: the big tensor on a T4 next to the 3 GB doc matrix
                q = (torch.log1p(torch.relu(lg)) * x["attention_mask"].unsqueeze(-1).half()).amax(1)
            l = F.cross_entropy((q.half() @ D.T).float() / a.tau, torch.from_numpy(gold[mb]).cuda(), reduction="sum") / len(b)
            scaler.scale(l).backward(); loss += l.item()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update(); sched.step()
        run = 0.98 * run + 0.02 * loss if s else loss
        if s % 100 == 0 or s == steps - 1: print(f"step {s}/{steps} loss {run:.4f} {time.time() - t0:.0f}s", flush=True)
    log["train_steps"], log["train_seconds"] = steps, time.time() - t0

    model.eval()
    log["dev_r10_ft"] = recall10(encode(model, tok, [query_text(train[i]) for i in dv_idx], a.len, 16), D, gold[dv_idx])
    print("dev R@10 fine-tuned", log["dev_r10_ft"], flush=True); json.dump(log, open(P("metrics.json"), "w"), indent=1)
    Qt = encode(model, tok, [query_text(train[i]) for i in team["rows"]], a.len, 16)
    np.savez(P("team_dev_pool_scores.npz"), pool_scores=pool_scores(Qt, D, team["pool"]), rows=team["rows"]); del Qt
    print("team dev pool scores saved", flush=True)
    Q = encode(model, tok, [query_text(r) for r in test], a.len, 16)
    np.savez(P("test_pool_scores.npz"), pool_scores=pool_scores(Q, D, np.load(a.pool)))
    torch.save(model.state_dict(), P("model.pt")); print("done", log, flush=True)


if __name__ == "__main__":
    main()

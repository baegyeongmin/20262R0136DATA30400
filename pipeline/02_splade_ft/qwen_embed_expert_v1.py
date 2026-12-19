"""Qwen3-Embedding expert (2026-12-10): frozen catalog embeddings + query-side LoRA.

Stages (each skipped when its output exists, so a stopped run resumes):
  1. docs.f16.npy      catalog items encoded once with the frozen model (no instruction)
  2. zero-shot dev R@10 on the last DEV train queries
  3. LoRA on the query side only: full-catalog softmax against the frozen doc matrix
  4. test_q.f16.npy    test queries encoded with the trained adapter (+ dev R@10 after training)
Usage: python qwen_embed_expert_v1.py --data DIR --out DIR [--model Qwen/Qwen3-Embedding-8B] [--smoke N]
       E5 variant (2026-12-11): --model intfloat/e5-large-v2 --e5 (same recipe, E5 prefixes and mean pooling)
"""
import argparse, json, os, random, re, time
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

TASK = "Given five customer reviews of one product, retrieve the product they describe"
DEV = 1000
clean = lambda s: re.sub(r"<[^>]+>|\[\[VIDEOID:[^\]]*\]\]", " ", s or "")


E5 = False  # --e5: E5 recipe (intfloat/e5-*-v2): "query: "/"passage: " prefixes, mean pooling, right padding


def doc_text(x):
    return ("passage: " if E5 else "") + "\n".join(p for p in [x["title"], f"Store: {x['store']}" if x["store"] else "", clean(x["features"]),
                                                             clean(x["description"])] if p.strip())


def query_text(r):
    return ("query: " if E5 else f"Instruct: {TASK}\nQuery:") + "\n".join(clean(v["text"]) for v in r["reviews"])


def embed(model, batch):  # Qwen: left padding -> the last position is the final (eos) token; E5: masked mean
    h = model(**batch).last_hidden_state
    if E5:
        m = batch["attention_mask"].unsqueeze(-1).to(h.dtype); return F.normalize(((h * m).sum(1) / m.sum(1)).float(), dim=-1)
    return F.normalize(h[:, -1].float(), dim=-1)


@torch.no_grad()
def encode(model, tok, texts, maxlen, bs, dt):
    order = np.argsort([-len(t) for t in texts], kind="stable")
    out = np.zeros((len(texts), model.config.hidden_size), np.float16); t0 = time.time()
    for s in range(0, len(texts), bs):
        idx = order[s:s + bs]
        b = tok([texts[i] for i in idx], padding=True, truncation=True, max_length=maxlen, return_tensors="pt").to("cuda")
        with torch.autocast("cuda", dtype=dt):
            out[idx] = embed(model, b).cpu().numpy()
        if (s // bs) % 200 == 0: print(f"  encode {s + len(idx)}/{len(texts)}  {time.time() - t0:.0f}s", flush=True)
    assert np.isfinite(out).all(), "non-finite embeddings (fp16 overflow?)"
    return out


def recall10(Q, D, gold):
    hits = 0
    for s in range(0, len(Q), 256):
        top = torch.topk(Q[s:s + 256] @ D.T, 10, dim=1).indices.cpu().numpy()
        hits += int((top == gold[s:s + 256, None]).any(1).sum())
    return hits / len(Q)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-Embedding-8B")
    ap.add_argument("--smoke", type=int, default=0, help="tiny subset for a pipeline check")
    ap.add_argument("--qlen", type=int, default=512); ap.add_argument("--dlen", type=int, default=512)
    ap.add_argument("--bs", type=int, default=8); ap.add_argument("--ebs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--tau", type=float, default=0.05)
    ap.add_argument("--epochs", type=float, default=1.0); ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--pool", default="", help="parent pool .npy (19858x600 int32, -1 pad) for pool-aligned scores")
    ap.add_argument("--zeroshot_only", action="store_true", help="stop after the zero-shot dev check (go/no-go)")
    ap.add_argument("--team_dev", default="", help="npz rows (train row idx) + pool: excluded from training, pool scores exported")
    ap.add_argument("--e5", action="store_true", help="E5 recipe: prefixes, mean pooling, right padding, BERT LoRA targets")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); P = lambda f: os.path.join(a.out, f)
    global E5; E5 = a.e5
    random.seed(42); np.random.seed(42); torch.manual_seed(42); torch.cuda.manual_seed_all(42)  # added 2026-12-11 (steps 1000+); steps 0-999 ran unseeded
    L = lambda f: json.load(open(os.path.join(a.data, f), encoding="utf-8"))
    cat, train, test = L("catalog.json"), L("train_gold.json"), L("test_queries.json")
    gold = np.array([int(r["item_id"][1:]) for r in train])
    if a.smoke:  # catalog = smoke golds + filler; ids re-mapped
        train, test = train[:a.smoke], test[:64]
        keep = np.unique(np.concatenate([gold[:a.smoke], np.arange(4 * a.smoke)]))
        remap = {int(k): i for i, k in enumerate(keep)}; cat = [cat[k] for k in keep]
        gold = np.array([remap[int(g)] for g in gold[:a.smoke]])
    dev = min(DEV, len(train) // 5); tr_idx = np.arange(len(train) - dev); dv_idx = np.arange(len(train) - dev, len(train))
    team = np.load(a.team_dev) if a.team_dev else None
    if team is not None:  # held-out team dev queries: never trained on, so their scores can feed the learned fusion
        tr_idx = np.setdiff1d(tr_idx, team["rows"]); print("train rows after team-dev exclusion", len(tr_idx), flush=True)
    dt = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16  # T4 only emulates bf16
    tok = AutoTokenizer.from_pretrained(a.model, padding_side="right" if E5 else "left")
    model = AutoModel.from_pretrained(a.model, torch_dtype=dt, attn_implementation="sdpa").cuda().eval()
    print(f"model {a.model} dtype {dt} hidden {model.config.hidden_size} catalog {len(cat)} train {len(train)}", flush=True)
    log = json.load(open(P("metrics.json"))) if os.path.exists(P("metrics.json")) else {}
    save = lambda: json.dump(log, open(P("metrics.json"), "w"), indent=1)

    if not os.path.exists(P("docs.f16.npy")):
        np.save(P("docs.f16.npy"), encode(model, tok, [doc_text(x) for x in cat], a.dlen, a.ebs, dt))
    D = torch.from_numpy(np.load(P("docs.f16.npy"))).cuda().float()
    qtexts = [query_text(r) for r in train]
    if "dev_r10_zeroshot" not in log:
        Qd = torch.from_numpy(encode(model, tok, [qtexts[i] for i in dv_idx], a.qlen, a.ebs, dt)).cuda().float()
        log["dev_r10_zeroshot"] = recall10(Qd, D, gold[dv_idx]); save(); print("dev R@10 zero-shot", log["dev_r10_zeroshot"], flush=True)

    if a.zeroshot_only: print("zero-shot only: stop", log, flush=True); return
    from peft import LoraConfig, PeftModel, get_peft_model
    if not os.path.exists(P("adapter/adapter_config.json")):
        model.gradient_checkpointing_enable(); model.enable_input_require_grads()
        ck = P("ckpt/adapter_config.json"); start = 0
        if os.path.exists(ck):  # resume after a dropped session (optimizer moments restart)
            pm = PeftModel.from_pretrained(model, P("ckpt"), is_trainable=True); start = json.load(open(P("ckpt/step.json")))["step"]
            print("resumed from step", start, flush=True)
        else:
            pm = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05, target_modules=["query", "key", "value", "dense"] if E5 else [
                "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
        params = [p for p in pm.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
        rng = np.random.default_rng(0); steps = int(a.epochs * (len(tr_idx) // a.bs))
        qlen_chars = np.array([len(x) for x in qtexts])
        def grouped(perm):  # length-grouped batches (less padding); groups of 64 batches sorted by length, batch order shuffled
            out = []
            for g in range(0, len(perm), a.bs * 64):
                chunk = perm[g:g + a.bs * 64]; chunk = chunk[np.argsort(qlen_chars[chunk], kind="stable")]
                out += [chunk[i:i + a.bs] for i in range(0, len(chunk) - a.bs + 1, a.bs)]  # full batches only (keeps step slicing aligned)
            return np.concatenate([out[i] for i in rng.permutation(len(out))])
        order = np.concatenate([grouped(rng.permutation(tr_idx)) for _ in range(int(np.ceil(a.epochs)))])
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + start + 1) / 50) * max(0.0, 1 - (s + start) / steps))
        scaler = torch.amp.GradScaler("cuda", enabled=dt == torch.float16)
        pm.train(); t0 = time.time(); run = []
        for st in range(start, steps):
            idx = order[st * a.bs:(st + 1) * a.bs]
            b = tok([qtexts[i] for i in idx], padding=True, truncation=True, max_length=a.qlen, return_tensors="pt").to("cuda")
            with torch.autocast("cuda", dtype=dt):
                q = embed(pm, b)
            loss = F.cross_entropy(q @ D.T / a.tau, torch.from_numpy(gold[idx]).cuda())
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0); scaler.step(opt); scaler.update(); sched.step()
            run.append(loss.item())
            if st % 100 == 0 or st == steps - 1:
                print(f"  step {st}/{steps} loss {np.mean(run[-100:]):.4f} {time.time() - t0:.0f}s", flush=True)
            if st % 500 == 499:
                pm.save_pretrained(P("ckpt")); json.dump({"step": st + 1}, open(P("ckpt/step.json"), "w"))
        pm.save_pretrained(P("adapter")); log["train_steps"] = steps; log["train_seconds"] = time.time() - t0; save()
        pm.eval()
    else:
        pm = PeftModel.from_pretrained(model, P("adapter")).eval()
    if "dev_r10_lora" not in log:
        Qd = torch.from_numpy(encode(pm, tok, [qtexts[i] for i in dv_idx], a.qlen, a.ebs, dt)).cuda().float()
        log["dev_r10_lora"] = recall10(Qd, D, gold[dv_idx]); save(); print("dev R@10 LoRA", log["dev_r10_lora"], flush=True)
    if team is not None and not os.path.exists(P("team_dev_pool_scores.npz")):
        Qt = torch.from_numpy(encode(pm, tok, [qtexts[i] for i in team["rows"]], a.qlen, a.ebs, dt)).cuda().float()
        p = torch.from_numpy(team["pool"]).cuda().long(); sc = Qt @ D.T
        S = torch.gather(sc, 1, p.clamp(min=0)).masked_fill(p < 0, float("nan")).cpu().numpy().astype(np.float16)
        np.savez(P("team_dev_pool_scores.npz"), pool_scores=S, rows=team["rows"]); print("team dev pool scores saved", flush=True)
    if not os.path.exists(P("test_q.f16.npy")):
        np.save(P("test_q.f16.npy"), encode(pm, tok, [query_text(r) for r in test], a.qlen, a.ebs, dt))
    if a.pool and not a.smoke and not os.path.exists(P("test_pool_scores.npz")):  # small download: pool scores + top200
        pool = np.load(a.pool); Q = torch.from_numpy(np.load(P("test_q.f16.npy"))).cuda().float()
        S = np.zeros(pool.shape, np.float16); ids = np.zeros((len(Q), 200), np.int32); top = np.zeros((len(Q), 200), np.float16)
        for s in range(0, len(Q), 512):
            sc = Q[s:s + 512] @ D.T; v, i = torch.topk(sc, 200, dim=1)
            ids[s:s + 512], top[s:s + 512] = i.cpu().numpy(), v.cpu().numpy()
            p = torch.from_numpy(pool[s:s + 512]).cuda().long()
            S[s:s + 512] = torch.gather(sc, 1, p.clamp(min=0)).masked_fill(p < 0, float("nan")).cpu().numpy()
        np.savez(P("test_pool_scores.npz"), pool_scores=S, top_ids=ids, top_scores=top)
    print("done", log, flush=True)


if __name__ == "__main__":
    main()

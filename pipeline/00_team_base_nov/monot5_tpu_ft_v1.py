"""monoT5-3B fine-tuned on our train queries on a Kaggle TPU v5e-8 (2026-12-11), then it scores the team dev and test candidates.

LoRA (r 16 on every attention and feed-forward matrix) on the frozen bf16 model. One training example = one query with its gold
item and 7 hard negatives from the fine-tuned SPLADE top-30; the loss is a softmax over the 8 relevance scores
(logit "true" - logit "false"), gold first. Train rows = train minus the last 1000 minus the team dev rows, one pass.
All 8 chips run (xmp.spawn: queries split 8 ways, gradients averaged each step); every batch has a fixed shape (8 x 512 when
training, 32 x 512 when scoring) so XLA compiles once. Outputs as monot5_tpu_v1.py, plus the LoRA weights.
Usage: python monot5_tpu_ft_v1.py --data DIR --cand cand.npz --negs train_top30.npy --out DIR
"""
import argparse, json, os, time
import numpy as np
from monot5_tpu_v1 import L, MODEL, TOK, build_inputs, doc_text, finish, load_on_chips, pair_maker, query_text, save_part, score_on_chip

G = 8  # gold + 7 negatives per query


def build_train(a, tok):
    J = lambda f: json.load(open(os.path.join(a.data, f), encoding="utf-8"))
    cat, train = J("catalog.json"), J("train_gold.json")
    gold = np.array([int(r["item_id"][1:]) for r in train]); top = np.load(a.negs)
    rows = np.setdiff1d(np.arange(len(train) - 1000), np.load(a.cand)["dev_rows"])  # never the team dev rows or the last 1000
    rng = np.random.default_rng(42); items = np.zeros((len(rows), G), np.int64)
    for j, n in enumerate(rows):
        neg = [x for x in top[n] if x != gold[n]][:15]  # the 15 hardest
        items[j, 0] = gold[n]; items[j, 1:] = rng.choice(neg, G - 1, replace=False)
    enc = lambda texts, m: tok(texts, add_special_tokens=False, truncation=True, max_length=m).input_ids
    qids = enc([query_text(train[i]) for i in rows], a.qlen)
    uniq = np.unique(items); dids = dict(zip(uniq.tolist(), enc([doc_text(cat[i]) for i in uniq], a.dlen)))
    pair = pair_maker(tok); X = np.zeros((len(rows), G, L), np.int32)
    for j in range(len(rows)):
        for k in range(G):
            ids = pair(qids[j], dids[int(items[j, k])]); X[j, k, :len(ids)] = ids
    return X


def prepare(m):
    """Gradient checkpointing (the XLA version, so the compiler keeps the recompute) and LoRA, same init on every chip."""
    import functools, torch
    from peft import LoraConfig, get_peft_model
    m.config.use_cache = False; m.gradient_checkpointing_enable(); m.enable_input_require_grads()
    try:
        import torch_xla.utils.checkpoint as xc
        m._set_gradient_checkpointing(enable=True, gradient_checkpointing_func=functools.partial(xc.checkpoint, use_reentrant=True))
    except Exception as e:
        print("XLA checkpoint not set, using torch's:", repr(e)[:200], flush=True)
    torch.manual_seed(42)
    return get_peft_model(m, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules=["q", "k", "v", "o", "wi", "wo"]))


def _mp_fn(index, cfg):
    import torch, torch.nn.functional as F, torch_xla.core.xla_model as xm, torch_xla.runtime as xr
    rank, world = xr.global_ordinal(), xr.world_size(); dev = xm.xla_device()
    model = load_on_chips(rank, world, dev, prepare)
    if rank == 0: model.print_trainable_parameters()
    X = np.load(cfg["xt"], mmap_mode="r"); idx = np.arange(rank, len(X) // world * world, world)  # same step count on every chip
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg["lr"], weight_decay=0.0)
    dec = torch.zeros((G, 1), dtype=torch.long, device=dev); tgt = torch.zeros(1, dtype=torch.long, device=dev)
    model.train(); t0 = time.time(); losses = []
    for s, j in enumerate(idx):
        xt = torch.from_numpy(X[j].astype(np.int64)).to(dev)
        lg = model(input_ids=xt, attention_mask=(xt != 0).long(), decoder_input_ids=dec).logits[:, 0]
        loss = F.cross_entropy((lg[:, 1176] - lg[:, 6136]).float()[None], tgt)  # gold is candidate 0
        opt.zero_grad(); loss.backward(); xm.optimizer_step(opt); xm.mark_step()
        if rank == 0 and (s % 50 == 0 or s == len(idx) - 1):
            losses.append(loss.item()); print(f"  step {s + 1}/{len(idx)} loss {np.mean(losses[-10:]):.4f}  {time.time() - t0:.0f}s", flush=True)
    xm.save({k: v for k, v in model.state_dict().items() if "lora_" in k}, os.path.join(cfg["out"], "lora.pt"))
    if rank == 0: json.dump({"train_queries": int(len(X)), "steps_per_chip": int(len(idx)), "train_seconds": time.time() - t0, "loss_log": losses},
                            open(os.path.join(cfg["out"], "train_log.json"), "w"))
    model.eval()
    for split, xp in cfg["score"]:
        save_part(cfg["out"], split, rank, *score_on_chip(model, xp, rank, world, dev))
        xm.rendezvous(f"scored_{split}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--cand", required=True); ap.add_argument("--negs", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--splits", default="dev,test"); ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--qlen", type=int, default=320); ap.add_argument("--dlen", type=int, default=180)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    import random, torch, torch_xla.distributed.xla_multiprocessing as xmp
    from huggingface_hub import snapshot_download
    from transformers import T5TokenizerFast
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    snapshot_download(MODEL, allow_patterns=["*.json", "*.safetensors", "*.bin", "*.model"]); tok = T5TokenizerFast.from_pretrained(TOK)
    assert tok.convert_tokens_to_ids(["▁true", "▁false"]) == [1176, 6136]
    t0 = time.time(); Xt = build_train(a, tok); xt = os.path.join(a.out, "train_x.npy"); np.save(xt, Xt)
    print(f"train: {len(Xt)} queries x {G} candidates built in {time.time() - t0:.0f}s", flush=True)
    metas, score = {}, []
    for split in a.splits.split(","):
        t0 = time.time(); X, *meta = build_inputs(a, split, tok); xp = os.path.join(a.out, f"{split}_x.npy"); np.save(xp, X)
        metas[split] = (len(X), tuple(meta)); score.append((split, xp)); print(f"{split}: {len(X)} pairs built in {time.time() - t0:.0f}s", flush=True)
    t0 = time.time(); xmp.spawn(_mp_fn, args=({"xt": xt, "score": score, "out": a.out, "lr": a.lr},), start_method="fork")
    log = {"model": MODEL, "finetune": "LoRA r16, 1 pass, gold + 7 SPLADE-FT negatives, listwise softmax", "lr": a.lr, "seconds_tpu": time.time() - t0}
    for split, xp in score:
        finish(a.out, split, metas[split][0], metas[split][1], log); os.remove(xp)
    os.remove(xt)


if __name__ == "__main__":
    main()

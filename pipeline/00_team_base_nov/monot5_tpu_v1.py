"""monoT5 reranker expert on a Kaggle TPU v5e-8 (2026-12-11): same scores and outputs as monot5_expert_v1.py.

TPU rules: all 8 chips run in parallel (xmp.spawn, the pairs are split 8 ways), and every batch has the same shape
(fixed batch size, every row padded to 512 tokens, the last batch filled with dummy rows), so XLA compiles once.
The 3B model is moved onto the chips one process at a time so host RAM does not hold 8 copies at once.
Usage: python monot5_tpu_v1.py --data DIR --cand cand.npz --out DIR [--splits dev,test]
"""
import argparse, json, os, re, time
import numpy as np

MODEL, TOK = "castorini/monot5-3b-msmarco-10k", "google-t5/t5-3b"  # same SentencePiece vocab; the monoT5 repo has no tokenizer.json
L, BS = 512, 32  # fixed sequence length and per-chip batch
clean = lambda s: re.sub(r"<[^>]+>|\[\[VIDEOID:[^\]]*\]\]", " ", s or "")


def doc_text(x):
    return "\n".join(p for p in [x["title"], f"Store: {x['store']}" if x["store"] else "", clean(x["features"]), clean(x["description"])] if p.strip())


def query_text(r):
    return " ".join(clean(v["text"]) for v in r["reviews"])


def pair_maker(tok):
    """(query ids, doc ids) -> ids of "Query: q Document: d Relevant:" + </s>, cut to L."""
    enc = lambda t: tok(t, add_special_tokens=False).input_ids
    pq, pd, pr = enc("Query:"), enc(" Document:"), enc(" Relevant:")
    return lambda q, d: (pq + q + pd + d + pr + [tok.eos_token_id])[:L]


def build_inputs(a, split, tok):
    """Token ids for every (query, candidate) pair: Query: q Document: d Relevant: </s>, padded to L."""
    J = lambda f: json.load(open(os.path.join(a.data, f), encoding="utf-8"))
    cat = J("catalog.json"); qs = J("train_gold.json") if split == "dev" else J("test_queries.json")
    c = np.load(a.cand); rows, pool, pos = c[f"{split}_rows"], c[f"{split}_pool"], c[f"{split}_pos"]
    enc = lambda texts, n: tok(texts, add_special_tokens=False, truncation=True, max_length=n).input_ids
    pair = pair_maker(tok)
    qids = enc([query_text(qs[i]) for i in rows], a.qlen)
    items = np.take_along_axis(pool, pos, 1); uniq = np.unique(items[items >= 0])
    dids = dict(zip(uniq.tolist(), enc([doc_text(cat[i]) for i in uniq], a.dlen)))
    pairs = [(n, k) for n in range(len(rows)) for k in range(pos.shape[1]) if items[n, k] >= 0]
    X = np.zeros((len(pairs), L), np.int32)  # pad id 0
    for j, (n, k) in enumerate(pairs):
        ids = pair(qids[n], dids[int(items[n, k])]); X[j, :len(ids)] = ids
    gold = np.array([int(qs[i]["item_id"][1:]) for i in rows]) if split == "dev" else None
    return X, np.array(pairs, np.int32), rows, pool, pos, items, gold


def score_on_chip(model, xpath, rank, world, dev):
    """This chip's share of the pairs saved in xpath, in fixed BS x L batches: (pair index, logit true - logit false)."""
    import torch, torch_xla.core.xla_model as xm
    X = np.load(xpath, mmap_mode="r"); idx = np.arange(rank, len(X), world)
    nb = (len(idx) + BS - 1) // BS; out = []; buf = []; t0 = time.time()
    dec = torch.zeros((BS, 1), dtype=torch.long, device=dev)  # decoder_start_token_id = 0
    with torch.no_grad():
        for b in range(nb):
            j = idx[b * BS:(b + 1) * BS]; x = np.zeros((BS, L), np.int64); x[:len(j)] = X[j]  # last batch: dummy rows keep the shape
            xt = torch.from_numpy(x).to(dev)
            lg = model(input_ids=xt, attention_mask=(xt != 0).long(), decoder_input_ids=dec).logits[:, 0]
            buf.append(lg[:, 1176] - lg[:, 6136]); xm.mark_step()
            if len(buf) == 50 or b == nb - 1:
                out.append(torch.cat(buf).float().cpu().numpy()); buf = []
                if rank == 0: print(f"  chip0 batch {b + 1}/{nb}  {time.time() - t0:.0f}s  ({(b + 1) * BS * world / (time.time() - t0):.0f} pairs/s all chips)", flush=True)
    return idx, np.concatenate(out)[:len(idx)]


def save_part(out, split, rank, idx, sc):
    np.save(os.path.join(out, f"{split}_part_{rank}.npy"), np.stack([idx.astype(np.float64), sc.astype(np.float64)], 1))


def finish(out, split, n, meta, log):
    """Collect the chips' parts, write the pool score file and metrics (same files as monot5_expert_v1.py)."""
    pairs, rows, pool, pos, items, gold = meta
    sc = np.full(n, np.nan)
    for f in os.listdir(out):
        if f.startswith(f"{split}_part_"): p = np.load(os.path.join(out, f)); sc[p[:, 0].astype(int)] = p[:, 1]; os.remove(os.path.join(out, f))
    assert np.isfinite(sc).all(), "missing pair scores"
    S = np.full(pool.shape, np.nan, np.float32); S[pairs[:, 0], pos[pairs[:, 0], pairs[:, 1]]] = sc
    log = dict(log, split=split, pairs=n)
    if gold is not None:
        sk = np.take_along_axis(S, pos, 1); top = np.take_along_axis(items, np.argsort(-np.nan_to_num(sk, nan=-1e9), 1)[:, :10], 1)
        log.update(r10_monot5_rerank=float((top == gold[:, None]).any(1).mean()), r10_rrf_order=float((items[:, :10] == gold[:, None]).any(1).mean()),
                   recall_at_K=float((items == gold[:, None]).any(1).mean()))
    np.savez(os.path.join(out, "team_dev_pool_scores.npz" if split == "dev" else "test_pool_scores.npz"), pool_scores=S.astype(np.float16), rows=rows)
    json.dump(log, open(os.path.join(out, f"metrics_{split}.json"), "w"), indent=1); print("done", log, flush=True)


def load_on_chips(rank, world, dev, prepare=lambda m: m):
    """Load the bf16 model one process at a time (host RAM never holds 8 copies), prepare it, move it to this chip."""
    import torch, torch_xla.core.xla_model as xm
    from transformers import T5ForConditionalGeneration
    for r in range(world):
        if r == rank: model = prepare(T5ForConditionalGeneration.from_pretrained(MODEL, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, dropout_rate=0.0)).to(dev)
        xm.rendezvous(f"load{r}")
    return model


def _mp_fn(index, cfg):
    import torch_xla.core.xla_model as xm, torch_xla.runtime as xr
    rank, world = xr.global_ordinal(), xr.world_size(); dev = xm.xla_device()
    model = load_on_chips(rank, world, dev).eval()
    save_part(cfg["out"], cfg["split"], rank, *score_on_chip(model, cfg["x"], rank, world, dev))
    xm.rendezvous("done")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--cand", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--splits", default="dev,test"); ap.add_argument("--qlen", type=int, default=320); ap.add_argument("--dlen", type=int, default=180)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    import random, torch, torch_xla.distributed.xla_multiprocessing as xmp
    from huggingface_hub import snapshot_download
    from transformers import T5TokenizerFast
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    snapshot_download(MODEL, allow_patterns=["*.json", "*.safetensors", "*.bin", "*.model"]); tok = T5TokenizerFast.from_pretrained(TOK)
    assert tok.convert_tokens_to_ids(["▁true", "▁false"]) == [1176, 6136]
    for split in a.splits.split(","):
        t0 = time.time(); X, pairs, rows, pool, pos, items, gold = build_inputs(a, split, tok)
        xp = os.path.join(a.out, f"{split}_x.npy"); np.save(xp, X)
        print(f"{split}: {len(X)} pairs built in {time.time() - t0:.0f}s, max len {(X != 0).sum(1).max()}", flush=True)
        t0 = time.time(); xmp.spawn(_mp_fn, args=({"x": xp, "out": a.out, "split": split},), start_method="fork")
        finish(a.out, split, len(X), (pairs, rows, pool, pos, items, gold), {"model": MODEL, "seconds_tpu": time.time() - t0}); os.remove(xp)


if __name__ == "__main__":
    main()

"""monoT5 reranker expert (2026-12-11): zero-shot relevance for the top-K candidates of each query.

Input "Query: {reviews} Document: {product} Relevant:" -> score = logit("true") - logit("false") at the first decoder step.
Model: castorini/monot5-3b-msmarco-10k (T5 pretraining: C4 + public task mixture; fine-tuned on MS MARCO passage only).
Candidates: the first K pool positions by the parent's RRF score (cand npz: rows/pos per split). Other pool slots get NaN,
so the output has the same format as qwen_embed_expert_v1.py (pool_scores aligned to the 600-slot pool).
Usage: python monot5_expert_v1.py --data DIR --out DIR --cand cand.npz --split dev|test [--model ...]
"""
import argparse, json, os, random, time
import numpy as np
import torch
from transformers import T5TokenizerFast, T5ForConditionalGeneration
from qwen_embed_expert_v1 import clean, doc_text  # doc_text has no prefix while E5 is False


def query_text(r):
    return " ".join(clean(v["text"]) for v in r["reviews"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True); ap.add_argument("--cand", required=True)
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--model", default="castorini/monot5-3b-msmarco-10k")
    ap.add_argument("--tok", default="google-t5/t5-3b", help="same SentencePiece vocab; the monoT5 repo has no tokenizer.json")
    ap.add_argument("--qlen", type=int, default=320); ap.add_argument("--dlen", type=int, default=180); ap.add_argument("--bs", type=int, default=16); ap.add_argument("--fp32", action="store_true")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); P = lambda f: os.path.join(a.out, f)
    random.seed(42); np.random.seed(42); torch.manual_seed(42); torch.cuda.manual_seed_all(42)
    L = lambda f: json.load(open(os.path.join(a.data, f), encoding="utf-8"))
    cat = L("catalog.json"); qs = L("train_gold.json") if a.split == "dev" else L("test_queries.json")
    c = np.load(a.cand); rows, pool, pos = c[f"{a.split}_rows"], c[f"{a.split}_pool"], c[f"{a.split}_pos"]  # pos: (N, K) pool slots
    gold = np.array([int(qs[i]["item_id"][1:]) for i in rows]) if a.split == "dev" else None
    dt = torch.float32 if a.fp32 else torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    tok = T5TokenizerFast.from_pretrained(a.tok)
    model = T5ForConditionalGeneration.from_pretrained(a.model, dtype=dt).cuda().eval()
    T, F_ = tok.convert_tokens_to_ids("▁true"), tok.convert_tokens_to_ids("▁false"); assert (T, F_) == (1176, 6136), (T, F_)  # ids used by pygaggle monoT5
    print(f"model {a.model} {dt} gpu {torch.cuda.get_device_name()} queries {len(rows)} K {pos.shape[1]} true/false ids {T} {F_}", flush=True)
    enc = lambda s, n: tok(s, add_special_tokens=False, truncation=True, max_length=n).input_ids
    pq, pd, pr = enc("Query:", 8), enc(" Document:", 8), enc(" Relevant:", 8)
    dcache = {}
    S = np.full(pool.shape, np.nan, np.float32); N, K = pos.shape
    pairs = [(n, k) for n in range(N) for k in range(K) if pool[n, pos[n, k]] >= 0]
    qids = {}
    t0 = time.time(); start = 0
    if os.path.exists(P(f"{a.split}_partial.npz")):
        z = np.load(P(f"{a.split}_partial.npz")); S, start = z["S"], int(z["done"]); print("resume at pair", start, flush=True)
    with torch.no_grad():
        for b in range(start, len(pairs), a.bs):
            ids = []
            for n, k in pairs[b:b + a.bs]:
                if n not in qids: qids[n] = enc(query_text(qs[rows[n]]), a.qlen)
                item = int(pool[n, pos[n, k]])
                if item not in dcache: dcache[item] = enc(doc_text(cat[item]), a.dlen)
                ids.append(pq + qids[n] + pd + dcache[item] + pr + [tok.eos_token_id])
            m = max(map(len, ids))
            x = torch.tensor([i + [tok.pad_token_id] * (m - len(i)) for i in ids], device="cuda")
            att = (x != tok.pad_token_id).long()
            dec = torch.full((len(ids), 1), model.config.decoder_start_token_id, device="cuda")
            lg = model(input_ids=x, attention_mask=att, decoder_input_ids=dec).logits[:, 0].float()
            sc = (lg[:, T] - lg[:, F_]).cpu().numpy()
            assert np.isfinite(sc).all(), "non-finite scores (fp16 overflow?)"
            for (n, k), s in zip(pairs[b:b + a.bs], sc): S[n, pos[n, k]] = s
            if (b // a.bs) % 250 == 0:
                print(f"  pairs {b + len(ids)}/{len(pairs)}  {time.time() - t0:.0f}s", flush=True)
                np.savez(P(f"{a.split}_partial.npz"), S=S, done=b + len(ids))
    log = {"model": a.model, "split": a.split, "K": int(K), "pairs": len(pairs), "seconds": time.time() - t0}
    if gold is not None:  # rerank-only recall@10 inside the K candidates vs the RRF order
        items = np.take_along_axis(pool, pos, 1); sk = np.take_along_axis(S, pos, 1)
        top = np.take_along_axis(items, np.argsort(-np.nan_to_num(sk, nan=-1e9), 1)[:, :10], 1)
        log["r10_monot5_rerank"] = float((top == gold[:, None]).any(1).mean())
        log["r10_rrf_order"] = float((items[:, :10] == gold[:, None]).any(1).mean())
        log["recall_at_K"] = float((items == gold[:, None]).any(1).mean())
    name = "team_dev_pool_scores.npz" if a.split == "dev" else "test_pool_scores.npz"
    np.savez(P(name), pool_scores=S.astype(np.float16), rows=rows)
    json.dump(log, open(P(f"metrics_{a.split}.json"), "w"), indent=1); print("done", log, flush=True)


if __name__ == "__main__":
    main()

"""Structural checks with the fine-tuned SPLADE query encoder (2026-12-11), run on Colab.

1. Review memory: about half of the test golds are train items, and each train item has exactly one 5-review bundle.
   Match each test bundle against the 20000 train bundles with the fine-tuned query encoder and compare with the TF-IDF
   memory, using the label-free estimate of qmem_eval.py: estimated true matches = test rows whose best z-score clears a
   null threshold - expected false positives. Null = the 3000 train rows the encoder never saw (team dev + last 1000) against
   every other train bundle (always a different product, because train items are unique), so the null queries are as
   unseen as test queries.
2. Truncation: about 35% of bundles exceed 512 tokens. Per-review encoding with a max over the 5 reviews has no truncation;
   compared with the concatenated query on dev retrieval (last 1000 train rows and the team dev rows).
Outputs (/content/splmem): metrics.json, test_mem_top50.npz (best variant: train row index and z-score per test row).
"""
import json, os, re, sys, time
import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, "/content")
from transformers import AutoModelForMaskedLM, AutoTokenizer
from qwen_embed_expert_v1 import DEV, clean, recall10
from splade_expert_v1 import encode, query_text

O = "/content/splmem"; os.makedirs(O, exist_ok=True); t00 = time.time()
J = lambda f: json.load(open("/content/data/" + f, encoding="utf-8"))
train, test = J("train_gold.json"), J("test_queries.json")
gold = np.array([int(r["item_id"][1:]) for r in train]); team = np.load("/content/data/team_dev.npz")["rows"]
unseen = np.union1d(team, np.arange(len(train) - DEV, len(train)))
M = "naver/splade-cocondenser-ensembledistil"; tok = AutoTokenizer.from_pretrained(M)
model = AutoModelForMaskedLM.from_pretrained(M); model.load_state_dict(torch.load("/content/splft/model.pt")); model = model.cuda().eval()
D = torch.load("/content/spl/docs.pt").cuda()


def per_review(R, chunk=4000):
    """Max over the 5 per-review SPLADE vectors of each bundle (SPLADE pools by max, so this is the untruncated query)."""
    out = torch.zeros((len(R), D.shape[1]), dtype=torch.float16, device="cuda")
    for s in range(0, len(R), chunk):
        V = encode(model, tok, [clean(v["text"]) for r in R[s:s + chunk] for v in r["reviews"]], 256, 32)
        out[s:s + chunk] = V.view(-1, 5, V.shape[1]).amax(1); del V
    return out


V = {"concat": (encode(model, tok, [query_text(r) for r in train], 512, 16), encode(model, tok, [query_text(r) for r in test], 512, 16))}
V["review_max"] = (per_review(train), per_review(test))
print(f"encoded {time.time() - t00:.0f}s", flush=True)
log = {}
for k, (Qa, _) in V.items():  # dev retrieval: does the untruncated query help the retriever?
    for name, rows in (("last1000", np.arange(len(train) - DEV, len(train))), ("team_dev", team)):
        log[f"dev_r10_{k}_{name}"] = recall10(Qa[torch.from_numpy(rows).cuda()], D, gold[rows])
print({k: v for k, v in log.items()}, flush=True)

docs = lambda R: " ".join(clean(x["text"]) for x in R["reviews"])
tf = TfidfVectorizer(sublinear_tf=True, min_df=2, stop_words="english", dtype=np.float32).fit([docs(r) for r in train] + [docs(r) for r in test])
XA, XQ = tf.transform([docs(r) for r in train]), tf.transform([docs(r) for r in test])
del D; torch.cuda.empty_cache()
for Qa, Qt in V.values():  # cosine: normalise in place, in chunks (a full float copy would not fit next to the rest on a T4)
    for X in (Qa, Qt):
        for s in range(0, len(X), 2000): X[s:s + 2000] /= X[s:s + 2000].float().norm(dim=1, keepdim=True).clamp(min=1e-6).half()
B = {k: Qa for k, (Qa, _) in V.items()}; T = {k: Qt for k, (_, Qt) in V.items()}
rz = lambda Z: (Z - Z.mean(1, keepdims=True)) / Z.std(1, keepdims=True)


def zrows(rows, test_side):
    """Row-wise z-scores against the 20000 train bundles, per variant (own bundle excluded for train-side rows)."""
    out = {}
    xt = (XQ[rows] if test_side else XA[rows]) @ XA.T; out["tfidf"] = rz(xt.toarray())
    for k in V:
        q = T[k][torch.from_numpy(rows).cuda()] if test_side else B[k][torch.from_numpy(rows).cuda()]
        out[k] = rz((q @ B[k].T).float().cpu().numpy())
    out["tfidf+review_max"] = rz(out["tfidf"] + out["review_max"]); out["tfidf+concat"] = rz(out["tfidf"] + out["concat"])
    if not test_side:
        for Z in out.values(): Z[np.arange(len(rows)), rows] = -99.0
    return out


best = {}; arg = {}; null = {}
for s in range(0, len(test), 1000):
    rows = np.arange(s, min(s + 1000, len(test))); Z = zrows(rows, True)
    for k, z in Z.items():
        best.setdefault(k, []).append(z.max(1)); arg.setdefault(k, []).append(np.argsort(-z, 1)[:, :50]); arg.setdefault(k + "_z", []).append(-np.sort(-z, 1)[:, :50])
for s in range(0, len(unseen), 1000):
    for k, z in zrows(unseen[s:s + 1000], False).items(): null.setdefault(k, []).append(z.max(1))
best = {k: np.concatenate(v) for k, v in best.items()}; null = {k: np.concatenate(v) for k, v in null.items()}
est = {k: {str(fp): int((best[k] >= np.quantile(null[k], 1 - fp)).sum() - fp * len(test)) for fp in (0.1, 0.05, 0.02, 0.01)} for k in best}
log["memory_estimated_true_matches"] = est
top1 = {k: np.concatenate(arg[k])[:, 0] for k in best}
log["top1_agreement_vs_tfidf"] = {k: float((top1[k] == top1["tfidf"]).mean()) for k in best}
for k, v in est.items(): print(f"{k:18s}", v, flush=True)
win = max(est, key=lambda k: est[k]["0.02"]); log["best_variant"] = win
np.savez(os.path.join(O, "test_mem_top50.npz"), idx=np.concatenate(arg[win]).astype(np.int32), z=np.concatenate(arg[win + "_z"]).astype(np.float16),
         **{f"idx_{k}": np.concatenate(arg[k])[:, :10].astype(np.int32) for k in best})
log["seconds"] = time.time() - t00; json.dump(log, open(os.path.join(O, "metrics.json"), "w"), indent=1); print("done", log["best_variant"], flush=True)

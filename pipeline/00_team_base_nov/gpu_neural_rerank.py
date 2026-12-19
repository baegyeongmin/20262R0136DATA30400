"""Small CPU NN reranker over a COMPLETED, verified gpu_ltr_rebuild run only.

    python gpu_neural_rerank.py self-test
    python gpu_neural_rerank.py --data-dir D --ltr-run LTR --run-dir NEW train
    python gpu_neural_rerank.py --data-dir D --ltr-run LTR --run-dir NEW train --resume
    python gpu_neural_rerank.py --data-dir D --ltr-run LTR --run-dir NEW predict

Requires completed LTR prepare.json + selection.json, the 312-feature fit/dev
memmaps, candidate matrices, alignment and frozen ranker.txt/dev score export.
Predict additionally requires COMPLETED LTR predict output, its CSV/receipt and
all test feature chunk receipts. Missing/stale artifacts fail; no feature jobs,
old-cache imports, refits, extra data, network or GPU work ever start here.
Dataset files are SHA-hashed as bytes only; no dataset/review JSON is decoded.
Labels/query/catalog order come from verified LTR alignment/output artifacts.

Reuses the EXACT Ranker (624->64/LN/ReLU/dropout.15->32/ReLU->1) and transform
definitions from next_neural.py by compiling only those AST nodes. Importing the
legacy command pipelines (and their old common/cache globals) is avoided. Loss,
EMA and schedule follow refined_neural.py: .5 hard32 softmax + .5 full400 softmax,
AdamW lr .001/WD .03, clip5, EMA .995, epoch cosine T_max12 eta_min .00005.
Fixed seed42/4 CPU threads, query batches 32 (or --batch-size 64), no AMP.
Sign-log mean/std use first <=128 covered FIT rows, all 400 candidates, std>=.03.
No dev/audit statistics enter normalization. Only the original 16k OOF fit rows
with an EXISTING positive train; missing positives are excluded, never injected.

At every epoch raw and EMA score ALL 400 dev candidates. Selection considers
standalone NN and LGBM-weight1 + NN-weight {.25,.5,1} RRF (offset30, rank zero
term 1/31). Strict improvements only; ties retain earlier epoch/raw/trial.
Stops at 12 epochs or after >=6 epochs and >=4 since best. Frozen LGBM alone is
reported, not a selectable replacement. Dev is selection-biased, never an audit.

best.pt AND last.pt contain optimizer/scheduler/raw/EMA/RNG/normalization/config/
verified input fingerprints. Saves are atomic, every --save-every batches and
before/after dev evaluation; a crash replays at most work since the last save.
Best includes the selected inference state. Resume reconciles an evaluated best
ahead of a pre-evaluation last checkpoint, without losing its history/export.
The same learning/evaluation/save configuration is required on resume.

Exports dev_scores.npz/test_scores.npz have pool, scores, query_ids,
checkpoint_sha256 (=best.pt SHA), model_sha256, data_hashes_json and a SAME
split-independent scoring_config_json containing LGBM SHA, nnvariant, frozen
weights, normalization and source hashes. Scores are the selected combined RRF
matrix (standalone is NN-only RRF, with identical NN ranking). Feed this combined
source to gpu_late_fusion --ltr-scores; retain real CE as its separate --ce-scores.
Predict recomputes frozen LGBM and selected NN on verified test features, writes
CSV + receipts. Scores are cached in atomic, hash-verified query chunks.

Memory: mmap + query chunks; default --memory-gb 3, bounded 32/64-query batches.
Linux read-only mmap pages are advised away after batches to avoid accumulating
the entire 8+GiB fit file in RSS. This is an RSS guard, not an OS hard cap; real
runtime/RAM are unmeasured. Full artifact hashing is I/O-heavy. No input is edited.
No actual training runs on import. self-test fabricates tiny 400-product pools,
tests weight updates, exact resume, normalization, export/alignment and tampering.
Numeric stdout only. Errors: 1 unexpected/dependency, 2 config, 3 missing/schema,
4 overwrite refused, 6 nonfinite, 7 hash/order/OOF mismatch, 9 memory budget.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import copy
import csv
import gc
import hashlib
import json
import math
import mmap
import os
from pathlib import Path
import random
import sys
import tempfile
import time
import warnings

sys.dont_write_bytecode = True
warnings.filterwarnings("ignore")
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import lightgbm as lgb
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
VERSION, SEED, K, WIDTH = 1, 42, 400, 312
WEIGHTS = (.25, .5, 1.)
SOURCES = (Path(__file__).name, "next_neural.py", "refined_neural.py")


class NeuralError(Exception):
    def __init__(self, code): self.code = code


class Interrupted(Exception):
    """Synthetic-test-only simulated disconnect."""


def require(value, code=3):
    if not value: raise NeuralError(code)


def emit(**values):
    require(all(isinstance(v, (int, float)) and math.isfinite(v) for v in values.values()), 6)
    print(json.dumps(values, sort_keys=True), flush=True)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""): h.update(chunk)
    return h.hexdigest()


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def array_hash(value):
    h = hashlib.sha256()
    h.update(str(value.dtype).encode()); h.update(str(value.shape).encode())
    h.update(memoryview(np.ascontiguousarray(value)).cast("B"))
    return h.hexdigest()


def read(path):
    require(Path(path).is_file())
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def atomic_torch(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(value, tmp); os.replace(tmp, path)


def atomic_npz(path, **values):
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f: np.savez(f, **values)
    os.replace(tmp, path)


def code_hashes():
    return {name: digest(ROOT / name) for name in SOURCES}


def seed_all():
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    torch.set_num_threads(4)


def rng_state():
    return {"python":random.getstate(), "numpy":np.random.get_state(), "torch":torch.get_rng_state()}


def restore_rng(value):
    random.setstate(value["python"]); np.random.set_state(value["numpy"]); torch.set_rng_state(value["torch"])


def recipe():
    source = ROOT / "next_neural.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    nodes = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef))
             and n.name in ("Ranker", "transform")]
    require(len(nodes) == 2)
    env = {"__name__":"_gpu_neural_recipe", "np":np, "torch":torch, "nn":nn}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), env)
    return env["Ranker"], env["transform"]


Ranker, transform = recipe()


def memory_guard(args):
    try:
        import psutil
        rss = psutil.Process().memory_info().rss
    except ImportError:
        rss = 0
    require(rss <= args.memory_gb * 1024 ** 3, 9)
    return rss


def discard_pages(*values):
    if hasattr(mmap, "MADV_DONTNEED"):
        for value in values:
            if isinstance(value, np.memmap):
                with contextlib.suppress(OSError, ValueError, AttributeError):
                    value._mmap.madvise(mmap.MADV_DONTNEED)


def close_maps(values):
    for value in values:
        if isinstance(value, np.memmap): value._mmap.close()


def verified_file(root, name, expected):
    path = (root / name).resolve()
    require(path.is_relative_to(root) and path.is_file() and digest(path) == expected, 7)


def validate_candidates(candidates, count, catalog=50000):
    require(candidates.shape == (count, K) and np.issubdtype(candidates.dtype, np.integer), 7)
    for start in range(0, count, 128):
        part = candidates[start:start+128]
        require(part.min() >= 0 and part.max() < catalog
                and all(len(np.unique(row)) == K for row in part), 7)


def inputs(args):
    root = args.ltr_run
    run = read(root / "run.json")
    fp = run.pop("fingerprint")
    require(signature(run) == fp and run["version"] == 1 and run["seed"] == SEED, 7)
    run["fingerprint"] = fp
    require(run["width"] == WIDTH and run["candidates"] == K
            and run["folds"] == 4 and run["word_epochs"] == 3, 7)
    require(set(run["data"])=={"catalog.json","train_gold.json","test_queries.json"}
            and {"gpu_ltr_rebuild.py","common.py","next_words.py","crossfit_rank.py"}<=set(run["code"]),7)
    for name, sha in run["code"].items(): verified_file(ROOT, name, sha)
    # Stream bytes only: no catalog/train/test JSON decoding occurs in this file.
    for name, sha in run["data"].items(): verified_file(args.data_dir, name, sha)
    prepared, selected = read(root / "prepare.json"), read(root / "selection.json")
    require(prepared["fingerprint"] == selected["fingerprint"] == fp
            and prepared["features"] == WIDTH and prepared["fit_in_sample_features"] is False
            and prepared["audit_scored"] is False and selected["oof_fit_features"] is True
            and selected["fit_only"] is True and selected["audit_used"] is False
            and selected["feature_width"] == WIDTH and selected["candidate_count"] == K, 7)
    required = {"features_fit.npy","features_dev.npy","candidates_fit.npy","candidates_dev.npy","alignment.npz"}
    require(required <= prepared["artifacts"].keys(), 7)
    for name, sha in prepared["artifacts"].items(): verified_file(root, name, sha)
    verified_file(root, "ranker.txt", selected["model_sha256"])
    verified_file(root, "dev_scores.npz", selected["dev_scores_sha256"])
    with np.load(root / "alignment.npz", allow_pickle=False) as a:
        alignment = {name:a[name] for name in ("fit_indices","dev_indices","fit_labels","dev_labels",
                    "fit_query_ids","dev_query_ids","catalog_item_ids")}
    require(len(alignment["fit_indices"]) == len(alignment["fit_labels"]) == 16000
            and len(alignment["dev_indices"]) == len(alignment["dev_labels"]) == 2000
            and len(alignment["catalog_item_ids"]) == 50000, 7)
    require(len(np.unique(alignment["catalog_item_ids"]))==50000
            and alignment["fit_indices"].min()>=0 and alignment["fit_indices"].max()<20000
            and alignment["dev_indices"].min()>=0 and alignment["dev_indices"].max()<20000,7)
    require(len(np.unique(alignment["fit_indices"])) == 16000
            and len(np.unique(alignment["dev_indices"])) == 2000
            and not np.intersect1d(alignment["fit_indices"],alignment["dev_indices"]).size, 7)
    for split, count in (("fit",16000),("dev",2000)):
        require(alignment[split+"_query_ids"].shape == (count,)
                and len(np.unique(alignment[split+"_query_ids"])) == count
                and alignment[split+"_labels"].min() >= 0 and alignment[split+"_labels"].max() < 50000, 7)
    # Validate explicit inner-fold exclusion records as well as source/prepare hashes.
    fit_set = set(alignment["fit_indices"].tolist())
    seen = []
    for i in range(4):
        proof = read(root / "contexts" / f"fold_{i}" / "fold.json")
        tr, val = set(proof["training"]), set(proof["validation"])
        require(tr | val == fit_set and not tr & val and tr and val
                and proof["global_dev_excluded"] and proof["global_audit_excluded"]
                and proof["checkpoint_selection"] is False, 7)
        seen.extend(proof["validation"])
    require(len(seen) == len(set(seen)) == 16000 and set(seen) == fit_set, 7)
    arrays = {}
    for split, count in (("fit",16000),("dev",2000)):
        arrays[split] = np.load(root / f"features_{split}.npy", mmap_mode="r", allow_pickle=False)
        arrays[split+"_candidates"] = np.load(root / f"candidates_{split}.npy", mmap_mode="r", allow_pickle=False)
        require(arrays[split].shape == (count,K,WIDTH) and arrays[split].dtype == np.float32, 7)
        validate_candidates(arrays[split+"_candidates"],count)
    with np.load(root / "dev_scores.npz",allow_pickle=False) as z:
        require(str(z["model_sha256"]) == selected["model_sha256"]
                and z["query_ids"].tolist() == alignment["dev_query_ids"].tolist()
                and np.array_equal(z["pool"],arrays["dev_candidates"])
                and json.loads(str(z["data_hashes_json"])) == run["data"]
                and json.loads(str(z["scoring_config_json"]))["fingerprint"] == fp, 7)
        base = z["scores"].astype(np.float32)
    require(base.shape == (2000,K) and np.isfinite(base).all(), 6)
    source = {"ltr_fingerprint":fp, "ltr_run_sha256":digest(root/"run.json"),
              "prepared_sha256":digest(root/"prepare.json"), "selection_sha256":digest(root/"selection.json"),
              "lgbm_sha256":selected["model_sha256"], "alignment_sha256":digest(root/"alignment.npz"),
              "artifacts":prepared["artifacts"], "data_hashes":run["data"], "ltr_code_hashes":run["code"],
              "nn_code_hashes":code_hashes()}
    source["fingerprint"] = signature(source)
    return {"source":source,"run":run,"alignment":alignment,"arrays":arrays,"base":base}


def fit_rows(pool, labels):
    mask = pool == labels[:,None]
    require((mask.sum(1) <= 1).all(), 7)
    return np.flatnonzero(mask.any(1)), mask


def normalization(x, covered, original_indices):
    sample = covered[:min(128,len(covered))]
    require(len(sample)>0)
    values = np.asarray(x[sample])
    require(np.isfinite(values).all(),6)
    z = np.sign(values)*np.log1p(np.abs(values))
    mean, std = z.mean((0,1)), np.maximum(z.std((0,1)),.03)
    require(np.isfinite(mean).all() and np.isfinite(std).all(),6)
    return mean.astype(np.float32),std.astype(np.float32),np.asarray(original_indices)[sample]


def network_scores(model,x,mean,std,batch):
    model.eval()
    scores = np.empty(x.shape[:2],np.float32)
    with torch.inference_mode():
        for start in range(0,len(x),batch):
            values = np.asarray(x[start:start+batch])
            require(np.isfinite(values).all(),6)
            scores[start:start+len(values)] = model(transform(values,mean,std)).numpy()
            discard_pages(x)
    require(np.isfinite(scores).all(),6)
    return scores


def ranks(scores):
    order = np.argsort(-scores,axis=1,kind="stable")
    out = np.empty(order.shape,np.int32)
    np.put_along_axis(out,order,np.broadcast_to(np.arange(scores.shape[1]),scores.shape),1)
    return out


def combine(base, neural, choice):
    nn_term = 1. / (31. + ranks(neural))
    value = choice["nn_weight"]*nn_term
    if choice["lgbm_weight"]:
        value += choice["lgbm_weight"]/(31.+ranks(base))
    return value.astype(np.float32)


def recall(pool,scores,labels):
    top = np.argsort(-scores,axis=1,kind="stable")[:,:10]
    return float(np.mean(np.any(np.take_along_axis(pool,top,1)==labels[:,None],1)))


def evaluate_epoch(raw,ema,x,pool,labels,base,mean,std,batch,epoch):
    trials, best = [], None
    for variant,model in (("raw",raw),("ema",ema)):
        predicted = network_scores(model,x,mean,std,batch)
        for lgbm_weight,weight in ((0.,1.),*((1.,w) for w in WEIGHTS)):
            choice={"epoch":epoch,"nn_variant":variant,"lgbm_weight":lgbm_weight,"nn_weight":weight,"offset":30}
            score=recall(pool,combine(base,predicted,choice),labels)
            trial={**choice,"dev_recall_at_10":score}
            trials.append(trial)
            if best is None or score>best["dev_recall_at_10"]: best=trial
        emit(epoch=epoch,variant=0 if variant=="raw" else 1,
             standalone_recall_at_10=trials[-4]["dev_recall_at_10"],
             best_variant_recall_at_10=max(v["dev_recall_at_10"] for v in trials[-4:]))
    return trials,best


def train_config(args,width):
    return {"seed":SEED,"width":width,"pool":K,"epochs":12,"batch_size":args.batch_size,
            "eval_batch_size":args.eval_batch_size,"save_every":args.save_every,"lr":.001,"weight_decay":.03,
            "ema":.995,"cosine_epochs":12,"eta_min":.00005,"hard_negatives":32,"hard_loss_weight":.5,
            "full_loss_weight":.5,"clip_norm":5.,"minimum_epochs":6,"patience":4,"threads":4,
            "memory_gb":args.memory_gb}


def load_checkpoint(path,source,config):
    require(path.is_file(),7)
    value=torch.load(path,map_location="cpu",weights_only=False)  # trusted own run only
    require(value["version"]==VERSION and value["source"]==source and value["config"]==config,7)
    return value


class Trainer:
    def __init__(self,root,source,config,mean,std,checkpoint=None):
        self.root,self.source,self.config=root,source,config
        root.mkdir(parents=True,exist_ok=True)
        self.raw=Ranker(config["width"]); self.ema=copy.deepcopy(self.raw)
        for p in self.ema.parameters(): p.requires_grad_(False)
        self.optimizer=torch.optim.AdamW(self.raw.parameters(),lr=.001,weight_decay=.03)
        self.schedule=torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer,T_max=12,eta_min=.00005)
        self.mean,self.std=mean,std
        self.state={"epoch":0,"cursor":0,"step":0,"evaluated":0,"history":[],"best":None,
                    "loss_sum":0.,"loss_count":0}
        if checkpoint is not None:
            self.raw.load_state_dict(checkpoint["raw"],strict=True); self.ema.load_state_dict(checkpoint["ema"],strict=True)
            self.optimizer.load_state_dict(checkpoint["optimizer"]); self.schedule.load_state_dict(checkpoint["scheduler"])
            self.mean,self.std=checkpoint["mean"],checkpoint["std"]
            self.state=checkpoint["state"]
            restore_rng(checkpoint["rng"])

    def payload(self):
        return {"version":VERSION,"source":self.source,"config":self.config,"state":self.state,
                "raw":self.raw.state_dict(),"ema":self.ema.state_dict(),"optimizer":self.optimizer.state_dict(),
                "scheduler":self.schedule.state_dict(),"rng":rng_state(),"mean":self.mean,"std":self.std}

    def save_last(self):
        atomic_torch(self.root/"last.pt",self.payload())

    def run(self,x,pool,labels,dev,dev_pool,dev_labels,base,max_epochs=12,stop_after=None):
        covered,mask=fit_rows(pool,labels)
        require(len(covered)>0)
        if not (self.root/"last.pt").exists(): self.save_last()
        while True:
            state=self.state
            if state["evaluated"]<state["epoch"]:
                trials,choice=evaluate_epoch(self.raw,self.ema,dev,dev_pool,dev_labels,base,
                                             self.mean,self.std,self.config["eval_batch_size"],state["epoch"])
                record={"epoch":state["epoch"],"trials":trials,
                        "loss":state["loss_sum"]/max(1,state["loss_count"])}
                state["history"].append(record); state["evaluated"]=state["epoch"]
                if state["best"] is None or choice["dev_recall_at_10"]>state["best"]["dev_recall_at_10"]:
                    state["best"]=choice
                    selected=self.raw if choice["nn_variant"]=="raw" else self.ema
                    payload=self.payload(); payload["chosen_state_dict"]=selected.state_dict()
                    atomic_torch(self.root/"best.pt",payload)
                self.save_last()
                atomic_json(self.root/"history.json",state["history"])
                emit(epoch=state["epoch"],best_epoch=state["best"]["epoch"],
                     selected_dev_recall_at_10=state["best"]["dev_recall_at_10"])
            if state["epoch"]>=max_epochs or (state["epoch"]>=6 and state["epoch"]-state["best"]["epoch"]>=4):
                return state
            # Replay the tiny sequence of epoch permutations to match the old
            # default_rng(42) stream without persisting an in-flight order array.
            order_rng=np.random.default_rng(SEED)
            for _ in range(state["epoch"]+1): order=order_rng.permutation(covered)
            batches=math.ceil(len(order)/self.config["batch_size"])
            if state["cursor"]==0:
                state["loss_sum"],state["loss_count"]=0.,0
            self.raw.train()
            for b in range(state["cursor"],batches):
                ids=order[b*self.config["batch_size"]:(b+1)*self.config["batch_size"]]
                values=np.asarray(x[ids]); require(np.isfinite(values).all(),6)
                score=self.raw(transform(values,self.mean,self.std)); positive=torch.from_numpy(mask[ids])
                gold=score[positive].unsqueeze(1)
                hard=score.masked_fill(positive,-1e4).topk(32,dim=1).values
                loss=.5*F.cross_entropy(torch.cat([gold,hard],dim=1),torch.zeros(len(ids),dtype=torch.long))
                loss+=.5*F.cross_entropy(score,torch.from_numpy(mask[ids].argmax(1)))
                require(torch.isfinite(loss).item(),6)
                self.optimizer.zero_grad(); loss.backward()
                norm=torch.nn.utils.clip_grad_norm_(self.raw.parameters(),5.)
                require(torch.isfinite(norm).item(),6)
                self.optimizer.step()
                with torch.no_grad():
                    for averaged,current in zip(self.ema.parameters(),self.raw.parameters()):
                        averaged.mul_(.995).add_(current,alpha=.005)
                state["cursor"]=b+1; state["step"]+=1
                state["loss_sum"]+=float(loss.detach()); state["loss_count"]+=1
                discard_pages(x,pool)
                if state["step"]%self.config["save_every"]==0:
                    memory_guard(argparse.Namespace(memory_gb=self.config["memory_gb"]))
                    self.save_last()
                    emit(epoch=state["epoch"]+1,step=state["step"],loss=float(loss.detach()))
                    if stop_after is not None and state["step"]>=stop_after: raise Interrupted()
            self.schedule.step(); state["epoch"]+=1; state["cursor"]=0
            self.save_last()  # safe trained epoch before raw/EMA evaluation


def resumed_checkpoint(root,source,config):
    if not (root/"last.pt").is_file():
        # best.pt also holds complete raw/EMA/optimizer/RNG state, so a backup of
        # best alone can recover its selected epoch without inventing state.
        return load_checkpoint(root/"best.pt",source,config)
    last=load_checkpoint(root/"last.pt",source,config)
    if (root/"best.pt").exists():
        best=load_checkpoint(root/"best.pt",source,config)
        # Best includes COMPLETE training state after its evaluation. Prefer it
        # only when it is ahead of the saved pre-evaluation last state.
        if (best["state"]["step"],best["state"]["evaluated"])>(last["state"]["step"],last["state"]["evaluated"]):
            last=best
        require(last["state"]["best"] is None or best["state"]["best"]["dev_recall_at_10"]
                >=last["state"]["best"]["dev_recall_at_10"],7)
    else:
        require(last["state"]["best"] is None,7)
    return last


def scoring_config(source,best,normalization_sha):
    choice=best["state"]["best"]
    return {"model":"next_neural.Ranker64_32","feature_width":best["config"]["width"],"candidates":K,
            "nnvariant":choice["nn_variant"],"lgbm_sha256":source["lgbm_sha256"],
            "lgbm_weight":choice["lgbm_weight"],"frozenweight":choice["nn_weight"],"offset":30,
            "normalization_sha256":normalization_sha,"ltr_fingerprint":source["ltr_fingerprint"],
            "prepared_sha256":source["prepared_sha256"],"nn_source_fingerprint":source["fingerprint"],
            "code_hashes":source["nn_code_hashes"],"selection_biased_dev":True}


def export(path,pool,scores,query_ids,best_sha,source,config):
    require(pool.shape==scores.shape and len(query_ids)==len(pool)
            and np.isfinite(scores).all() and len(np.unique(query_ids))==len(query_ids),7)
    atomic_npz(path,pool=np.asarray(pool),scores=scores.astype(np.float32),query_ids=np.asarray(query_ids,dtype=str),
               checkpoint_sha256=np.array(best_sha),model_sha256=np.array(best_sha),
               data_hashes_json=np.array(json.dumps(source["data_hashes"],sort_keys=True)),
               scoring_config_json=np.array(json.dumps(config,sort_keys=True)))


def train(args):
    require(not (args.run_dir/"selection.json").exists() or args.resume,4)
    bundle=inputs(args)
    source,arrays,alignment=bundle["source"],bundle["arrays"],bundle["alignment"]
    config=train_config(args,WIDTH)
    run_path=args.run_dir/"run.json"
    if args.resume:
        require(read(run_path)=={"source":source,"config":config},7)
    else:
        require(not args.run_dir.exists() or not any(args.run_dir.iterdir()),4)
        args.run_dir.mkdir(parents=True,exist_ok=True)
        atomic_json(run_path,{"source":source,"config":config})
    seed_all()
    durable=(args.run_dir/"last.pt").is_file() or (args.run_dir/"best.pt").is_file()
    if args.resume and durable:
        checkpoint=resumed_checkpoint(args.run_dir,source,config)
        mean,std=checkpoint["mean"],checkpoint["std"]
        require((args.run_dir/"normalization.npz").is_file(),7)
    else:
        checkpoint=None
        covered,_=fit_rows(arrays["fit_candidates"],alignment["fit_labels"])
        mean,std,sample=normalization(arrays["fit"],covered,alignment["fit_indices"])
        normalization_path=args.run_dir/"normalization.npz"
        if normalization_path.exists():
            with np.load(normalization_path,allow_pickle=False) as z:
                require(np.array_equal(z["mean"],mean) and np.array_equal(z["std"],std)
                        and np.array_equal(z["fit_sample_original_indices"],sample),7)
        else:
            atomic_npz(normalization_path,mean=mean,std=std,fit_sample_original_indices=sample)
    with np.load(args.run_dir/"normalization.npz",allow_pickle=False) as z:
        require(np.array_equal(z["mean"],mean) and np.array_equal(z["std"],std),7)
    atomic_json(args.run_dir/"environment.json",{"torch":torch.__version__,"numpy":np.__version__,
                "lightgbm":lgb.__version__,"device":"cpu","threads":4,"memory_gb":args.memory_gb})
    emit(lgbm_dev_recall_at_10=recall(arrays["dev_candidates"],bundle["base"],alignment["dev_labels"]))
    trainer=Trainer(args.run_dir,source,config,mean,std,checkpoint)
    discard_pages(arrays["fit"]); memory_guard(args)
    with threadpool_limits(limits=4):
        trainer.run(arrays["fit"],arrays["fit_candidates"],alignment["fit_labels"],arrays["dev"],
                    arrays["dev_candidates"],alignment["dev_labels"],bundle["base"])
    best=load_checkpoint(args.run_dir/"best.pt",source,config)
    model=Ranker(WIDTH); model.load_state_dict(best["chosen_state_dict"],strict=True)
    scores=network_scores(model,arrays["dev"],best["mean"],best["std"],args.eval_batch_size)
    combined=combine(bundle["base"],scores,best["state"]["best"])
    best_sha=digest(args.run_dir/"best.pt")
    frozen=scoring_config(source,best,digest(args.run_dir/"normalization.npz"))
    export(args.run_dir/"dev_scores.npz",arrays["dev_candidates"],combined,alignment["dev_query_ids"],best_sha,source,frozen)
    require(abs(recall(arrays["dev_candidates"],combined,alignment["dev_labels"])
                -best["state"]["best"]["dev_recall_at_10"])<1e-12,7)
    atomic_json(args.run_dir/"selection.json",{"source_fingerprint":source["fingerprint"],"config":config,
                "best_sha256":best_sha,"best":best["state"]["best"],"scoring_config":frozen,
                "normalization_sha256":digest(args.run_dir/"normalization.npz"),
                "dev_scores_sha256":digest(args.run_dir/"dev_scores.npz"),"selection_biased_dev":True,
                "lgbm_dev_recall_at_10":recall(arrays["dev_candidates"],bundle["base"],alignment["dev_labels"]),
                "fit_only":True,"audit_scored":False})
    close_maps(arrays.values())
    emit(training_complete=1,best_epoch=best["state"]["best"]["epoch"],
         dev_recall_at_10=best["state"]["best"]["dev_recall_at_10"])


def verified_test(args,bundle):
    root,run=args.ltr_run,bundle["run"]
    proof=read(root/"prediction_receipt.json")
    require(proof["fingerprint"]==run["fingerprint"] and proof["model_sha256"]==bundle["source"]["lgbm_sha256"]
            and proof["source_hashes"]==run["data"] and proof["code_hashes"]==run["code"]
            and proof["gold_injected"] is False,7)
    verified_file(root,"predictions.csv",proof["csv_sha256"])
    verified_file(root,"test_scores.npy",proof["scores_sha256"])
    query_ids=[]
    with (root/"predictions.csv").open(encoding="utf-8",newline="") as f:
        reader=csv.reader(f)
        require(next(reader)==["query_id"]+[f"item_id_{i}" for i in range(1,11)],7)
        for row in reader:
            require(len(row)==11,7); query_ids.append(row[0])
    require(len(query_ids)==len(set(query_ids))==19858,7)
    x=np.load(root/"features_test.npy",mmap_mode="r",allow_pickle=False)
    pool=np.load(root/"candidates_test.npy",mmap_mode="r",allow_pickle=False)
    require(x.shape==(19858,K,WIDTH) and x.dtype==np.float32,7)
    validate_candidates(pool,19858)
    context=signature({"run":run["fingerprint"],"split":"test","word_model":run["words_model"]})
    chunk_size=run["chunk_size"]
    for start in range(0,len(x),chunk_size):
        end=min(len(x),start+chunk_size)
        chunk=read(root/"contexts"/"test"/f"chunk_{start:07d}.json")
        key=signature({"context":context,"start":start,"end":end,"pool":array_hash(pool[start:end])})
        require(chunk["key"]==key and chunk["features"]==array_hash(x[start:end]),7)
        discard_pages(x)
    with np.load(root/"test_scores.npz",allow_pickle=False) as z:
        require(z["query_ids"].tolist()==query_ids and np.array_equal(z["pool"],pool)
                and str(z["model_sha256"])==bundle["source"]["lgbm_sha256"],7)
    return x,pool,np.asarray(query_ids,dtype=str)


def score_chunks(args,model,booster,x,pool,query_ids,best,source,best_sha,normalization_sha):
    directory=args.run_dir/"test_chunks"; directory.mkdir(exist_ok=True)
    frozen=scoring_config(source,best,normalization_sha)
    key={"source":source["fingerprint"],"best_sha256":best_sha,"scoring_config":frozen,
         "query_order":array_hash(query_ids),"eval_batch_size":args.eval_batch_size}
    key["fingerprint"]=signature(key)
    manifest=directory/"manifest.json"
    if manifest.exists(): require(read(manifest)==key,7)
    else: atomic_json(manifest,key)
    scores=np.empty(pool.shape,np.float32)
    for start in range(0,len(x),args.eval_batch_size):
        end=min(len(x),start+args.eval_batch_size)
        stamp=directory/f"{start:07d}.json"; path=directory/f"{start:07d}.npz"
        chunk_key=signature({"run":key["fingerprint"],"start":start,"end":end,
                             "features":array_hash(x[start:end]),"pool":array_hash(pool[start:end])})
        if stamp.exists():
            proof=read(stamp)
            require(proof["key"]==chunk_key and path.is_file() and digest(path)==proof["sha256"],7)
            with np.load(path,allow_pickle=False) as z: part=z["scores"]
        else:
            nn_scores=network_scores(model,np.asarray(x[start:end]),best["mean"],best["std"],args.eval_batch_size)
            values=booster.predict(np.asarray(x[start:end]).reshape(-1,x.shape[-1]),num_threads=4)
            base=np.asarray(values,dtype=np.float32).reshape(end-start,K)
            part=combine(base,nn_scores,best["state"]["best"])
            atomic_npz(path,scores=part)
            atomic_json(stamp,{"key":chunk_key,"sha256":digest(path)})
        require(part.shape==(end-start,K) and np.isfinite(part).all(),6)
        scores[start:end]=part
        discard_pages(x); memory_guard(args)
        if start%(args.eval_batch_size*16)==0: emit(scored_queries=end,total=len(x))
    return scores,frozen


def write_csv(path,query_ids,catalog_ids,predictions):
    require(not path.exists(),4)
    require(predictions.shape==(len(query_ids),10) and predictions.min()>=0 and predictions.max()<len(catalog_ids),7)
    require(all(len(np.unique(row))==10 for row in predictions),7)
    tmp=path.with_name(path.name+".tmp")
    columns=["query_id"]+[f"item_id_{i}" for i in range(1,11)]
    with tmp.open("w",encoding="utf-8",newline="") as f:
        writer=csv.writer(f); writer.writerow(columns)
        for q,ids in zip(query_ids,predictions): writer.writerow([str(q)]+[str(catalog_ids[i]) for i in ids])
    with tmp.open(encoding="utf-8",newline="") as f:
        reader=csv.reader(f); require(next(reader)==columns,7); count=0
        for count,row in enumerate(reader,1):
            require(count<=len(query_ids) and row==[str(query_ids[count-1])]
                    +[str(catalog_ids[i]) for i in predictions[count-1]],7)
        require(count==len(query_ids),7)
    os.replace(tmp,path)


def predict(args):
    require(not (args.run_dir/"predictions.csv").exists(),4)
    bundle=inputs(args); source=bundle["source"]
    selected=read(args.run_dir/"selection.json"); config=selected["config"]
    require(selected["source_fingerprint"]==source["fingerprint"]
            and digest(args.run_dir/"best.pt")==selected["best_sha256"]
            and digest(args.run_dir/"normalization.npz")==selected["normalization_sha256"],7)
    require(read(args.run_dir/"run.json")=={"source":source,"config":config},7)
    verified_file(args.run_dir,"dev_scores.npz",selected["dev_scores_sha256"])
    best=load_checkpoint(args.run_dir/"best.pt",source,config)
    with np.load(args.run_dir/"normalization.npz",allow_pickle=False) as z:
        require(np.array_equal(z["mean"],best["mean"]) and np.array_equal(z["std"],best["std"]),7)
    require(args.eval_batch_size==config["eval_batch_size"],7)
    seed_all(); model=Ranker(WIDTH); model.load_state_dict(best["chosen_state_dict"],strict=True)
    close_maps(bundle["arrays"].values())
    x,pool,query_ids=verified_test(args,bundle)
    booster=lgb.Booster(model_file=str(args.ltr_run/"ranker.txt"))
    with threadpool_limits(limits=4):
        scores,frozen=score_chunks(args,model,booster,x,pool,query_ids,best,source,
                                  selected["best_sha256"],selected["normalization_sha256"])
    require(frozen==selected["scoring_config"],7)
    export(args.run_dir/"test_scores.npz",pool,scores,query_ids,selected["best_sha256"],source,frozen)
    top=np.take_along_axis(pool,np.argsort(-scores,axis=1,kind="stable")[:,:10],1)
    write_csv(args.run_dir/"predictions.csv",query_ids,bundle["alignment"]["catalog_item_ids"],top)
    atomic_json(args.run_dir/"prediction_receipt.json",{"source_fingerprint":source["fingerprint"],
        "best_sha256":selected["best_sha256"],"lgbm_sha256":source["lgbm_sha256"],"scoring_config":frozen,
        "csv_sha256":digest(args.run_dir/"predictions.csv"),"scores_sha256":digest(args.run_dir/"test_scores.npz"),
        "query_order_sha256":array_hash(query_ids),"data_hashes":source["data_hashes"],
        "selection_biased_dev":True,"audit_scored":False,"gold_injected":False})
    close_maps((x,pool)); emit(prediction_complete=1,queries=len(query_ids),candidates=K)


def self_test(args):
    checks=0; seed_all()
    model=Ranker(6)
    require(model.network[0].in_features==12 and model.network[0].out_features==64
            and model.network[4].out_features==32,7)
    sample=np.zeros((2,K,6),np.float32); sample[:,:,0]=3
    t=transform(sample,np.zeros(6,np.float32),np.ones(6,np.float32)).numpy()
    require(t.shape==(2,K,12) and np.allclose(t[:,:,6:],0.,atol=1e-4)
            and np.allclose(t[:,:,0],np.log(4)),7)
    checks+=1
    rng=np.random.default_rng(SEED)
    x=rng.normal(size=(16,K,6)).astype(np.float32)
    pool=np.tile(np.arange(K),(16,1)).astype(np.int32); labels=np.arange(16,dtype=np.int32)
    for i in range(16): x[i,i,0]=8
    labels[-1]=999  # absent dev gold remains a miss
    covered,_=fit_rows(pool[:12],labels[:12])
    mean,std,normal_sample=normalization(x[:12],covered,np.arange(100,112))
    require(np.array_equal(normal_sample,np.arange(100,112)),7); checks+=1
    source={"fingerprint":"synthetic","prepared_sha256":"synthetic-prepared","lgbm_sha256":"synthetic-lgbm",
            "ltr_fingerprint":"synthetic-ltr","nn_code_hashes":code_hashes(),"data_hashes":{}}
    opts=argparse.Namespace(batch_size=4,eval_batch_size=2,save_every=1,memory_gb=3.)
    config=train_config(opts,6)
    with tempfile.TemporaryDirectory(prefix="neural_synthetic_") as temporary:
        root=Path(temporary)
        seed_all(); full=Trainer(root/"full",source,config,mean,std)
        before=full.raw.network[0].weight.detach().clone()
        full.run(x[:12],pool[:12],labels[:12],x[12:],pool[12:],labels[12:],x[12:,:,0],max_epochs=2)
        require(not torch.equal(before,full.raw.network[0].weight),7); checks+=1
        seed_all(); interrupted=Trainer(root/"resume",source,config,mean,std)
        try:
            interrupted.run(x[:12],pool[:12],labels[:12],x[12:],pool[12:],labels[12:],x[12:,:,0],max_epochs=2,stop_after=1)
        except Interrupted: pass
        else: raise NeuralError(7)
        ck=resumed_checkpoint(root/"resume",source,config)
        resumed=Trainer(root/"resume",source,config,mean,std,ck)
        resumed.run(x[:12],pool[:12],labels[:12],x[12:],pool[12:],labels[12:],x[12:,:,0],max_epochs=2)
        require(all(torch.equal(a,b) for a,b in zip(full.raw.state_dict().values(),resumed.raw.state_dict().values()))
                and all(torch.equal(a,b) for a,b in zip(full.ema.state_dict().values(),resumed.ema.state_dict().values()))
                and full.state["history"]==resumed.state["history"],7); checks+=1
        # Disconnect after evaluated best.pt but before last.pt. Recover the full
        # evaluated state/history, and also support a best-only copied backup.
        gap=root/"gap"; gap.mkdir()
        complete=load_checkpoint(root/"full"/"best.pt",source,config)
        atomic_torch(gap/"best.pt",complete)
        old=copy.deepcopy(complete); old["state"]["evaluated"]=0
        old["state"]["history"]=[]; old["state"]["best"]=None
        atomic_torch(gap/"last.pt",old)
        recovered=resumed_checkpoint(gap,source,config)
        require(recovered["state"]["evaluated"]==complete["state"]["evaluated"]
                and recovered["state"]["history"]==complete["state"]["history"],7)
        (gap/"last.pt").unlink()
        require(resumed_checkpoint(gap,source,config)["state"]["best"]==complete["state"]["best"],7)
        checks+=1
        best=load_checkpoint(root/"resume"/"best.pt",source,config)
        chosen=Ranker(6); chosen.load_state_dict(best["chosen_state_dict"])
        ns=network_scores(chosen,x[12:],mean,std,2)
        combined=combine(x[12:,:,0],ns,best["state"]["best"])
        require(recall(pool[12:],combined,labels[12:])<=.75,7); checks+=1
        class FakeBooster:
            def predict(self,values,**kwargs): return values[:,0]
        opts.run_dir=root/"exports"; opts.run_dir.mkdir()
        ids=np.array(["q12","q13","q14","q15"])
        sha=digest(root/"resume"/"best.pt")
        scores,frozen=score_chunks(opts,chosen,FakeBooster(),x[12:],pool[12:],ids,best,source,sha,"normalization")
        again,_=score_chunks(opts,chosen,FakeBooster(),x[12:],pool[12:],ids,best,source,sha,"normalization")
        require(np.array_equal(scores,again) and np.array_equal(scores,combined),7); checks+=1
        export(opts.run_dir/"dev_scores.npz",pool[12:],scores,ids,sha,source,frozen)
        with np.load(opts.run_dir/"dev_scores.npz",allow_pickle=False) as z:
            require(z["query_ids"].tolist()==ids.tolist() and z["pool"].shape==z["scores"].shape==(4,K)
                    and str(z["checkpoint_sha256"])==sha and json.loads(str(z["scoring_config_json"]))==frozen,7)
        checks+=1
        top=np.take_along_axis(pool[12:],np.argsort(-scores,axis=1,kind="stable")[:,:10],1)
        write_csv(opts.run_dir/"predictions.csv",ids,np.array([str(i) for i in range(500)]),top)
        checks+=1
        # A valid-looking stale shard with changed bytes must not be reused.
        shard=opts.run_dir/"test_chunks"/"0000000.npz"
        with shard.open("ab") as f: f.write(b"synthetic_tamper")
        try: score_chunks(opts,chosen,FakeBooster(),x[12:],pool[12:],ids,best,source,sha,"normalization")
        except NeuralError as e: require(e.code==7)
        else: raise NeuralError(7)
        checks+=1
    emit(self_test_passed=1,checks=checks)


class NumericParser(argparse.ArgumentParser):
    def error(self,message): raise NeuralError(2)


def parser_for():
    parser=NumericParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    def paths(p,suppress=False):
        default=lambda v: argparse.SUPPRESS if suppress else v
        p.add_argument("--data-dir",type=Path,default=default(Path(os.environ.get("PROJECT_DATA",
            ROOT.parent/"project_release"/"project_release"))))
        p.add_argument("--ltr-run",type=Path,default=default(None))
        p.add_argument("--run-dir",type=Path,default=default(ROOT/"gpu_runs"/"neural_rerank_seed42"))
        p.add_argument("--memory-gb",type=float,default=default(3.))
    paths(parser)
    sub=parser.add_subparsers(dest="command",required=True,parser_class=NumericParser)
    p=sub.add_parser("train"); paths(p,True)
    p.add_argument("--batch-size",type=int,choices=(32,64),default=32)
    p.add_argument("--eval-batch-size",type=int,choices=(32,64),default=64)
    p.add_argument("--save-every",type=int,default=50)
    p.add_argument("--resume",action="store_true"); p.set_defaults(func=train)
    p=sub.add_parser("predict"); paths(p,True)
    p.add_argument("--eval-batch-size",type=int,choices=(32,64),default=64); p.set_defaults(func=predict)
    for name in ("self-test","selftest"):
        p=sub.add_parser(name); paths(p,True); p.set_defaults(func=self_test)
    return parser


def main(argv=None):
    try:
        args=parser_for().parse_args(argv)
        args.data_dir=args.data_dir.expanduser().resolve(); args.run_dir=args.run_dir.expanduser().resolve()
        require(math.isfinite(args.memory_gb) and 1<=args.memory_gb<=9,2)
        if args.command not in ("self-test","selftest"):
            require(args.ltr_run is not None,2); args.ltr_run=args.ltr_run.expanduser().resolve()
            blocked=[args.data_dir,args.ltr_run]+[ROOT/n for n in ("cache","output","models",".git")]
            require(not any(args.run_dir==p or p in args.run_dir.parents for p in blocked)
                    and args.run_dir not in args.ltr_run.parents,2)
            if hasattr(args,"save_every"): require(args.save_every>0,2)
        with threadpool_limits(limits=4): args.func(args)
        return 0
    except NeuralError as error:
        emit(error_code=error.code); return error.code
    except KeyboardInterrupt:
        emit(interrupted=1); return 130
    except Exception:
        emit(error_code=1); return 1


if __name__=="__main__": sys.exit(main())

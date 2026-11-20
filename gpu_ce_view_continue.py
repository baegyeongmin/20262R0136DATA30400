"""Two-epoch review-view continuation of a COMPLETED gpu_ce_pretrained run.

    python gpu_ce_view_continue.py self-test
    python gpu_ce_view_continue.py --data-dir D --base-run CE2 --run-dir NEW prepare
    python gpu_ce_view_continue.py --data-dir D --base-run CE2 --run-dir NEW prepare --reuse-parent-dev-scores
    python gpu_ce_view_continue.py --data-dir D --run-dir NEW train
    python gpu_ce_view_continue.py --data-dir D --run-dir NEW train --resume
    python gpu_ce_view_continue.py --data-dir D --run-dir NEW predict
    python gpu_ce_view_continue.py --data-dir D --run-dir NEW --pool-run P score-pool-dev
    python gpu_ce_view_continue.py --data-dir D --run-dir NEW --pool-run P score-pool-test

Prepare validates the completed base selection/checkpoint/source/data/artifact
hashes, then atomically COPIES original model/prepared/sparse artifacts and the
selected best checkpoint into a new private root. --link-mode symlink optionally
links immutable model/prepared files instead; warmstart.pt is always copied.
Default copy survives deletion of the old runtime/run. --resume on prepare reuses
only identical verified files under the same immutable preparation plan.
Optional --reuse-parent-dev-scores copies the completed parent's dev_scores.npz
ONLY after verifying selected checkpoint SHA, exact query IDs/pool, data hashes,
ALL original scoring-config fields, prepared/token identity and finite float32
scores. Missing cache falls back to real scoring; stale metadata is refused.
It can replace ONLY a pending untouched warmstart evaluation (epoch0/step0/
evaluated-1/cursor0); never a post-training or resumed epoch1 evaluation. Explicit
model.eval() preserves the real evaluator's mode, and no Torch RNG is consumed.
--no-epoch0-cache on train forces ordinary scoring. Cache use/identity is recorded
in checkpoints/baseline/selection. Cache precision must match training precision.
No download, new data, negative pool, tokenization, feature or audit job occurs.

Train uses the selected base weights at epoch 0 (WARMSTARTED, never called frozen
pretrained), a FRESH AdamW/linear schedule for exactly 2 ADDITIONAL epochs at
lr1e-5, 7 negatives/pool30, and the existing cp.run_training engine unchanged.
The current checked-in source has no cp.train_examples function; its closure
calls ce.pair_inputs, which is the sole augmentation seam used here. Both cp and
ce are private module copies in this process. No source or other job is patched.

Only training: independently per query draw k~Uniform{1..5}, then a uniform
k-subset of its five COMPLETE [review tokens, SEP] groups. Retain selected groups
in original order after CLS; never truncate/re-budget/re-tokenize them. Every
positive/negative for the query shares that exact view. Empty reviews still have
their SEP group. Uses default CPU Torch RNG, covered by the original engine's
saved/restored RNG; no separate unsaved generator. Original input arrays are
never mutated. Preparation rejects ambiguous queries not beginning CLS or not
containing EXACTLY five SEP group boundaries. Dev/test always use all five.

Epoch0 is a selectable baseline; ties keep earlier weights. Original before/
periodic/pre-eval/post-eval atomic saves, cursor/optimizer/scaler/RNG resume,
best/last reconciliation and checkpoint_manifest.json schema are retained.
Checkpoint payloads/fingerprints add warmstart + new-source + view-policy identity.
Epoch0 best checkpoint is preserved as checkpoints/epoch0.pt. Its score export
uses its ACTUAL best.pt digest at baseline save, never pretrained.safetensors SHA.
Best-update exports likewise use actual saved best.pt SHA. Rare interruption
windows can trigger a replacement full-dev score pass to repair missing exports.

Outputs: copied model/prepared/sparse, warmstart.pt, prepared.json, environment,
checkpoints/{best,last,epoch0}.pt, compatible checkpoint_manifest.json (best/last),
history, baseline_metrics.json, selection.json, dev_scores.npz,
dev_scores_epoch0.npz and best-update dev score exports. predict delegates to the
same cp model/eval/chunk/CSV path using FULL original test views, with matching
split-independent export scoring_config_json extended by continuation provenance.
Use as a CE source for gpu_late_fusion; no claim of improvement or fresh audit.

GPU defaults match the base engine: batch4/accum4, eval200 pairs, fp16, checkpoint
every100 updates, gradient checkpointing. T4 supports fp16; bf16 is refused by
the reused guard. Full dev eval costs 2000x400 pairs per checkpoint and can be
slow. Synthetic tests alone use a tiny random BERT on CPU, fabricated tokens/
pools, actual shared engine, warmstart, exact resume and score/hash identities.
No real training starts on import. Numeric JSON only; error codes as base CE.

Official postrank bridge: --run-dir stays the VIEW run, --pool-run is an already
prepared label-free gpu_postrank pool (e.g. SWC top200 subset). score-pool-dev /
score-pool-test call the frozen gp.score implementation in a private module with
private cp/ce and temporary sys.modules aliases, ALL restored in finally. Its
original pool verification/math/shards are retained (default 64 queries/shard,
64 real pairs/forward), while cp.load_prepared accepts the verified view schema.
No training/view augmentation hook is active. Exports are P/dev_scores.npz and
P/test_scores.npz, with actual view best.pt scalar SHA and split-independent
continuation/new-code identity. Real-pair finite validation precedes export.
Use this scored subset as CE input when fusing onto the separate parent600 pool;
the bridge never rebuilds/expands pools. Existing shards from another model/key
are refused: use an unscored pool copy or this same view's matching shards.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import sys
import tempfile
import types
import warnings

sys.dont_write_bytecode = True
warnings.filterwarnings("ignore")
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
VERSION = 1
POLICY = {"name":"uniform_complete_review_subset_v1", "keep_min":1, "keep_max":5,
          "preserve_group_order":True, "shared_per_query_across_pairs":True,
          "rng":"default_cpu_torch_rng_in_engine_checkpoint", "train_only":True,
          "eval_views":5, "extra_epochs":2, "learning_rate":1e-5, "fresh_optimizer_schedule":True}


def private_module(name, filename):
    spec=importlib.util.spec_from_file_location(name, ROOT/filename)
    module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module
    spec.loader.exec_module(module)
    return module


# Only definitions/imports, no command/data work. The active trainer is another
# process; these objects and all hooks below are private to this wrapper.
cp=private_module("_ce_view_private_cp","gpu_ce_pretrained.py")
ce=private_module("_ce_view_private_ce","gpu_crossencoder.py")
gp=private_module("_ce_view_private_gp","gpu_postrank.py")
cp.ce=ce
ge=cp.ge
ge.libs()
emit,require,digest,read_json=ge.emit,ge.require,ge.digest,ge.read_json
atomic_json,signature,save_arrays=ge.atomic_json,ge.signature,ge.save_arrays
BASE_LOAD_PREPARED,BASE_LOAD_STATE=cp.load_prepared,cp.load_state
BASE_EXPORT,BASE_SAVE,BASE_CODES=cp.export_scores,cp.save_checkpoint,cp.code_hashes


def code_hashes():
    return {**BASE_CODES(),"gpu_postrank.py":digest(ROOT/"gpu_postrank.py"),
            Path(__file__).name:digest(Path(__file__))}


def safe_relative(name):
    path=PurePosixPath(name)
    require(not path.is_absolute() and path.parts and ".." not in path.parts and "\\" not in name,2)
    return path


def copy_checked(source,target,expected,mode="copy"):
    require(source.is_file() and digest(source)==expected,7)
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists() or target.is_symlink():
        require(target.is_file() and digest(target)==expected,7)
        return
    temporary=target.with_name(target.name+".tmp")
    with contextlib.suppress(FileNotFoundError): temporary.unlink()
    if mode=="symlink": temporary.symlink_to(source.resolve())
    else: shutil.copyfile(source,temporary)
    require(digest(temporary)==expected,7)
    os.replace(temporary,target)


def split_groups(ids,length,cls,sep):
    require(1<=length<=len(ids) and int(ids[0])==cls,3)
    values=np.asarray(ids[:length],dtype=np.int32)
    ends=np.flatnonzero(values==sep)
    require(len(ends)==5 and ends[-1]==length-1,3)
    groups=[]; start=1
    for end in ends:
        require(end>=start,3)
        groups.append(values[start:end+1].copy()); start=end+1
    return groups


def validate_queries(tokens,cls,sep):
    require(tokens["q_ids"].ndim==2 and tokens["q_len"].shape==(len(tokens["q_ids"]),),3)
    for row,length in zip(tokens["q_ids"],tokens["q_len"]): split_groups(row,int(length),cls,sep)


def make_views(queries,qi,meta):
    unique,inverse=np.unique(np.asarray(qi,dtype=np.int64),return_inverse=True)
    ids=np.full((len(unique),queries["q_ids"].shape[1]),meta["pad_id"],dtype=np.int32)
    lengths=np.empty(len(unique),dtype=np.int32)
    for local,index in enumerate(unique):
        groups=split_groups(queries["q_ids"][index],int(queries["q_len"][index]),meta["cls_id"],meta["sep_id"])
        keep=int(torch.randint(1,6,()).item())
        chosen=torch.randperm(5)[:keep].sort().values.tolist()
        packed=np.concatenate((np.array([meta["cls_id"]],dtype=np.int32),*[groups[j] for j in chosen]))
        require(len(packed)<=int(queries["q_len"][index]),3)
        ids[local,:len(packed)]=packed; lengths[local]=len(packed)
    return {"q_ids":ids,"q_len":lengths},inverse


@contextlib.contextmanager
def train_views(model,fit,meta):
    original=ce.pair_inputs
    def pair_inputs(queries,docs,qi,di,pair_meta,device):
        if queries is fit and model.training:
            viewed,local=make_views(queries,qi,meta)
            return original(viewed,docs,local,di,pair_meta,device)
        return original(queries,docs,qi,di,pair_meta,device)
    ce.pair_inputs=pair_inputs
    try: yield
    finally: ce.pair_inputs=original


def validate_base(args):
    require(args.base_run is not None,2)
    base_args=argparse.Namespace(data_dir=args.data_dir,run_dir=args.base_run)
    meta=BASE_LOAD_PREPARED(base_args)
    checkpoint,selected=cp.selected(base_args,meta)
    require(selected["fit_only"] is True and selected["audit_used"] is False
            and meta["config"]["candidates"]==400,7)
    epochs=selected["config"]["epochs"]
    require([h["epoch"] for h in selected["history"]]==list(range(epochs+1))
            and 0<=selected["best_epoch"]<=epochs,7)
    require(checkpoint["config"]==selected["config"]
            and checkpoint["epoch"]==selected["best_epoch"],7)
    return meta,selected


def validate_parent_cache(path,parent,selected,dev):
    """No inference/RNG work. Metadata mismatch is stale, never a cache miss."""
    expected={"max_length":parent["config"]["max_length"],"doc_length":parent["config"]["doc_length"],
        "query_length":parent["query_length"],"candidates":parent["config"]["candidates"],
        "precision":selected["config"]["precision"],"model":cp.MODEL,"revision":cp.REVISION,
        "model_sha256":parent["model_files"]["model.safetensors"]["sha256"],
        "code_hashes":parent["code_hashes"],"prepared_fingerprint":parent["fingerprint"]}
    with np.load(path,allow_pickle=False) as z:
        require({"pool","scores","query_ids","checkpoint_sha256","data_hashes_json","scoring_config_json"}
                <=set(z.files),7)
        require(str(z["checkpoint_sha256"])==selected["checkpoint_sha256"]
                and np.array_equal(z["query_ids"],dev["query_ids"])
                and np.array_equal(z["pool"],dev["candidates"])
                and json.loads(str(z["data_hashes_json"]))==parent["source_hashes"]
                and json.loads(str(z["scoring_config_json"]))==expected,7)
        scores=z["scores"]
    require(scores.dtype==np.float32 and scores.shape==dev["candidates"].shape and np.isfinite(scores).all(),7)
    identity={"file":"warmstart_dev_scores.npz","sha256":digest(path),"size":path.stat().st_size,
        "parent_checkpoint_sha256":selected["checkpoint_sha256"],"parent_prepared_fingerprint":parent["fingerprint"],
        "dev_tokens_sha256":parent["artifacts"]["prepared/dev.npz"],
        "doc_tokens_sha256":parent["artifacts"]["prepared/documents.npz"],
        "query_order_sha256":signature(dev["query_ids"].tolist()),"scoring_config":expected,"full_views":5}
    return scores,identity


def baseline_pending(state):
    return state is None or (state["epoch"]==0 and state["step"]==0 and state["evaluated"]==-1
                             and state["cursor"]==0)


@contextlib.contextmanager
def cached_warmstart(model,dev,docs,state,scores,identity,stats):
    original=ce.score_candidates
    eligible=baseline_pending(state) and scores is not None
    consumed=False
    def score(current,queries,documents,pool,meta,device,args):
        nonlocal consumed
        if eligible and not consumed and current is model and queries is dev and documents is docs:
            require(np.array_equal(pool,dev["candidates"]),7)
            model.eval()  # identical mode transition to the real evaluator
            consumed=True; stats["used"]=True; stats["identity"]=identity
            stats["hits"]=stats.get("hits",0)+1
            emit(warmstart_epoch0=1,epoch0_cache_used=1,queries=len(scores))
            return scores.copy()
        return original(current,queries,documents,pool,meta,device,args)
    ce.score_candidates=score
    try: yield
    finally: ce.score_candidates=original


def optional_cache(args,meta,dev):
    declared=meta.get("epoch0_cache")
    path=args.run_dir/"warmstart_dev_scores.npz"
    if getattr(args,"no_epoch0_cache",False) or declared is None or not path.is_file():
        return None,None
    require(cp.file_record(path)=={"sha256":declared["sha256"],"size":declared["size"]},7)
    scores,identity=validate_parent_cache(path,read_json(args.run_dir/"base_prepared.json"),
                                        read_json(args.run_dir/"base_selection.json"),dev)
    require(identity==declared and identity["scoring_config"]["precision"]==args.precision,7)
    return scores,identity


def prepare(args):
    require(args.base_run is not None,2)
    base,selected=validate_base(args)
    continuation={"policy":POLICY,"base_fingerprint":base["fingerprint"],
                  "base_prepare_sha256":digest(args.base_run/"prepared.json"),
                  "base_selection_sha256":digest(args.base_run/"selection.json"),
                  "base_checkpoint_sha256":selected["checkpoint_sha256"],
                  "base_best_epoch":selected["best_epoch"],"base_code_hashes":base["code_hashes"],
                  "new_code_hashes":code_hashes(),"initialization":"warmstarted_selected_CE"}
    cache_identity=None
    if args.reuse_parent_dev_scores and (args.base_run/"dev_scores.npz").is_file():
        _,cache_identity=validate_parent_cache(args.base_run/"dev_scores.npz",base,selected,
                         ge.arrays(argparse.Namespace(run_dir=args.base_run),"dev"))
    plan={"continuation":continuation,"source_hashes":base["source_hashes"],"link_mode":args.link_mode,
          "reuse_parent_dev_scores":args.reuse_parent_dev_scores,"epoch0_cache":cache_identity}
    plan_path=args.run_dir/"prepare_plan.json"
    if plan_path.exists():
        require(args.resume and read_json(plan_path)==plan,7)
    else:
        require(not args.run_dir.exists() or not any(args.run_dir.iterdir()),4)
        args.run_dir.mkdir(parents=True,exist_ok=True); atomic_json(plan_path,plan)
    copy_checked(args.base_run/"prepared.json",args.run_dir/"base_prepared.json",continuation["base_prepare_sha256"])
    copy_checked(args.base_run/"selection.json",args.run_dir/"base_selection.json",continuation["base_selection_sha256"])
    copy_checked(args.base_run/"checkpoints"/"best.pt",args.run_dir/"warmstart.pt",selected["checkpoint_sha256"])
    if cache_identity is not None:
        copy_checked(args.base_run/"dev_scores.npz",args.run_dir/"warmstart_dev_scores.npz",cache_identity["sha256"])
    receipt=cp.verify_model(argparse.Namespace(run_dir=args.base_run))
    for name,record in receipt["files"].items():
        safe_relative(name)
        copy_checked(args.base_run/"model"/name,args.run_dir/"model"/name,record["sha256"],args.link_mode)
    copy_checked(args.base_run/"model"/"download.json",args.run_dir/"model"/"download.json",
                 digest(args.base_run/"model"/"download.json"),args.link_mode)
    for name,sha in base["artifacts"].items():
        relative=safe_relative(name)
        require(relative.parts[0] in ("prepared","sparse") and relative.suffix==".npz",7)
        copy_checked(args.base_run/name,args.run_dir/name,sha,args.link_mode)
    tokenizer=cp.tokenizer_for(args)
    require(tokenizer.cls_token_id is not None,3)
    for split in ("fit","dev","test"):
        tokens=ge.arrays(args,split)
        validate_queries(tokens,int(tokenizer.cls_token_id),base["sep_id"])
    meta={key:value for key,value in base.items() if key!="fingerprint"}
    meta.update(code_hashes=code_hashes(),continuation=continuation,cls_id=int(tokenizer.cls_token_id),
                warmstart_file=cp.file_record(args.run_dir/"warmstart.pt"),epoch0_cache=cache_identity)
    meta["fingerprint"]=signature(meta)
    path=args.run_dir/"prepared.json"
    if path.exists(): require(read_json(path)==meta,7)
    else: atomic_json(path,meta)
    emit(prepared=1,fit=meta["counts"]["fit"],dev=meta["counts"]["dev"],test=meta["counts"]["test"],
         warmstart_base_epoch=selected["best_epoch"],extra_epochs=2,epoch0_cache_available=int(cache_identity is not None))


def load_prepared(args):
    value=read_json(args.run_dir/"prepared.json")
    fp=value.pop("fingerprint")
    require(signature(value)==fp and value["version"]==cp.VERSION,7)
    value["fingerprint"]=fp
    require(value["code_hashes"]==code_hashes() and value["continuation"]["policy"]==POLICY
            and value["continuation"]["new_code_hashes"]==code_hashes(),7)
    require(value["source_hashes"]==cp.gx.data_hashes(args),7)
    require(cp.verify_model(args)["files"]==value["model_files"],7)
    for name,sha in value["artifacts"].items():
        safe_relative(name); require(digest(args.run_dir/name)==sha,7)
    identity=value["continuation"]
    require(digest(args.run_dir/"base_prepared.json")==identity["base_prepare_sha256"]
            and digest(args.run_dir/"base_selection.json")==identity["base_selection_sha256"]
            and cp.file_record(args.run_dir/"warmstart.pt")==value["warmstart_file"]
            and value["warmstart_file"]["sha256"]==identity["base_checkpoint_sha256"],7)
    return value


def export_scores(path,pool,scores,query_ids,checkpoint_sha,meta,args):
    require(pool.shape==scores.shape and len(query_ids)==len(pool) and np.isfinite(scores[pool>=0]).all(),7)
    config={"max_length":meta["config"]["max_length"],"doc_length":meta["config"]["doc_length"],
            "query_length":meta["query_length"],"candidates":meta["config"]["candidates"],
            "precision":args.precision,"model":cp.MODEL,"revision":cp.REVISION,
            "model_sha256":meta["model_files"]["model.safetensors"]["sha256"],
            "code_hashes":code_hashes(),"prepared_fingerprint":meta["fingerprint"],
            "continuation":meta["continuation"],"epoch0_identity":"warmstarted_selected_CE"}
    save_arrays(path,pool=pool,scores=scores,query_ids=query_ids,checkpoint_sha256=np.array(checkpoint_sha),
                data_hashes_json=np.array(json.dumps(meta["source_hashes"],sort_keys=True)),
                scoring_config_json=np.array(json.dumps(config,sort_keys=True)))


@contextlib.contextmanager
def engine_identity(meta,cache_stats=None):
    old=(cp.load_prepared,cp.export_scores,cp.save_checkpoint,cp.code_hashes,cp.load_state)
    def save(directory,name,payload,state):
        enriched={**payload,"continuation":meta["continuation"],"wrapper_code_hashes":code_hashes(),
                  "epoch0_identity":"warmstarted_selected_CE","epoch0_cache_usage":dict(cache_stats or {})}
        BASE_SAVE(directory,name,enriched,state)
    def load(path,fp):
        checkpoint=BASE_LOAD_STATE(path,fp)
        require(checkpoint["continuation"]==meta["continuation"]
                and checkpoint["wrapper_code_hashes"]==code_hashes(),7)
        return checkpoint
    cp.load_prepared=load_prepared; cp.export_scores=export_scores; cp.save_checkpoint=save
    cp.code_hashes=code_hashes; cp.load_state=load
    try: yield
    finally: cp.load_prepared,cp.export_scores,cp.save_checkpoint,cp.code_hashes,cp.load_state=old


def preserve_epoch0(directory,meta):
    best=directory/"best.pt"
    if best.is_file():
        state=cp.load_state(best,meta["fingerprint"])
        if state["epoch"]==0:
            copy_checked(best,directory/"epoch0.pt",digest(best))


def score_checkpoint(args,meta,checkpoint_path,tag):
    state=cp.load_state(checkpoint_path,meta["fingerprint"])
    model=cp.load_relevance(args,ge.device_for(args),state["model"])
    dev,docs=ge.arrays(args,"dev"),ge.arrays(args,"documents")
    provenance={"checkpoint_sha256":digest(checkpoint_path),"prepared_fingerprint":meta["fingerprint"],
                "continuation":meta["continuation"],"code_hashes":code_hashes(),"source_hashes":meta["source_hashes"]}
    scores=cp.gx.score_expanded(model,dev,docs,dev["candidates"],meta,ge.device_for(args),args,
                               args.run_dir/("repair_scores_"+tag),provenance)
    export_scores(args.run_dir/("dev_scores"+("_epoch0" if tag=="epoch0" else "")+".npz"),
                  dev["candidates"],scores,dev["query_ids"],digest(checkpoint_path),meta,args)


def valid_export(path,sha,meta):
    if not path.exists(): return False
    with np.load(path,allow_pickle=False) as z:
        require(json.loads(str(z["data_hashes_json"]))==meta["source_hashes"],7)
        config=json.loads(str(z["scoring_config_json"]))
        require(config["prepared_fingerprint"]==meta["fingerprint"]
                and config["continuation"]==meta["continuation"]
                and config["code_hashes"]==code_hashes(),7)
        return str(z["checkpoint_sha256"])==sha


def train(args):
    require(args.epochs==2 and args.lr==1e-5 and args.hard_negatives==7 and args.negative_pool==30
            and args.batch_size>0 and args.grad_accum>0 and args.save_every>0 and args.eval_batch_size>0
            and args.score_chunk>0 and args.log_every>0,2)
    meta=load_prepared(args); ge.seed_all(); device=ge.device_for(args,training=True)
    fit,dev,docs=(ge.arrays(args,n) for n in ("fit","dev","documents"))
    forbidden=ge.arrays(args,"forbidden")["products"]
    require(len(fit["labels"])==16000 and len(dev["labels"])==2000
            and fit["candidates"].shape[1]==dev["candidates"].shape[1]==400,7)
    directory=args.run_dir/"checkpoints"; directory.mkdir(exist_ok=True)
    config={k:getattr(args,k) for k in cp.TRAIN_KEYS}
    cached_scores,cache_identity=optional_cache(args,meta,dev)
    cache_stats={"available":cached_scores is not None,"used":False,"hits":0,"identity":cache_identity}
    with engine_identity(meta,cache_stats):
        cp.environment(args)
        if args.resume:
            state=cp.load_state(directory/"last.pt",meta["fingerprint"])
            require(state["config"]==config,7)
            cp.reconcile_best(state,directory/"best.pt",meta["fingerprint"],config)
            preserve_epoch0(directory,meta)
            if (directory/"epoch0.pt").exists():
                prior=cp.load_state(directory/"epoch0.pt",meta["fingerprint"]).get("epoch0_cache_usage",{})
                if prior.get("used"): cache_stats.update(prior)
            initial=state["model"]
        else:
            require(not (directory/"best.pt").exists() and not (directory/"last.pt").exists()
                    and not (args.run_dir/"selection.json").exists(),4)
            state=None
            warm=BASE_LOAD_STATE(args.run_dir/"warmstart.pt",meta["continuation"]["base_fingerprint"])
            initial=warm["model"]
        model=cp.load_relevance(args,device,initial,args.gradient_checkpointing)
        del initial
        if not args.resume: del warm
        def on_evaluation(record,scores,is_best):
            if record["epoch"]==0:
                preserve_epoch0(directory,meta)
                export_scores(args.run_dir/"dev_scores_epoch0.npz",dev["candidates"],scores,dev["query_ids"],
                              digest(directory/"epoch0.pt"),meta,args)
                atomic_json(args.run_dir/"baseline_metrics.json",{**record,"baseline":"warmstarted_selected_CE",
                            "checkpoint_sha256":digest(directory/"epoch0.pt"),
                            "base_checkpoint_sha256":meta["continuation"]["base_checkpoint_sha256"],
                            "epoch0_cache":dict(cache_stats)})
            if is_best:
                sha=digest(directory/"best.pt")
                export_scores(args.run_dir/"dev_scores.npz",dev["candidates"],scores,dev["query_ids"],sha,meta,args)
                export_scores(args.run_dir/f"dev_scores_best_epoch{record['epoch']}.npz",dev["candidates"],scores,
                              dev["query_ids"],sha,meta,args)
        with train_views(model,fit,meta),cached_warmstart(model,dev,docs,state,cached_scores,cache_identity,cache_stats):
            state=cp.run_training(model,fit,dev,docs,forbidden,meta,args,state,directory,device,on_evaluation=on_evaluation)
        require([h["epoch"] for h in state["history"]]==[0,1,2],7)
        best_sha=digest(directory/"best.pt")
        if not valid_export(args.run_dir/"dev_scores.npz",best_sha,meta): score_checkpoint(args,meta,directory/"best.pt","best")
        require((directory/"epoch0.pt").is_file(),7)
        epoch0_sha=digest(directory/"epoch0.pt")
        if not valid_export(args.run_dir/"dev_scores_epoch0.npz",epoch0_sha,meta):
            score_checkpoint(args,meta,directory/"epoch0.pt","epoch0")
        baseline=state["history"][0]
        if not (args.run_dir/"baseline_metrics.json").exists():
            atomic_json(args.run_dir/"baseline_metrics.json",{**baseline,"baseline":"warmstarted_selected_CE",
                        "checkpoint_sha256":epoch0_sha,"base_checkpoint_sha256":meta["continuation"]["base_checkpoint_sha256"],
                        "epoch0_cache":dict(cache_stats)})
        atomic_json(args.run_dir/"selection.json",{"version":cp.VERSION,"fingerprint":meta["fingerprint"],
            "checkpoint_sha256":best_sha,"best_epoch":state["best_epoch"],"dev_recall_at_10":state["best_recall"],
            "warmstart_dev_recall_at_10":baseline["dev_recall_at_10"],"epoch0_checkpoint_sha256":epoch0_sha,
            "history":state["history"],"config":config,"selection_metric":"dev_recall_at_10; epoch0 is warmstarted",
            "fit_only":True,"audit_used":False,"selection_biased_dev":True,"continuation":meta["continuation"],
            "code_hashes":code_hashes(),"dev_scores_sha256":digest(args.run_dir/"dev_scores.npz"),
            "epoch0_cache":read_json(args.run_dir/"baseline_metrics.json").get("epoch0_cache",{})})
    emit(training_complete=1,best_epoch=state["best_epoch"],dev_recall_at_10=state["best_recall"])


def predict(args):
    meta=load_prepared(args)
    require(read_json(args.run_dir/"selection.json")["continuation"]==meta["continuation"],7)
    with engine_identity(meta):
        cp.predict(args)
    path=args.run_dir/"prediction_receipt.json"
    receipt=read_json(path)
    atomic_json(path,{**receipt,"continuation":meta["continuation"],"epoch0_identity":"warmstarted_selected_CE",
                      "selection_biased_dev":True})


@contextlib.contextmanager
def postrank_context(meta):
    """Private inference bindings only; never activate the training-view hook."""
    names={"gpu_ce_pretrained":cp,"gpu_crossencoder":ce}
    aliases={name:sys.modules.get(name) for name in names}
    old=(gp.cp,gp.ce,gp.ge,gp.scoring_config,gp.export)
    original_config,original_export=gp.scoring_config,gp.export
    def config(pool_meta,ce_meta,args):
        require(ce_meta["fingerprint"]==meta["fingerprint"]
                and ce_meta["continuation"]==meta["continuation"],7)
        value=original_config(pool_meta,ce_meta,args)
        return {**value,"ce_run_kind":"review_view_continuation","continuation":meta["continuation"],
                "epoch0_identity":"warmstarted_selected_CE","view_wrapper_code_hashes":code_hashes()}
    def export(path,pool,scores,query_ids,checkpoint_sha,hashes,config,word_rrf):
        require(np.isfinite(scores[pool>=0]).all() and np.array_equal(np.isneginf(scores),pool<0),6)
        require(config["continuation"]==meta["continuation"]
                and config["view_wrapper_code_hashes"]==code_hashes(),7)
        return original_export(path,pool,scores,query_ids,checkpoint_sha,hashes,config,word_rrf)
    try:
        for name,module in names.items(): sys.modules[name]=module
        gp.cp,gp.ce,gp.ge=cp,ce,ge
        gp.scoring_config,gp.export=config,export
        with engine_identity(meta): yield gp
    finally:
        gp.cp,gp.ce,gp.ge,gp.scoring_config,gp.export=old
        for name,module in aliases.items():
            if module is None: sys.modules.pop(name,None)
            else: sys.modules[name]=module


def score_pool(args,split):
    require(args.pool_run is not None and args.eval_batch_size>0 and args.score_chunk>0,2)
    meta=load_prepared(args)
    selected=read_json(args.run_dir/"selection.json")
    require(selected["fingerprint"]==meta["fingerprint"] and selected["continuation"]==meta["continuation"]
            and selected["checkpoint_sha256"]==digest(args.run_dir/"checkpoints"/"best.pt"),7)
    # Do not overload the view run's --run-dir: frozen gp.score explicitly owns
    # only the prepared POOL output directory; ce_run refers to this view run.
    delegated=argparse.Namespace(data_dir=args.data_dir,run_dir=args.pool_run,ce_run=args.run_dir,
        checkpoint="best",device=args.device,precision=args.precision,eval_batch_size=args.eval_batch_size,
        score_chunk=args.score_chunk,sparse_run=None,words_run=None,category_run=None)
    with postrank_context(meta) as private_gp:
        private_gp.check_paths(delegated)
        pool_meta,_=private_gp.load_pool(delegated,split)
        require(pool_meta["gold_injected"] is False and pool_meta["audit_used"] is False,7)
        private_gp.score(delegated,split)
    path=args.pool_run/f"{split}_scores.json"
    result=read_json(path)
    atomic_json(path,{**result,"ce_run_kind":"review_view_continuation","continuation":meta["continuation"],
                "view_prepared_fingerprint":meta["fingerprint"],"view_wrapper_code_hashes":code_hashes(),
                "selection_biased_dev":True})


def self_test(args):
    from transformers import BertConfig,BertForSequenceClassification
    ge.seed_all(); cpu=torch.device("cpu"); checks=0
    ids=[]
    for i in range(6):
        packed=[1]
        for review in range(5): packed += [10+review*20+i,16+review*20+i,2]
        ids.append(packed)
    fit={"q_ids":np.asarray(ids,np.int32),"q_len":np.full(6,16,np.int32),
         "candidates":np.tile(np.arange(12),(6,1)).astype(np.int32),"labels":np.arange(6,dtype=np.int32)}
    docs={"ids":(200+np.arange(72,dtype=np.int32)).reshape(24,3),"len":np.full(24,3,np.int32)}
    meta={"fingerprint":"synthetic","cls_id":1,"sep_id":2,"pad_id":0,
          "continuation":{"policy":POLICY,"base_checkpoint_sha256":"warm-sha"},
          "config":{"max_length":512,"doc_length":160,"candidates":12},"query_length":351,
          "model_files":{"model.safetensors":{"sha256":"pretrained-sha"}},"source_hashes":{}}
    validate_queries(fit,1,2)
    original=fit["q_ids"].copy(); pairs=np.repeat(np.array([2,0,4]),8)
    rng=ge.rng_state(); viewed,inverse=make_views(fit,pairs,meta)
    ge.restore_rng(rng); again,other=make_views(fit,pairs,meta)
    require(np.array_equal(viewed["q_ids"],again["q_ids"]) and np.array_equal(inverse,other)
            and np.array_equal(original,fit["q_ids"]),7)
    for row,length in zip(viewed["q_ids"],viewed["q_len"]):
        require(1<=np.sum(row[:length]==2)<=5 and length<=16 and row[0]==1,7)
    for start in (0,8,16): require(len(set(inverse[start:start+8].tolist()))==1,7)
    checks+=1
    # Complete groups/relative budgets: each kept review retains both tokens+SEP.
    for local,query in enumerate(np.unique(pairs)):
        row=viewed["q_ids"][local,:viewed["q_len"][local]][1:]
        require(len(row)%3==0 and all(np.array_equal(row[j:j+3],fit["q_ids"][query,k:k+3])
                    for j in range(0,len(row),3) for k in [next((k for k in range(1,16,3)
                        if fit["q_ids"][query,k]==row[j]),-100)]),7)
    checks+=1
    config=BertConfig(vocab_size=600,hidden_size=16,num_hidden_layers=1,num_attention_heads=2,
                      intermediate_size=32,max_position_embeddings=128,num_labels=1,
                      hidden_dropout_prob=.1,attention_probs_dropout_prob=.1)
    pretrained=BertForSequenceClassification(config)
    warm=cp.Relevance(copy.deepcopy(pretrained))
    with torch.no_grad(): warm.model.classifier.weight.add_(.2)
    dev={key:value[:3].copy() for key,value in fit.items()}
    dev["labels"][0]=23  # no dev gold injection: absent from fixed pool
    opts=argparse.Namespace(epochs=2,batch_size=2,grad_accum=2,hard_negatives=7,negative_pool=30,lr=1e-5,
            weight_decay=.01,warmup_ratio=.1,precision="fp32",gradient_checkpointing=False,eval_batch_size=5,
            train_limit=0,save_every=1,log_every=99)
    with tempfile.TemporaryDirectory(prefix="ce_view_synthetic_") as temporary:
        root=Path(temporary); opts.run_dir=root
        pretrained.save_pretrained(root/"model")
        loaded=cp.load_relevance(opts,cpu,warm.state_dict())
        require(all(torch.equal(a,b) for a,b in zip(loaded.state_dict().values(),warm.state_dict().values()))
                and not torch.equal(loaded.model.classifier.weight,pretrained.classifier.weight),7)
        checks+=1
        baseline_scores=ce.score_candidates(loaded,dev,docs,dev["candidates"],meta,cpu,opts)
        baseline=ce.recall_at(ce.rerank(dev["candidates"],baseline_scores),dev["labels"],10)
        def fresh():
            model=cp.Relevance(BertForSequenceClassification(config)); model.load_state_dict(warm.state_dict()); return model
        seen=[]
        def exported(record,scores,is_best):
            if is_best:
                directory=opts.run_dir/"checkpoints"
                export_scores(opts.run_dir/"dev_scores.npz",dev["candidates"],scores,np.array(["q0","q1","q2"]),
                              digest(directory/"best.pt"),meta,opts)
            seen.append(record)
        ge.seed_all(); reference=fresh(); opts.run_dir=root/"full"; opts.run_dir.mkdir()
        with engine_identity(meta),train_views(reference,fit,meta):
            full=cp.run_training(reference,fit,dev,docs,np.array([],np.int32),meta,opts,None,
                                  opts.run_dir/"checkpoints",cpu,on_evaluation=exported)
        require(full["history"][0]["dev_recall_at_10"]==baseline and full["history"][0]["epoch"]==0,7)
        checks+=1
        ge.seed_all(); interrupted=fresh(); opts.run_dir=root/"resumed"; opts.run_dir.mkdir()
        try:
            with engine_identity(meta),train_views(interrupted,fit,meta):
                cp.run_training(interrupted,fit,dev,docs,np.array([],np.int32),meta,opts,None,
                    opts.run_dir/"checkpoints",cpu,stop_after=1,on_evaluation=exported)
        except cp.Interrupted: pass
        else: raise ge.ExperimentError(7)
        with engine_identity(meta):
            state=cp.load_state(opts.run_dir/"checkpoints"/"last.pt",meta["fingerprint"])
            cp.reconcile_best(state,opts.run_dir/"checkpoints"/"best.pt",meta["fingerprint"],
                              {key:getattr(opts,key) for key in cp.TRAIN_KEYS})
            resumed=fresh(); resumed.load_state_dict(state["model"])
            with train_views(resumed,fit,meta):
                final=cp.run_training(resumed,fit,dev,docs,np.array([],np.int32),meta,opts,state,
                        opts.run_dir/"checkpoints",cpu,on_evaluation=exported)
        require(all(torch.equal(a,b) for a,b in zip(reference.state_dict().values(),resumed.state_dict().values()))
                and final["history"]==full["history"],7)
        checks+=1
        with np.load(opts.run_dir/"dev_scores.npz",allow_pickle=False) as z:
            provenance=json.loads(str(z["scoring_config_json"]))
            require(str(z["checkpoint_sha256"])==digest(opts.run_dir/"checkpoints"/"best.pt")
                    and str(z["checkpoint_sha256"])!="pretrained-sha"
                    and provenance["continuation"]==meta["continuation"]
                    and provenance["epoch0_identity"]=="warmstarted_selected_CE"
                    and z["query_ids"].tolist()==["q0","q1","q2"],7)
        manifest=read_json(opts.run_dir/"checkpoint_manifest.json")
        require(set(manifest["files"])=={"checkpoints/best.pt","checkpoints/last.pt"}
                and all(cp.file_record(opts.run_dir/name)==value for name,value in manifest["files"].items()),7)
        checks+=1
        # Hook restored and full-view eval unchanged after training.
        require(np.array_equal(original,fit["q_ids"]),7)
        eval_model=fresh()
        with train_views(eval_model,fit,meta):
            eval_model.eval()
            plain=ce.pair_inputs(fit,docs,np.array([0]),np.array([0]),meta,cpu)
            require(plain["token_type_ids"][0,:16].sum().item()==0
                    and plain["input_ids"][0,:16].tolist()==original[0].tolist(),7)
        checks+=1
        # Parent score-cache validation uses the ORIGINAL export schema and token
        # artifact/prepared identity, never the new continuation's best SHA.
        parent={**meta,"fingerprint":"synthetic_parent","code_hashes":BASE_CODES(),
                "artifacts":{"prepared/dev.npz":"synthetic_dev_tokens",
                             "prepared/documents.npz":"synthetic_doc_tokens"}}
        selected={"checkpoint_sha256":"warm-sha","config":{"precision":"fp32"}}
        dev["query_ids"]=np.array(["q0","q1","q2"])
        parent_path=root/"parent_dev_scores.npz"
        BASE_EXPORT(parent_path,dev["candidates"],baseline_scores,dev["query_ids"],"warm-sha",parent,opts)
        cached,identity=validate_parent_cache(parent_path,parent,selected,dev)
        require(np.array_equal(cached,baseline_scores) and identity["parent_checkpoint_sha256"]=="warm-sha",7)
        with np.load(parent_path,allow_pickle=False) as z:
            original_cache={name:z[name] for name in z.files}
        for field,value in (("query_ids",np.array(["wrong","q1","q2"])),
                            ("checkpoint_sha256",np.array("wrong-checkpoint"))):
            bad=root/(field+"_bad.npz"); save_arrays(bad,**{**original_cache,field:value})
            try: validate_parent_cache(bad,parent,selected,dev)
            except ge.ExperimentError as error: require(error.code==7)
            else: raise ge.ExperimentError(7)
        checks+=1
        # Real shared-engine cache baseline has identical metrics/weights/history
        # to the full forward pass, including the Torch review/dropout RNG stream.
        ge.seed_all(); cached_model=fresh(); opts.run_dir=root/"cached"; opts.run_dir.mkdir()
        usage={"used":False,"hits":0}
        with engine_identity(meta,usage),train_views(cached_model,fit,meta),\
                cached_warmstart(cached_model,dev,docs,None,cached,identity,usage):
            cached_final=cp.run_training(cached_model,fit,dev,docs,np.array([],np.int32),meta,opts,None,
                opts.run_dir/"checkpoints",cpu,on_evaluation=exported)
        require(usage["used"] and usage["hits"]==1 and cached_final["history"]==full["history"]
                and all(torch.equal(a,b) for a,b in zip(reference.state_dict().values(),cached_model.state_dict().values())),7)
        checks+=1
        # A resumed epoch1 pending evaluation MUST call the real evaluator.
        pending={"epoch":1,"step":2,"evaluated":0,"cursor":0}
        never={"used":False,"hits":0}; real_calls=[]; original_score=ce.score_candidates
        def counted(*a,**k):
            real_calls.append(1); return original_score(*a,**k)
        ce.score_candidates=counted
        try:
            with cached_warmstart(cached_model,dev,docs,pending,cached,identity,never):
                ce.score_candidates(cached_model,dev,docs,dev["candidates"],meta,cpu,opts)
        finally: ce.score_candidates=original_score
        require(len(real_calls)==1 and not never["used"] and never["hits"]==0,7)
        # Direct cache hit must consume no Torch RNG and must explicitly set eval.
        probe=fresh(); probe.train(); before=torch.get_rng_state().clone(); direct={"used":False,"hits":0}
        with cached_warmstart(probe,dev,docs,None,cached,identity,direct):
            returned=ce.score_candidates(probe,dev,docs,dev["candidates"],meta,cpu,opts)
        require(not probe.training and torch.equal(before,torch.get_rng_state()) and np.array_equal(returned,cached),7)
        checks+=1
        # Cached baseline followed by a mid-epoch disconnect/resume is exact too.
        ge.seed_all(); cm=fresh(); opts.run_dir=root/"cached_resume"; opts.run_dir.mkdir()
        usage={"used":False,"hits":0}
        try:
            with engine_identity(meta,usage),train_views(cm,fit,meta),\
                    cached_warmstart(cm,dev,docs,None,cached,identity,usage):
                cp.run_training(cm,fit,dev,docs,np.array([],np.int32),meta,opts,None,
                    opts.run_dir/"checkpoints",cpu,stop_after=1,on_evaluation=exported)
        except cp.Interrupted: pass
        else: raise ge.ExperimentError(7)
        with engine_identity(meta,usage):
            state=cp.load_state(opts.run_dir/"checkpoints"/"last.pt",meta["fingerprint"])
            cp.reconcile_best(state,opts.run_dir/"checkpoints"/"best.pt",meta["fingerprint"],
                              {key:getattr(opts,key) for key in cp.TRAIN_KEYS})
            cm=fresh(); cm.load_state_dict(state["model"])
            with train_views(cm,fit,meta),cached_warmstart(cm,dev,docs,state,cached,identity,usage):
                cached_resumed=cp.run_training(cm,fit,dev,docs,np.array([],np.int32),meta,opts,state,
                    opts.run_dir/"checkpoints",cpu,on_evaluation=exported)
        require(usage["hits"]==1 and cached_resumed["history"]==full["history"]
                and all(torch.equal(a,b) for a,b in zip(reference.state_dict().values(),cm.state_dict().values())),7)
        with np.load(opts.run_dir/"dev_scores.npz",allow_pickle=False) as z:
            require(str(z["checkpoint_sha256"])==digest(opts.run_dir/"checkpoints"/"best.pt")
                    and str(z["checkpoint_sha256"])!="warm-sha",7)
        checks+=1
        # Genuine extended view metadata + real tiny checkpoint through the
        # FROZEN gp.score function, not a mocked load_prepared shortcut.
        view_root,pool_root,data_root=root/"bridge_view",root/"bridge_pool",root/"bridge_data"
        for path in (view_root,pool_root,data_root): path.mkdir()
        for name in ("catalog.json","train_gold.json","test_queries.json"):
            (data_root/name).write_text("[]",encoding="utf-8")
        (view_root/"prepared").mkdir(); (view_root/"checkpoints").mkdir()
        pretrained.save_pretrained(view_root/"model")
        model_files={name:cp.file_record(view_root/"model"/name) for name in ("config.json","model.safetensors")}
        atomic_json(view_root/"model"/"download.json",{"model":cp.MODEL,"revision":cp.REVISION,"files":model_files})
        bridge_arrays={"fit":fit,"dev":dev,"test":{**dev,"query_ids":np.array(["t0","t1","t2"])},
                       "documents":docs,"forbidden":{"products":np.array([],np.int32)}}
        for split,arrays in bridge_arrays.items(): save_arrays(view_root/"prepared"/(split+".npz"),**arrays)
        hashes=cp.gx.data_hashes(argparse.Namespace(data_dir=data_root))
        catalogue_hash=signature([str(i) for i in range(24)])
        parent={"version":cp.VERSION,"fingerprint":"temporary", "model":cp.MODEL,"revision":cp.REVISION,
                "config":meta["config"],"query_length":meta["query_length"],"sep_id":2,"pad_id":0,
                "model_files":model_files,"source_hashes":hashes,"code_hashes":BASE_CODES(),
                "split_hash":"synthetic_product_split","order_sha256":{"catalog":catalogue_hash},
                "artifacts":{f"prepared/{name}.npz":digest(view_root/"prepared"/(name+".npz")) for name in bridge_arrays}}
        parent.pop("fingerprint"); parent["fingerprint"]=signature(parent)
        atomic_json(view_root/"base_prepared.json",parent)
        ge.save_checkpoint(view_root/"warmstart.pt",{"version":cp.VERSION,"fingerprint":parent["fingerprint"],
                           "model":warm.state_dict()})
        base_choice={"checkpoint_sha256":digest(view_root/"warmstart.pt"),"best_epoch":1,"config":{"precision":"fp32"}}
        atomic_json(view_root/"base_selection.json",base_choice)
        continuation={"policy":POLICY,"base_fingerprint":parent["fingerprint"],
            "base_checkpoint_sha256":base_choice["checkpoint_sha256"],"base_best_epoch":1,
            "base_prepare_sha256":digest(view_root/"base_prepared.json"),
            "base_selection_sha256":digest(view_root/"base_selection.json"),
            "new_code_hashes":code_hashes(),"base_code_hashes":BASE_CODES(),"initialization":"warmstarted_selected_CE"}
        view_meta={k:v for k,v in parent.items() if k!="fingerprint"}
        view_meta.update(code_hashes=code_hashes(),continuation=continuation,cls_id=1,
                         warmstart_file=cp.file_record(view_root/"warmstart.pt"),epoch0_cache=None)
        view_meta["fingerprint"]=signature(view_meta)
        atomic_json(view_root/"prepared.json",view_meta)
        with engine_identity(view_meta):
            cp.save_checkpoint(view_root/"checkpoints","best.pt",{"version":cp.VERSION,"fingerprint":view_meta["fingerprint"],
                "model":warm.state_dict(),"epoch":0,"config":{},"dev_recall_at_10":baseline}, {"step":0,"epoch":0})
        view_sha=digest(view_root/"checkpoints"/"best.pt")
        atomic_json(view_root/"selection.json",{"fingerprint":view_meta["fingerprint"],"checkpoint_sha256":view_sha,
                    "best_epoch":0,"continuation":continuation})
        grid=np.array([[0,1,2,-1],[3,4,5,-1],[6,7,8,-1]],np.int32)
        pool_meta={"version":gp.VERSION,"base":3,"budget":4,"sparse_fingerprint":"sparse",
            "word_model_sha256":"word","category":None,"split_hash":parent["split_hash"],
            "source_hashes":hashes,"order_sha256":{"catalog":catalogue_hash},"code_hashes":gp.code_hashes(),
            "gold_injected":False,"audit_used":False,"artifacts":{}}
        for split in ("dev","test"):
            path=pool_root/f"pool_{split}.npz"
            save_arrays(path,pool=grid,query_ids=bridge_arrays[split]["query_ids"],word_rrf=np.zeros(grid.shape,np.float32))
            pool_meta["artifacts"][path.name]=digest(path)
        pool_meta["fingerprint"]=signature(pool_meta); atomic_json(pool_root/"pool.json",pool_meta)
        bridge_args=argparse.Namespace(data_dir=data_root,run_dir=view_root,pool_run=pool_root,
                     device="cpu",precision="fp32",eval_batch_size=64,score_chunk=64)
        aliases={name:sys.modules.get(name) for name in ("gpu_ce_pretrained","gpu_crossencoder")}
        loads=cp.load_relevance; observed=[]
        def inference_load(*a,**k):
            model=loads(*a,**k)
            def observe(network,inputs):
                values=inputs[0]; mask=values["token_type_ids"]==0
                require(not network.training and len(values["input_ids"])<=64
                        and torch.all(((values["input_ids"]==2)&mask).sum(1)==5).item(),7)
                observed.append(len(values["input_ids"]))
            model.register_forward_pre_hook(observe); return model
        cp.load_relevance=inference_load
        try:
            score_pool(bridge_args,"dev"); score_pool(bridge_args,"test")
        finally: cp.load_relevance=loads
        configs=[]
        for split in ("dev","test"):
            with np.load(pool_root/f"{split}_scores.npz",allow_pickle=False) as z:
                require(str(z["checkpoint_sha256"])==view_sha and z["checkpoint_sha256"].shape==()
                        and np.array_equal(z["pool"],grid) and np.isfinite(z["scores"][grid>=0]).all(),7)
                config_string=str(z["scoring_config_json"]); configs.append(config_string)
                require(json.loads(config_string)["continuation"]==continuation
                        and json.loads(config_string)["view_wrapper_code_hashes"]==code_hashes(),7)
        require(configs[0]==configs[1] and sum(observed)==18
                and all(sys.modules.get(name) is value for name,value in aliases.items()),7)
        checks+=1
        wrong=copy.deepcopy(view_meta); wrong["code_hashes"][Path(__file__).name]="wrong-source"
        wrong.pop("fingerprint"); wrong["fingerprint"]=signature(wrong)
        atomic_json(view_root/"prepared.json",wrong)
        try: score_pool(bridge_args,"dev")
        except ge.ExperimentError as error: require(error.code==7)
        else: raise ge.ExperimentError(7)
        finally: atomic_json(view_root/"prepared.json",view_meta)
        require(all(sys.modules.get(name) is value for name,value in aliases.items()),7)
        checks+=1
    emit(self_test_passed=1,checks=checks)


def parser_for():
    p=ge.NumericParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    def paths(x,suppress=False):
        default=lambda v:argparse.SUPPRESS if suppress else v
        x.add_argument("--data-dir",type=Path,default=default(Path(os.environ.get("PROJECT_DATA",
            ROOT.parent/"project_release"/"project_release"))))
        x.add_argument("--base-run",type=Path,default=default(None))
        x.add_argument("--pool-run",type=Path,default=default(None))
        x.add_argument("--run-dir",type=Path,default=default(ROOT/"gpu_runs"/"ce_view_continue_seed42"))
    def gpu(x):
        x.add_argument("--device",choices=("cuda","cpu"),default="cuda")
        x.add_argument("--precision",choices=("fp16","bf16","fp32"),default="fp16")
        x.add_argument("--eval-batch-size",type=int,default=200)
        x.add_argument("--score-chunk",type=int,default=512)
        x.set_defaults(checkpoint="best")
    paths(p); sub=p.add_subparsers(dest="command",required=True,parser_class=ge.NumericParser)
    x=sub.add_parser("prepare"); paths(x,True)
    x.add_argument("--link-mode",choices=("copy","symlink"),default="copy")
    x.add_argument("--reuse-parent-dev-scores",action="store_true")
    x.add_argument("--resume",action="store_true"); x.set_defaults(func=prepare)
    x=sub.add_parser("train"); paths(x,True); gpu(x)
    x.add_argument("--batch-size",type=int,default=4); x.add_argument("--grad-accum",type=int,default=4)
    x.add_argument("--save-every",type=int,default=100); x.add_argument("--log-every",type=int,default=50)
    x.add_argument("--gradient-checkpointing",action=argparse.BooleanOptionalAction,default=True)
    x.add_argument("--resume",action="store_true")
    x.add_argument("--no-epoch0-cache",action="store_true",help="force ordinary full-view baseline scoring")
    x.set_defaults(func=train,epochs=2,lr=1e-5,hard_negatives=7,negative_pool=30,weight_decay=.01,warmup_ratio=.1,train_limit=0)
    x=sub.add_parser("predict"); paths(x,True); gpu(x); x.set_defaults(func=predict)
    for name,split in (("score-pool-dev","dev"),("score-pool-test","test")):
        x=sub.add_parser(name); paths(x,True); gpu(x)
        x.set_defaults(eval_batch_size=64,score_chunk=64,func=lambda a,s=split:score_pool(a,s))
    for name in ("self-test","selftest"):
        x=sub.add_parser(name); paths(x,True); x.set_defaults(func=self_test)
    return p


def main(argv=None):
    try:
        args=parser_for().parse_args(argv)
        args.data_dir=args.data_dir.expanduser().resolve(); args.run_dir=args.run_dir.expanduser().resolve()
        if args.base_run is not None: args.base_run=args.base_run.expanduser().resolve()
        if args.pool_run is not None: args.pool_run=args.pool_run.expanduser().resolve()
        if args.command not in ("self-test","selftest"):
            blocked=[args.data_dir]+[ROOT/n for n in ("cache","output","models",".git")]
            if args.base_run is not None:
                blocked.append(args.base_run); require(args.run_dir not in args.base_run.parents,2)
            require(not any(args.run_dir==path or path in args.run_dir.parents for path in blocked),2)
        args.func(args); return 0
    except ge.ExperimentError as error:
        emit(error_code=error.code); return error.code
    except KeyboardInterrupt:
        emit(interrupted=1); return 130
    except Exception:
        emit(error_code=1); return 1


if __name__=="__main__": sys.exit(main())

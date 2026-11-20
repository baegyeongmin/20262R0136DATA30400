"""CPU-role recovery on the resume2 T4 VM (separate BASE /content/final_cpu_20261120).

Host (local, numeric only):
    python restore_cpu_resume.py pack          # verify pinned archives, write fold_proofs.tar(+json)
Remote, in order (root uploads phase-1 files to --inbox first):
    python restore_cpu_resume.py stage         # phase 1: ranker/run/alignment, data link, source copy,
                                               #   words run, fold.json proofs, NN+hardmix weights
    python restore_cpu_resume.py category      # rebuild FULL fit-16k category model with the FROZEN
                                               #   build_indexes/category_models, then a 32-row dev probe
    python restore_cpu_resume.py launch-ltr    # detached ORIGINAL gpu_ltr_rebuild predict (fresh test)
    python restore_cpu_resume.py stage-training  # phase 2: 6.29GB fit/dev archive -> verified arrays
    python restore_cpu_resume.py launch-nn     # detached nn-wait: LTR receipt + training_ready, then
                                               #   ORIGINAL gpu_neural_rerank predict
    python restore_cpu_resume.py self-test     # synthetic only

Trust: archive SHA/size, LTR fingerprint and prepare artifact hashes are PINNED below from the
numeric receipts (ranker_manifest/feature_manifest/pause_recovery/words3_transfer/prepare.json).
Nothing is overwritten: an existing file must have identical bytes (else 7). Only whitelisted tar
members are read; the pause archive's old contexts/test JSON receipts (arrays lost) are never
extracted, so the test context is rebuilt fresh. Folds: only the four fold.json proofs (no OOF
word/category checkpoints) - NN inputs() needs nothing else; they are re-derived from the frozen
product_folds and must match exactly. The regenerated category model is checked twice: (a) before
predict, frozen evidence/feature_context on dev rows 0..31 -> frozen ranker.txt must reproduce the
pool exactly and the archived dev LightGBM scores (atol 1e-4); (b) after phase 2, the same probe
features must match features_dev[:32]. NN run.json (absent from the pause archive) is regenerated
as {"source": inputs().source, "config": selection.config}; best.pt embeds both and is checked.
No training, no audit, no reselection. CPU children get CUDA_VISIBLE_DEVICES="".
Errors: 1 unexpected, 2 config, 3 missing, 4 refused overwrite/relaunch, 5 LTR child died,
7 hash/consistency, 8 unsafe archive member; frozen-module codes pass through.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tarfile
import tempfile
import time

HOST = Path(__file__).resolve().parent
LTR, NN, HARD, WORDS = "runs/ltr_rebuild_v1", "runs/neural_rerank_v1", "runs/ltr_hardmix_v1", "runs/words_nov20_v1"
FP = "61f157f065f4f013fc7caf823febb91db054d7a0478d5ff69578a861d25fbbcd"
RANKER = {"sha256": "9ee40c8d5dfaf527d746de359f367b74ecdc6408e43ad67f13a46601b3f94f5b", "size": 5661319}
FEATURES = {"sha256": "1578c058921762a66c0630ed440fc083ceeb801d83dd627dd2a641f8a5d7348b", "size": 6290644823}
PAUSE = {"sha256": "25054c477ea8bbd4815c5f7c19506f72833a0877a2687b59eb7bc4b239cad536", "size": 8798569}
WORDS_TAR = {"sha256": "61b4811d3546ee2071d0ba93618e188029eff74400186de9123986e554949b89", "size": 528584393}
FOLDS = ("02d681ab557e3ee26c5b33cdf58b0df5685ed0734e09ecda68d8cbb6f2b8662d",
         "08f6ff83f584c2a55da4aee187e7a148d4d28c0b15b7b93d33828dfaa456c942",
         "ff5f6fdd01aa00ed1dac0ac34457a37a248b385b054289fddedb5353c14d0fb6",
         "6f8ef2c45107c44cacdd3befa668d9f76d4c6ffb4c6ab958ab1f6129383968c0")
ARTIFACTS = {"alignment.npz": "9d0b880ee4f226f8e47984703f34862d7355c92174a540b56d9621db349787de",
             "candidates_dev.npy": "6b5b6044a0ef0ad585a8f35dfa44f98c44e6409cb8e5c6371c995d8f75fe56dd",
             "candidates_fit.npy": "1dbade8295f5d49eaca6897b4f0589d92664987358b32b1850e00d9ee0accc18",
             "features_dev.npy": "cd459c3de82ea8a1912e592c751358f281a9b9eac6f9c780a4a77075225ff9d2",
             "features_fit.npy": "c0e422fb8bde87f5e0e12a4a4336ee24872b0f39de38994e94f3cf922bdee13a"}
NN_SOURCES = {"gpu_neural_rerank.py": "a010c809aea603aef1b88962b1e24348e957a32281618960ea25ea5adf81eea3",
              "next_neural.py": "a33bc2078e25347fbc5d894ec8d69166d5ab5f10ebd63a8aac20340187665c09",
              "refined_neural.py": "7101bbb03196222e6bdf134c42ae6e5b8e9b125cae98f94f536663c9b43c4722"}
NN_DEV_RECALL, PROBE = .6865, 32
CHILD_ENV = {"CUDA_VISIBLE_DEVICES": "", "USE_TF": "0", "TOKENIZERS_PARALLELISM": "false",
             "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2", "MKL_NUM_THREADS": "2",
             "PYTHONDONTWRITEBYTECODE": "1"}


class Fail(Exception):
    def __init__(self, code):
        self.code = code


def require(condition, code=7):
    if not condition:
        raise Fail(code)


def emit(**values):
    require(all(isinstance(v, (int, float)) for v in values.values()), 1)
    print(json.dumps(values, sort_keys=True), flush=True)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check(path, record):
    path = Path(path)
    require(path.is_file(), 3)
    require(path.stat().st_size == record["size"] and sha256(path) == record["sha256"], 7)


def read(path):
    require(Path(path).is_file(), 3)
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def safe(name):
    p = PurePosixPath(name)
    return not p.is_absolute() and ".." not in p.parts and "" not in p.parts and "\\" not in name


def extract(archive, base, plan):
    """plan: member -> 'write' | 'optional' | 'same' (must already exist). Others are skipped.

    Existing targets must be byte-identical (idempotent rerun); never overwritten. Returns sha map.
    """
    done = {}
    with tarfile.open(archive, "r:*") as bundle:
        for member in bundle:
            action = plan.get(member.name)
            if action is None:
                continue
            require(member.isfile() and safe(member.name) and member.name not in done, 8)
            target, source = base / member.name, bundle.extractfile(member)
            h = hashlib.sha256()
            if target.exists() or action == "same":
                require(target.is_file(), 3)
                for block in iter(lambda: source.read(4 << 20), b""):
                    h.update(block)
                require(h.hexdigest() == sha256(target), 7)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                tmp = target.with_name(target.name + ".restore.tmp")
                with tmp.open("wb") as out:
                    for block in iter(lambda: source.read(4 << 20), b""):
                        h.update(block)
                        out.write(block)
                os.replace(tmp, target)
            done[member.name] = h.hexdigest()
    require(all(name in done for name, action in plan.items() if action != "optional"), 3)
    return done


def write_tar(path, members):
    require(not path.exists(), 4)
    tmp = path.with_name(path.name + ".tmp")
    with tarfile.open(tmp, "w") as out:
        for name, data in sorted(members.items()):
            info = tarfile.TarInfo(name)
            info.size, info.mode, info.mtime = len(data), 0o644, 0
            out.addfile(info, io.BytesIO(data))
    os.replace(tmp, path)


def assemble(inbox, target, pin):
    receipt = read(inbox / "words3_transfer.json")
    require(receipt["archive_sha256"] == pin["sha256"] and receipt["archive_size"] == pin["size"], 7)
    if not (target.is_file() and target.stat().st_size == pin["size"] and sha256(target) == pin["sha256"]):
        tmp = target.with_name(target.name + ".tmp")
        target.parent.mkdir(parents=True, exist_ok=True)
        with tmp.open("wb") as out:
            for part in receipt["parts"]:
                require(Path(part["name"]).name == part["name"], 8)
                check(inbox / part["name"], part)
                out.write((inbox / part["name"]).read_bytes())
        os.replace(tmp, target)
        check(target, pin)
    return receipt


def fold_name(i):
    return f"{LTR}/contexts/fold_{i}/fold.json"


# ------------------------------------------------------------------ host
def pack(a):
    out = HOST / "output"
    check(out / "ltr_recovery_scp" / "ranker.tar.gz", RANKER)
    check(out / "ltr_recovery_scp" / "training_features.tar.gz", FEATURES)
    check(out / "pause_20261120" / "pause_recovery.tar.gz", PAUSE)
    transfer = out / "cpu_nov20_transfer"
    receipt = read(transfer / "words3_transfer.json")
    require(receipt["archive_sha256"] == WORDS_TAR["sha256"], 7)
    for part in receipt["parts"]:
        check(transfer / part["name"], part)
    members = {}
    for i, expected in enumerate(FOLDS):
        archive = out / "ltr_cpu_nov20_backup" / "archives" / f"fold_{i}.tar.gz"
        require(sha256(archive) == expected, 7)
        with tarfile.open(archive, "r:gz") as bundle:
            for member in bundle:
                if member.name == fold_name(i):
                    require(member.isfile() and fold_name(i) not in members, 8)
                    members[fold_name(i)] = bundle.extractfile(member).read()
        require(fold_name(i) in members, 3)
        value = json.loads(members[fold_name(i)])
        require(len(value["training"]) + len(value["validation"]) == 16000, 7)
    dest = out / "cpu_resume_20261120"
    dest.mkdir(exist_ok=True)
    write_tar(dest / "fold_proofs.tar", members)
    record = {"sha256": sha256(dest / "fold_proofs.tar"), "size": (dest / "fold_proofs.tar").stat().st_size,
              "members": {n: hashlib.sha256(b).hexdigest() for n, b in members.items()},
              "fold_archive_sha256": list(FOLDS)}
    atomic_json(dest / "fold_proofs.json", record)
    phase1 = (["restore_cpu_resume.py", "output/ltr_recovery_scp/ranker.tar.gz",
               "output/pause_20261120/pause_recovery.tar.gz", "output/cpu_resume_20261120/fold_proofs.tar",
               "output/cpu_resume_20261120/fold_proofs.json", "output/cpu_nov20_transfer/words3_transfer.json"]
              + ["output/cpu_nov20_transfer/" + p["name"] for p in receipt["parts"]])
    atomic_json(dest / "upload_plan.json", {"inbox": "/content/cpu_resume_inbox", "phase1": phase1,
                "phase2": ["output/ltr_recovery_scp/training_features.tar.gz"]})
    emit(cpu_resume_packed=1, fold_proofs=len(members), phase1_files=len(phase1), proof_bytes=record["size"])


# ------------------------------------------------------------------ remote phase 1
def lightgbm_ok():
    from importlib import metadata
    try:
        return metadata.version("lightgbm") == "4.6.0"
    except metadata.PackageNotFoundError:
        return False


def stage(a):
    base, inbox = a.base, a.inbox
    require(lightgbm_ok(), 3)
    state = base / "cpu_resume"
    state.mkdir(parents=True, exist_ok=True)
    run = base / LTR
    # 1. ranker archive: run/environment/prepare/selection/history/ranker/dev scores/alignment.
    check(inbox / "ranker.tar.gz", RANKER)
    names = ("run.json", "environment.json", "prepare.json", "selection.json", "train_history.json",
             "ranker.txt", "dev_scores.npz", "alignment.npz")
    got = extract(inbox / "ranker.tar.gz", base, {f"{LTR}/{n}": "write" for n in names})
    config, prepared, selected = read(run / "run.json"), read(run / "prepare.json"), read(run / "selection.json")
    require(config["fingerprint"] == prepared["fingerprint"] == selected["fingerprint"] == FP
            and prepared["artifacts"] == ARTIFACTS and got[f"{LTR}/alignment.npz"] == ARTIFACTS["alignment.npz"]
            and selected["model_sha256"] == got[f"{LTR}/ranker.txt"]
            and selected["dev_scores_sha256"] == got[f"{LTR}/dev_scores.npz"]
            and config["words_run"] == str(base / WORDS) and config["chunk_size"] == 32
            and config["category_features"] == 50000, 7)
    # 2. data: hash-verify the restored GPU copy, then link (bytes only, never decoded here).
    data, source = base / "data", a.gpu_base / "data"
    for name, expected in config["data"].items():
        require(sha256(source / name) == expected, 7)
    if data.exists() or data.is_symlink():
        require(all(sha256(data / n) == s for n, s in config["data"].items()), 7)
    else:
        data.symlink_to(source.resolve(), target_is_directory=True)
    # 3. source: exact tracked bytes of the frozen LTR + NN files (GPU source copy, else inbox).
    expected = dict(config["code"], **NN_SOURCES)
    (base / "source").mkdir(exist_ok=True)
    for name, sha in sorted(expected.items()):
        require(safe(name) and "/" not in name, 8)
        dst = base / "source" / name
        if dst.exists():
            require(sha256(dst) == sha, 7)
            continue
        src = next((d / name for d in (a.gpu_base / "source", inbox) if (d / name).is_file()), None)
        require(src is not None, 3)
        raw = src.read_bytes()
        require(hashlib.sha256(raw).hexdigest() == sha, 7)
        tmp = dst.with_name(dst.name + ".tmp")
        tmp.write_bytes(raw)
        os.replace(tmp, dst)
    # 4. words run (529MB tar from its 16 original parts; file hashes from its receipt).
    receipt = assemble(inbox, state / "words3_private.tar.gz", WORDS_TAR)
    words = extract(state / "words3_private.tar.gz", base, {f"{WORDS}/{n}": "write" for n in receipt["files"]})
    require(all(words[f"{WORDS}/{n}"] == s for n, s in receipt["files"].items()), 7)
    # 5. fold.json exclusion proofs only.
    proof = read(inbox / "fold_proofs.json")
    check(inbox / "fold_proofs.tar", proof)
    require(proof["fold_archive_sha256"] == list(FOLDS) and set(proof["members"]) == {fold_name(i) for i in range(4)}, 7)
    folds = extract(inbox / "fold_proofs.tar", base, {fold_name(i): "write" for i in range(4)})
    require(folds == proof["members"], 7)
    # 6. pause archive: NN + hardmix weights; LTR jsons must equal the ranker copies; contexts/test skipped.
    check(inbox / "pause_recovery.tar.gz", PAUSE)
    plan = {f"{NN}/{n}": "write" for n in ("best.pt", "last.pt", "normalization.npz", "selection.json", "dev_scores.npz")}
    plan.update({f"{NN}/environment.json": "optional", f"{HARD}/ranker.txt": "write", f"{HARD}/selection.json": "write",
                 f"{HARD}/dev_scores.npz": "optional", f"{HARD}/train_history.json": "optional"})
    plan.update({f"{LTR}/{n}": "same" for n in ("selection.json", "run.json", "prepare.json")})
    paused = extract(inbox / "pause_recovery.tar.gz", base, plan)
    nn = read(base / NN / "selection.json")
    require(nn["best_sha256"] == paused[f"{NN}/best.pt"] and nn["normalization_sha256"] == paused[f"{NN}/normalization.npz"]
            and nn["dev_scores_sha256"] == paused[f"{NN}/dev_scores.npz"]
            and abs(nn["best"]["dev_recall_at_10"] - NN_DEV_RECALL) < 1e-9, 7)
    hard = read(base / HARD / "selection.json")
    require(hard["model_sha256"] == paused[f"{HARD}/ranker.txt"] and hard["fingerprint"] == FP, 7)
    atomic_json(state / "stage.json", {"fingerprint": FP, "ranker": RANKER, "pause": PAUSE, "words": WORDS_TAR,
                "fold_proofs": proof["sha256"], "source": expected, "data": config["data"],
                "nn_best_sha256": nn["best_sha256"], "old_test_receipts_extracted": 0})
    emit(cpu_phase1_staged=1, source_files=len(expected), word_files=len(words), fold_proofs=len(folds),
         nn_best_epoch=int(nn["best"]["epoch"]), nn_dev_recall_at_10=float(nn["best"]["dev_recall_at_10"]))


def frozen(base, name):
    os.environ.update(CHILD_ENV)
    sys.dont_write_bytecode = True
    os.chdir(base / "source")
    sys.path.insert(0, str(base / "source"))
    module = __import__(name)
    require(Path(module.__file__).resolve().parent == (base / "source").resolve(), 7)
    return module


def ltr_args(base):
    return argparse.Namespace(data_dir=(base / "data").resolve(), words_run=(base / WORDS).resolve(),
                              run_dir=(base / LTR).resolve(), memory_gb=9., category_features=50000,
                              chunk_size=32, resume=False)


def category(a):
    base, state = a.base, a.base / "cpu_resume"
    require((state / "stage.json").is_file(), 3)
    ltr = frozen(base, "gpu_ltr_rebuild")
    np, lgb, torch = ltr.np, ltr.lgb, ltr.torch
    args = ltr_args(base)
    mods, config, words = ltr.run_state(args)            # code/data/words hashes == archived run.json
    require(config["fingerprint"] == FP, 7)
    mods.common.seed_all()
    torch.set_num_threads(4)
    catalog, train, test, fit, dev, audit, gold = ltr.checked_data(args, mods)
    run = args.run_dir
    with np.load(run / "alignment.npz", allow_pickle=False) as z:
        require(np.array_equal(z["fit_indices"], fit) and np.array_equal(z["dev_indices"], dev)
                and np.array_equal(z["fit_labels"], gold[fit]) and np.array_equal(z["dev_labels"], gold[dev])
                and z["catalog_item_ids"].tolist() == [str(r["item_id"]) for r in catalog]
                and z["dev_query_ids"].tolist() == [str(train[int(i)]["query_id"]) for i in dev], 7)
        classes = z["classes"]
    for fold, (inner, held) in enumerate(ltr.product_folds(train, fit)):
        key = ltr.sig({"run": FP, "training": inner.tolist(), "validation": held.tolist(), "fixed_epoch": 3})
        require(read(base / fold_name(fold)) == {"key": key, "training": inner.tolist(), "validation": held.tolist(),
                "global_dev_excluded": True, "global_audit_excluded": True, "checkpoint_selection": False}, 7)
    with ltr.threadpool_limits(limits=4):
        index = ltr.build_indexes(args, mods, catalog, train, test, FP)
        rare = index["rare"]
        saved = ltr.joblib.load(args.words_run / "cache" / "index.joblib")   # saved word vocab/IDF
        require(saved["vectorizer"].vocabulary_ == rare["vectorizer"].vocabulary_
                and np.array_equal(saved["idf"], rare["idf"]), 7)
        del saved
        q = mods.wrapper.scatter_rows(mods.reviewaware.transform(rare["vectorizer"].transform(
            [mods.common.query_text(train[int(i)]) for i in fit]), rare["idf"]), fit, len(train))
        labels = np.full(len(train), "", dtype=object)
        labels[fit] = [str(train[int(i)]["category_path"]) for i in fit]
        require(np.asarray(np.unique(labels[fit]), dtype=str).tolist() == classes.tolist(), 7)
        model = ltr.category_models(run / "models", FP, q, rare["docs"], labels, gold, fit, index["category_columns"])
        del q, labels
        ltr.release()
        # Probe: frozen dev path on rows 0..31 (= original dev chunk 0) with the rebuilt model.
        rows = [train[int(i)] for i in dev[:PROBE]]
        directory = state / "probe" / "dev"
        dev_key = ltr.sig({"run": FP, "split": "dev", "word_model": words["model_sha256"]})
        ltr.evidence(args, mods, directory, dev_key, args.words_run / "best.pt", model, rows, index, classes)
        x = ltr.map_output(directory / "features.npy", (PROBE, ltr.K, ltr.WIDTH))
        path = directory / "candidates.npy"
        c = np.lib.format.open_memmap(path, mode="r+" if path.exists() else "w+", dtype=np.int32, shape=(PROBE, ltr.K))
        ltr.feature_context(args, mods, directory, dev_key, rows, np.arange(PROBE), x, c, index, catalog)
        features, pool = np.array(x), np.array(c)
        ltr.close_map(x)
        ltr.close_map(c)
    booster = lgb.Booster(model_file=str(run / "ranker.txt"))
    scores = booster.predict(features.reshape(-1, ltr.WIDTH), num_threads=4).reshape(PROBE, ltr.K).astype(np.float32)
    with np.load(run / "dev_scores.npz", allow_pickle=False) as z:
        ref_pool, ref = z["pool"][:PROBE], z["scores"][:PROBE]
    diff = float(np.max(np.abs(scores - ref)))
    order = lambda s: np.argsort(-s, axis=1, kind="stable")[:, :10]
    top10 = float(np.mean(np.all(np.take_along_axis(pool, order(scores), 1) == np.take_along_axis(ref_pool, order(ref), 1), 1)))
    emit(category_rebuilt=1, probe_rows=PROBE, probe_pool_equal=int(np.array_equal(pool, ref_pool)),
         probe_max_abs_score_diff=diff, probe_top10_equal_fraction=top10)
    require(np.array_equal(pool, ref_pool) and diff <= 1e-4, 7)
    atomic_json(state / "category.json", {"fingerprint": FP, "category_sha256": sha256(model),
                "category_receipt_sha256": sha256(run / "models" / "category.json"),
                "probe_features": ltr.array_hash(features), "probe_candidates": ltr.array_hash(pool),
                "probe_max_abs_score_diff": diff, "probe_top10_equal_fraction": top10})


def alive(receipt, script):
    if not receipt.is_file():
        return False
    pid = read(receipt)["pid"]
    cmdline = Path(f"/proc/{pid}/cmdline")
    try:
        return script.encode() in cmdline.read_bytes()
    except OSError:
        return False


def detach(command, cwd, log, receipt):
    with log.open("ab") as out:
        child = subprocess.Popen(command, cwd=cwd, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                                 start_new_session=True, env=dict(os.environ, **CHILD_ENV))
    atomic_json(receipt, {"pid": child.pid, "started_at": time.time()})
    return child.pid


def launch_ltr(a):
    base, state = a.base, a.base / "cpu_resume"
    require((state / "category.json").is_file() and (base / LTR / "models" / "category.json").is_file(), 3)
    require(not (base / LTR / "prediction_receipt.json").exists(), 4)
    require(not alive(state / "ltr_launch.json", "gpu_ltr_rebuild.py"), 4)   # dead child: resumable relaunch
    command = [sys.executable, "-u", "gpu_ltr_rebuild.py", "--data-dir", str(base / "data"), "--words-run",
               str(base / WORDS), "--run-dir", str(base / LTR), "--memory-gb", "9", "predict"]
    pid = detach(command, base / "source", state / "ltr_predict.log", state / "ltr_launch.json")
    emit(ltr_predict_launched=1, pid=pid)


# ------------------------------------------------------------------ remote phase 2
def stage_training(a):
    base, state, run = a.base, a.base / "cpu_resume", a.base / LTR
    probe = read(state / "category.json")
    archive = a.inbox / "training_features.tar.gz"
    check(archive, FEATURES)
    plan = {f"{LTR}/{n}": "write" for n in ("features_fit.npy", "features_dev.npy", "candidates_fit.npy", "candidates_dev.npy")}
    plan.update({f"{LTR}/{n}": "same" for n in ("alignment.npz", "run.json", "prepare.json", "environment.json")})
    got = extract(archive, base, plan)
    require(all(got[f"{LTR}/{n}"] == s for n, s in ARTIFACTS.items()), 7)
    import numpy as np
    x = np.load(run / "features_dev.npy", mmap_mode="r", allow_pickle=False)
    c = np.load(run / "candidates_dev.npy", mmap_mode="r", allow_pickle=False)
    with np.load(run / "dev_scores.npz", allow_pickle=False) as z:
        pool_equal = bool(np.array_equal(z["pool"], c))
    features = np.load(state / "probe" / "dev" / "features.npy", allow_pickle=False)
    candidates = np.load(state / "probe" / "dev" / "candidates.npy", allow_pickle=False)
    diff = float(np.max(np.abs(np.asarray(x[:PROBE]) - features)))
    close = bool(np.allclose(np.asarray(x[:PROBE]), features, rtol=1e-5, atol=1e-5))
    emit(training_arrays_verified=len(ARTIFACTS), dev_pool_equal=int(pool_equal),
         probe_feature_max_abs_diff=diff, probe_features_close=int(close))
    require(pool_equal and np.array_equal(np.asarray(c[:PROBE]), candidates) and close, 7)
    atomic_json(state / "training_ready.json", {"fingerprint": FP, "artifacts": ARTIFACTS, "features_archive": FEATURES,
                "probe_feature_max_abs_diff": diff, "category_sha256": probe["category_sha256"]})


def launch_nn(a):
    state = a.base / "cpu_resume"
    require((state / "stage.json").is_file(), 3)
    require(not (a.base / NN / "predictions.csv").exists() and not alive(state / "nn_launch.json", "nn-wait"), 4)
    command = [sys.executable, "-u", str(Path(__file__).resolve()), "--base", str(a.base), "--inbox", str(a.inbox),
               "--gpu-base", str(a.gpu_base), "nn-wait"]
    pid = detach(command, a.base / "source", state / "nn_predict.log", state / "nn_launch.json")
    emit(nn_watch_launched=1, pid=pid)


def nn_wait(a):
    base, state = a.base, a.base / "cpu_resume"
    receipt, ready = base / LTR / "prediction_receipt.json", state / "training_ready.json"
    while not (receipt.is_file() and ready.is_file()):
        require(alive(state / "ltr_launch.json", "gpu_ltr_rebuild.py") or receipt.is_file(), 5)
        time.sleep(60)
    gnr = frozen(base, "gpu_neural_rerank")
    ns = argparse.Namespace(ltr_run=(base / LTR).resolve(), data_dir=(base / "data").resolve())
    bundle = gnr.inputs(ns)
    gnr.close_maps(bundle["arrays"].values())
    source, run = bundle["source"], base / NN
    selected = read(run / "selection.json")
    require(selected["source_fingerprint"] == source["fingerprint"]
            and sha256(run / "best.pt") == selected["best_sha256"]
            and sha256(run / "normalization.npz") == selected["normalization_sha256"], 7)
    best = gnr.load_checkpoint(run / "best.pt", source, selected["config"])   # embedded source/config equality
    require(abs(best["state"]["best"]["dev_recall_at_10"] - NN_DEV_RECALL) < 1e-9, 7)
    del best
    value = {"source": source, "config": selected["config"]}
    if (run / "run.json").exists():
        require(read(run / "run.json") == value, 7)
    else:
        gnr.atomic_json(run / "run.json", value)
    command = [sys.executable, "-u", "gpu_neural_rerank.py", "--data-dir", str(base / "data"), "--ltr-run",
               str(base / LTR), "--run-dir", str(run), "predict",
               "--eval-batch-size", str(selected["config"]["eval_batch_size"])]
    code = subprocess.call(command, cwd=base / "source", env=dict(os.environ, **CHILD_ENV))
    emit(nn_predict_exit=code)
    require(code == 0, code or 1)


# ------------------------------------------------------------------ synthetic self-test
def self_test(a):
    checks = 0
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        root = Path(tmp)
        def tar(name, members, links=()):
            path = root / name
            with tarfile.open(path, "w:gz") as out:
                for n, data in members.items():
                    info = tarfile.TarInfo(n); info.size = len(data); out.addfile(info, io.BytesIO(data))
                for n in links:
                    info = tarfile.TarInfo(n); info.type = tarfile.SYMTYPE; info.linkname = "/etc/passwd"; out.addfile(info)
            return path
        def code(fn):
            try:
                fn()
            except Fail as e:
                return e.code
            return 0
        dest = root / "base"
        pause = tar("p.tar.gz", {"runs/n/best.pt": b"W", "runs/l/contexts/test/chunk_0000000.json": b"{}",
                                 "runs/l/run.json": b"R", "../evil": b"X"})
        (dest / "runs/l").mkdir(parents=True)
        (dest / "runs/l/run.json").write_bytes(b"R")
        got = extract(pause, dest, {"runs/n/best.pt": "write", "runs/l/run.json": "same", "runs/n/env.json": "optional"})
        require(got["runs/n/best.pt"] == hashlib.sha256(b"W").hexdigest()); checks += 1
        require(not (dest / "runs/l/contexts").exists() and not (root / "evil").exists()); checks += 1  # skipped
        require(extract(pause, dest, {"runs/n/best.pt": "write"}) == {"runs/n/best.pt": got["runs/n/best.pt"]}); checks += 1
        require(code(lambda: extract(tar("q.tar.gz", {"runs/n/best.pt": b"V"}), dest, {"runs/n/best.pt": "write"})) == 7); checks += 1
        require((dest / "runs/n/best.pt").read_bytes() == b"W"); checks += 1        # never overwritten
        (dest / "runs/l/run.json").write_bytes(b"S")
        require(code(lambda: extract(pause, dest, {"runs/l/run.json": "same"})) == 7); checks += 1
        require(code(lambda: extract(pause, dest, {"runs/l/prepare.json": "same"})) == 3); checks += 1
        require(code(lambda: extract(tar("s.tar.gz", {}, ["runs/n/x"]), dest, {"runs/n/x": "write"})) == 8); checks += 1
        require(not (dest / "runs/n/x").exists()); checks += 1
        # fold-proof tar roundtrip (uncompressed, deterministic)
        write_tar(root / "f.tar", {fold_name(0): b'{"a":1}'})
        require(code(lambda: write_tar(root / "f.tar", {})) == 4); checks += 1
        require(extract(root / "f.tar", dest, {fold_name(0): "write"})[fold_name(0)] == hashlib.sha256(b'{"a":1}').hexdigest()); checks += 1
        # words assembly from parts with a pinned archive record
        blob = os.urandom(1000)
        inbox = root / "inbox"; inbox.mkdir()
        parts = []
        for i in range(0, 1000, 300):
            name = "w.part%03d" % len(parts); (inbox / name).write_bytes(blob[i:i + 300])
            parts.append({"name": name, "size": len(blob[i:i + 300]), "sha256": hashlib.sha256(blob[i:i + 300]).hexdigest()})
        pin = {"sha256": hashlib.sha256(blob).hexdigest(), "size": 1000}
        atomic_json(inbox / "words3_transfer.json", {"archive_sha256": pin["sha256"], "archive_size": 1000, "parts": parts})
        assemble(inbox, root / "w.tar.gz", pin)
        require((root / "w.tar.gz").read_bytes() == blob); checks += 1
        require(code(lambda: assemble(inbox, root / "w2.tar.gz", dict(pin, sha256="0" * 64))) == 7); checks += 1
        (inbox / "w.part001").write_bytes(b"x" * 300)
        require(code(lambda: assemble(inbox, root / "w3.tar.gz", pin)) == 7 and not (root / "w3.tar.gz").exists()); checks += 1
        require(code(lambda: check(root / "missing", pin)) == 3); checks += 1
        require(not alive(root / "none.json", "x")); checks += 1
        require(safe("runs/a/b.json") and not safe("/abs") and not safe("a/../b") and not safe("a\\b")); checks += 1
    emit(self_test_passed=1, checks=checks)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", type=Path, default=Path("/content/final_cpu_20261120"))
    p.add_argument("--inbox", type=Path, default=Path("/content/cpu_resume_inbox"))
    p.add_argument("--gpu-base", type=Path, default=Path("/content/final_gpu_20261120"))
    p.add_argument("command", choices=("pack", "stage", "category", "launch-ltr", "stage-training",
                                       "launch-nn", "nn-wait", "self-test"))
    commands = {"pack": pack, "stage": stage, "category": category, "launch-ltr": launch_ltr,
                "stage-training": stage_training, "launch-nn": launch_nn, "nn-wait": nn_wait, "self-test": self_test}
    try:
        a = p.parse_args(argv)
    except SystemExit:
        emit(error_code=2)
        return 2
    try:
        commands[a.command](a)
        return 0
    except Exception as error:   # Fail and the frozen modules' RebuildError/NeuralError carry .code
        value = getattr(error, "code", 1)
        value = value if isinstance(value, int) else 1
        emit(error_code=value)
        return value


if __name__ == "__main__":
    sys.exit(main())

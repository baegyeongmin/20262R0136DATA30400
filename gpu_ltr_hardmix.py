"""Hard-negative-mix variant of the FROZEN gpu_ltr_rebuild ranker (no source edits).

    python gpu_ltr_hardmix.py self-test
    python gpu_ltr_hardmix.py --base-run BASE <exact LTR flags> --run-dir VARIANT train
    python gpu_ltr_hardmix.py --base-run BASE <exact LTR flags> --run-dir VARIANT predict

<exact LTR flags> = the SAME --data-dir/--words-run/--memory-gb/--category-features/
--chunk-size used for BASE: gpu_ltr_rebuild.run_state recomputes the fingerprint
(which excludes run_dir) and refuses (7) any difference.

Why: the frozen training_sample takes the first 32 negatives in pool order
(sparse RRF 200, then word 200), so strong word-only negatives at pool positions
200+ reach training only through the random tail. This variant changes ONLY the
sampler: per covered fit query, 1 positive; 16 leading pool-order (sparse) negatives;
16 negatives with the best word-retrieval rank (raw feature 103 = 1/(1+word rank),
0 if not in the word top-200); unique; refilled alternately from both orders up to 32;
then 31 seeded tail negatives (one default_rng(42) stream, as the frozen sampler).
Gold is never a negative and never injected; queries without a positive are skipped.
Features (sealed 312), candidates, LightGBM parameters, dev early stopping, export
schema and every receipt are the frozen code's own.

train: requires BASE prepare.json/run.json with matching fingerprint. VARIANT must be
new (or an earlier clone of the same BASE). Hardlinks (same inode, verified) run.json,
prepare.json, alignment.npz, features/candidates fit+dev and the four fold.json
proofs, then runs the frozen ltr.train in this process with training_sample replaced.
predict: requires completed VARIANT training AND a completed BASE predict whose
receipt, CSV/score hashes and every test feature chunk receipt verify. Hardlinks
features_test.npy (opened READ-ONLY here, so no write can reach BASE), the test
context (evidence, sparse lists, chunk receipts), cached indexes and the full
category model; COPIES candidates_test.npy (the frozen code rewrites it). The frozen
ltr.predict then reuses the verified features and scores ONLY the variant model.
Outputs never copy BASE ranker/selection/scores. selection.json,
prediction_receipt.json and the dev/test score exports get variant, sampler_policy
and hardmix_wrapper_sha256 added (all frozen keys preserved; NN schema intact).
Size, mtime and inode of every linked BASE file are checked unchanged afterwards (7).
Linux/same filesystem assumed for hardlinks. Numeric stdout only; LTR error codes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parent
WORD_RANK = 103
POLICY = {"name": "hardmix_v1", "positive": 1, "sparse_leading": 16, "word_hard": 16, "hard_total": 32,
          "tail": 31, "group": 64, "word_rank_feature_index": WORD_RANK, "seed": 42,
          "refill": "alternate pool order and word rank", "frozen_sampler": "first 32 pool-order negatives"}
TRAIN_LINKS = ("run.json", "prepare.json", "alignment.npz", "features_fit.npy", "features_dev.npy",
               "candidates_fit.npy", "candidates_dev.npy") + tuple(f"contexts/fold_{i}/fold.json" for i in range(4))
PREDICT_LINKS = ("features_test.npy", "cache/indexes.joblib", "cache/indexes.json", "cache/reviewaware.joblib",
                 "models/category.joblib", "models/category.json")


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ---------------------------------------------------------------- sampler (pure)
def hard_negatives(negative, word_rank):
    """negative: pool positions in pool order; word_rank: 1/(1+rank) per position (0 = absent)."""
    by_word = negative[np.argsort(-word_rank[negative], kind="stable")]
    by_word = by_word[word_rank[by_word] > 0]
    chosen, seen = [], set()

    def take(source, limit):
        for p in source:
            if len(chosen) >= limit:
                return
            if p not in seen:
                chosen.append(int(p))
                seen.add(int(p))

    take(negative[:POLICY["sparse_leading"]], POLICY["sparse_leading"])
    take(by_word, POLICY["sparse_leading"] + POLICY["word_hard"])
    for a, b in zip(negative, np.r_[by_word, np.full(max(0, len(negative) - len(by_word)), -1)]):
        if len(chosen) >= POLICY["hard_total"]:
            break
        take([a], POLICY["hard_total"])
        if b >= 0:
            take([b], POLICY["hard_total"])
    return np.array(chosen[:POLICY["hard_total"]], dtype=np.int64)


def make_sampler(ltr):
    def training_sample(x, candidates, labels, group_size=64):
        ltr.require(group_size == POLICY["group"] and x.shape[-1] == ltr.WIDTH and ltr.BASE == 104, 7)
        positive = candidates == labels[:, None]
        covered = np.flatnonzero(positive.any(1))
        ltr.require(len(covered) > 0)
        result = np.empty((len(covered) * group_size, x.shape[-1]), dtype=np.float32)
        target = np.zeros(len(covered) * group_size, dtype=np.int32)
        rng = np.random.default_rng(ltr.SEED)
        for j, row in enumerate(covered):
            pos = np.flatnonzero(positive[row])
            ltr.require(len(pos) == 1, 7)
            negative = np.flatnonzero(~positive[row])
            word_rank = np.asarray(x[row, :, WORD_RANK], dtype=np.float64)
            # Layout guard: the raw word-rank feature is in [0, 1] with <= 200 retrieved items.
            ltr.require(((word_rank >= 0) & (word_rank <= 1)).all() and (word_rank > 0).sum() <= 200, 7)
            hard = hard_negatives(negative, word_rank)
            rest = np.setdiff1d(negative, hard, assume_unique=True)
            tail = rng.choice(rest, group_size - 1 - len(hard), replace=False)
            selected = np.r_[pos, hard, tail]
            result[j * group_size:(j + 1) * group_size] = x[row, selected]
            target[j * group_size] = 1
        return result, target, [group_size] * len(covered), covered
    return training_sample


# ---------------------------------------------------------------- hooks (in-process only)
def install(ltr, base_fingerprint, predict_readonly=None):
    own = sha256(__file__)
    extra = {"variant": "hardmix_v1", "sampler_policy": POLICY, "hardmix_wrapper_sha256": own,
             "base_run_fingerprint": base_fingerprint}
    original_save_npz, original_atomic_json, original_map_output = ltr.save_npz, ltr.atomic_json, ltr.map_output

    def save_npz(path, **values):
        if Path(path).name in ("dev_scores.npz", "test_scores.npz"):
            config = json.loads(str(values["scoring_config_json"]))
            config.update(extra)  # identical, split-independent additions for dev and test
            values["scoring_config_json"] = np.array(json.dumps(config, sort_keys=True))
        return original_save_npz(path, **values)

    def atomic_json(path, value):
        if Path(path).name in ("selection.json", "prediction_receipt.json"):
            value = {**value, **extra}
        return original_atomic_json(path, value)

    def map_output(path, shape):
        if predict_readonly is not None and Path(path).resolve() == predict_readonly:
            value = np.load(path, mmap_mode="r", allow_pickle=False)  # writes raise instead of reaching BASE
            ltr.require(value.shape == shape and value.dtype == np.float32, 7)
            return value
        return original_map_output(path, shape)

    ltr.training_sample = make_sampler(ltr)
    ltr.save_npz, ltr.atomic_json, ltr.map_output = save_npz, atomic_json, map_output
    return extra


# ---------------------------------------------------------------- cloning
def snapshot(base, names):
    out = {}
    for name in names:
        s = (base / name).stat()
        out[name] = [s.st_size, s.st_mtime_ns, s.st_ino]
    return out


def link_all(ltr, base, variant, names):
    for name in names:
        src, dst = base / name, variant / name
        ltr.require(src.is_file(), 3)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():  # earlier clone of the same BASE: must still be the same inode
            ltr.require(os.path.samefile(src, dst), 7)
            continue
        try:
            os.link(src, dst)
        except OSError:
            ltr.require(False, 2)  # hardlinks need the same filesystem
        ltr.require(os.path.samefile(src, dst), 7)


def base_fingerprint(ltr, base):
    run = ltr.read(base / "run.json")
    prepared = ltr.read(base / "prepare.json")
    fingerprint = run.pop("fingerprint")
    ltr.require(ltr.sig(run) == fingerprint and prepared["fingerprint"] == fingerprint, 7)
    return fingerprint


def clone_train(ltr, base, variant):
    fingerprint = base_fingerprint(ltr, base)
    receipt = variant / "hardmix_clone.json"
    if receipt.exists():
        ltr.require(ltr.read(receipt)["base_fingerprint"] == fingerprint, 7)
    else:
        ltr.require(not variant.exists() or not any(variant.iterdir()), 4)
    ltr.require(not (variant / "selection.json").exists(), 4)
    link_all(ltr, base, variant, TRAIN_LINKS)
    state = snapshot(base, TRAIN_LINKS)
    ltr.atomic_json(receipt, {"base_run": str(base), "base_fingerprint": fingerprint, "links": state,
                              "policy": POLICY, "hardmix_wrapper_sha256": sha256(__file__)})
    return fingerprint, state


def verify_base_predict(ltr, base, fingerprint):
    run = ltr.read(base / "run.json")
    proof = ltr.read(base / "prediction_receipt.json")
    ltr.require(proof["fingerprint"] == fingerprint and proof["gold_injected"] is False
                and proof["csv_sha256"] == sha256(base / "predictions.csv")
                and proof["scores_sha256"] == sha256(base / "test_scores.npy"), 7)
    x = np.load(base / "features_test.npy", mmap_mode="r", allow_pickle=False)
    pool = np.load(base / "candidates_test.npy", mmap_mode="r", allow_pickle=False)
    ltr.require(x.shape == (len(pool), ltr.K, ltr.WIDTH) and x.dtype == np.float32, 7)
    context = ltr.sig({"run": fingerprint, "split": "test", "word_model": run["words_model"]})
    stamps = []
    for start in range(0, len(x), run["chunk_size"]):
        end = min(len(x), start + run["chunk_size"])
        name = f"contexts/test/chunk_{start:07d}.json"
        chunk = ltr.read(base / name)
        key = ltr.sig({"context": context, "start": start, "end": end, "pool": ltr.array_hash(pool[start:end])})
        ltr.require(chunk["key"] == key and chunk["features"] == ltr.array_hash(x[start:end]), 7)
        stamps.append(name)
    ltr.close_map(x)
    ltr.close_map(pool)
    return stamps


def clone_predict(ltr, base, variant):
    fingerprint = base_fingerprint(ltr, base)
    ltr.require(ltr.read(variant / "hardmix_clone.json")["base_fingerprint"] == fingerprint, 7)
    selection = ltr.read(variant / "selection.json")
    ltr.require(selection["fingerprint"] == fingerprint and selection.get("variant") == "hardmix_v1"
                and selection["model_sha256"] == sha256(variant / "ranker.txt"), 7)
    ltr.require(not (variant / "predictions.csv").exists(), 4)
    stamps = verify_base_predict(ltr, base, fingerprint)
    context = [f"contexts/test/{p.name}" for p in sorted((base / "contexts" / "test").iterdir())
               if p.is_file() and not p.name.endswith(".tmp")]
    names = tuple(dict.fromkeys(PREDICT_LINKS + tuple(context) + tuple(stamps)))
    link_all(ltr, base, variant, names)
    copy = variant / "candidates_test.npy"
    if not copy.exists():  # private copy: the frozen feature_context rewrites candidates
        shutil.copyfile(base / "candidates_test.npy", copy)
    ltr.require(not os.path.samefile(copy, base / "candidates_test.npy"), 7)
    state = snapshot(base, names)
    ltr.atomic_json(variant / "hardmix_predict_clone.json", {"base_fingerprint": fingerprint, "links": state,
                    "copied": {"candidates_test.npy": sha256(copy)}, "hardmix_wrapper_sha256": sha256(__file__)})
    return fingerprint, state


# ---------------------------------------------------------------- self-test
def self_test():
    import gpu_ltr_rebuild as ltr
    checks = 0
    rng = np.random.default_rng(0)
    n = 6
    x = rng.normal(size=(n, ltr.K, ltr.WIDTH)).astype(np.float32)
    candidates = np.tile(np.arange(ltr.K, dtype=np.int32), (n, 1))
    labels = np.array([3, 250, 10, 399, 7, 9999], dtype=np.int32)  # last query has no positive
    x[:, :, WORD_RANK] = 0
    for i in range(n):  # strong word negatives live at pool positions 200+
        for r, p in enumerate(range(390, 190, -1)):
            x[i, p, WORD_RANK] = 1. / (1 + r)
    x[2, :, WORD_RANK] = 0
    x[2, [300, 301, 302], WORD_RANK] = [1., .5, 1 / 3]  # few word items: refill from pool order
    sampler = make_sampler(ltr)
    data, target, groups, covered = sampler(x, candidates, labels)
    require(covered.tolist() == [0, 1, 2, 3, 4] and groups == [64] * 5 and target.reshape(5, 64)[:, 0].sum() == 5)
    for j, row in enumerate(covered):
        negative = np.flatnonzero(candidates[row] != labels[row])
        hard = hard_negatives(negative, x[row, :, WORD_RANK].astype(np.float64))
        require(len(hard) == 32 and len(set(hard.tolist())) == 32 and labels[row] not in candidates[row, hard])
        require(np.array_equal(hard[:16], negative[:16]))
        group = data[j * 64:(j + 1) * 64]
        require(np.array_equal(group[0], x[row, labels[row]]))  # positive first, exactly once
    hard0 = hard_negatives(np.flatnonzero(candidates[0] != 3), x[0, :, WORD_RANK].astype(np.float64))
    require(set(range(390, 374, -1)) <= set(hard0.tolist()) and (hard0 >= 200).sum() == 16)
    frozen = np.flatnonzero(candidates[0] != 3)[:32]
    require((frozen >= 200).sum() == 0)  # the frozen sampler never picks them as hard
    hard2 = hard_negatives(np.flatnonzero(candidates[2] != 10), x[2, :, WORD_RANK].astype(np.float64))
    require({300, 301, 302} <= set(hard2.tolist()) and len(hard2) == 32)
    again = sampler(x, candidates, labels)
    require(np.array_equal(again[0], data))  # deterministic seeded tail
    tails = [set(map(int, np.flatnonzero(np.isin(x[r], data[j * 64 + 33:(j + 1) * 64]).all(1))))
             for j, r in enumerate(covered)]
    require(all(len(t) == 31 for t in tails))  # tail distinct from positive/hard rows
    checks += 1
    bad = x.copy()
    bad[0, 5, WORD_RANK] = 2.
    try:
        sampler(bad, candidates, labels)
    except ltr.RebuildError as error:
        require(error.code == 7)
    else:
        raise AssertionError
    checks += 1
    with tempfile.TemporaryDirectory(prefix="hardmix_", ignore_cleanup_errors=True) as temporary:
        root = Path(temporary)
        base, variant = root / "base", root / "variant"
        run = {"version": 1, "seed": 42, "words_model": "w", "chunk_size": 2}
        run["fingerprint"] = ltr.sig(run)
        for name in TRAIN_LINKS:
            (base / name).parent.mkdir(parents=True, exist_ok=True)
            (base / name).write_bytes(name.encode())
        ltr.atomic_json(base / "run.json", run)
        ltr.atomic_json(base / "prepare.json", {"fingerprint": run["fingerprint"]})
        fingerprint, state = clone_train(ltr, base, variant)
        require(all(os.path.samefile(base / n, variant / n) for n in TRAIN_LINKS) and fingerprint == run["fingerprint"])
        clone_train(ltr, base, variant)  # idempotent re-clone of the same BASE
        require(snapshot(base, TRAIN_LINKS) == state)
        for target_dir in (root / "other",):
            target_dir.mkdir()
            (target_dir / "stray.txt").write_text("x")
            try:
                clone_train(ltr, base, target_dir)
            except ltr.RebuildError as error:
                require(error.code == 4)
            else:
                raise AssertionError
        tampered = dict(run, chunk_size=3)
        ltr.atomic_json(base / "run.json", tampered)  # fingerprint no longer matches
        try:
            clone_train(ltr, base, root / "fresh")
        except ltr.RebuildError as error:
            require(error.code == 7)
        else:
            raise AssertionError
        checks += 1
        extra = install(ltr, run["fingerprint"], predict_readonly=(root / "ro.npy").resolve())
        ltr.save_npz(root / "dev_scores.npz", pool=np.zeros((1, 2)), scores=np.zeros((1, 2)),
                     scoring_config_json=np.array(json.dumps({"fingerprint": "f", "features": 312})))
        ltr.save_npz(root / "test_scores.npz", pool=np.zeros((1, 2)), scores=np.zeros((1, 2)),
                     scoring_config_json=np.array(json.dumps({"fingerprint": "f", "features": 312})))
        configs = []
        for name in ("dev_scores.npz", "test_scores.npz"):
            with np.load(root / name, allow_pickle=False) as z:
                configs.append(json.loads(str(z["scoring_config_json"])))
        require(configs[0] == configs[1] and configs[0]["fingerprint"] == "f"
                and configs[0]["sampler_policy"] == POLICY and configs[0]["hardmix_wrapper_sha256"] == sha256(__file__))
        ltr.atomic_json(root / "selection.json", {"model_sha256": "m", "fingerprint": "f"})
        ltr.atomic_json(root / "other.json", {"a": 1})
        require(ltr.read(root / "selection.json")["variant"] == "hardmix_v1" and ltr.read(root / "other.json") == {"a": 1})
        np.save(root / "ro.npy", np.zeros((2, 3), np.float32))
        readonly = ltr.map_output(root / "ro.npy", (2, 3))
        try:
            readonly[0, 0] = 1.
        except ValueError:
            pass
        else:
            raise AssertionError("read-only features accepted a write")
        ltr.close_map(readonly)
        require(extra["variant"] == "hardmix_v1")
        checks += 1
    ltr.emit(self_test_passed=1, checks=checks)
    return 0


def require(condition):
    if not condition:
        raise AssertionError("self-test check failed")


# ---------------------------------------------------------------- CLI
def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    import gpu_ltr_rebuild as ltr
    try:
        if argv == ["self-test"]:
            return self_test()
        own = argparse.ArgumentParser(add_help=False)
        own.add_argument("--base-run", type=Path, required=True)
        known, rest = own.parse_known_args(argv)
        largs = ltr.parser_for().parse_args(rest)
        ltr.require(largs.command in ("train", "predict"), 2)
        base = known.base_run.expanduser().resolve()
        variant = largs.run_dir.expanduser().resolve()
        inside = lambda a, b: a == b or b in a.parents
        ltr.require(not inside(variant, base) and not inside(base, variant), 2)
        if largs.command == "train":
            fingerprint, state = clone_train(ltr, base, variant)
            install(ltr, fingerprint)
        else:
            fingerprint, state = clone_predict(ltr, base, variant)
            install(ltr, fingerprint, predict_readonly=(variant / "features_test.npy").resolve())
        code = ltr.main(rest)
        ltr.require(snapshot(base, list(state)) == state, 7)  # BASE files untouched
        return code
    except ltr.RebuildError as error:
        ltr.emit(error_code=error.code)
        return error.code
    except SystemExit:
        ltr.emit(error_code=2)
        return 2
    except Exception:
        ltr.emit(error_code=1)
        return 1


if __name__ == "__main__":
    sys.exit(main())

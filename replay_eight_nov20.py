"""Verified Nov20 EIGHT-source CACHED-SCORE replay, never model inference.

    python replay_eight_nov20.py --data-dir D --artifact-root ASSETS --out-dir NEW
    python replay_eight_nov20.py self-test

Layout: parent600,words3,category,swc200,e5,ltr312,nn312,fusion_nn,fusion_seven
as documented by replay_seven_nov20, plus fusion_eight/{recipe.json,
dev_receipt.json,prediction_receipt.json}, top-level selection_receipt.json (the
exact pinned probe JSON), and lora/{adapter_best.pt,selection.json,
dev_e5_lora_pool_scores.npz,test_e5_lora_pool_scores.npz,
checkpoint_manifest.remote.json,mirror_state.json}. --selection-receipt may
point to the same immutable probe JSON elsewhere. The original seven prediction
receipt is not needed: the original EIGHT prediction receipt is mandatory.

Reuses frozen eight.test and seven/multi/glf validation/math, plus the unchanged
seven replay's NN/tree model checks. LoRA checkpoint bytes are only streamed
through SHA256, never deserialized. Both score hashes/sizes and adapter/selection
must match the observed remote manifest AND actual remote_verified mirror state.
LoRA selection key/step/config must exactly reconstruct the scoring metadata.
Dev inputs/provenance are verified without rerunning any search or using gold.
All test identities must then match the frozen recipe/receipts. Stored word
cosines/category coherence are recomputed; all neural scores remain CACHED.
No training maps (including the 9GB LTR features), model cache, forward pass,
training, audit, downloads or network. Data is loaded inside Python only.

Copies three frozen fusion recipes/receipts and the probe byte exactly. Publishes
NEW output atomically only after original CSV SHA and exact19858 release-order,
ten-unique-valid-products CSV contract match. Emits only numeric JSON; no public
score claim. Real replay/runtime unmeasured; self-test uses fabricated files.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

sys.dont_write_bytecode = True
import prepare_nov20_replay as pack
import replay_seven_nov20 as prior
import gpu_eight_lora_fusion as eight

ROOT = Path(__file__).resolve().parent
OFFICIAL = eight.OFFICIAL
ROWS = 19858
LAYOUT = (*prior.LAYOUT, "lora", "fusion_eight")
LORA_FILES = ("adapter_best.pt", "selection.json", "dev_e5_lora_pool_scores.npz",
              "test_e5_lora_pool_scores.npz")


def namespace(args, run=None, base=None, seven=None, split="dev", probe=None):
    root = args.artifact_root
    ns = prior.namespace(args, run or root/"fusion_eight", base or root/"fusion_nn", split)
    ns.seven_fusion_run = seven or root/"fusion_seven"
    ns.addition_scores = root/"lora"/f"{split}_e5_lora_pool_scores.npz"
    ns.selection_receipt = probe or args.selection_receipt or root/"selection_receipt.json"
    return ns


def verify_lora(root, meta, base):
    """Only hash checkpoint bytes; reconstruct config from the original selection."""
    import gpu_e5_query_lora as lora
    eight.addition_identity(meta, base)
    manifest = pack.read(root/"checkpoint_manifest.remote.json")
    state = pack.read(root/"mirror_state.json")
    pack.need(state["version"] == 1 and isinstance(state["source"], dict)
        and isinstance(state["source"].get("session"), str)
        and isinstance(state["source"].get("remote_run"), str)
        and type(manifest["step"]) is int and type(manifest["epoch"]) is int)
    records = {}
    for name in LORA_FILES:
        observed, actual = manifest["files"][name], state["files"][name]
        pack.need(actual["remote_verified"] == 1 and type(actual["step"]) is int
            and actual["sha256"] == observed["sha256"] and actual["size"] == observed["size"])
        pack.verify_file(root/name, observed)
        records[name] = {"sha256": observed["sha256"], "size": observed["size"]}
    chosen = pack.read(root/"selection.json")
    cfg = json.loads(meta["scoring_config_json"])
    pack.need(chosen["accepted"] is True and chosen["selection_biased_dev"] is True
        and chosen["audit_used"] is False and chosen["adapter_sha256"] == meta["checkpoint_sha256"]
        == records["adapter_best.pt"]["sha256"]
        and lora.scoring_config(chosen["key"], chosen["best"]) == cfg
        and chosen["key"]["config"] == lora.CONFIG
        and chosen["best"]["step"] == cfg["selected_step"] > 0
        and manifest["step"] >= chosen["best"]["step"]
        and chosen["history"][0]["step"] == 0
        and max(chosen["history"], key=lambda h: h["pool_recall_at_10"]) == chosen["best"]
        and chosen["best"]["pool_recall_at_10"] > chosen["history"][0]["pool_recall_at_10"])
    for name in LORA_FILES:
        pack.need(state["files"][name]["step"] >= chosen["best"]["step"])
    return {"adapter_sha256": chosen["adapter_sha256"], "files": records,
        "remote_manifest_sha256": pack.sha(root/"checkpoint_manifest.remote.json"),
        "mirror_state_sha256": pack.sha(root/"mirror_state.json")}


def validate_receipts(recipe, dev, original, identity, models, data, rows=ROWS):
    eight.validate_recipe(recipe, identity)
    expected = [{"weight": w, "dev_recall_at_10": v} for w, v in eight.EXPECTED]
    pack.need(dev["recipe_fingerprint"] == recipe["fingerprint"] and dev["trials"] == expected
        and dev["best"] == {"weight": recipe["lora_weight"], "dev_recall_at_10": recipe["dev_recall_at_10"]}
        and dev["queries"] == 2000 and dev["accepted"] is True and dev["audit_used"] is False
        and dev["selection_biased_dev"] is True and dev["matches_predeclared_probe"] is True
        and dev["selection_receipt_sha256"] == eight.SELECTION_SHA)
    pack.need(original["recipe_fingerprint"] == recipe["fingerprint"]
        and original["provenance"] == recipe["provenance"] and original["weights"] == recipe["weights"]
        and original["base_weights_frozen"] is True
        and original["seven_recipe_fingerprint"] == identity["recipe_fingerprint"]
        and original["seven_recipe_sha256"] == identity["recipe_sha256"]
        and original["selection_receipt_sha256"] == eight.SELECTION_SHA
        and original["model_sha256"] == models and original["data_hashes"] == data
        and original["rows"] == rows and original["items_per_row"] == 10
        and original["gold_used"] is False and original["test_tuning"] is False
        and original["audit_used"] is False and original["kaggle_claim"] is False
        and eight.sha_value(original["csv_sha256"])
        and original["csv_files"] == {"predictions.csv": original["csv_sha256"], OFFICIAL: original["csv_sha256"]})


def verify_inputs(args):
    ns = namespace(args)
    base, _, identity = eight.load_base(ns)
    recipe = pack.read(ns.run_dir/"recipe.json")
    dev = pack.read(ns.run_dir/"dev_receipt.json")
    original = pack.read(ns.run_dir/"prediction_receipt.json")
    eight.validate_recipe(recipe, identity)
    eight.load_probe(ns, base)  # Pinned receipt SHA/probe source; no search.
    _, _, nn_config, _ = eight.seven.load_base(ns)
    retrieval = pack.verify_retrieval(ns.words_run, ns.category_run, ns.pool_run, args.data_dir)
    pack.need(retrieval["fusion"] == base["provenance"]["base"]["provenance"]["fusion"])
    old_models = prior.verify_models(args.artifact_root, base, nn_config)
    lora = verify_lora(args.artifact_root/"lora", recipe["provenance"]["addition"]["metadata"], base)
    models = {"tree": old_models["tree"], "ltr": old_models["nn"], "ce": old_models["ce"],
        "e5": old_models["e5"], "lora": lora["adapter_sha256"]}
    validate_receipts(recipe, dev, original, identity, models, retrieval["data_hashes"])
    pool, ids, terms, provenance, receipt, _ = eight.inputs(ns, "dev")
    pack.need(pool.shape == (2000, 600) and len(ids) == 2000 and provenance == recipe["provenance"]
        and receipt == dev["inputs"])
    del pool, ids, terms
    return recipe, original, retrieval, models, lora


def validate_output(run, original, ns, rows=ROWS):
    current = pack.read(run/"prediction_receipt.json")
    pack.need(current == original and pack.sha(run/"predictions.csv")
        == pack.sha(run/OFFICIAL) == original["csv_sha256"])
    _, catalog, _, queries, _ = eight.seven.mf.ge.common_data(ns, test=True)
    pack.need(len(queries) == rows and len({str(q["query_id"]) for q in queries}) == rows)
    eight.seven.validate_csv(run/"predictions.csv", catalog, queries)
    return len(queries)


def replay(args):
    target = pack.clean(args.out_dir); pack.need(not target.exists(), 4)
    for source in (args.data_dir, args.artifact_root):
        pack.need(target != source and source not in target.parents and target not in source.parents, 2)
    probe = args.selection_receipt or args.artifact_root/"selection_receipt.json"
    pack.need(not probe.is_relative_to(target), 2)
    with pack.category_paths(), contextlib.redirect_stdout(io.StringIO()):
        recipe, original, retrieval, models, lora = verify_inputs(args)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="eight_cached_replay_", dir=target.parent) as temporary:
        stage = Path(temporary)/"output"; stage.mkdir(); copied = {}
        for directory in ("fusion_nn", "fusion_seven", "fusion_eight"):
            (stage/directory).mkdir()
            for filename in ("recipe.json", "dev_receipt.json"):
                source, dest = args.artifact_root/directory/filename, stage/directory/filename
                shutil.copyfile(source, dest); pack.need(pack.sha(dest) == pack.sha(source))
                copied[directory+"/"+filename] = pack.sha(dest)
        shutil.copyfile(probe, stage/"selection_receipt.json")
        pack.need(pack.sha(stage/"selection_receipt.json") == pack.sha(probe) == eight.SELECTION_SHA)
        ns = namespace(args, stage/"fusion_eight", stage/"fusion_nn", stage/"fusion_seven", "test", stage/"selection_receipt.json")
        with pack.category_paths(), contextlib.redirect_stdout(io.StringIO()):
            eight.test(ns)  # Exact frozen engine; no dev selection or model inference.
            count = validate_output(ns.run_dir, original, ns)
        for name in ("predictions.csv", OFFICIAL):
            shutil.copyfile(ns.run_dir/name, stage/name)
            pack.need(pack.sha(stage/name) == original["csv_sha256"])
        receipt = {"version": 1, "cached_scores_only": True, "model_forward_recomputed": False,
            "training_features_required": False, "rows": count, "items_per_row": 10,
            "csv_files": original["csv_files"], "matches_original_prediction_sha256": True,
            "recipe_fingerprint": recipe["fingerprint"], "frozen_recipe_copies_sha256": copied,
            "selection_receipt_sha256": eight.SELECTION_SHA,
            "original_prediction_receipt_sha256": pack.sha(args.artifact_root/"fusion_eight/prediction_receipt.json"),
            "data_hashes": retrieval["data_hashes"], "model_sha256": models, "lora_verification": lora,
            "provenance": recipe["provenance"], "dev_recall_at_10": recipe["dev_recall_at_10"],
            "selection_biased_dev": True, "audit_used": False, "test_tuning": False, "kaggle_claim": False,
            "source_hashes": {**eight.code_hashes(), **pack.tools(),
                "replay_seven_nov20.py": pack.sha(ROOT/"replay_seven_nov20.py"),
                Path(__file__).name: pack.sha(Path(__file__))}}
        pack.immutable_json(stage/"replay_receipt.json", receipt)
        pack.need(not target.exists(), 4); os.rename(stage, target)
    pack.emit(cached_eight_replayed=1, rows=count, csv_sha_matched=1)


def parser_for():
    p = eight.seven.mf.ge.NumericParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", nargs="?", choices=("replay", "self-test"), default="replay")
    for name in ("data-dir", "artifact-root", "out-dir", "selection-receipt"): p.add_argument("--"+name, type=Path)
    p.add_argument("--chunk", type=int, default=64)
    return p


def main(argv=None):
    try:
        args = parser_for().parse_args(argv)
        if args.command == "self-test": return self_test()
        pack.need(args.chunk > 0, 2)
        for name in ("data_dir", "artifact_root", "out_dir"):
            pack.need(getattr(args, name) is not None, 2); setattr(args, name, pack.clean(getattr(args, name)))
        if args.selection_receipt is not None: args.selection_receipt = pack.clean(args.selection_receipt)
        for name in LAYOUT: pack.need(pack.clean(args.artifact_root/name).is_dir(), 3)
        eight.seven.mf.ge.libs()
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=4): replay(args)
        return 0
    except KeyboardInterrupt: pack.emit(interrupted=1); return 130
    except Exception as e:
        code = getattr(e, "code", 1); pack.emit(error_code=code); return code


def self_test():
    import copy
    import csv
    import numpy as np
    import gpu_e5_query_lora as engine
    from unittest.mock import patch
    eight.seven.mf.ge.libs(); checks = 0
    def fails(fn, code=7):
        try: fn()
        except Exception as e: pack.need(getattr(e, "code", None) == code)
        else: raise pack.Failure(code)
    with tempfile.TemporaryDirectory(prefix="eight_replay_synthetic_") as temporary:
        root = Path(temporary); assets = root/"assets"; assets.mkdir()
        for name in LAYOUT: (assets/name).mkdir()
        lr = assets/"lora"; pool = np.arange(24, dtype=np.int32).reshape(2, 12)
        ids = {"dev": ["synthetic_a", "synthetic_b"], "test": ["synthetic_c", "synthetic_d"]}
        data = {n: pack.signature(n) for n in ("catalog.json", "train_gold.json", "test_queries.json")}
        key = {"version": 1, "config": engine.CONFIG, "code_sha256": pack.sha(ROOT/"gpu_e5_query_lora.py"),
            "plan_sha256": pack.sha(engine.PLAN_FILE), "weights_sha256": eight.e5.WEIGHTS_SHA,
            "e5_fingerprint": pack.signature("e5"), "pool_fingerprint": pack.signature("pool"),
            "seal_fingerprint": pack.signature("seal"), "products_vector_sha256": pack.signature("products")}
        best = {"step": 500, "pool_recall_at_10": .6}
        selection = {"key": key, "best": best, "accepted": True, "selection_biased_dev": True, "audit_used": False,
            "history": [{"step": 0, "pool_recall_at_10": .5105}, best]}
        (lr/"adapter_best.pt").write_bytes(b"fabricated-adapter-only")
        selection["adapter_sha256"] = pack.sha(lr/"adapter_best.pt")
        pack.immutable_json(lr/"selection.json", selection)
        cfg = engine.scoring_config(key, best)
        for split in ids:
            np.savez(lr/f"{split}_e5_lora_pool_scores.npz", pool=pool, scores=np.tile(np.arange(12), (2, 1)).astype(np.float32),
                query_ids=np.asarray(ids[split]), checkpoint_sha256=np.array(selection["adapter_sha256"]),
                scoring_config_json=np.array(json.dumps(cfg)), data_hashes_json=np.array(json.dumps(data)))
        meta = {"checkpoint_sha256": selection["adapter_sha256"], "scoring_config_json": json.dumps(cfg), "data_hashes": data}
        old_e5_cfg = {"weights_sha256": eight.e5.WEIGHTS_SHA, "prepared_fingerprint": key["e5_fingerprint"],
            "pool_fingerprint": key["pool_fingerprint"], "code_hashes": eight.e5.code_hashes()}
        extras = {n: {"checkpoint_sha256": eight.e5.WEIGHTS_SHA if n == "e5" else pack.signature(n),
            "scoring_config_json": json.dumps(old_e5_cfg if n == "e5" else {}), "data_hashes": data} for n in ("ce", "ltr", "e5")}
        base = {"provenance": {"base": {"provenance": {"extras": extras,
            "fusion": {"source_hashes": data, "pool_fingerprint": key["pool_fingerprint"]}}}}}
        records = {n: pack.file_record(lr/n) for n in LORA_FILES}
        manifest = {"files": records, "step": 500, "epoch": 1}
        state = {"version": 1, "source": {"session": "synthetic", "remote_run": "/synthetic/run"},
            "files": {n: {**v, "step": 500, "epoch": 1, "remote_verified": 1} for n, v in records.items()}}
        pack.immutable_json(lr/"checkpoint_manifest.remote.json", manifest)
        pack.immutable_json(lr/"mirror_state.json", state)
        proof = verify_lora(lr, meta, base); checks += 1
        old = (lr/"adapter_best.pt").read_bytes(); (lr/"adapter_best.pt").write_bytes(old+b"tamper")
        fails(lambda: verify_lora(lr, meta, base)); (lr/"adapter_best.pt").write_bytes(old); checks += 1
        bad_state = copy.deepcopy(state); bad_state["files"][LORA_FILES[-1]]["remote_verified"] = 0
        (lr/"mirror_state.json").write_text(json.dumps(bad_state)); fails(lambda: verify_lora(lr, meta, base))
        (lr/"mirror_state.json").write_text(json.dumps(state)); checks += 1
        wrong = {**meta, "checkpoint_sha256": pack.signature("different-model")}
        fails(lambda: verify_lora(lr, wrong, base)); checks += 1
        # Production recipe/receipt checks, followed by real frozen test math/CSV.
        fixed = {"sparse": 1., "word": 1., "category": .5, "ce": 1.5, "ltr": 1., "e5": .5, "tree": 1.}
        identity = {"weights": fixed, "recipe_fingerprint": "synthetic-seven", "recipe_sha256": pack.signature("seven"),
            "dev_recall_at_10": .7075, "provenance": {**base["provenance"], "tree": {"metadata": {"checkpoint_sha256": pack.signature("tree")}}}}
        provenance = {"seven": identity, "addition": eight.addition_identity(meta, base),
            "selection_receipt_sha256": eight.SELECTION_SHA, "probe_source_sha256": eight.PROBE_SHA,
            "code_hashes": eight.code_hashes()}
        recipe = {"version": 1, "offset": 30, "grid": list(eight.GRID), "base_weights_frozen": True,
            "weights": {**fixed, "lora": .5}, "lora_weight": .5, "dev_recall_at_10": .711,
            "accepted": True, "rejected": False, "provenance": provenance, "code_hashes": eight.code_hashes(),
            "selection_biased_dev": True, "audit_used": False, "test_tuning": False}
        recipe["fingerprint"] = eight.signature(recipe)
        dev = {"recipe_fingerprint": recipe["fingerprint"], "selection_receipt_sha256": eight.SELECTION_SHA,
            "trials": [{"weight": w, "dev_recall_at_10": v} for w, v in eight.EXPECTED],
            "best": {"weight": .5, "dev_recall_at_10": .711}, "queries": 2000, "accepted": True,
            "audit_used": False, "selection_biased_dev": True, "matches_predeclared_probe": True, "inputs": {}}
        for folder in ("fusion_nn", "fusion_seven", "fusion_eight"):
            pack.immutable_json(assets/folder/"recipe.json", recipe)
            pack.immutable_json(assets/folder/"dev_receipt.json", dev)
        (assets/"selection_receipt.json").write_text('{"fabricated":1}')
        opts = argparse.Namespace(data_dir=root/"unused_data", artifact_root=assets, out_dir=root/"output", selection_receipt=None, chunk=2)
        terms = {n: eight.seven.mf.glf.rank_term(np.tile(np.arange(12), (2, 1))) for n in (*eight.seven.TERMS, "tree", "lora")}
        def fake_inputs(a, split): return pool, ids[split], terms, provenance, {}, {}
        catalog = [{"item_id": str(i)} for i in range(24)]
        queries = [{"query_id": v} for v in ids["test"]]
        class Common:
            def submit(self, catalog, rows, top, path):
                with path.open("w", encoding="utf-8", newline="") as f:
                    w = csv.writer(f); w.writerow(["query_id"]+[f"item_id_{i}" for i in range(1, 11)])
                    for q, items in zip(rows, top): w.writerow([q["query_id"]]+[catalog[int(i)]["item_id"] for i in items])
        def fake_data(a, test=True):
            pack.need(test is True)
            return Common(), catalog, [], queries, (np.array([], int),)*3
        reference = root/"reference"; reference.mkdir()
        shutil.copyfile(assets/"fusion_eight/recipe.json", reference/"recipe.json")
        shutil.copyfile(assets/"fusion_eight/dev_receipt.json", reference/"dev_receipt.json")
        with patch.multiple(eight, NTEST=2, CATALOG=24), patch.object(eight, "load_base", return_value=(base, {}, identity)), \
             patch.object(eight, "inputs", side_effect=fake_inputs), patch.object(eight.seven.mf.ge, "common_data", side_effect=fake_data), \
             contextlib.redirect_stdout(io.StringIO()): eight.test(namespace(opts, run=reference))
        original = pack.read(reference/"prediction_receipt.json")
        shutil.copyfile(reference/"prediction_receipt.json", assets/"fusion_eight/prediction_receipt.json")
        models = original["model_sha256"]
        validate_receipts(recipe, dev, {**original, "rows": ROWS}, identity, models, data); checks += 1
        for name, value in (("csv_sha256", "0"*64), ("model_sha256", {}), ("data_hashes", {}), ("rows", 2)):
            bad = {**original, "rows": ROWS, name: value}
            fails(lambda b=bad: validate_receipts(recipe, dev, b, identity, models, data))
        checks += 1
        real_validate = validate_output
        def tiny_output(run, p, ns): return real_validate(run, p, ns, rows=2)
        retrieval = {"data_hashes": data}
        with patch(__name__+".verify_inputs", return_value=(recipe, original, retrieval, models, proof)), \
             patch(__name__+".validate_output", side_effect=tiny_output), \
             patch.multiple(eight, NTEST=2, CATALOG=24, SELECTION_SHA=pack.sha(assets/"selection_receipt.json")), \
             patch.object(eight, "validate_recipe", return_value=recipe["fingerprint"]), \
             patch.object(eight, "load_base", return_value=(base, {}, identity)), patch.object(eight, "inputs", side_effect=fake_inputs), \
             patch.object(eight.seven.mf.ge, "common_data", side_effect=fake_data), contextlib.redirect_stdout(io.StringIO()) as log:
            # Keep the fabricated dev receipt consistent with this synthetic pin.
            synthetic_dev = {**dev, "selection_receipt_sha256": eight.SELECTION_SHA}
            (assets/"fusion_eight/dev_receipt.json").write_text(json.dumps(synthetic_dev))
            synthetic_original = {**original, "selection_receipt_sha256": eight.SELECTION_SHA}
            with patch(__name__+".verify_inputs", return_value=(recipe, synthetic_original, retrieval, models, proof)):
                replay(opts)
        result = pack.read(opts.out_dir/"replay_receipt.json")
        pack.need(result["cached_scores_only"] is True and result["model_forward_recomputed"] is False
            and result["training_features_required"] is False and pack.sha(opts.out_dir/OFFICIAL) == original["csv_sha256"]
            and len(log.getvalue().strip().splitlines()) == 1); checks += 1
        fails(lambda: replay(opts), 4); checks += 1
        with patch.object(eight.seven.mf.ge, "common_data", side_effect=fake_data):
            fails(lambda: real_validate(reference, original, namespace(opts)))
        checks += 1
        # Order and model tampering go through the actual frozen NPZ loader.
        from gpu_late_fusion import load_extra
        fails(lambda: load_extra(lr/"test_e5_lora_pool_scores.npz", ids["test"][::-1], data)); checks += 1
        fails(lambda: load_extra(lr/"test_e5_lora_pool_scores.npz", ids["test"], {})); checks += 1
        # Production orchestration uses real receipt/LoRA verification; only
        # the retrieval/NN/tree IO and large dev result are fabricated providers.
        (assets/"fusion_eight/dev_receipt.json").write_text(json.dumps(dev))
        (assets/"fusion_eight/prediction_receipt.json").write_text(json.dumps({**original, "rows": ROWS}))
        retrieval = {"data_hashes": data, "fusion": base["provenance"]["base"]["provenance"]["fusion"]}
        old_models = {"tree": models["tree"], "nn": models["ltr"], "ce": models["ce"], "e5": models["e5"]}
        with patch.object(eight, "load_base", return_value=(base, {}, identity)), \
             patch.object(eight, "load_probe", return_value={}), \
             patch.object(eight.seven, "load_base", return_value=({}, {}, {}, {})), \
             patch.object(pack, "verify_retrieval", return_value=retrieval), \
             patch.object(prior, "verify_models", return_value=old_models), \
             patch.object(eight, "inputs", return_value=(np.empty((2000, 600), np.int32),
                 list(range(2000)), {}, provenance, {}, {})):
            verified = verify_inputs(opts)
        pack.need(verified[0] == recipe and verified[3] == models); checks += 1
    pack.emit(self_test_passed=1, checks=checks)
    return 0


if __name__ == "__main__": sys.exit(main())

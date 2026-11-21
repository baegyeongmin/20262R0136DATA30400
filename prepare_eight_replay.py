"""PRIVATE portable eight-source cached-replay packaging; no jobs/network.

    python prepare_eight_replay.py stage --data-dir DATA --artifact-root NEW_STAGE
    python prepare_eight_replay.py pack --artifact-root NEW_STAGE --asset-dir ASSETS
    python prepare_eight_replay.py restore --retrieval-manifest RET_JSON \
      --score-manifest EIGHT_JSON --artifact-root NEW_RESTORED
    python prepare_eight_replay.py self-test

stage ONLY after finalize_resume2 completed and published its final receipt/CSV.
Defaults name the original static output/release_assets retrieval archive and
the completed resume2 CPU/GPU/fusion outputs. All paths configurable. Original
archive is streamed/verified/extracted through prepare_nov20_replay's restore
APIs; never rebuilt. Remote CPU seal, actual CE/LoRA mirror SHA+size receipts,
frozen replay/model/loaders, both split provenances, and original final hashes
are mandatory. No fabricated prediction receipt or training feature maps.

pack writes ONLY eight_scores_models.tar.gz + immutable independent manifest;
keep existing retrieval_assets.tar.gz + manifest as the separate static asset.
Each archive strictly <2GB. restore verifies BOTH before safe allowlisted
extraction into a NEW flat portable root accepted by replay_eight_nov20.py.
No inference, search, refit, tokenization, model deserialization, public sharing,
credentials/authentication, runtime creation or network. Packages contain PRIVATE
retrieval vocabulary/models and must not be publicly shared. No URLs published.
Hashes provide integrity, not authentication; use trusted release sidecars.
Numeric stdout only. Errors2 config,3 missing,4 overwrite,7 integrity,9 size.
"""
from __future__ import annotations
import argparse
import contextlib
import os
from pathlib import Path, PurePosixPath
import shutil
import sys
import tempfile

sys.dont_write_bytecode = True
import prepare_nov20_replay as pack
import replay_eight_nov20 as replay8

ROOT = Path(__file__).resolve().parent
CPU = {"ltr": ("run.json", "prepare.json", "selection.json", "ranker.txt", "alignment.npz", "dev_scores.npz", "test_scores.npz", "prediction_receipt.json"),
       "nn": ("run.json", "selection.json", "best.pt", "normalization.npz", "dev_scores.npz", "test_scores.npz", "prediction_receipt.json")}
CPU_DEPLOYMENT={"nn/deployment_ready.json","nn/inference_attestation.json"}
LORA = (*replay8.LORA_FILES, "checkpoints/best.pt", "checkpoints/last.pt", "preflight.json")
STATIC_DIRS = {"parent600", "words3", "category"}
DYNAMIC = {f"{target}/{name}" for source,target in (("ltr","ltr312"),("nn","nn312")) for name in CPU[source]}
DYNAMIC |= {"nn312/"+name.split("/",1)[1] for name in CPU_DEPLOYMENT}
DYNAMIC |= {f"{folder}/{name}" for folder in ("fusion_nn", "fusion_seven", "fusion_eight")
            for name in ("recipe.json", "dev_receipt.json", "prediction_receipt.json")}
DYNAMIC |= {f"swc200/{name}" for name in ("dev_scores.npz", "test_scores.npz", "dev_scores.json", "test_scores.json", "checkpoint_manifest.remote.json", "mirror_state.json")}
DYNAMIC |= {"e5/dev_scores.npz", "e5/test_scores.npz", "selection_receipt.json"}
DYNAMIC |= {"lora/"+n for n in (*LORA, "checkpoint_manifest.remote.json", "mirror_state.json")}
DYNAMIC |= {"evidence/"+n for n in ("cpu_exports.json", "completed.json", "final_receipt.json", "retrieval_assets.manifest.json")}
REQUIRED = DYNAMIC - {"fusion_nn/prediction_receipt.json","nn312/deployment_ready.json","nn312/inference_attestation.json"}
STAGE_MANIFEST = "eight_stage.manifest.json"


@contextlib.contextmanager
def archive_api():
    """Reuse frozen pack/restore mechanics with a PRIVATE exact eight allowlist."""
    previous = pack.SCORES, pack.ASSETS
    pack.SCORES = DYNAMIC
    pack.ASSETS = {**pack.ASSETS, "scores": "eight_scores_models"}
    try: yield
    finally: pack.SCORES, pack.ASSETS = previous


def tools():
    return {**pack.tools(), "prepare_eight_replay.py": pack.sha(Path(__file__)),
        "replay_eight_nov20.py": pack.sha(ROOT/"replay_eight_nov20.py"),
        "replay_seven_nov20.py": pack.sha(ROOT/"replay_seven_nov20.py")}


def copy_checked(source, dest, expected=None):
    source = pack.clean(source); before = pack.file_record(source)
    if expected is not None: pack.need(before == {n: expected[n] for n in ("sha256", "size")})
    dest.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as src, dest.open("xb") as dst: shutil.copyfileobj(src, dst, 4<<20)
    pack.verify_file(dest, before); pack.verify_file(source, before)


def mirror_files(directory, names):
    manifest = pack.read(directory/"checkpoint_manifest.remote.json")
    state = pack.read(directory/"mirror_state.json")
    records = {}
    for name in names:
        expected, saved = manifest["files"][name], state["files"][name]
        pack.need(saved["remote_verified"] == 1 and saved["sha256"] == expected["sha256"] and saved["size"] == expected["size"])
        pack.verify_file(directory/name, expected); records[name] = expected
    return records


def cpu_files(args, exports):
    expected = {f"{key}/{name}" for key in CPU for name in CPU[key]}
    keys=set(exports["files"])
    pack.need(expected <= keys <= expected|CPU_DEPLOYMENT and len(expected)==15)
    pack.need(replay8.eight.sha_value(exports["cpu_runtime_sha256"]))
    if keys-expected:
        pack.need(keys-expected == CPU_DEPLOYMENT and exports["training_array_bytes_verified"] is False
            and exports["model_forward_probe_rows"]==64 and exports["score_max_abs_diff"]==0
            and exports["deployment_ready_sha256"]==exports["files"]["nn/deployment_ready.json"]["sha256"]
            and exports["nn_inference_attestation_sha256"]==exports["files"]["nn/inference_attestation.json"]["sha256"])
    else:pack.need(replay8.eight.sha_value(exports["training_ready_sha256"]))
    result = {}
    for key, names in CPU.items():
        for name in names:
            record = exports["files"][key+"/"+name]
            remote = PurePosixPath(record["remote"])
            run = "ltr_rebuild_v1" if key == "ltr" else "neural_rerank_v1"
            pack.need(remote.is_absolute() and ".." not in remote.parts and str(remote).endswith("/runs/"+run+"/"+name))
            path = pack.clean(args.cpu_dir/key/name); pack.verify_file(path, record)
            result[("ltr312" if key == "ltr" else "nn312")+"/"+name] = path
    for name in keys-expected:
        record=exports["files"][name];path=pack.clean(args.cpu_dir/name)
        pack.verify_file(path,record);result["nn312/"+name.split("/",1)[1]]=path
    if keys-expected:
        ready=pack.read(args.cpu_dir/"nn/deployment_ready.json")
        attested=pack.read(args.cpu_dir/"nn/inference_attestation.json")
        pack.need(ready["model_forward_probe_rows"]==64 and ready["score_max_abs_diff"]==0
            and ready["training_array_bytes_verified"] is False and ready["refit"] is False
            and attested["model_forward_on_test_features"] is True
            and attested["training_array_bytes_verified"] is False and attested["normalization_refitted"] is False)
    return result


def collect(args):
    completed = pack.read(args.completed)
    final = pack.read(args.final_dir/"receipt.json")
    exports = pack.read(args.cpu_manifest)
    recipe = pack.read(args.eight_fusion_run/"recipe.json")
    prediction = pack.read(args.eight_fusion_run/"prediction_receipt.json")
    pack.need(completed["rows"] == final["rows"] == prediction["rows"] == 19858
        and completed["csv_sha256"] == final["csv_sha256"] == prediction["csv_sha256"]
        and final["items_per_row"] == 10 and final["dev_recall_at_10"] == recipe["dev_recall_at_10"] == .711
        and final["selection_biased_dev"] is True and final["kaggle_measured"] is False
        and final["gold_used"] is False and final["audit_used"] is False
        and final["recipe_fingerprint"] == recipe["fingerprint"]
        and final["recipe_sha256"] == pack.sha(args.eight_fusion_run/"recipe.json")
        and final["prediction_receipt_sha256"] == pack.sha(args.eight_fusion_run/"prediction_receipt.json")
        and final["cpu_exports"] == exports
        and pack.sha(args.final_dir/"2025320605_final.csv") == final["csv_sha256"])
    files = cpu_files(args, exports)
    for directory, source in (("fusion_nn", args.nn_fusion_run), ("fusion_seven", args.seven_fusion_run), ("fusion_eight", args.eight_fusion_run)):
        for name in ("recipe.json", "dev_receipt.json", "prediction_receipt.json"):
            path = pack.clean(source/name)
            if directory == "fusion_nn" and name == "prediction_receipt.json" and not path.exists(): continue
            pack.need(path.is_file(), 3); files[directory+"/"+name] = path
    ce = mirror_files(args.ce_dir, ("dev_scores.npz", "test_scores.npz"))
    for split, count in (("dev", 2000), ("test", 19858)):
        report = pack.read(args.ce_dir/f"{split}_scores.json")
        pack.need(report["queries"] == count and report["export_sha256"] == ce[f"{split}_scores.npz"]["sha256"])
        for suffix in ("npz", "json"): files[f"swc200/{split}_scores.{suffix}"] = pack.clean(args.ce_dir/f"{split}_scores.{suffix}")
    for name in ("checkpoint_manifest.remote.json", "mirror_state.json"):
        files["swc200/"+name] = pack.clean(args.ce_dir/name)
    mirror_files(args.lora_dir, LORA)
    for name in (*LORA, "checkpoint_manifest.remote.json", "mirror_state.json"): files["lora/"+name] = pack.clean(args.lora_dir/name)
    files.update({"e5/dev_scores.npz": args.e5_dev, "e5/test_scores.npz": args.e5_test,
        "selection_receipt.json": args.selection_receipt, "evidence/cpu_exports.json": args.cpu_manifest,
        "evidence/completed.json": args.completed, "evidence/final_receipt.json": args.final_dir/"receipt.json",
        "evidence/retrieval_assets.manifest.json": args.retrieval_manifest})
    pack.need(REQUIRED <= files.keys() <= DYNAMIC)
    return files


def verify_models_scores(root, data_dir, ret, csv_path):
    import numpy as np
    args = argparse.Namespace(data_dir=data_dir, artifact_root=root, out_dir=root/"unused_replay_output", selection_receipt=None, chunk=64)
    with pack.category_paths(), contextlib.redirect_stdout(__import__("io").StringIO()):
        recipe, prediction, retrieval, models, _ = replay8.verify_inputs(args)
        ns = replay8.namespace(args, split="test")
        pool, ids, terms, provenance, receipt, _ = replay8.eight.inputs(ns, "test")
        pack.need(provenance == recipe["provenance"] and receipt == prediction["inputs"]
            and len(ids) == 19858 and pool.shape == (19858, 600))
        with np.load(root/"words3/alignment.npz", allow_pickle=False) as saved:
            catalog_ids = saved["catalog_item_ids"].tolist()
        pack.need(len(catalog_ids) == 50000 and pack.sha(csv_path) == prediction["csv_sha256"])
        replay8.eight.seven.validate_csv(csv_path, [{"item_id": str(v)} for v in catalog_ids],
            [{"query_id": str(v)} for v in ids])
        del pool, ids, terms
        # The completed seven-source receipt is independent evidence of the same
        # original tree/NN/CE/E5 test inputs, not a new tuning decision.
        _, _, _, six_identity = replay8.eight.seven.load_base(ns)
        seven = pack.read(root/"fusion_seven/recipe.json")
        seven_dev, seven_pred = (pack.read(root/"fusion_seven"/n) for n in ("dev_receipt.json", "prediction_receipt.json"))
        replay8.prior.validate_selection(seven, seven_dev, seven_pred, six_identity)
        pack.need(seven_pred["inputs"] == prediction["inputs"]["seven"])
    pack.need(all(retrieval[n] == ret["context"][n] for n in retrieval)
        and ret["context"]["tool_source_hashes"] == pack.tools())
    pack.check_sources([ret["context"]["original_source_hashes"], replay8.eight.code_hashes()])
    optional = root/"fusion_nn/prediction_receipt.json"
    if optional.exists():
        six = pack.read(root/"fusion_nn/recipe.json"); proof = pack.read(optional)
        pack.need(proof["recipe_fingerprint"] == six["fingerprint"] and proof["provenance"] == six["provenance"]
            and proof["weights"] == six["weights"] and proof["rows"] == 19858
            and proof["gold_used"] is False and proof["audit_used"] is False and proof["test_tuning"] is False)
    ce_meta = recipe["provenance"]["seven"]["provenance"]["base"]["provenance"]["extras"]["ce"]
    for split in ("dev", "test"):
        pack.need(pack.read(root/"swc200"/f"{split}_scores.json")["checkpoint_sha256"] == ce_meta["checkpoint_sha256"])
    return {"recipe_fingerprint": recipe["fingerprint"], "final_csv_sha256": prediction["csv_sha256"],
        "model_sha256": models, "data_hashes": retrieval["data_hashes"]}


def stage(args):
    target = pack.clean(args.artifact_root); pack.need(not target.exists(), 4)
    sources = (args.cpu_dir, args.final_dir, args.ce_dir, args.lora_dir, args.nn_fusion_run,
        args.seven_fusion_run, args.eight_fusion_run, args.data_dir, args.retrieval_manifest.parent)
    for source in sources:
        pack.need(target != source and source not in target.parents and target not in source.parents, 2)
    ret = pack.validate_asset(args.retrieval_manifest)
    pack.need(ret["kind"] == "retrieval")
    files = collect(args)  # Fail before extraction if finalizer/receipts are incomplete.
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="eight_stage_", dir=target.parent) as temporary:
        folder = Path(temporary)/"portable"; folder.mkdir()
        pack.extract_verified(args.retrieval_manifest, ret, folder)
        for name, source in sorted(files.items()):
            pack.relative(name); pack.need(name in DYNAMIC)
            copy_checked(source, folder/name)
        verified = verify_models_scores(folder, args.data_dir, ret, args.final_dir/"2025320605_final.csv")
        all_files = {**ret["files"], **{name: pack.file_record(folder/name) for name in files}}
        context = {**verified, "retrieval_manifest_fingerprint": ret["fingerprint"],
            "retrieval_archive": ret["archive"], "retrieval_manifest_sha256": pack.sha(args.retrieval_manifest),
            "fusion": ret["context"]["fusion"], "tool_source_hashes": pack.tools(), "package_tools": tools(),
            "original_source_hashes": {**ret["context"]["original_source_hashes"], **replay8.eight.code_hashes()},
            "cached_scores_only": True, "training_features_included": False, "publication": "private_not_published"}
        value = {"version": 1, "kind": "eight_replay_stage", "files": all_files,
            "context": context, "code_commit": pack.code_commit(args.code_commit)}
        value["fingerprint"] = pack.signature(value)
        pack.immutable_json(folder/STAGE_MANIFEST, value)
        verify_stage(folder)
        pack.need(not target.exists(), 4); os.rename(folder, target)
    pack.emit(staged=1, files=len(all_files), cached_scores_only=1)


def verify_stage(root):
    root = pack.clean(root); value = pack.read(root/STAGE_MANIFEST)
    unsigned = dict(value); fp = unsigned.pop("fingerprint", None)
    pack.need(pack.signature(unsigned) == fp and value["version"] == 1 and value["kind"] == "eight_replay_stage"
        and value["context"]["package_tools"] == tools() and value["context"]["cached_scores_only"] is True
        and value["context"]["training_features_included"] is False)
    actual = set()
    for path in root.rglob("*"):
        pack.clean(path)
        if path.is_file(): actual.add(path.relative_to(root).as_posix())
    extras = {STAGE_MANIFEST} | ({"restore_receipt.json"} if (root/"restore_receipt.json").exists() else set())
    pack.need(actual == set(value["files"]) | extras and REQUIRED <= value["files"].keys())
    for name, record in value["files"].items():
        first = pack.relative(name).parts[0]
        if first in STATIC_DIRS: pack.allowed("retrieval", name)
        else: pack.need(name in DYNAMIC)
        pack.verify_file(root/name, record)
    return value


def pack_scores(args):
    pack.need(args.asset_dir != args.artifact_root and args.artifact_root not in args.asset_dir.parents
        and args.asset_dir not in args.artifact_root.parents, 2)
    value = verify_stage(args.artifact_root)
    ret = pack.validate_asset(args.retrieval_manifest)
    pack.need(ret["fingerprint"] == value["context"]["retrieval_manifest_fingerprint"]
        and ret["archive"] == value["context"]["retrieval_archive"]
        and pack.sha(args.retrieval_manifest) == value["context"]["retrieval_manifest_sha256"])
    for name, record in ret["files"].items(): pack.need(value["files"][name] == record)
    files = {name: args.artifact_root/name for name in value["files"] if name in DYNAMIC}
    with archive_api():
        dynamic = pack.write_asset(args.asset_dir, "scores", files,
            {**value["context"], "stage_manifest": value}, value["code_commit"])
        pack.pair(ret, dynamic)
    pack.emit(eight_packed=1, files=len(files), dynamic_bytes=dynamic["archive"]["size"], static_bytes=ret["archive"]["size"])


def restore(args):
    target = pack.clean(args.artifact_root); pack.need(not target.exists(), 4)
    with archive_api():
        ret, dynamic = (pack.validate_asset(p) for p in (args.retrieval_manifest, args.score_manifest))
        pack.pair(ret, dynamic)
        value = dynamic["context"]["stage_manifest"]
        pack.need(value["files"] == {**ret["files"], **dynamic["files"]}
            and value["context"]["retrieval_archive"] == ret["archive"])
        for source in (args.retrieval_manifest.parent, args.score_manifest.parent):
            pack.need(target != source and source not in target.parents and target not in source.parents, 2)
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="eight_restore_", dir=target.parent) as temporary:
            folder = Path(temporary)/"portable"; folder.mkdir()
            pack.extract_verified(args.retrieval_manifest, ret, folder)
            pack.extract_verified(args.score_manifest, dynamic, folder)
            pack.immutable_json(folder/STAGE_MANIFEST, value)
            pack.immutable_json(folder/"restore_receipt.json", {"version": 1,
                "retrieval_manifest": ret["fingerprint"], "score_manifest": dynamic["fingerprint"],
                "retrieval_tar_sha256": ret["archive"]["sha256"], "score_tar_sha256": dynamic["archive"]["sha256"],
                "stage_manifest_fingerprint": value["fingerprint"], "cached_scores_only": True})
            verify_stage(folder)
            pack.need(not target.exists(), 4); os.rename(folder, target)
    pack.emit(restored=1, files=len(value["files"]), cached_scores_only=1)


def parser_for():
    p = replay8.eight.seven.mf.ge.NumericParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True, parser_class=replay8.eight.seven.mf.ge.NumericParser)
    ret = ROOT/"output/release_assets/retrieval_assets.manifest.json"
    s = sub.add_parser("stage"); s.set_defaults(func=stage)
    s.add_argument("--data-dir", type=Path, required=True); s.add_argument("--artifact-root", type=Path, required=True)
    defaults = {"retrieval-manifest": ret, "cpu-dir": ROOT/"output/finalize_resume2/cpu",
        "cpu-manifest": ROOT/"output/finalize_resume2/cpu_exports.json", "completed": ROOT/"output/finalize_resume2/completed.json",
        "final-dir": ROOT/"output/nov20_final_resume2", "nn-fusion-run": ROOT/"gpu_runs/multi_ce200_nn_e5_pipeline_v1",
        "seven-fusion-run": ROOT/"gpu_runs/seven_nn_original_tree_v1", "eight-fusion-run": ROOT/"gpu_runs/eight_lora_resume2_v1",
        "ce-dir": ROOT/"output/swc200_resume2_backup", "lora-dir": ROOT/"output/e5_query_lora_resume2_backup",
        "e5-dev": ROOT/"output/gpu_colab/e5_dev_pool_scores.npz", "e5-test": ROOT/"output/gpu_colab/e5_test_pool_scores.npz",
        "selection-receipt": ROOT/"output/experiments/e5_lora_addition_dev.json"}
    for name, default in defaults.items(): s.add_argument("--"+name, type=Path, default=default)
    s.add_argument("--code-commit")
    s = sub.add_parser("pack"); s.set_defaults(func=pack_scores)
    s.add_argument("--artifact-root", type=Path, required=True); s.add_argument("--asset-dir", type=Path, required=True)
    s.add_argument("--retrieval-manifest", type=Path, default=ret)
    s = sub.add_parser("restore"); s.set_defaults(func=restore)
    for name in ("retrieval-manifest", "score-manifest", "artifact-root"): s.add_argument("--"+name, type=Path, required=True)
    sub.add_parser("self-test").set_defaults(func=lambda a:self_test())
    return p


def main(argv=None):
    try:
        args = parser_for().parse_args(argv)
        for name, value in vars(args).items():
            if isinstance(value, Path): setattr(args, name, pack.clean(value))
        args.func(args); return 0
    except KeyboardInterrupt: pack.emit(interrupted=1); return 130
    except Exception as e:
        code = getattr(e, "code", 1); pack.emit(error_code=code); return code


def self_test():
    import copy
    import json
    from unittest.mock import patch
    checks = 0
    def fails(fn, code=7):
        try: fn()
        except Exception as e: pack.need(getattr(e, "code", None) == code)
        else: raise pack.Failure(code)
    with tempfile.TemporaryDirectory(prefix="eight_pack_synthetic_") as temporary:
        root = Path(temporary); assets = root/"assets"; source = root/"source"; source.mkdir()
        static = source/"pool.json"; static.write_text('{"synthetic":1}')
        context = {"data_hashes": {"synthetic": "1"}, "fusion": {"synthetic": 1}, "tool_source_hashes": pack.tools()}
        ret = pack.write_asset(assets, "retrieval", {"parent600/pool.json": static}, context, "0"*40)
        ret_path = assets/"retrieval_assets.manifest.json"
        stage_dir = root/"stage"; stage_dir.mkdir()
        pack.extract_verified(ret_path, ret, stage_dir)
        dynamic_names = set(REQUIRED)
        for name in dynamic_names:
            path = stage_dir/name; path.parent.mkdir(parents=True, exist_ok=True); path.write_text('{"synthetic":1}')
        all_files = {**ret["files"], **{n: pack.file_record(stage_dir/n) for n in dynamic_names}}
        value = {"version": 1, "kind": "eight_replay_stage", "files": all_files, "code_commit": "0"*40,
            "context": {**context, "package_tools": tools(), "cached_scores_only": True, "training_features_included": False,
                "retrieval_manifest_fingerprint": ret["fingerprint"], "retrieval_archive": ret["archive"],
                "retrieval_manifest_sha256": pack.sha(ret_path)}}
        value["fingerprint"] = pack.signature(value); pack.immutable_json(stage_dir/STAGE_MANIFEST, value)
        verify_stage(stage_dir); checks += 1
        opts = argparse.Namespace(artifact_root=stage_dir, retrieval_manifest=ret_path, asset_dir=assets)
        with contextlib.redirect_stdout(__import__("io").StringIO()): pack_scores(opts)
        dynamic_path = assets/"eight_scores_models.manifest.json"
        with archive_api():
            dynamic = pack.validate_asset(dynamic_path)
            pack.need(set(dynamic["files"]) == dynamic_names and not any(n.startswith("parent600/") for n in dynamic["files"]))
        checks += 1
        opts = argparse.Namespace(artifact_root=root/"restored", retrieval_manifest=ret_path, score_manifest=dynamic_path)
        with contextlib.redirect_stdout(__import__("io").StringIO()): restore(opts)
        restored = verify_stage(opts.artifact_root); pack.need(restored == value); checks += 1
        fails(lambda: restore(opts), 4); checks += 1
        file = stage_dir/"selection_receipt.json"; saved = file.read_bytes(); file.write_bytes(saved+b"tamper")
        fails(lambda: verify_stage(stage_dir)); file.write_bytes(saved); checks += 1
        forbidden = stage_dir/"features_fit.npy"; forbidden.write_bytes(b"forbidden")
        fails(lambda: verify_stage(stage_dir)); forbidden.unlink(); checks += 1
        with archive_api():
            for name in ("../escape", "/absolute", "lora/../../escape", "test_queries.json", "ltr312/features_test.npy"):
                fails(lambda n=name: pack.allowed("scores", n))
        checks += 1
        # Whitelisted CPU seal must cover EXACT15 files and the actual bytes.
        cpu_dir = root/"cpu"; records = {}
        for key in CPU:
            for name in CPU[key]:
                path = cpu_dir/key/name; path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(b"synthetic")
                run = "ltr_rebuild_v1" if key == "ltr" else "neural_rerank_v1"
                records[key+"/"+name] = {**pack.file_record(path), "remote": "/synthetic/runs/"+run+"/"+name}
        exports = {"files": records, "cpu_runtime_sha256": pack.signature("runtime"), "training_ready_sha256": pack.signature("ready")}
        cp = argparse.Namespace(cpu_dir=cpu_dir); pack.need(len(cpu_files(cp, exports)) == 15); checks += 1
        bad = copy.deepcopy(exports); bad["files"].pop("nn/best.pt")
        fails(lambda: cpu_files(cp, bad)); checks += 1
        (cpu_dir/"nn/best.pt").write_bytes(b"tamper"); fails(lambda: cpu_files(cp, exports)); checks += 1
        (cpu_dir/"nn/best.pt").write_bytes(b"synthetic")
        ready={"model_forward_probe_rows":64,"score_max_abs_diff":0,
            "training_array_bytes_verified":False,"refit":False}
        attested={"model_forward_on_test_features":True,"training_array_bytes_verified":False,
            "normalization_refitted":False}
        deployed=copy.deepcopy(exports)
        for name,value in (("deployment_ready.json",ready),("inference_attestation.json",attested)):
            path=cpu_dir/"nn"/name;pack.immutable_json(path,value)
            deployed["files"]["nn/"+name]={**pack.file_record(path),
                "remote":"/synthetic/runs/neural_rerank_v1/"+name}
        deployed.update(training_array_bytes_verified=False,model_forward_probe_rows=64,score_max_abs_diff=0,
            deployment_ready_sha256=deployed["files"]["nn/deployment_ready.json"]["sha256"],
            nn_inference_attestation_sha256=deployed["files"]["nn/inference_attestation.json"]["sha256"])
        deployed.pop("training_ready_sha256")
        pack.need(len(cpu_files(cp,deployed))==17);checks+=1
        bad=copy.deepcopy(deployed);bad["files"].pop("nn/inference_attestation.json")
        fails(lambda:cpu_files(cp,bad));checks+=1
        bad=copy.deepcopy(deployed);bad["training_array_bytes_verified"]=True
        fails(lambda:cpu_files(cp,bad));checks+=1
        bad=copy.deepcopy(deployed);bad["score_max_abs_diff"]=.01
        fails(lambda:cpu_files(cp,bad));checks+=1
        # Remote verification state is independent of an observed manifest.
        mirror = root/"mirror"; mirror.mkdir(); (mirror/"adapter_best.pt").write_bytes(b"synthetic")
        record = pack.file_record(mirror/"adapter_best.pt")
        pack.immutable_json(mirror/"checkpoint_manifest.remote.json", {"files": {"adapter_best.pt": record}})
        pack.immutable_json(mirror/"mirror_state.json", {"files": {"adapter_best.pt": {**record, "remote_verified": 0}}})
        fails(lambda: mirror_files(mirror, ("adapter_best.pt",))); checks += 1
        (mirror/"mirror_state.json").write_text(json.dumps({"files": {"adapter_best.pt": {**record, "remote_verified": 1}}}))
        mirror_files(mirror, ("adapter_best.pt",)); checks += 1
        original = pack.SCORES
        try:
            with archive_api(): raise pack.Failure(7)
        except pack.Failure: pass
        pack.need(pack.SCORES is original); checks += 1
    pack.emit(self_test_passed=1, checks=checks)


if __name__ == "__main__": sys.exit(main())

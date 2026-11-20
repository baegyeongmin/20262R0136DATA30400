"""Host packer + uploader for CE-scoring recovery on the NEW T4 final-gpu-resume2-20261120.

    python prepare_gpu_resume2.py self-test
    python prepare_gpu_resume2.py pack            # verify inputs, write output/gpu_resume2_20261120
    python prepare_gpu_resume2.py upload          # sequential uploads via colab_transport (new session)
    then on the runtime: colab_transport.py --session final-gpu-resume2-20261120 exec -f colab_restore_resume2.py

pack verifies, never trusting file names:
  * output/gpu_colab/final_gpu_input.zip (sha recorded; its inner bundle_manifest is checked remotely);
  * the 11 ORIGINAL initial_replay parts in output/gpu_recovery_20261120 against gpu_recovery.json
    (reused in place, never repacked; only the initial archive's parts);
  * output/pretrained_ce_v1_backup/checkpoints/epoch1_selected.pt == the recovery best sha
    (0b128791...) and the ORIGINAL output/pretrained_ce_v1_recovery_backup/selection.json, whose
    checkpoint_sha256 must equal it;
  * output/gpu_colab/swc200_stage.tar.gz against swc200_stage.json;
  * score progress in output/swc200_score_backup: every dev/test bundle (and dev_scores.npz/json)
    must be listed in mirror_state.json with remote_verified == 1 and matching size/sha; test bundles
    must be contiguous from 000 (gaps stop the pack); packed uncompressed into <= 90 MB tar packs;
  * sources: every git-tracked *.py and *_PLAN.json -> source_resume2.tar.gz (per-file sha).
Writes resume2.json (every upload's local path, remote name, size, sha256 and the expected CE
fingerprint/best epoch/pool fingerprint). Refuses to overwrite an existing output directory.
upload re-hashes each file before sending it to /content/<remote_name>. No dataset is read; only
receipts and archives are hashed. Numeric stdout only. Codes: 1 unexpected, 3 missing, 4 overwrite,
7 hash/receipt mismatch.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile

import colab_restore_resume2 as restore

ROOT = Path(__file__).resolve().parent
SESSION = "final-gpu-resume2-20261120"
BEST_SHA = "0b1287915f697025b546b3aed2a566ab4fe57c6fd58aee9b3517d71e93efe2c8"
PACK_LIMIT = 90 * 1024 * 1024
require, emit, sha256 = restore.require, restore.emit, restore.sha256


def paths(root):
    out = root / "output"
    return {"zip": out / "gpu_colab" / "final_gpu_input.zip", "recovery": out / "gpu_recovery_20261120",
            "best": out / "pretrained_ce_v1_backup" / "checkpoints" / "epoch1_selected.pt",
            "selection": out / "pretrained_ce_v1_recovery_backup" / "selection.json",
            "swc200": out / "gpu_colab" / "swc200_stage.tar.gz", "swc200_receipt": out / "gpu_colab" / "swc200_stage.json",
            "progress": out / "swc200_score_backup",
            "pool": root / "gpu_runs" / "postrank_swc200_nov20_v1" / "pool.json",
            "out": out / "gpu_resume2_20261120"}


def record(path, remote_name, kind):
    require(path.is_file(), 3)
    return {"local": str(path), "remote_name": remote_name, "size": path.stat().st_size, "sha256": sha256(path),
            "kind": kind}


def tracked_sources(root):
    names = subprocess.run(["git", "ls-files", "*.py", "*_PLAN.json"], cwd=root, capture_output=True, text=True,
                           check=True).stdout.split()
    return [n for n in names if "/" not in n]


def write_tar(path, members):
    tmp = path.with_name(path.name + ".tmp")
    with tarfile.open(tmp, "w") as out:
        for name, source in members:
            out.add(source, arcname=name, recursive=False)
    os.replace(tmp, path)


def pack(root, sources=None):
    p = paths(root)
    out = p["out"]
    require(not out.exists() or not any(out.iterdir()), 4)
    out.mkdir(parents=True, exist_ok=True)
    uploads = []
    zip_entry = record(p["zip"], "final_gpu_input.zip", "input_zip")
    uploads.append(zip_entry)
    recovery = json.loads((p["recovery"] / "gpu_recovery.json").read_text(encoding="utf-8"))
    initial = recovery["files"]["initial_replay.tar.gz"]
    for part in initial["parts"]:
        entry = record(p["recovery"] / part["name"], part["name"], "initial_part")
        require(entry["size"] == part["size"] and entry["sha256"] == part["sha256"], 7)
        uploads.append(entry)
    best = record(p["best"], "ce_best_epoch1.pt", "best_checkpoint")
    require(best["sha256"] == BEST_SHA == recovery["files"]["checkpoints/best.pt"]["sha256"], 7)
    selection = record(p["selection"], "ce_selection.json", "selection")
    chosen = json.loads(p["selection"].read_text(encoding="utf-8"))
    require(chosen["checkpoint_sha256"] == BEST_SHA, 7)
    uploads += [best, selection]
    swc = record(p["swc200"], "swc200_stage.tar.gz", "swc200_stage")
    expected = json.loads(p["swc200_receipt"].read_text(encoding="utf-8"))
    require(swc["sha256"] == expected["sha256"] and swc["size"] == expected["size"], 7)
    uploads.append(swc)
    mirror = json.loads((p["progress"] / "mirror_state.json").read_text(encoding="utf-8"))["files"]
    bundles, exports = {}, {}
    for name, entry in sorted(mirror.items()):
        is_bundle = restore.BUNDLE.fullmatch(name)
        if not (is_bundle or name in ("dev_scores.npz", "dev_scores.json")):
            continue
        local = p["progress"] / name
        if entry.get("remote_verified") != 1 or not local.is_file():
            continue
        actual = {"size": local.stat().st_size, "sha256": sha256(local)}
        require(actual == {"size": entry["size"], "sha256": entry["sha256"]}, 7)
        (bundles if is_bundle else exports)[name] = actual
    for split in ("dev", "test"):
        indices = sorted(int(restore.BUNDLE.fullmatch(n).group(2)) for n in bundles if n.startswith(split + "_"))
        require(indices == list(range(len(indices))), 7)  # contiguous from 000
    packs, current, size = [], [], 0
    for name in sorted(bundles) + sorted(exports):
        file_size = (p["progress"] / name).stat().st_size
        if current and size + file_size > PACK_LIMIT:
            packs.append(current)
            current, size = [], 0
        current.append(name)
        size += file_size
    if current:
        packs.append(current)
    pack_entries = []
    for i, names in enumerate(packs):
        target = out / f"score_progress_{i:02d}.tar"
        write_tar(target, [(n, p["progress"] / n) for n in names])
        pack_entries.append(record(target, target.name, "score_progress"))
    uploads += pack_entries
    names = tracked_sources(root) if sources is None else sources
    source_files = {n: sha256(root / n) for n in names}
    # Local preflight: the remote restore never overwrites, so a tracked source that differs from the
    # copy already inside the input zip or the swc200 stage would stop it after a long upload.
    import zipfile
    staged = {}
    with zipfile.ZipFile(p["zip"]) as bundle:
        for info in bundle.infolist():
            if info.filename.startswith("source/") and not info.is_dir() and info.filename.count("/") == 1:
                staged[info.filename[7:]] = restore.sha_bytes(bundle.read(info))  # sources only, never data/
    with tarfile.open(p["swc200"]) as bundle:
        for member in bundle.getmembers():
            if member.isfile() and member.name.startswith("source/") and member.name.count("/") == 1:
                sha = restore.sha_bytes(bundle.extractfile(member).read())
                require(staged.setdefault(member.name[7:], sha) == sha, 7)
    require(not [n for n in source_files if n in staged and staged[n] != source_files[n]], 7)
    source_tar = out / "source_resume2.tar.gz"
    tmp = source_tar.with_name(source_tar.name + ".tmp")
    with tarfile.open(tmp, "w:gz", compresslevel=6) as bundle:
        for n in names:
            bundle.add(root / n, arcname="source/" + n, recursive=False)
    os.replace(tmp, source_tar)
    source_entry = {**record(source_tar, source_tar.name, "sources"), "files": source_files}
    uploads.append(source_entry)
    pool = json.loads(p["pool"].read_text(encoding="utf-8"))
    test_bundles = sum(n.startswith("test_") for n in bundles)
    manifest = {"version": 1, "session": SESSION, "base": str(restore.BASE), "uploads": uploads,
                "zip": zip_entry, "initial_replay": {**initial, "parts": initial["parts"]},
                "best": best, "selection": selection, "swc200_stage": swc, "sources": source_entry,
                "progress": {"packs": pack_entries, "bundles": bundles, "exports": exports,
                             "test_bundles": test_bundles, "test_rows": min(19858, test_bundles * restore.GROUP)},
                "expected": {"best_epoch": chosen["best_epoch"], "ce_fingerprint": chosen["fingerprint"],
                             "pool_fingerprint": pool["fingerprint"]},
                "packer_sha256": sha256(Path(__file__)), "restore_sha256": sha256(Path(restore.__file__))}
    target = out / "resume2.json"
    target.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    emit(resume2_packed=1, uploads=len(uploads) + 1, test_bundles=test_bundles,
         dev_bundles=sum(n.startswith("dev_") for n in bundles), packs=len(pack_entries), sources=len(names))
    return manifest


def upload(root):
    out = paths(root)["out"]
    manifest = json.loads((out / "resume2.json").read_text(encoding="utf-8"))
    entries = manifest["uploads"] + [{"local": str(out / "resume2.json"), "remote_name": "resume2.json"},
                                     {"local": str(ROOT / "colab_restore_resume2.py"),
                                      "remote_name": "colab_restore_resume2.py"}]
    for index, entry in enumerate(entries, 1):
        local = Path(entry["local"])
        if "sha256" in entry:
            require(local.stat().st_size == entry["size"] and sha256(local) == entry["sha256"], 7)
        result = subprocess.run([sys.executable, str(ROOT / "colab_transport.py"), "--session", SESSION, "upload",
                                 str(local), "/content/" + entry["remote_name"]], cwd=ROOT,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        require(result.returncode == 0, 1)
        emit(resume2_uploaded=index, total=len(entries))


def self_test():
    """Fabricated tree: pack verification, then the real restore with installs/model checks off."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temporary:
        root = Path(temporary) / "project"
        p = paths(root)
        for key in ("recovery", "progress"):
            p[key].mkdir(parents=True)
        p["zip"].parent.mkdir(parents=True)
        import zipfile
        with zipfile.ZipFile(p["zip"], "w") as z:
            z.writestr("source/common.py", "x = 1\n")
            z.writestr("data/catalog.json", "[]")
            z.writestr("bundle_manifest.json", json.dumps({"sha256": {"source/common.py": restore.sha_bytes(b"x = 1\n"),
                                                                      "data/catalog.json": restore.sha_bytes(b"[]")}}))
        replay = io.BytesIO()
        with tarfile.open(fileobj=replay, mode="w:gz") as out:
            for name, data in (("runs/pretrained_ce_v1/prepared.json", b"{}"), ("source/common.py", b"x = 1\n")):
                info = tarfile.TarInfo(name)
                info.size = len(data)
                out.addfile(info, io.BytesIO(data))
        whole = replay.getvalue()
        step = len(whole) // 3 + 1
        parts = []
        for i in range(3):
            chunk = whole[i * step:(i + 1) * step]
            (p["recovery"] / f"recover_initial.part{i:03d}").write_bytes(chunk)
            parts.append({"name": f"recover_initial.part{i:03d}", "size": len(chunk), "sha256": restore.sha_bytes(chunk)})
        global BEST_SHA
        saved_best = BEST_SHA
        p["best"].parent.mkdir(parents=True)
        p["best"].write_bytes(b"best-weights")
        BEST_SHA = sha256(p["best"])
        try:
            (p["recovery"] / "gpu_recovery.json").write_text(json.dumps({"files": {
                "initial_replay.tar.gz": {"sha256": restore.sha_bytes(whole), "size": len(whole), "parts": parts},
                "checkpoints/best.pt": {"sha256": BEST_SHA, "size": 12, "parts": []}}}))
            p["selection"].parent.mkdir(parents=True)
            p["selection"].write_text(json.dumps({"checkpoint_sha256": BEST_SHA, "best_epoch": 1, "fingerprint": "F"}))
            stage = io.BytesIO()
            with tarfile.open(fileobj=stage, mode="w:gz") as out:
                info = tarfile.TarInfo("runs/postrank_swc200_nov20_v1/pool.json")
                info.size = 2
                out.addfile(info, io.BytesIO(b"{}"))
            p["swc200"].write_bytes(stage.getvalue())
            p["swc200_receipt"].write_text(json.dumps({"sha256": sha256(p["swc200"]), "size": p["swc200"].stat().st_size}))
            mirror = {}
            for name, split, start in (("dev_000.tar.gz", "dev", 0), ("test_000.tar.gz", "test", 0),
                                       ("test_001.tar.gz", "test", 512), ("test_003.tar.gz", "test", 1536)):
                buffer = io.BytesIO()
                with tarfile.open(fileobj=buffer, mode="w:gz") as out:
                    members = {f"runs/postrank_swc200_nov20_v1/scores_{split}/manifest.json": b'{"stamp":"S"}'}
                    members.update({f"runs/postrank_swc200_nov20_v1/scores_{split}/{r:07d}.npz": b"npz"
                                    for r in range(start, start + 512, 64)})
                    for member, data in members.items():
                        info = tarfile.TarInfo(member)
                        info.size = len(data)
                        out.addfile(info, io.BytesIO(data))
                (p["progress"] / name).write_bytes(buffer.getvalue())
                mirror[name] = {"sha256": sha256(p["progress"] / name), "size": len(buffer.getvalue()),
                                "remote_verified": 1}
            mirror["test_003.tar.gz"]["remote_verified"] = 0  # unverified -> excluded, keeps contiguity
            (p["progress"] / "dev_scores.npz").write_bytes(b"dev-export")
            mirror["dev_scores.npz"] = {"sha256": sha256(p["progress"] / "dev_scores.npz"), "size": 10, "remote_verified": 1}
            (p["progress"] / "mirror_state.json").write_text(json.dumps({"files": mirror}))
            p["pool"].parent.mkdir(parents=True)
            p["pool"].write_text(json.dumps({"fingerprint": "POOL"}))
            (root / "tool.py").write_text("print(1)\n")
            manifest = pack(root, sources=["tool.py"])
            require(manifest["progress"]["test_bundles"] == 2 and set(manifest["progress"]["exports"]) == {"dev_scores.npz"})
            try:
                pack(root, sources=["tool.py"])
            except restore.RestoreError as error:
                require(error.code == 4)  # never overwrite an existing pack
            else:
                raise AssertionError
            inbox = Path(temporary) / "content"
            inbox.mkdir()
            for entry in manifest["uploads"]:
                (inbox / entry["remote_name"]).write_bytes(Path(entry["local"]).read_bytes())
            base = Path(temporary) / "base"
            receipt = restore.restore(manifest, inbox, base, install=False, verify_models=False)
            require(receipt["test_rows_restored"] == 1024 and receipt["dev_shards_restored"] == 8)
            require((base / "runs/pretrained_ce_v1/checkpoints/best.pt").read_bytes() == b"best-weights"
                    and (base / "runs/postrank_swc200_nov20_v1/dev_scores.npz").read_bytes() == b"dev-export"
                    and (base / "source/tool.py").is_file() and (base / "data/catalog.json").is_file())
            import shutil
            shutil.rmtree(p["out"])
            (root / "common.py").write_text("x = 2\n")  # tracked source differs from the zip's staged copy
            try:
                pack(root, sources=["tool.py", "common.py"])
            except restore.RestoreError as error:
                require(error.code == 7)
            else:
                raise AssertionError("source conflict accepted")
            shutil.rmtree(p["out"])
            (p["progress"] / "test_000.tar.gz").write_bytes(b"tampered")  # local bundle changed after mirroring
            try:
                pack(root, sources=["tool.py"])
            except restore.RestoreError as error:
                require(error.code == 7)
            else:
                raise AssertionError("tampered bundle accepted")
        finally:
            BEST_SHA = saved_best
    emit(self_test_passed=1, checks=4)
    return 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    try:
        if argv == ["self-test"]:
            return self_test()
        require(argv in (["pack"], ["upload"]), 3)
        return 0 if (pack(ROOT) if argv == ["pack"] else upload(ROOT)) is not False else 1
    except restore.RestoreError as error:
        emit(error_code=error.code)
        return error.code
    except Exception:
        emit(error_code=1)
        return 1


if __name__ == "__main__":
    sys.exit(main())

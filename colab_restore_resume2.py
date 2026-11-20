"""Remote bootstrap for the NEW T4 (final-gpu-resume2-20261120): restore CE scoring state.

Run on the new runtime after prepare_gpu_resume2.py upload put every listed file in /content:
    python colab_restore_resume2.py            (remote; or colab exec -f)
    python colab_restore_resume2.py self-test  (local, fabricated archives only)

Order (every step hash-verified; any conflict or mismatch stops with a numeric code):
 1. all uploads present with the manifest size/sha256;
 2. pinned packages (transformers 4.57.3, huggingface-hub 0.36.2, tokenizers 0.22.2,
    lightgbm 4.6.0, scipy/scikit-learn/joblib ranges of the original setup);
 3. final_gpu_input.zip -> BASE (source/, data/), then its bundle_manifest.json hashes;
 4. initial_replay.tar.gz assembled from the 11 original parts (each part and the whole
    file verified) -> BASE (source/ + runs/pretrained_ce_v1 prepared/model state);
 5. the selected epoch-1 best checkpoint -> runs/pretrained_ce_v1/checkpoints/best.pt and the
    ORIGINAL selection.json (its checkpoint_sha256 must equal the checkpoint);
 6. swc200_stage.tar.gz -> BASE (two 600 pools + gp/words/category/archiver sources);
 7. source_resume2.tar.gz -> BASE/source (same bytes as any file already restored, else stop);
 8. verified score progress: every dev/test bundle (members limited to
    runs/postrank_swc200_nov20_v1/scores_{dev,test}/manifest.json and its own 64-row shards,
    identical manifest bytes) -> BASE, plus dev_scores.npz/json -> the pool run;
 9. gpu_ce_pretrained.load_prepared + chosen_checkpoint('best') (fingerprint, model files,
    best sha), gpu_postrank.load_pool for dev/test, every restored shard stamp == manifest stamp.
Existing files are never overwritten: identical bytes are skipped, different bytes stop (7).
Writes /content/resume2_restore_receipt.json. Numeric stdout only.
Codes: 1 unexpected, 3 missing, 6 nonfinite, 7 hash/identity/conflict, 8 unsafe archive member.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile

BASE = Path("/content/final_gpu_20261120")
INBOX = Path("/content")
CE_RUN = "runs/pretrained_ce_v1"
POOL_RUN = "runs/postrank_swc200_nov20_v1"
BUNDLE = re.compile(r"(dev|test)_(\d{3})\.tar\.gz")
MEMBER = re.compile(re.escape(POOL_RUN) + r"/scores_(dev|test)/(manifest\.json|\d{7}\.npz)")
TOTALS, GROUP, SHARD = {"dev": 2000, "test": 19858}, 512, 64
PACKAGES = ["transformers==4.57.3", "huggingface-hub==0.36.2", "tokenizers==0.22.2", "lightgbm==4.6.0",
            "scikit-learn>=1.4,<2", "scipy>=1.12,<2", "joblib>=1.3,<2"]


class RestoreError(Exception):
    def __init__(self, code):
        self.code = code


def require(condition, code=7):
    if not condition:
        raise RestoreError(code)


def emit(**values):
    print(json.dumps(values, sort_keys=True), flush=True)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def check_file(path, record):
    require(Path(path).is_file(), 3)
    require(Path(path).stat().st_size == record["size"] and sha256(path) == record["sha256"], 7)


def safe_name(name):
    pure = PurePosixPath(name)
    require(not pure.is_absolute() and ".." not in pure.parts and name not in ("", "."), 8)
    return pure


def place(dest, name, data):
    """Write one archive member; identical existing bytes are skipped, different bytes stop."""
    target = dest.joinpath(*safe_name(name).parts)
    require(target.resolve().is_relative_to(dest.resolve()), 8)
    if target.exists():
        require(target.is_file() and sha256(target) == sha_bytes(data), 7)
        return 0
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".restore_tmp")
    tmp.write_bytes(data)
    os.replace(tmp, target)
    return 1


def extract_tar(archive, dest, allowed=None):
    written = 0
    with tarfile.open(archive) as bundle:
        members = bundle.getmembers()
        for member in members:
            require(member.isfile() or member.isdir(), 8)  # no links/devices
            safe_name(member.name)
            if allowed is not None and member.isfile():
                require(allowed(member.name), 8)
        for member in members:
            if member.isfile():
                written += place(dest, member.name, bundle.extractfile(member).read())
    return written


def extract_zip(archive, dest):
    written = 0
    with zipfile.ZipFile(archive) as bundle:
        for info in bundle.infolist():
            safe_name(info.filename.rstrip("/"))
        for info in bundle.infolist():
            if not info.is_dir():
                written += place(dest, info.filename, bundle.read(info))
    return written


def assemble(parts, record, inbox, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".restore_tmp")
    with tmp.open("wb") as out:
        for part in parts:
            require(Path(part["name"]).name == part["name"], 8)
            check_file(inbox / part["name"], part)
            with (inbox / part["name"]).open("rb") as handle:
                shutil.copyfileobj(handle, out, 4 << 20)
    check_file(tmp, record)
    os.replace(tmp, target)


def bundle_rule(name):
    split, index = BUNDLE.fullmatch(name).groups()
    start = int(index) * GROUP
    end = min(TOTALS[split], start + GROUP)
    rows = {f"{row:07d}.npz" for row in range(start, end, SHARD)}

    def allowed(member):
        match = MEMBER.fullmatch(member)
        return bool(match) and match.group(1) == split and (match.group(2) == "manifest.json" or match.group(2) in rows)
    return split, rows, allowed


def restore(manifest, inbox, base, install=True, verify_models=True):
    uploads = {u["remote_name"]: u for u in manifest["uploads"]}
    for name, record in uploads.items():
        check_file(inbox / name, record)
    emit(uploads_verified=len(uploads))
    if install:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *PACKAGES], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        emit(packages_installed=len(PACKAGES))
    base.mkdir(parents=True, exist_ok=True)
    counts = {"zip": extract_zip(inbox / manifest["zip"]["remote_name"], base)}
    bundle_manifest = json.loads((base / "bundle_manifest.json").read_text(encoding="utf-8"))
    for name, expected in bundle_manifest["sha256"].items():
        require(sha256(base / name) == expected, 7)
    initial = manifest["initial_replay"]
    archive = base / "initial_replay_restore.tar.gz"
    assemble(initial["parts"], initial, inbox, archive)
    counts["initial_replay"] = extract_tar(archive, base)
    run = base / CE_RUN
    best, selection = manifest["best"], manifest["selection"]
    counts["best"] = place(base, f"{CE_RUN}/checkpoints/best.pt", (inbox / best["remote_name"]).read_bytes())
    check_file(run / "checkpoints" / "best.pt", best)
    counts["selection"] = place(base, f"{CE_RUN}/selection.json", (inbox / selection["remote_name"]).read_bytes())
    require(json.loads((run / "selection.json").read_text())["checkpoint_sha256"] == best["sha256"], 7)
    counts["swc200_stage"] = extract_tar(inbox / manifest["swc200_stage"]["remote_name"], base)
    counts["sources"] = extract_tar(inbox / manifest["sources"]["remote_name"], base,
                                    allowed=lambda n: n.startswith("source/") and n.count("/") == 1)
    for name, sha in manifest["sources"]["files"].items():
        require(sha256(base / "source" / name) == sha, 7)  # every staged source has the packed bytes
    progress = manifest["progress"]
    with tempfile.TemporaryDirectory(dir=str(inbox)) as temporary:
        staging = Path(temporary)
        for pack in progress["packs"]:
            extract_tar(inbox / pack["remote_name"], staging, allowed=lambda n: n.count("/") == 0)
        manifests, restored = {}, {"dev": set(), "test": set()}
        for name, record in progress["bundles"].items():
            check_file(staging / name, record)
            split, rows, allowed = bundle_rule(name)
            with tarfile.open(staging / name) as bundle:
                names = {m.name for m in bundle.getmembers() if m.isfile()}
                require(names == {f"{POOL_RUN}/scores_{split}/manifest.json"}
                        | {f"{POOL_RUN}/scores_{split}/{r}" for r in rows}, 8)
                data = bundle.extractfile(f"{POOL_RUN}/scores_{split}/manifest.json").read()
                require(manifests.setdefault(split, data) == data, 7)  # one identical manifest per split
            extract_tar(staging / name, base, allowed=allowed)
            restored[split] |= rows
        for name, record in progress["exports"].items():
            check_file(staging / name, record)
            place(base, f"{POOL_RUN}/{name}", (staging / name).read_bytes())
    counts["shards"] = {s: len(v) for s, v in restored.items()}
    stamps = {}
    if verify_models:
        stamps = verify(base, best["sha256"], manifest["expected"])
    receipt = {"version": 1, "manifest_sha256": manifest.get("self_sha256"), "counts": counts,
               "test_rows_restored": len(restored["test"]) * SHARD, "dev_shards_restored": len(restored["dev"]),
               "dev_exports_restored": sorted(progress["exports"]), "verified_models": bool(verify_models),
               "stamps": stamps}
    return receipt


def verify(base, best_sha, expected):
    os.environ["USE_TF"] = "0"
    sys.path.insert(0, str(base / "source"))
    import numpy as np
    import gpu_ce_pretrained as cp
    import gpu_postrank as gp
    cp.ge.libs()
    ns = argparse.Namespace(data_dir=base / "data", run_dir=base / CE_RUN, checkpoint="best")
    meta = cp.load_prepared(ns)  # code hashes, model files, data, artifacts
    _, checkpoint_sha, best_epoch = cp.chosen_checkpoint(ns, meta)  # selection + best.pt fingerprint
    require(checkpoint_sha == best_sha and best_epoch == expected["best_epoch"]
            and meta["fingerprint"] == expected["ce_fingerprint"], 7)
    stamps = {}
    for split in ("dev", "test"):
        pool_meta, _ = gp.load_pool(argparse.Namespace(run_dir=base / POOL_RUN, data_dir=base / "data"), split)
        directory = base / POOL_RUN / f"scores_{split}"
        if not (directory / "manifest.json").exists():
            continue
        stamp = json.loads((directory / "manifest.json").read_text())["stamp"]
        for shard in sorted(directory.glob("*.npz")):
            with np.load(shard, allow_pickle=False) as z:
                require(str(z["stamp"]) == stamp and np.isfinite(z["scores"][z["scores"] > -np.inf]).all(), 7)
        stamps[split] = stamp
        require(pool_meta["fingerprint"] == expected["pool_fingerprint"], 7)
    emit(models_verified=1, best_epoch=best_epoch)
    return stamps


# ---------------------------------------------------------------- self-test
def self_test():
    """Fabricated tiny archives only: safety, conflicts, assembly, bundle rules, restore order."""
    import io
    checks = 0
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temporary:
        root = Path(temporary)

        def tar(path, members, mode="w:gz"):
            with tarfile.open(path, mode) as out:
                for name, data in members.items():
                    info = tarfile.TarInfo(name)
                    info.size = len(data)
                    out.addfile(info, io.BytesIO(data))
            return path

        evil = tar(root / "evil.tar.gz", {"../escape.txt": b"x"})
        for archive in (evil,):
            try:
                extract_tar(archive, root / "dest")
            except RestoreError as error:
                require(error.code == 8)
            else:
                raise AssertionError("traversal accepted")
        link = root / "link.tar"
        with tarfile.open(link, "w") as out:
            info = tarfile.TarInfo("source/x.py")
            info.type = tarfile.SYMTYPE
            info.linkname = "/etc/passwd"
            out.addfile(info)
        try:
            extract_tar(link, root / "dest")
        except RestoreError as error:
            require(error.code == 8)
        else:
            raise AssertionError("symlink accepted")
        checks += 1
        dest = root / "dest"
        good = tar(root / "good.tar.gz", {"source/a.py": b"A"})
        require(extract_tar(good, dest) == 1 and extract_tar(good, dest) == 0)  # identical bytes skipped
        try:
            extract_tar(tar(root / "other.tar.gz", {"source/a.py": b"B"}), dest)
        except RestoreError as error:
            require(error.code == 7)  # never overwrite different bytes
        else:
            raise AssertionError("conflict accepted")
        checks += 1
        whole = b"0123456789" * 50
        parts = []
        for i in range(3):
            chunk = whole[i * 200:(i + 1) * 200]
            (root / f"p{i}").write_bytes(chunk)
            parts.append({"name": f"p{i}", "size": len(chunk), "sha256": sha_bytes(chunk)})
        record = {"size": len(whole), "sha256": sha_bytes(whole)}
        assemble(parts, record, root, root / "whole.bin")
        require((root / "whole.bin").read_bytes() == whole)
        (root / "p1").write_bytes(b"x" * 200)
        try:
            assemble(parts, record, root, root / "whole2.bin")
        except RestoreError as error:
            require(error.code == 7)
        else:
            raise AssertionError("bad part accepted")
        checks += 1
        split, rows, allowed = bundle_rule("test_038.tar.gz")  # last, partial group
        require(split == "test" and sorted(rows)[0] == "0019456.npz" and len(rows) == 7)
        require(allowed(f"{POOL_RUN}/scores_test/0019840.npz") and not allowed(f"{POOL_RUN}/scores_test/0019904.npz")
                and not allowed(f"{POOL_RUN}/scores_dev/0019456.npz") and allowed(f"{POOL_RUN}/scores_test/manifest.json"))
        require(len(bundle_rule("dev_003.tar.gz")[1]) == 8)  # rows 1536..1984
        checks += 1
    emit(self_test_passed=1, checks=checks)
    return 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    try:
        if argv == ["self-test"]:
            return self_test()
        manifest_path = INBOX / "resume2.json"
        require(manifest_path.is_file(), 3)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        receipt = restore(manifest, INBOX, BASE)
        (INBOX / "resume2_restore_receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True))
        emit(resume2_restore_complete=1, test_rows_restored=receipt["test_rows_restored"],
             dev_shards_restored=receipt["dev_shards_restored"])
        return 0
    except RestoreError as error:
        emit(error_code=error.code)
        return error.code
    except Exception:
        emit(error_code=1)
        return 1


if __name__ == "__main__":
    sys.exit(main())

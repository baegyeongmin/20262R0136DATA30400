"""Private backup of the verified EXACT CPU state (lexical index, category model, runtime receipts).

    python colab_cpu_state_backup.py run                                  # remote, root
    python colab_cpu_state_backup.py verify --archive A --manifest M      # local, after download
    python colab_cpu_state_backup.py self-test                            # fabricated files only

run: whitelisted members only (no datasets, review text or bulk feature arrays):
  runs/ltr_rebuild_v1/cache/{indexes.joblib,indexes.json,reviewaware.joblib}
  runs/ltr_rebuild_v1/models/{category.joblib,category.json}
  cpu_resume/{cpu_runtime.json,category.json,stage.json}, cpu_resume/batch/batch256_v1/*.json,
  cpu_resume/probe/dev/*.json (evidence/chunk/sparse receipts), and the helper sources
  restore_cpu_resume.py + colab_cpu_batch_probe.py from the inbox (hashes recorded).
Before: frozen receipts verify (index and category key = LTR fingerprint, artifact hashes) and the
cpu_runtime.json probe result is exact (no changed columns, max diff 0). Every member is hashed
while it is streamed into the tar; after writing, every source file is re-hashed and must be
unchanged (inference reads these files concurrently) and the archive is re-read member by member.
Output: <base>/cpu_state_backup/cpu_state.tar.gz + cpu_state.json (never overwritten). The JSON
records size/SHA-256 of the archive and of every member, the fingerprint and the FP/batch flags.
Numeric stdout only. Errors: 3 missing, 4 overwrite, 7 hash/receipt mismatch, 8 unsafe member.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import sys
import tarfile
import tempfile

FP = "61f157f065f4f013fc7caf823febb91db054d7a0478d5ff69578a861d25fbbcd"
LTR = "runs/ltr_rebuild_v1"
FIXED = (f"{LTR}/cache/indexes.joblib", f"{LTR}/cache/indexes.json", f"{LTR}/cache/reviewaware.joblib",
         f"{LTR}/models/category.joblib", f"{LTR}/models/category.json",
         "cpu_resume/cpu_runtime.json", "cpu_resume/category.json", "cpu_resume/stage.json")
GLOBS = ("cpu_resume/batch/batch256_v1/*.json", "cpu_resume/probe/dev/*.json")
SOURCES = ("restore_cpu_resume.py", "colab_cpu_batch_probe.py")


class Fail(Exception):
    def __init__(self, code):
        self.code = code


def require(condition, code=7):
    if not condition:
        raise Fail(code)


def emit(**values):
    print(json.dumps(values, sort_keys=True), flush=True)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    require(Path(path).is_file(), 3)
    return json.loads(Path(path).read_text(encoding="utf-8"))


def receipt_ok(directory, stamp, names):
    value = read(directory / stamp)
    require(value["key"] == FP and set(value["artifacts"]) == set(names), 7)
    require(all(sha256(directory / n) == s for n, s in value["artifacts"].items()), 7)


def members(base, inbox):
    """(arcname, path) pairs; arcnames are relative, whitelisted, unique."""
    out = [(name, base / name) for name in FIXED]
    for pattern in GLOBS:
        out += [(p.relative_to(base).as_posix(), p) for p in sorted(base.glob(pattern)) if p.is_file()]
    out += [(f"source/{name}", inbox / name) for name in SOURCES]
    names = [n for n, _ in out]
    require(len(names) == len(set(names)) and all(not PurePosixPath(n).is_absolute() and ".." not in n.split("/")
                                                  and not n.endswith(".npy") for n in names), 8)
    require(all(p.is_file() for _, p in out), 3)
    return out


class Hashing:
    def __init__(self, handle):
        self.handle, self.hash, self.size = handle, hashlib.sha256(), 0

    def read(self, size=-1):
        block = self.handle.read(size)
        self.hash.update(block)
        self.size += len(block)
        return block


def archive_members(archive):
    found = {}
    with tarfile.open(archive, "r:gz") as bundle:
        for member in bundle:
            require(member.isfile() and member.name not in found, 8)
            h, source = hashlib.sha256(), bundle.extractfile(member)
            for block in iter(lambda: source.read(4 << 20), b""):
                h.update(block)
            found[member.name] = {"sha256": h.hexdigest(), "size": member.size}
    return found


def pack(base, inbox, dest):
    archive, manifest = dest / "cpu_state.tar.gz", dest / "cpu_state.json"
    require(not archive.exists() and not manifest.exists(), 4)
    receipt_ok(base / LTR / "cache", "indexes.json", ("indexes.joblib", "reviewaware.joblib"))
    receipt_ok(base / LTR / "models", "category.json", ("category.joblib",))
    runtime = read(base / "cpu_resume" / "cpu_runtime.json")
    require(runtime["reference"]["close"] is True and runtime["reference"]["changed_columns"] == []
            and runtime["reference"]["max_abs_diff"] == 0.0, 7)
    listed = members(base, inbox)
    before = {name: sha256(path) for name, path in listed}
    dest.mkdir(parents=True, exist_ok=True)
    tmp = archive.with_name(archive.name + ".tmp")
    streamed = {}
    with tarfile.open(tmp, "w:gz", compresslevel=1) as out:
        for name, path in listed:
            info = out.gettarinfo(str(path), arcname=name)
            with path.open("rb") as handle:
                reader = Hashing(handle)
                out.addfile(info, reader)
            streamed[name] = {"sha256": reader.hash.hexdigest(), "size": reader.size}
    require(all(streamed[n]["sha256"] == before[n] == sha256(p) for n, p in listed), 7)   # unchanged throughout
    require(archive_members(tmp) == streamed, 7)
    os.replace(tmp, archive)
    value = {"fingerprint": FP, "files": {archive.name: {"sha256": sha256(archive), "size": archive.stat().st_size}},
             "members": streamed, "environment_flags": runtime.get("environment_flags"),
             "probe_batch_queries": runtime.get("probe_batch_queries"),
             "source_sha256": {n: streamed[f"source/{n}"]["sha256"] for n in SOURCES},
             "excluded": "datasets, review text, *.npy feature/evidence arrays"}
    tmp = manifest.with_name(manifest.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, manifest)
    return value


def verify(archive, manifest):
    value = read(manifest)
    record = value["files"][Path(archive).name]
    require(Path(archive).stat().st_size == record["size"] and sha256(archive) == record["sha256"], 7)
    require(archive_members(archive) == value["members"], 7)
    return len(value["members"])


def run(a):
    value = pack(a.base, a.inbox, a.base / "cpu_state_backup")
    emit(cpu_state_backed_up=1, members=len(value["members"]),
         bytes=value["files"]["cpu_state.tar.gz"]["size"])


def self_test(a):
    checks = 0
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        root = Path(tmp)
        base, inbox = root / "base", root / "inbox"
        def write(rel, data):
            p = base / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(data); return p
        def stamp(rel, names):
            d = base / rel
            (d / "x").parent.mkdir(parents=True, exist_ok=True)
            (d / stamp_name[rel]).write_text(json.dumps({"key": FP, "artifacts": {n: sha256(d / n) for n in names}}))
        stamp_name = {f"{LTR}/cache": "indexes.json", f"{LTR}/models": "category.json"}
        for rel in ("indexes.joblib", "reviewaware.joblib"):
            write(f"{LTR}/cache/{rel}", rel.encode() * 100)
        write(f"{LTR}/models/category.joblib", b"NB")
        stamp(f"{LTR}/cache", ("indexes.joblib", "reviewaware.joblib")); stamp(f"{LTR}/models", ("category.joblib",))
        write("cpu_resume/cpu_runtime.json", json.dumps({"reference": {"close": True, "changed_columns": [], "max_abs_diff": 0.0},
              "environment_flags": {"OPENBLAS_CORETYPE": "Haswell"}, "probe_batch_queries": 256}).encode())
        for rel in ("cpu_resume/category.json", "cpu_resume/stage.json", "cpu_resume/batch/batch256_v1/result.json",
                    "cpu_resume/probe/dev/evidence.json", "cpu_resume/probe/dev/chunk_0000000.json"):
            write(rel, b"{}")
        write("cpu_resume/probe/dev/features.npy", b"BULK"); write("data/catalog.json", b"PRIVATE")
        inbox.mkdir()
        for name in SOURCES:
            (inbox / name).write_text("# source")
        def code(fn):
            try:
                fn()
            except Fail as e:
                return e.code
            return 0
        value = pack(base, inbox, root / "out")
        names = set(value["members"])
        require(f"{LTR}/cache/indexes.joblib" in names and "cpu_resume/probe/dev/evidence.json" in names
                and "source/restore_cpu_resume.py" in names); checks += 1
        require(not any(n.endswith(".npy") or n.startswith("data/") for n in names)); checks += 1
        require(verify(root / "out" / "cpu_state.tar.gz", root / "out" / "cpu_state.json") == len(names)); checks += 1
        require(code(lambda: pack(base, inbox, root / "out")) == 4); checks += 1          # never overwrite
        with (root / "out" / "cpu_state.tar.gz").open("ab") as f:
            f.write(b"x")
        require(code(lambda: verify(root / "out" / "cpu_state.tar.gz", root / "out" / "cpu_state.json")) == 7); checks += 1
        write(f"{LTR}/models/category.joblib", b"CHANGED")
        require(code(lambda: pack(base, inbox, root / "out2")) == 7); checks += 1         # receipt must verify
        write(f"{LTR}/models/category.joblib", b"NB")
        write("cpu_resume/cpu_runtime.json", json.dumps({"reference": {"close": False, "changed_columns": [304],
              "max_abs_diff": .00125}}).encode())
        require(code(lambda: pack(base, inbox, root / "out3")) == 7); checks += 1         # only exact state
        (inbox / SOURCES[0]).unlink()
        write("cpu_resume/cpu_runtime.json", json.dumps({"reference": {"close": True, "changed_columns": [],
              "max_abs_diff": 0.0}}).encode())
        require(code(lambda: pack(base, inbox, root / "out4")) == 3); checks += 1         # missing source
    emit(self_test_passed=1, checks=checks)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("run", "verify", "self-test"))
    p.add_argument("--base", type=Path, default=Path("/content/final_cpu_20261120"))
    p.add_argument("--inbox", type=Path, default=Path("/content/cpu_resume_inbox"))
    p.add_argument("--archive", type=Path)
    p.add_argument("--manifest", type=Path)
    a = p.parse_args(argv)
    try:
        if a.command == "verify":
            emit(cpu_state_verified=1, members=verify(a.archive, a.manifest))
        else:
            {"run": run, "self-test": self_test}[a.command](a)
        return 0
    except Exception as error:
        value = getattr(error, "code", 1)
        value = value if isinstance(value, int) else 1
        emit(error_code=value)
        return value


if __name__ == "__main__":
    sys.exit(main())

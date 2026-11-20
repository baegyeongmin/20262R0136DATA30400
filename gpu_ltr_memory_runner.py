"""Optional memory-policy wrapper for the FROZEN gpu_ltr_rebuild.py (no source edits).

    python gpu_ltr_memory_runner.py self-test
    python gpu_ltr_memory_runner.py <exact gpu_ltr_rebuild.py CLI>       # e.g. ... prepare --resume

Why: gpu_ltr_rebuild.memory_guard compares psutil RSS to --memory-gb. RSS includes
FILE-BACKED pages of the shared feature memmaps (features_fit.npy is ~8 GB), which grow
as chunks are written and are reclaimable page cache, not heap. The guard can therefore
stop a healthy run with code 9.

What this wrapper changes, in this process only, by rebinding module attributes:
  * map_output / np.lib.format.open_memmap: register returned shared memmaps (modes
    r, r+, w+; never copy-on-write "c") in a weak registry. Same files, same objects.
  * memory_guard(args, estimated): unchanged estimate check. Then every live registered
    map is flush()ed (msync) and, on Linux, madvise(MADV_DONTNEED)'d: the pages leave
    this process's page tables while their contents stay in the file/page cache, so later
    reads return identical bytes. The budget check then uses anonymous memory
    (RssAnon + RssShmem from /proc/self/status) instead of total RSS. Off Linux it falls
    back to psutil RSS (the original rule). It returns the checked value for the log.
  * run_state: after the frozen run_state validates/creates run.json, append this
    wrapper's sha256, the frozen code hashes and the policy to
    <run_dir>/memory_policy.json. run.json, code_hashes() and every fingerprint stay
    identical, so runs started without the wrapper resume with it and vice versa.
No feature, model, candidate or selection computation is touched: numerical outputs are
identical. Guard calls happen only at the frozen code's own points (after the atomic
chunk receipt in feature_context, word-epoch callbacks, train preflight).
Use only for a NEW process (e.g. prepare --resume after a code-9 stop); never attach to
a live process. Errors/exit codes are gpu_ltr_rebuild's own.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import os
from pathlib import Path
import sys
import tempfile
import time
import weakref

ROOT = Path(__file__).resolve().parent
SHARED_MODES = {"r", "r+", "w+"}
POLICY = {"guard_metric": "RssAnon+RssShmem (Linux) else psutil rss",
          "flush_then_madvise_dontneed": True, "estimate_check": "unchanged", "results_changed": False}
_maps = []  # weakref.ref list: numpy memmaps are unhashable, so no WeakSet


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def register(value):
    import numpy as np
    if isinstance(value, np.memmap) and getattr(value, "mode", None) in SHARED_MODES:
        if not any(ref() is value for ref in _maps):
            _maps.append(weakref.ref(value))
    return value


def live_maps():
    _maps[:] = [ref for ref in _maps if ref() is not None]
    return [ref() for ref in _maps]


def drop_pages():
    """flush + MADV_DONTNEED on live shared maps; returns how many were released."""
    released = 0
    for value in live_maps():
        handle = getattr(value, "_mmap", None)
        if handle is None:
            continue
        try:
            value.flush()  # dirty pages reach the file first
            if hasattr(mmap, "MADV_DONTNEED"):
                handle.madvise(mmap.MADV_DONTNEED)  # shared file mapping: contents preserved
            released += 1
        except ValueError:  # closed by the frozen close_map()
            continue
    return released


def anonymous_rss():
    try:
        fields = dict(line.split(":", 1) for line in Path("/proc/self/status").read_text().splitlines() if ":" in line)
        return sum(int(fields[k].split()[0]) * 1024 for k in ("RssAnon", "RssShmem"))
    except (OSError, KeyError, ValueError):
        try:
            import psutil
            return psutil.Process().memory_info().rss  # original rule off Linux
        except ImportError:
            return 0


def install(ltr, argv=()):
    """Rebind attributes of the imported frozen module; its file is never modified."""
    import numpy as np
    original_map_output, original_open, original_run_state = ltr.map_output, np.lib.format.open_memmap, ltr.run_state

    def map_output(path, shape):
        return register(original_map_output(path, shape))

    def open_memmap(*a, **k):
        return register(original_open(*a, **k))

    def memory_guard(args, estimated=None):
        budget = args.memory_gb * 1024 ** 3
        if estimated is not None:
            ltr.require(estimated <= budget, 9)
        drop_pages()
        used = anonymous_rss()
        ltr.require(used <= budget, 9)
        return used

    def run_state(args, create=False):
        result = original_run_state(args, create)
        write_policy(args.run_dir, ltr, argv)
        return result

    ltr.map_output, ltr.memory_guard, ltr.run_state = map_output, memory_guard, run_state
    np.lib.format.open_memmap = open_memmap
    return ltr


def write_policy(run_dir, ltr, argv):
    path = Path(run_dir) / "memory_policy.json"
    value = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"executions": []}
    value["executions"].append({"time": time.time(), "argv": list(argv), "wrapper_sha256": sha256(__file__),
                                "frozen_code_hashes": ltr.code_hashes(), "policy": POLICY,
                                "platform": sys.platform, "madvise_available": hasattr(mmap, "MADV_DONTNEED")})
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def self_test():
    """Synthetic: identical bytes after flush/madvise, closed maps skipped, guard codes."""
    import numpy as np
    import gpu_ltr_rebuild as ltr
    install(ltr)
    checks = 0
    with tempfile.TemporaryDirectory(prefix="ltr_memory_", ignore_cleanup_errors=True) as temporary:
        root = Path(temporary)
        values = np.random.default_rng(0).normal(size=(3, 7, 5)).astype(np.float32)
        out = ltr.map_output(root / "x.npy", (3, 7, 5))
        out[:] = values
        side = np.lib.format.open_memmap(root / "c.npy", mode="w+", dtype=np.int32, shape=(3, 7))
        side[:] = 4
        require(len(live_maps()) == 2)
        used = ltr.memory_guard(argparse.Namespace(memory_gb=64.), 1024)
        require(isinstance(used, int) and np.array_equal(np.asarray(out), values) and (np.asarray(side) == 4).all())
        before = sha256(root / "x.npy")
        out[1] += 1.  # write after a drop, then drop again: still exact
        ltr.memory_guard(argparse.Namespace(memory_gb=64.))
        values[1] += 1.
        require(np.array_equal(np.load(root / "x.npy"), values) and sha256(root / "x.npy") != before)
        checks += 1
        reopened = ltr.map_output(root / "x.npy", (3, 7, 5))  # existing file -> r+ via frozen code
        require(reopened.mode == "r+" and np.array_equal(np.asarray(reopened), values))
        ltr.close_map(out)
        ltr.close_map(side)
        require(drop_pages() == 1)  # closed maps skipped, reopened one released
        ltr.close_map(reopened)
        copy = np.memmap(root / "x.npy", mode="c", dtype=np.uint8)
        require(register(copy) is copy and all(v is not copy for v in live_maps()))  # copy-on-write never released
        ltr.close_map(copy)
        del copy
        checks += 1
        for args, estimate in ((argparse.Namespace(memory_gb=64.), 65 * 1024 ** 3),
                               (argparse.Namespace(memory_gb=1e-9), None)):
            try:
                ltr.memory_guard(args, estimate)
            except ltr.RebuildError as error:
                require(error.code == 9)
            else:
                raise AssertionError("guard did not trip")
        checks += 1
        write_policy(root, ltr, ["prepare", "--resume"])
        write_policy(root, ltr, ["train"])
        policy = json.loads((root / "memory_policy.json").read_text(encoding="utf-8"))
        require(len(policy["executions"]) == 2 and policy["executions"][0]["frozen_code_hashes"] == ltr.code_hashes())
        checks += 1
    print(json.dumps({"self_test_passed": 1, "checks": checks, "madvise_available": int(hasattr(mmap, "MADV_DONTNEED")),
                      "anonymous_rss_source": int(Path("/proc/self/status").exists())}, sort_keys=True), flush=True)
    return 0


def require(condition):
    if not condition:
        raise AssertionError("self-test check failed")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["self-test"]:
        try:
            return self_test()
        except Exception:
            print(json.dumps({"error_code": 1}), flush=True)
            return 1
    import gpu_ltr_rebuild as ltr
    install(ltr, argv)
    return ltr.main(argv)  # frozen CLI, parsing, error codes and outputs


if __name__ == "__main__":
    sys.exit(main())

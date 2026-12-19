"""Bounded read-only full400 summaries for query_family_gate_v1 (no fitting).

prepare --archive A --audit-dir D --audit-sha H --acceptance J --acceptance-sha H
 --output-dir NEW [--max-seconds 7200]
self-test: fabricated archives only. Reuses the pinned bounded TAR reader and
the accepted old64 sampler. Writes ~15MB summaries, never full feature copies.
"""
from __future__ import annotations
import argparse
import gc
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import numpy as np

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
STREAM = ("ltr_augment_stream_v1.py", "7dca5d1bd58dcf13a7568226da8a3bb7d6c6ce5945bceae01d8149332e2a7fe0")
LTR = ("gpu_ltr_rebuild.py", "720363d19ea36994967cfbf6388396c873d4da09e78e1d6de6efe963003bcf86")
LAYOUT = {"base": 104, "width": 312, "families": {"lexical": [0, 77], "category": [77, 96], "word": [96, 104]},
          "blocks": ["base", "full400_z", "full400_rank"], "summary": ["base_mean", "base_population_std"],
          "summary_accumulator": "float64", "summary_output": "float32", "context": 400}


class Error(Exception):
    def __init__(self, code=7): self.code = code
def need(v, code=7):
    if not v: raise Error(code)
def canonical(x): return json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
def digest(x): return hashlib.sha256(x).hexdigest()
def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(4 << 20), b""): h.update(b)
    return h.hexdigest()
def record(p): return {"size": Path(p).stat().st_size, "sha256": sha(p)}
def read(p): return json.loads(Path(p).read_bytes())
def verify(p, h):
    p = Path(p); need(p.is_file() and not any(q.is_symlink() for q in (p, *p.parents)), 3)
    need(sha(p) == h); return record(p)
def atomic_json(p, obj):
    p = Path(p); need(not p.exists(), 4)
    with tempfile.TemporaryDirectory(prefix=".summary_seal_", dir=p.parent) as d:
        q = Path(d) / "json"
        with q.open("xb") as f: f.write(canonical(obj) + b"\n"); f.flush(); os.fsync(f.fileno())
        os.link(q, p)
def load_stream():
    p = ROOT / STREAM[0]; verify(p, STREAM[1])
    sp = importlib.util.spec_from_file_location("query_family_bounded_stream", p)
    m = importlib.util.module_from_spec(sp); sys.modules[sp.name] = m; sp.loader.exec_module(m)
    verify(p, STREAM[1]); return m


def summarize(values, base=104):
    need(values.ndim == 2 and values.shape[1] >= base and bool(np.isfinite(values).all()), 6)
    x = values[:, :base]
    out = np.r_[x.mean(0, dtype=np.float64), x.std(0, dtype=np.float64)].astype(np.float32)
    need(bool(np.isfinite(out).all()), 6); return out


def prepare(archive, audit_dir, audit_sha, acceptance_path, acceptance_sha, output_dir, max_seconds=7200,
            *, spec=None, stream=None, base=104, production=True):
    """Prior accepted audit is pass1; this independently hashes every byte in pass2.

    No transfer of frame/features required. Sampled legacy byte digests bridge
    the local archive summaries to the separately sealed remote frame later.
    """
    s = load_stream() if stream is None else stream; spec = s.PRODUCTION if spec is None else spec
    need(0 < max_seconds <= 7200, 2); start = time.monotonic(); last = start
    def clock(): need(time.monotonic() - start < max_seconds, 4)
    out = Path(output_dir)
    need(not out.exists() and not any(p.is_symlink() for p in (out, *out.parents)), 4)
    acceptance_rec = verify(acceptance_path, acceptance_sha); acceptance = read(acceptance_path)
    audit, meta = s.load_audit(audit_dir, audit_sha, spec)
    s.check_acceptance(acceptance, audit, audit_sha)
    if production:
        need(spec is s.PRODUCTION and base == 104)
        need(acceptance["original_ltr_slot"] == "tree" and acceptance["new_ltr_weight"] == 1)
        verify(ROOT / LTR[0], LTR[1])
    out.mkdir(parents=True)
    atomic_json(out / "attempt.json", {"kind": "query_family_summary_attempt_v1", "source_sha256": sha(__file__),
        "audit_sha256": audit_sha, "acceptance_sha256": acceptance_sha, "complete": False})
    maps = {"fit": np.lib.format.open_memmap(out / "fit_summaries.npy", mode="w+", dtype="<f4", shape=(spec.covered, 2 * base)),
            "dev": np.lib.format.open_memmap(out / "dev_summaries.npy", mode="w+", dtype="<f4", shape=(spec.dev, 2 * base))}
    lookup = {int(r): i for i, r in enumerate(meta["fit_rows"])}
    counts = {"fit": 0, "dev": 0}; hashes = {k: hashlib.sha256() for k in counts}; source_run = None
    try:
        def visit(name, member, reader):
            nonlocal last, source_run
            clock()
            if name == "run.json":
                need(member.size <= s.JSON_MAX); source_run = json.loads(s.exact(reader, member.size)); return None
            if not name.startswith("features_"): return None
            split = name[9:-4]; n = spec.fit if split == "fit" else spec.dev
            info = s.npy_header(reader, (n, spec.pool, spec.width), "<f4")
            need(all(info[k] == audit["members"][name][k] for k in info))
            need(member.size == info["header_bytes"] + n * spec.pool * spec.width * 4)
            for row in range(n):
                clock(); raw = s.exact(reader, spec.pool * spec.width * 4)
                values = np.frombuffer(raw, "<f4").reshape(spec.pool, spec.width)
                need(bool(np.isfinite(values).all()), 6)
                if split == "dev" or row in lookup:
                    i = row if split == "dev" else lookup[row]
                    maps[split][i] = summarize(values, base)  # ALL400, before sampling64.
                    chosen = np.arange(spec.pool) if split == "dev" else meta["fit_positions"][i]
                    hashes[split].update(np.ascontiguousarray(values[chosen]).tobytes())
                    counts[split] += 1
                now = time.monotonic()
                if production and now - last >= 30:
                    s.memory_guard()
                    print(json.dumps({"queries": sum(counts.values()), "elapsed_seconds": now - start}), flush=True); last = now
            return info
        members = s.walk_archive(archive, spec, visit)
        need(members == audit["members"] and counts == {"fit": spec.covered, "dev": spec.dev})
        if production:
            need(source_run["code"][LTR[0]] == LTR[1])  # absent/different source/layout => fail closed.
        for m in maps.values(): m.flush()
    finally:
        for m in maps.values(): m._mmap.close()
    clock(); verify(acceptance_path, acceptance_sha)
    need(sha(Path(audit_dir) / "audit.json") == audit_sha)
    need(record(Path(audit_dir) / "audit_metadata.npz") == audit["metadata"])
    files = {n: record(out / n) for n in ("fit_summaries.npy", "dev_summaries.npy")}
    result = {"version": 1, "kind": "query_family_full400_summaries_v1", "complete": True,
        "source_sha256": sha(__file__), "stream_source_sha256": STREAM[1], "ltr_source_sha256": LTR[1],
        "layout": LAYOUT if production else {**LAYOUT, "base": base, "context": spec.pool},
        "archive": audit["archive"], "members": audit["members"], "legacy_fingerprint": audit["legacy_fingerprint"],
        "data_hashes": source_run.get("data", {}),
        "audit_sha256": audit_sha, "acceptance_sha256": acceptance_sha, "acceptance_fingerprint": digest(canonical(acceptance)),
        "audit_metadata": audit["metadata"], "alignment": audit["alignment"],
        "fit_rows_sha256": digest(meta["fit_rows"].tobytes()), "fit_positions_sha256": digest(meta["fit_positions"].tobytes()),
        "legacy_slice_sha256": {k: h.hexdigest() for k, h in hashes.items()}, "files": files,
        "shapes": {"fit": [spec.covered, 2 * base], "dev": [spec.dev, 2 * base]},
        "training_performed": False, "gold_used_in_summary": False, "full_context_before_sampling": True,
        "dev_quality_computed": False, "test_used": False, "new_audit_access": False,
        "historical_negative_blocking_acknowledged": True}
    atomic_json(out / "summary_manifest.json", result); return result


def self_test():
    s = load_stream(); n = 0
    def ok(v):
        nonlocal n
        need(v, 99); n += 1
    def fail(fn):
        nonlocal n
        try: fn()
        except (Error, s.Error, OSError): n += 1
        else: need(False, 99)
    with tempfile.TemporaryDirectory(prefix="query_summary_synthetic_") as td:
        root = Path(td); archive, spec, original = s.synthetic_fixture(root)
        audit = s.audit_archive(archive, root / "audit", "f" * 64, spec=spec)
        audit_sha = sha(root / "audit/audit.json"); accept = s.synthetic_acceptance(audit, audit_sha)
        atomic_json(root / "accept.json", accept); accept_sha = sha(root / "accept.json")
        m = prepare(archive, root / "audit", audit_sha, root / "accept.json", accept_sha, root / "summaries",
            stream=s, spec=spec, base=1, production=False)
        ok(m["complete"] and m["shapes"] == {"fit": [5, 2], "dev": [2, 2]})
        _, arrays = s.load_audit(root / "audit", audit_sha, spec)
        fit = np.load(root / "summaries/fit_summaries.npy", allow_pickle=False)
        dev = np.load(root / "summaries/dev_summaries.npy", allow_pickle=False)
        ref = np.stack([summarize(original["fit_features"][r], 1) for r in arrays["fit_rows"]])
        ok(np.array_equal(fit, ref))
        ok(np.array_equal(dev, np.stack([summarize(v, 1) for v in original["dev_features"]])))
        selected = original["fit_features"][arrays["fit_rows"][0], arrays["fit_positions"][0]]
        ok(not np.array_equal(summarize(selected, 1), fit[0]))
        expected = b"".join(np.ascontiguousarray(original["fit_features"][r, p]).tobytes() for r, p in zip(arrays["fit_rows"], arrays["fit_positions"]))
        ok(m["legacy_slice_sha256"]["fit"] == digest(expected))
        ok(m["legacy_slice_sha256"]["dev"] == digest(original["dev_features"].tobytes()))
        ok(np.array_equal(summarize(original["fit_features"][0], 1), summarize(original["fit_features"][0, ::-1], 1)))
        fail(lambda: prepare(archive, root / "audit", audit_sha, root / "accept.json", accept_sha, root / "summaries", stream=s, spec=spec, base=1, production=False))
        fail(lambda: verify(root / "summaries/fit_summaries.npy", "0" * 64))
        fail(lambda: summarize(np.array([[np.nan]], np.float32), 1))
        fail(lambda: prepare(archive, root / "audit", audit_sha, root / "accept.json", "0" * 64, root / "bad", stream=s, spec=spec, base=1, production=False))
        # A failed final archive digest leaves no summary seal.
        from dataclasses import replace
        bad_spec = replace(spec, archive_sha="0" * 64)
        # Test final-pass failure without altering prior audit: inject a verified-reader late failure.
        old = s.walk_archive
        def late(*a, **kw): old(*a, **kw); raise Error(7)
        s.walk_archive = late
        try:
            fail(lambda: prepare(archive, root / "audit", audit_sha, root / "accept.json", accept_sha, root / "partial", stream=s, spec=spec, base=1, production=False))
            ok(not (root / "partial/summary_manifest.json").exists())
        finally: s.walk_archive = old
    return {"self_test_passed": True, "checks": n, "actual_data_accessed": False, "api_calls": 0}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__); sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("self-test"); r = sub.add_parser("prepare")
    for k in ("archive", "audit-dir", "audit-sha", "acceptance", "acceptance-sha", "output-dir"): r.add_argument("--" + k, required=True)
    r.add_argument("--max-seconds", type=float, default=7200)
    a = p.parse_args(argv)
    try:
        if a.command == "self-test": result = self_test()
        else:
            m = prepare(a.archive, a.audit_dir, a.audit_sha, a.acceptance, a.acceptance_sha, a.output_dir, a.max_seconds)
            result = {"complete": True, "fit": m["shapes"]["fit"][0], "dev": m["shapes"]["dev"][0], "manifest_sha256": sha(Path(a.output_dir) / "summary_manifest.json")}
    except Exception as e:
        print(json.dumps({"error_code": getattr(e, "code", 7), "error_type": type(e).__name__}), flush=True); return getattr(e, "code", 7)
    print(json.dumps(result, sort_keys=True), flush=True); return 0


if __name__ == "__main__": raise SystemExit(main())

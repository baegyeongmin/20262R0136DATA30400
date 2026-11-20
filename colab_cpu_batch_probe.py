"""Batch-shape replay of the original dev evidence for the CPU-role 32-row probe (v1 environment).

    python colab_cpu_batch_probe.py run          # root, detached; children use the exact CPU venv
    python colab_cpu_batch_probe.py self-test    # fabricated files only

Why: learned_words.encode works in 256-row batches and learned_words.retrieve in 64-query batches.
The original prepare encoded ALL 2000 dev queries (first batch: queries 0..255; reviews 0..255 of
10000), but restore_cpu_resume's probe encodes only 32 queries / 160 reviews, i.e. different GEMM
shapes. The first 256 dev queries in original order reproduce every first batch exactly.

run:
 1. Pins restore_cpu_resume.py and reference_dev32.npy by SHA; the active index cache receipt must
    verify and stay unchanged. models/category.{joblib,json} are kept if their frozen receipt verifies,
    else restored (copied) from cpu_resume/blas/v1_haswell_full/outputs/... after the same check,
    else left for the frozen code to rebuild under v1.
 2. Moves cpu_resume/probe, cpu_resume/category.json and cpu_resume/batch256_evidence to
    cpu_resume/batch/batch256_v1/before (label runs once).
 3. Runtime child (venv) checks v1 took effect: numpy X86_V4 off, OpenBLAS Haswell, torch AVX2.
 4. Probe child (venv, v1 env set before any import) runs the UNCHANGED restore_cpu_resume.category.
    Only two frozen attributes are wrapped while it runs: checked_data (to capture its own result)
    and evidence, for the probe directory only: the ORIGINAL evidence is called on the first 256
    original-order dev rows (same key, word checkpoint, category model) into batch256_evidence/dev;
    its catalog-wide word_docs/category_docs are hard-linked and the row arrays word_q/word_reviews/
    word_ids/category_q are sliced to the first 32 rows in probe/dev, with a frozen ltr.receipt. The
    32 rows passed in must equal the first 32 of the 256. feature_context, the tree gate and every
    other step are the frozen ones.
 5. Pass only if the tree gate passed AND all 312 columns allclose(reference, probe, 1e-5, 1e-5).
    Then cpu_resume/cpu_runtime.json (flags, probe_batch_queries=256, distributions, hashes) and
    launch-ltr + launch-nn with the same interpreter/environment. Else outputs move to
    batch/batch256_v1/outputs, exit 7, nothing launched. Numeric stdout only.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HELPER_SHA = "17f1cc9f2819dc62b981dceb6db4eb38bd252927c4f1813d3a26bbbb71b9dbac"
REFERENCE_SHA = "82a9c9ee19b14f3946d7e252f071c312322258539add5de75f653ee0fc53b9cd"
FP = "61f157f065f4f013fc7caf823febb91db054d7a0478d5ff69578a861d25fbbcd"
LTR, LABEL, BATCH, PROBE = "runs/ltr_rebuild_v1", "batch256_v1", 256, 32
ROW, CATALOG = ("word_q", "word_reviews", "word_ids", "category_q"), ("word_docs", "category_docs")
EVIDENCE = ("word_docs", "word_q", "word_reviews", "word_ids", "category_docs", "category_q")  # frozen order
V1 = {"NPY_DISABLE_CPU_FEATURES": "X86_V4", "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2",
      "MKL_NUM_THREADS": "2", "CUDA_VISIBLE_DEVICES": "", "USE_TF": "0", "PYTHONDONTWRITEBYTECODE": "1",
      "OPENBLAS_CORETYPE": "Haswell", "MKL_CBWR": "AVX2", "ATEN_CPU_CAPABILITY": "avx2", "DNNL_MAX_CPU_ISA": "AVX2"}
RUNTIME = r"""
import json, sys
import numpy, scipy.linalg, sklearn, torch, threadpoolctl
from numpy._core import _multiarray_umath as u
info = threadpoolctl.threadpool_info()
json.dump({"x86_v4": bool(u.__cpu_features__.get("X86_V4", False)),
           "torch_capability": torch.backends.cpu.get_cpu_capability(),
           "openblas": sorted({str(i.get("architecture")) for i in info if i.get("internal_api") == "openblas"})},
          open(sys.argv[1], "w"))
"""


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


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def receipt_ok(directory, stamp, names):
    """Frozen ltr.receipt format: {"key": FP, "artifacts": {name: sha}}."""
    if not (directory / stamp).is_file():
        return False
    value = read(directory / stamp)
    require(value["key"] == FP and set(value["artifacts"]) == set(names), 7)
    require(all((directory / n).is_file() and sha256(directory / n) == s for n, s in value["artifacts"].items()), 7)
    return True


def index_receipt(base):
    cache = base / LTR / "cache"
    require(receipt_ok(cache, "indexes.json", ("indexes.joblib", "reviewaware.joblib")), 3)
    return read(cache / "indexes.json")["artifacts"]


def ensure_model(base):
    """'kept' | 'restored' | 'rebuild' (frozen category_models rebuilds when no receipt)."""
    models = base / LTR / "models"
    if receipt_ok(models, "category.json", ("category.joblib",)):
        return "kept"
    require(not (models / "category.joblib").exists() and not (models / "category.json").exists(), 4)
    source = base / "cpu_resume" / "blas" / "v1_haswell_full" / "outputs" / LTR / "models"
    if not receipt_ok(source, "category.json", ("category.joblib",)):
        return "rebuild"
    models.mkdir(parents=True, exist_ok=True)
    for name in ("category.joblib", "category.json"):
        shutil.copyfile(source / name, models / name)
    require(receipt_ok(models, "category.json", ("category.joblib",)), 7)
    return "restored"


def movable(base):
    state = base / "cpu_resume"
    return [p for p in (state / "probe", state / "category.json", state / "batch256_evidence") if p.exists()]


def move_aside(base, dest):
    dest.mkdir(parents=True, exist_ok=False)
    moved = movable(base)
    for path in moved:
        os.replace(path, dest / path.relative_to(base / "cpu_resume"))
    return len(moved)


def variant_env(base_env):
    env = {k: v for k, v in base_env.items() if k not in V1}
    env.update(V1)
    return env


def runtime_ok(info):
    return (info.get("x86_v4") is False and bool(info.get("openblas"))
            and all(a.lower() == "haswell" for a in info["openblas"])
            and str(info.get("torch_capability")).lower() == "avx2")


def compare_reference(probe_path, reference_path):
    import numpy as np
    probe = np.load(probe_path, allow_pickle=False)
    reference = np.load(reference_path, allow_pickle=False)
    require(probe.shape == reference.shape == (32, 400, 312) and probe.dtype == reference.dtype == np.float32, 7)
    bad = ~np.isclose(reference, probe, rtol=1e-5, atol=1e-5)
    columns = [int(c) for c in np.flatnonzero(bad.any((0, 1)))]
    return {"max_abs_diff": float(np.max(np.abs(reference - probe))), "changed_columns": columns, "close": not columns}


# ------------------------------------------------------------------ probe child
def install(ltr, probe_dir, batch_dir):
    """Temporarily wrap frozen checked_data (capture) and evidence (probe directory only)."""
    original = (ltr.checked_data, ltr.evidence)
    captured, calls = {}, {"evidence": 0}

    def checked_data(args, mods):
        captured["data"] = original[0](args, mods)
        return captured["data"]

    def evidence(args, mods, directory, key, word_path, category_path, rows, state, classes):
        if Path(directory).resolve() != probe_dir.resolve():
            return original[1](args, mods, directory, key, word_path, category_path, rows, state, classes)
        catalog, train, test, fit, dev, audit, gold = captured["data"]
        first = [train[int(i)] for i in dev[:BATCH]]
        require(len(first) == BATCH and len(rows) == PROBE
                and [str(r["query_id"]) for r in rows] == [str(r["query_id"]) for r in first[:PROBE]], 7)
        original[1](args, mods, batch_dir, key, word_path, category_path, first, state, classes)
        np = ltr.np
        probe_dir.mkdir(parents=True, exist_ok=True)
        for name in ROW:
            value = np.load(batch_dir / f"{name}.npy", allow_pickle=False)
            require(len(value) == BATCH, 7)
            ltr.save_array(probe_dir / f"{name}.npy", np.ascontiguousarray(value[:PROBE]))
        for name in CATALOG:
            os.link(batch_dir / f"{name}.npy", probe_dir / f"{name}.npy")
        ltr.receipt(probe_dir / "evidence.json", key, [probe_dir / f"{n}.npy" for n in EVIDENCE])
        calls["evidence"] += 1

    ltr.checked_data, ltr.evidence = checked_data, evidence

    def restore():
        ltr.checked_data, ltr.evidence = original

    return restore, calls


def child(a):
    spec = importlib.util.spec_from_file_location("restore_cpu_resume", a.helper)
    helper = importlib.util.module_from_spec(spec)
    require(sha256(a.helper) == HELPER_SHA, 7)
    spec.loader.exec_module(helper)
    state = a.base / "cpu_resume"
    ltr = helper.frozen(a.base, "gpu_ltr_rebuild")
    restore, calls = install(ltr, state / "probe" / "dev", state / "batch256_evidence" / "dev")
    try:
        helper.category(argparse.Namespace(base=a.base, inbox=a.inbox, gpu_base=a.gpu_base))
    finally:
        restore()
    require(calls["evidence"] == 1, 7)
    emit(batch_probe_gate_passed=1, probe_batch_queries=BATCH)


# ------------------------------------------------------------------ parent
def run(a):
    base, state = a.base, a.base / "cpu_resume"
    require((state / "stage.json").is_file() and a.python.is_file(), 3)
    require(not (base / LTR / "prediction_receipt.json").exists() and not (state / "cpu_runtime.json").exists(), 4)
    require(sha256(a.helper) == HELPER_SHA and sha256(a.reference) == REFERENCE_SHA, 7)
    index = index_receipt(base)
    model = ensure_model(base)
    root = state / "batch" / LABEL
    move_aside(base, root / "before")
    env = variant_env(os.environ)
    out = root / "runtime.json"
    require(subprocess.call([str(a.python), "-c", RUNTIME, str(out)], env=env) == 0, 10)
    info = read(out)
    require(runtime_ok(info), 10)
    common = ["--base", str(base), "--inbox", str(a.inbox), "--gpu-base", str(a.gpu_base), "--helper", str(a.helper)]
    code = subprocess.call([str(a.python), "-u", str(Path(__file__).resolve()), "child"] + common, env=env)
    require(index_receipt(base) == index, 7)
    check = compare_reference(state / "probe" / "dev" / "features.npy", a.reference) if code == 0 else None
    if check is not None:
        emit(reference_max_abs_diff=check["max_abs_diff"], reference_changed_columns=check["changed_columns"])
    record = {"label": LABEL, "exit": code, "reference": check, "runtime": info, "model": model, "index": index}
    atomic_json(root / "result.json", record)
    if code != 0 or not check["close"]:
        move_aside(base, root / "outputs")
        emit(batch_probe_passed=0, gate_exit=code)
        raise Fail(7 if code in (0, 7) else code)
    listing = subprocess.check_output([str(a.python), "-c", "import json,importlib.metadata as m;"
        "print(json.dumps(sorted({d.metadata['Name']+'=='+d.version for d in m.distributions()})))"], env=env)
    atomic_json(state / "cpu_runtime.json", {"interpreter": str(a.python), "selected": "v1_haswell_full", **record,
                "probe_batch_queries": BATCH, "environment_flags": dict(V1), "distributions": json.loads(listing),
                "reference_sha256": REFERENCE_SHA, "category_gate": read(state / "category.json")})
    for command in ("launch-ltr", "launch-nn"):
        launched = subprocess.call([str(a.python), "-u", str(a.helper)] + common[:6] + [command], env=env)
        require(launched == 0, launched or 1)
    emit(batch_probe_passed=1, launched=2)


# ------------------------------------------------------------------ synthetic self-test
def self_test(a):
    import numpy as np
    import types
    checks = 0
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        base = Path(tmp)
        state, models = base / "cpu_resume", base / LTR / "models"
        def write_model(directory, payload=b"NB"):
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "category.joblib").write_bytes(payload)
            atomic_json(directory / "category.json", {"key": FP, "artifacts": {"category.joblib": hashlib.sha256(payload).hexdigest()}})
        def code(fn):
            try:
                fn()
            except Fail as e:
                return e.code
            return 0
        env = variant_env({"HOME": "h", "MKL_CBWR": "stale"})
        require(env["MKL_CBWR"] == "AVX2" and env["NPY_DISABLE_CPU_FEATURES"] == "X86_V4" and env["HOME"] == "h"); checks += 1
        require(runtime_ok({"x86_v4": False, "openblas": ["Haswell"], "torch_capability": "AVX2"})
                and not runtime_ok({"x86_v4": False, "openblas": ["SkylakeX"], "torch_capability": "AVX2"})
                and not runtime_ok({"x86_v4": False, "openblas": ["Haswell"], "torch_capability": "AVX512"})); checks += 1
        require(ensure_model(base) == "rebuild"); checks += 1
        write_model(state / "blas" / "v1_haswell_full" / "outputs" / LTR / "models")
        require(ensure_model(base) == "restored" and ensure_model(base) == "kept"
                and (state / "blas" / "v1_haswell_full" / "outputs" / LTR / "models" / "category.joblib").is_file()); checks += 1
        (models / "category.joblib").write_bytes(b"tampered")
        require(code(lambda: ensure_model(base)) == 7); checks += 1
        (state / "probe" / "dev").mkdir(parents=True); (state / "category.json").write_text("{}")
        require(move_aside(base, state / "batch" / LABEL / "before") == 2 and not movable(base)
                and (state / "batch" / LABEL / "before" / "category.json").is_file()); checks += 1
        # evidence wrapper with a fake frozen module
        probe, batch = state / "probe" / "dev", state / "batch256_evidence" / "dev"
        seen = []
        def original_evidence(args, mods, directory, key, wp, cp, rows, st, classes):
            seen.append((Path(directory), len(rows)))
            directory.mkdir(parents=True, exist_ok=True)
            n = len(rows)
            for name, shape in (("word_docs", (50, 4)), ("word_q", (n, 4)), ("word_reviews", (n, 5, 4)),
                                ("word_ids", (n, 3)), ("category_docs", (50, 2)), ("category_q", (n, 2))):
                np.save(directory / f"{name}.npy", np.arange(np.prod(shape), dtype=np.float32).reshape(shape))
        def save_array(path, value):
            np.save(path, value)
        def receipt(path, key, files):
            atomic_json(path, {"key": key, "artifacts": {p.name: sha256(p) for p in files}})
        train = [{"query_id": f"q{i}"} for i in range(400)]
        dev = np.arange(300, dtype=np.int64)
        ltr = types.SimpleNamespace(np=np, save_array=save_array, receipt=receipt, evidence=original_evidence,
                                    checked_data=lambda args, mods: (None, train, None, None, dev, None, None))
        restore, calls = install(ltr, probe, batch)
        ltr.checked_data(None, None)
        ltr.evidence(None, None, probe, FP, None, None, [train[i] for i in range(PROBE)], None, None)
        require(seen == [(batch, BATCH)] and calls["evidence"] == 1
                and np.load(probe / "word_q.npy").shape == (PROBE, 4) and np.load(probe / "word_reviews.npy").shape == (PROBE, 5, 4)
                and np.array_equal(np.load(probe / "category_q.npy"), np.load(batch / "category_q.npy")[:PROBE])
                and os.path.samefile(probe / "word_docs.npy", batch / "word_docs.npy")
                and set(read(probe / "evidence.json")["artifacts"]) == {f"{n}.npy" for n in EVIDENCE}); checks += 1
        other = state / "other"
        ltr.evidence(None, None, other, FP, None, None, [train[0]], None, None)
        require(seen[-1] == (other, 1)); checks += 1                       # non-probe calls pass through
        shutil.rmtree(probe)
        require(code(lambda: ltr.evidence(None, None, probe, FP, None, None, [train[i + 1] for i in range(PROBE)],
                                           None, None)) == 7); checks += 1   # rows must be the first 32
        restore()
        require(ltr.evidence is original_evidence); checks += 1
        ref = np.zeros((32, 400, 312), np.float32); pr = ref.copy(); pr[0, 0, 304] = .5 / 399
        np.save(base / "r.npy", ref); np.save(base / "p.npy", pr)
        require(compare_reference(base / "p.npy", base / "r.npy")["changed_columns"] == [304]); checks += 1
    emit(self_test_passed=1, checks=checks)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("run", "child", "self-test"))
    p.add_argument("--base", type=Path, default=Path("/content/final_cpu_20261120"))
    p.add_argument("--inbox", type=Path, default=Path("/content/cpu_resume_inbox"))
    p.add_argument("--gpu-base", type=Path, default=Path("/content/final_gpu_20261120"))
    p.add_argument("--helper", type=Path, default=Path("/content/cpu_resume_inbox/restore_cpu_resume.py"))
    p.add_argument("--python", type=Path, default=Path("/content/final_cpu_20261120/exact_cpu_venv/bin/python"))
    p.add_argument("--reference", type=Path, default=Path("/content/cpu_resume_inbox/reference_dev32.npy"))
    a = p.parse_args(argv)
    try:
        {"run": run, "child": child, "self-test": self_test}[a.command](a)
        return 0
    except Exception as error:
        value = getattr(error, "code", 1)
        value = value if isinstance(value, int) else 1
        emit(error_code=value)
        return value


if __name__ == "__main__":
    sys.exit(main())

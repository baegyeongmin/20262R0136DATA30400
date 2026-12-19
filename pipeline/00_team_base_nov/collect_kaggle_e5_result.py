"""Read-only selective collection of three EXACT PM kernels/versions, after COMPLETE.

    python collect_kaggle_e5_result.py collect --kind dual
    python collect_kaggle_e5_result.py collect --kind query --output-dir output/kaggle_20261123/QUERY
    python collect_kaggle_e5_result.py collect --kind large --include-products
    python collect_kaggle_e5_result.py self-test

SDK source inspected: official kaggle2.2.5 api/kaggle_api_extended.py,
kernels_status, kernels_output, download_file, _kernel_version_label; typed
ApiListKernelSessionOutputRequest and KernelWorkerStatus.COMPLETE. The high-level
kernels_output also saves an UNREQUESTED log, so this uses its official typed
listing + SDK download_file(stream) path instead. Signed URLs never enter logs,
receipts or exception output. No SDK imports/auth/network in synthetic tests.

Only owner pure30101 and dual v3/query v2/large v2 below can be contacted.
Metadata is small and retained for rejected models; accepted models additionally
get dev/test scores and best_dev.npy. --include-products permits only dual
best_products.npy or large anchors/products.npy. No weights, last.pt, tokens,
vocabulary, reviews, logs, training arrays, jobs, submissions or mutations.
Local root is strictly output/kaggle_20261123 descendants. Existing different
files cause failure; identical files are reused. All payloads are SHA-verified
before atomic no-overwrite publication. Output contains aggregates/hashes only.
Errors2 CLI/path,3 missing,4 incomplete/conflicting destination,7 integrity.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
SDK_VERSION = "2.2.5"
SPECS = {
    "dual": {"kernel": "pure30101/data304-private-e5-dual-20261123/3", "prefix": "e5_dual", "version": 3},
    "query": {"kernel": "pure30101/data304-query-full-20261123/2", "prefix": "e5_query_full", "version": 2},
    "large": {"kernel": "pure30101/data304-large-query-20261123/2", "prefix": "e5_large_query", "version": 2},
}
BOOTSTRAP = ("selection.json", "checkpoint_manifest.json")
METADATA = ("epoch0_comparison.json", "identity.json", "environment.json")
ACCEPTED = ("dev_pool_scores.npz", "test_pool_scores.npz", "best_dev.npy")
METRICS = ("full_r1", "full_r10", "full_r200", "pool_r10")


class Error(Exception):
    def __init__(self, code): self.code = code


class NumericParser(argparse.ArgumentParser):
    def error(self, message): raise Error(2)


def require(value, code=7):
    if not value: raise Error(code)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""): h.update(block)
    return h.hexdigest()


def sha_bytes(value): return hashlib.sha256(value).hexdigest()
def encoded(value): return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")
def read(path): return json.loads(Path(path).read_text(encoding="utf-8-sig"))
def valid_sha(value): return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def remote_safe(value):
    require(isinstance(value, str) and value and "\\" not in value and ":" not in value and "\x00" not in value, 7)
    require(not PurePosixPath(value).is_absolute() and all(p not in ("", ".", "..") for p in value.split("/")), 7)
    return value


def guard_output(path):
    root = (ROOT / "output/kaggle_20261123").resolve()
    path = Path(path).expanduser().resolve()
    require(path != root and path.is_relative_to(root), 2)
    return path


def local_path(root, name):
    remote_safe(name)
    path = (root / name).resolve()
    require(path.is_relative_to(root) and path != root, 2)
    return path


def file_record(path): return {"size": path.stat().st_size, "sha256": sha(path)}


def verify(path, expected):
    require(path.is_file(), 3)
    require(isinstance(expected, dict) and type(expected.get("size")) is int and expected["size"] >= 0
        and valid_sha(expected.get("sha256")) and file_record(path) == {k: expected[k] for k in ("size", "sha256")}, 7)


@contextlib.contextmanager
def silent():
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()): yield


def output_request(request_type, reference, token=None):
    require(reference in {s["kernel"] for s in SPECS.values()}, 2)
    owner, slug, version = reference.split("/")
    request = request_type()
    request.user_name, request.kernel_slug = owner, slug
    request.version_label = "v" + version
    request.page_size = 20  # official kernels_output default; server rejects 1000
    if token: request.page_token = token
    return request


class OfficialSDK:
    """Only status/list/read. URLs remain opaque private SDK objects in memory."""
    def __init__(self):
        import importlib.metadata
        require(importlib.metadata.version("kaggle") == SDK_VERSION, 7)
        with silent():
            from kaggle.api.kaggle_api_extended import KaggleApi
            self.api = KaggleApi(); self.api.authenticate()

    def status(self, reference):
        with silent(): result = self.api.kernels_status(reference)
        return result.status.name

    def list_outputs(self, reference):
        from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest
        entries, token, seen = {}, None, set()
        while True:
            request = output_request(ApiListKernelSessionOutputRequest, reference, token)
            with silent(), self.api.build_kaggle_client() as client:
                response = client.kernels.kernels_api_client.list_kernel_session_output(request)
            for item in response.files or []:
                name = remote_safe(item.file_name)
                require(name not in entries, 7); entries[name] = item
            token = response.next_page_token
            if not token: break
            require(token not in seen and len(seen) < 1000, 7); seen.add(token)
        return entries  # response.log deliberately ignored; never saved or printed

    def download(self, opaque_item, destination):
        import requests
        # Mirrors official kernels_output's streaming path, without automatic logs.
        with silent(), requests.get(opaque_item.url, stream=True, timeout=300) as response:
            response.raise_for_status()
            self.api.download_file(response, str(destination), None, quiet=True, resume=False)


def selection_complete(selection, manifest):
    require(type(selection.get("accepted")) is bool and selection["audit_used"] is False
        and selection["selection_biased_dev"] is True and type(selection["fixed_schedule_updates"]) is int
        and selection["fixed_schedule_updates"] == 750
        and type(manifest["epoch"]) is int and manifest["epoch"] in (2, 3), 7)
    history = selection["history"]
    require(isinstance(history, list) and len(history) == manifest["epoch"] + 1
        and all(isinstance(h, dict) and set(h) == set(METRICS) and all(type(h[n]) in (int, float)
            and math.isfinite(h[n]) and 0 <= h[n] <= 1 for n in METRICS) for h in history)
        and (len(history) == 4) == (history[2]["pool_r10"] > history[1]["pool_r10"]), 7)
    chosen = max(range(len(history)), key=lambda n: history[n]["pool_r10"])
    require(type(selection["selected_epoch"]) is int and selection["selected_epoch"] == chosen
        and selection["accepted"] is (history[chosen]["pool_r10"] > history[0]["pool_r10"])
        and valid_sha(selection["checkpoint_sha256"])
        and selection["best"]["epoch"] == chosen
        and selection["best"]["checkpoint_sha256"] == selection["checkpoint_sha256"]
        and all(selection["best"][n] == history[chosen][n] for n in METRICS), 7)


def publish(source, target, expected):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists(): verify(target, expected); return False
    # Same-filesystem hardlink publication is atomic and never overwrites a race.
    try: os.link(source, target)
    except FileExistsError: verify(target, expected); return False
    verify(target, expected)
    return True


def collect(kind, output, include_products=False, backend=None):
    require(kind in SPECS and (not include_products or kind in ("dual", "large")), 2)
    spec = SPECS[kind]; output = guard_output(output)
    backend = backend if backend is not None else OfficialSDK()
    require(backend.status(spec["kernel"]) == "COMPLETE", 4)  # before any download
    entries = backend.list_outputs(spec["kernel"])
    for name in entries: remote_safe(name)
    required_meta = METADATA + (("anchors/derivation.json",) if kind == "large" else ())
    all_names = set(BOOTSTRAP + required_meta + ACCEPTED + (("best_products.npy",) if kind == "dual"
        else ("anchors/products.npy",) if kind == "large" else ()))
    remote = {name: spec["prefix"] + "/" + name for name in all_names}
    require(all(remote[n] in entries for n in BOOTSTRAP), 3)
    output.mkdir(parents=True, exist_ok=True)
    transfers, reused = 0, 0
    with tempfile.TemporaryDirectory(prefix=".collect_stage_", dir=output) as temporary:
        staging = Path(temporary).resolve(); require(staging.parent == output, 2)
        sources, records = {}, {}
        for name in BOOTSTRAP:  # deliberately FIRST, in this order
            target = local_path(staging, name)
            backend.download(entries[remote[name]], target); transfers += 1
            require(target.is_file(), 3); sources[name] = target; records[name] = file_record(target)
        selection, manifest = read(sources["selection.json"]), read(sources["checkpoint_manifest.json"])
        selection_complete(selection, manifest)
        files = manifest["files"]
        require("selection.json" in files and "best_encoder.pt" in files, 3)
        verify(sources["selection.json"], files["selection.json"])
        require(files["best_encoder.pt"]["sha256"] == selection["checkpoint_sha256"], 7)
        selected = list(required_meta) + (list(ACCEPTED) if selection["accepted"] else [])
        if include_products and selection["accepted"]:
            selected.append("best_products.npy" if kind == "dual" else "anchors/products.npy")
        require(all(name in all_names and remote[name] in entries and name in files for name in selected), 3)
        for name in selected:
            final = local_path(output, name); expected = files[name]
            if final.is_file(): verify(final, expected); sources[name] = final; reused += 1
            else:
                target = local_path(staging, name); target.parent.mkdir(parents=True, exist_ok=True)
                backend.download(entries[remote[name]], target); transfers += 1
                verify(target, expected); sources[name] = target
            records[name] = {n: expected[n] for n in ("size", "sha256")}
        require(records["epoch0_comparison.json"]["sha256"] == selection["epoch0_parity_sha256"]
            and read(sources["identity.json"]) == selection["identity"], 7)
        if selection["accepted"] and "dev_vectors_sha256" in selection["best"]:
            require(records["best_dev.npy"]["sha256"] == selection["best"]["dev_vectors_sha256"], 7)
        if kind == "large":
            identity = selection["identity"]; derivation = read(sources["anchors/derivation.json"])
            require(records["anchors/derivation.json"]["sha256"] == identity["anchor_receipt_sha256"]
                and derivation["sealed"] is True and derivation["products_trainable"] is False
                and derivation["derived_by_pristine_encoder"] is True, 7)
            for name, key in (("products.npy", "derived_products_sha256"), ("dev_reference.npy", "epoch0_reference_sha256")):
                require(derivation["files"][name] == files["anchors/" + name]
                    and derivation["files"][name]["sha256"] == identity[key], 7)
        proof = {"version": 1, "kind": kind, "kernel": spec["kernel"], "remote_status": "COMPLETE",
            "sdk_version": SDK_VERSION, "accepted": selection["accepted"], "selected_epoch": selection["selected_epoch"],
            "checkpoint_sha256": selection["checkpoint_sha256"], "files": records,
            "include_products": include_products, "source_sha256": sha(Path(__file__)),
            "network_read_only": True, "weights_downloaded": False, "job_launched": False,
            "model_inference": False, "kaggle_score_claimed": False}
        receipt = "collection_with_products_receipt.json" if include_products else "collection_receipt.json"
        sources[receipt] = local_path(staging, receipt); sources[receipt].write_bytes(encoded(proof))
        records_to_publish = {**records, receipt: file_record(sources[receipt])}
        # Check EVERY existing destination before publishing ANY additional file.
        for name, expected in records_to_publish.items():
            target = local_path(output, name)
            if target.exists(): verify(target, expected)
        for name, expected in records_to_publish.items():
            target = local_path(output, name)
            if sources[name] != target and not publish(sources[name], target, expected): reused += 1
    return {"collection_complete": 1, "kind": kind, "version": spec["version"],
        "accepted": int(selection["accepted"]), "files": len(records), "transferred_files": transfers,
        "reused_files": reused, "bytes": sum(v["size"] for v in records.values()),
        "receipt_sha256": sha(output / receipt)}


def self_test():
    from unittest.mock import patch
    checks = 0
    class Request: pass
    for spec in SPECS.values():
        request = output_request(Request, spec["kernel"], "synthetic-next-page")
        owner, slug, version = spec["kernel"].split("/")
        require((request.user_name, request.kernel_slug, request.version_label, request.page_size, request.page_token)
            == (owner, slug, "v" + version, 20, "synthetic-next-page"))
    checks += 1
    class Fake:
        def __init__(self, blobs, status="COMPLETE"):
            self.blobs, self.state, self.calls = blobs, status, []
        def status(self, reference): require(reference in {s["kernel"] for s in SPECS.values()}); return self.state
        def list_outputs(self, reference): return {n: n for n in self.blobs}
        def download(self, item, destination): self.calls.append(item); destination.write_bytes(self.blobs[item])
    def fails(fn, code):
        try: fn()
        except Error as error: require(error.code == code)
        else: require(False)
    with tempfile.TemporaryDirectory(prefix="e5_collect_synthetic_") as temporary:
        root = Path(temporary)
        with patch(__name__ + ".ROOT", root):
            prefix = SPECS["query"]["prefix"] + "/"
            identity = {"synthetic_identity": True}
            history = [{"full_r1": .2, "full_r10": .5, "full_r200": .9, "pool_r10": v} for v in (.511, .6, .59)]
            payloads = {"epoch0_comparison.json": encoded({"synthetic_parity": True}),
                "identity.json": encoded(identity), "environment.json": encoded({"synthetic_environment": True}),
                "dev_pool_scores.npz": b"synthetic-dev", "test_pool_scores.npz": b"synthetic-test", "best_dev.npy": b"synthetic-vectors"}
            selection = {"accepted": True, "audit_used": False, "selection_biased_dev": True,
                "fixed_schedule_updates": 750, "history": history, "selected_epoch": 1, "identity": identity,
                "checkpoint_sha256": "a" * 64, "epoch0_parity_sha256": sha_bytes(payloads["epoch0_comparison.json"]),
                "best": {"epoch": 1, **history[1], "checkpoint_sha256": "a" * 64,
                    "dev_vectors_sha256": sha_bytes(payloads["best_dev.npy"])}}
            payloads["selection.json"] = encoded(selection)
            files = {n: {"size": len(b), "sha256": sha_bytes(b)} for n, b in payloads.items()}
            files["best_encoder.pt"] = {"size": 1, "sha256": "a" * 64}
            payloads["checkpoint_manifest.json"] = encoded({"epoch": 2, "step": 500, "files": files})
            blobs = {prefix + n: b for n, b in payloads.items()}; blobs[prefix + "last.pt"] = b"FORBIDDEN"
            out = root / "output/kaggle_20261123/query"
            api = Fake(blobs); result = collect("query", out, backend=api)
            require(result["files"] == 8 and api.calls[:2] == [prefix + n for n in BOOTSTRAP]
                and prefix + "last.pt" not in api.calls and not (out / "last.pt").exists()); checks += 1
            before = {n: (out / n).read_bytes() for n in payloads}
            result = collect("query", out, backend=Fake(blobs))
            require(result["transferred_files"] == 2 and all((out / n).read_bytes() == b for n, b in before.items())); checks += 1
            api = Fake(blobs, "RUNNING")
            fails(lambda: collect("query", root / "output/kaggle_20261123/running", backend=api), 4)
            require(not api.calls); checks += 1
            fails(lambda: collect("query", root / "escape", backend=Fake(blobs)), 2); checks += 1
            fails(lambda: collect("query", out, include_products=True, backend=Fake(blobs)), 2); checks += 1
            corrupt = dict(blobs); corrupt[prefix + "best_dev.npy"] = b"wrong"
            fails(lambda: collect("query", root / "output/kaggle_20261123/corrupt", backend=Fake(corrupt)), 7); checks += 1
            missing = dict(blobs); missing.pop(prefix + "test_pool_scores.npz")
            fails(lambda: collect("query", root / "output/kaggle_20261123/missing", backend=Fake(missing)), 3); checks += 1
            traversal = dict(blobs); traversal["../escape"] = b"bad"
            fails(lambda: collect("query", root / "output/kaggle_20261123/traversal", backend=Fake(traversal)), 7); checks += 1
            def resealed(changed_payloads, remote_prefix=prefix):
                copied = dict(changed_payloads)
                copied_files = {n: {"size": len(b), "sha256": sha_bytes(b)} for n, b in copied.items()
                    if n != "checkpoint_manifest.json"}
                copied_files["best_encoder.pt"] = {"size": 1, "sha256": "a" * 64}
                copied["checkpoint_manifest.json"] = encoded({"epoch": 2, "step": 500, "files": copied_files})
                return {remote_prefix + n: b for n, b in copied.items()}
            changed = json.loads(json.dumps(selection)); changed["best"]["dev_vectors_sha256"] = "b" * 64
            altered = {**payloads, "selection.json": encoded(changed)}
            fails(lambda: collect("query", root / "output/kaggle_20261123/selection-mismatch",
                backend=Fake(resealed(altered))), 7); checks += 1
            rejected = json.loads(json.dumps(selection))
            rejected["history"][1]["pool_r10"] = .50; rejected["history"][2]["pool_r10"] = .49
            rejected["accepted"], rejected["selected_epoch"] = False, 0
            rejected["best"] = {"epoch": 0, **rejected["history"][0], "checkpoint_sha256": "a" * 64}
            rejected_api = Fake(resealed({**payloads, "selection.json": encoded(rejected)}))
            result = collect("query", root / "output/kaggle_20261123/rejected", backend=rejected_api)
            require(result["accepted"] == 0 and result["files"] == 5
                and not any(prefix + name in rejected_api.calls for name in ACCEPTED)); checks += 1
            products, reference = b"synthetic-large-products", b"synthetic-large-reference"
            derived = encoded({"sealed": True, "products_trainable": False, "derived_by_pristine_encoder": True,
                "files": {n: {"size": len(b), "sha256": sha_bytes(b)} for n, b in
                    (("products.npy", products), ("dev_reference.npy", reference))}})
            large_identity = {"anchor_receipt_sha256": sha_bytes(derived), "derived_products_sha256": sha_bytes(products),
                "epoch0_reference_sha256": sha_bytes(reference)}
            large_selection = {**selection, "identity": large_identity}
            large_payloads = {**payloads, "identity.json": encoded(large_identity), "selection.json": encoded(large_selection),
                "anchors/derivation.json": derived, "anchors/products.npy": products, "anchors/dev_reference.npy": reference}
            large_prefix = SPECS["large"]["prefix"] + "/"; large_blobs = resealed(large_payloads, large_prefix)
            large_api = Fake(large_blobs); large_out = root / "output/kaggle_20261123/large"
            result = collect("large", large_out, backend=large_api)
            require(result["files"] == 9 and not (large_out / "anchors/products.npy").exists()
                and large_prefix + "anchors/dev_reference.npy" not in large_api.calls); checks += 1
            large_api = Fake(large_blobs)
            result = collect("large", large_out, include_products=True, backend=large_api)
            require(result["files"] == 10 and (large_out / "anchors/products.npy").read_bytes() == products
                and not (large_out / "anchors/dev_reference.npy").exists()); checks += 1
            fails(lambda: collect("other", root / "output/kaggle_20261123/other", backend=Fake(blobs)), 2); checks += 1
            (out / "best_dev.npy").write_bytes(b"different-existing")
            fails(lambda: collect("query", out, backend=Fake(blobs)), 7)
            require((out / "best_dev.npy").read_bytes() == b"different-existing"); checks += 1
    print(json.dumps({"self_test_passed": 1, "checks": checks, "network_executed": 0}), flush=True)


def main(argv=None):
    parser = NumericParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True, parser_class=NumericParser)
    p = sub.add_parser("collect"); p.add_argument("--kind", choices=tuple(SPECS), required=True)
    p.add_argument("--output-dir", type=Path); p.add_argument("--include-products", action="store_true")
    sub.add_parser("self-test")
    try:
        args = parser.parse_args(argv)
        if args.command == "self-test": self_test()
        else:
            output = args.output_dir or ROOT / f"output/kaggle_20261123/collected/{args.kind}_v{SPECS[args.kind]['version']}"
            print(json.dumps(collect(args.kind, output, args.include_products), sort_keys=True), flush=True)
        return 0
    except KeyboardInterrupt: print('{"interrupted":1}'); return 130
    except BaseException as error:
        code = getattr(error, "code", 1)
        if type(code) is not int or code <= 0 or code > 255: code = 1
        print(json.dumps({"error_code": code, "error_type": type(error).__name__}), flush=True); return code


if __name__ == "__main__": sys.exit(main())

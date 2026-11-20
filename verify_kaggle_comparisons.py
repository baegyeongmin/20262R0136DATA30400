"""Preflight the three required Kaggle comparison CSVs before uploading them (no score claimed).

    python verify_kaggle_comparisons.py self-test
    python verify_kaggle_comparisons.py [--data-dir D] [--copy-missing] [--overwrite]

Checks output/kaggle_comparisons/{bm25,dense,fine_tuning}/2025320605_final.csv, the copies
package_submission.py made of output/2025320605_{bm25,dense,finetuned}.csv:
  * the original exists and the copy is byte-identical (equal SHA-256);
  * header query_id,item_id_1..item_id_10; exactly 19,858 rows in test_queries.json order;
    ten distinct item ids per row, all in catalog.json; no extra columns;
  * the frozen verify_submission.verify also passes (run quietly, report to a temp file).
A missing copy is reported, never silently recreated; --copy-missing restores it as a
byte copy of the original and then verifies it. Per-method notes (retrieval method, source
script, model provenance, checkpoint availability) come from local source/receipt metadata
only. Writes output/kaggle_comparisons/verification.json (refuses to overwrite without
--overwrite). Reads the dataset JSON only to obtain query order and catalog ids; never
prints ids or text. Exit codes: 0 all verified, 1 unexpected, 3 missing file, 7 mismatch.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output"
COMPARISONS = OUT / "kaggle_comparisons"
HEADER = ["query_id"] + [f"item_id_{i}" for i in range(1, 11)]
ROWS = 19858
METHODS = {
    "bm25": {"original": "2025320605_bm25.csv", "script": "lexical.py",
             "method": "BM25 over catalog metadata (CountVectorizer unigrams+bigrams, min_df 2, k1 1.2, b 0.65); "
                       "query = log-tf of the five concatenated reviews; full 50,000-product catalog; top 10",
             "receipts": ["output/lexical_dev_metrics.json"], "checkpoints": []},
    "dense": {"original": "2025320605_dense.csv", "script": "dense.py",
              "method": "Frozen sentence-transformers/msmarco-MiniLM-L6-cos-v5 (CPU dynamic INT8), mean pooling, "
                        "equal token budget per review, max length 192; exact cosine search over the full catalog; top 10",
              "receipts": ["output/dense_dev_metrics.json", "model_provenance.json"],
              "checkpoints": ["cache/dense_products.npy"]},
    "fine_tuning": {"original": "2025320605_finetuned.csv", "script": "adapter.py",
                    "method": "Learning-to-rank fine-tuning of residual query/document retrieval HEADS over the FROZEN "
                              "MiniLM backbone (contrastive loss, in-batch + mined lexical/dense negatives, fit 16k, "
                              "dev early stopping). Not full transformer fine-tuning, not LightGBM, not a cross-encoder "
                              "(README: 'The pretrained transformer is frozen; this is head/adapter fine-tuning').",
                    "receipts": ["output/adapter_history.json", "model_provenance.json"],
                    "checkpoints": ["cache/adapter.pt"]},
}


class PreflightError(Exception):
    def __init__(self, code):
        self.code = code


def require(condition, code=7):
    if not condition:
        raise PreflightError(code)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def check_rows(path, test_ids, catalog_ids):
    """Pure contract check; returns counts only (never ids)."""
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        require(next(reader, None) == HEADER)
        count = 0
        for count, row in enumerate(reader, 1):
            require(count <= len(test_ids) and len(row) == 11 and row[0] == test_ids[count - 1])
            ids = row[1:]
            require(len(set(ids)) == 10 and all(i in catalog_ids for i in ids))
    require(count == len(test_ids))
    return {"rows": count, "columns": 11, "distinct_ids_per_row": 10, "query_order": "matches test_queries.json",
            "catalog_membership": "all valid"}


def file_info(relative):
    path = ROOT / relative
    return {"path": relative, "exists": path.is_file(), "sha256": sha256(path) if path.is_file() else None}


def receipt_summary(relative):
    """Small numeric/provenance fields only."""
    info = file_info(relative)
    if not info["exists"]:
        return info
    value = json.loads((ROOT / relative).read_text(encoding="utf-8"))
    keep = {}
    for key in ("model", "revision", "best_epoch", "best_recall@10", "recall@10", "training_scope", "fine_tuning",
                "documented_finetuning_data"):
        if key in value and isinstance(value[key], (str, int, float)):
            keep[key] = value[key]
    if relative.endswith("lexical_dev_metrics.json") and isinstance(value.get("bm25"), dict):
        keep["bm25_dev_recall@10"] = value["bm25"].get("recall@10")
    info["fields"] = keep
    return info


def verify_method(name, spec, test_ids, catalog_ids, frozen_verify, copy_missing):
    original = OUT / spec["original"]
    copy = COMPARISONS / name / "2025320605_final.csv"
    result = {"method": name, "retrieval_method": spec["method"], "source_script": spec["script"],
              "source_script_sha256": sha256(ROOT / spec["script"]) if (ROOT / spec["script"]).is_file() else None,
              "original": str(original.relative_to(ROOT)).replace("\\", "/"),
              "copy": str(copy.relative_to(ROOT)).replace("\\", "/"),
              "receipts": [receipt_summary(r) for r in spec["receipts"]],
              "checkpoints": [file_info(c) for c in spec["checkpoints"]], "copy_restored": False}
    require(original.is_file(), 3)
    result["original_sha256"] = sha256(original)
    if not copy.is_file():
        result["copy_status"] = "missing"
        if not copy_missing:
            result["verified"] = False
            return result
        copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original, copy)
        result["copy_restored"] = True
    result["copy_sha256"] = sha256(copy)
    require(result["copy_sha256"] == result["original_sha256"])  # byte-identical copy
    result["contract"] = check_rows(copy, test_ids, catalog_ids)
    if frozen_verify is not None:
        with tempfile.TemporaryDirectory() as temporary, contextlib.redirect_stdout(io.StringIO()):
            report = frozen_verify(copy, report_path=Path(temporary) / "report.json")
        require(report["rows"] == ROWS and report["sha256"] == result["copy_sha256"])
        result["frozen_verify_submission"] = "passed"
    result["copy_status"] = "present"
    result["verified"] = True
    return result


def run(args):
    target = COMPARISONS / "verification.json"
    require(args.overwrite or not target.exists(), 3)
    if args.data_dir is not None:
        os.environ["PROJECT_DATA"] = str(args.data_dir)
    import common  # noqa: E402  (reads PROJECT_DATA at import)
    from verify_submission import verify
    catalog, _, test = common.load_data()
    test_ids = [str(r["query_id"]) for r in test]
    catalog_ids = {str(r["item_id"]) for r in catalog}
    require(len(test_ids) == ROWS and len(catalog_ids) == 50000)
    results = [verify_method(name, spec, test_ids, catalog_ids, verify, args.copy_missing)
               for name, spec in METHODS.items()]
    report = {"methods": results, "all_verified": all(r["verified"] for r in results),
              "data_sha256": {n: sha256(common.DATA / n) for n in ("catalog.json", "test_queries.json")},
              "verifier_sha256": sha256(Path(__file__)), "kaggle_scores": "not measured by this helper",
              "note": "CSV copies created by package_submission.py from output/2025320605_<suffix>.csv"}
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, target)
    print(json.dumps({"all_verified": int(report["all_verified"]), "methods": len(results),
                      "missing_copies": sum(r["copy_status"] == "missing" for r in results),
                      "restored_copies": sum(r["copy_restored"] for r in results)}), flush=True)
    return 0 if report["all_verified"] else 7


def self_test():
    """Synthetic tiny CSVs only; no dataset, no real submission."""
    test_ids = [f"T{i}" for i in range(3)]
    catalog = {f"P{i}" for i in range(40)}
    rows = [[q] + [f"P{j + 10 * k}" for j in range(10)] for k, q in enumerate(test_ids)]
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)

        def write(name, header=HEADER, body=rows, bom=False):
            path = root / name
            with path.open("w", encoding="utf-8-sig" if bom else "utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(header)
                writer.writerows(body)
            return path

        assert check_rows(write("ok.csv"), test_ids, catalog)["rows"] == 3
        assert check_rows(write("bom.csv", bom=True), test_ids, catalog)["rows"] == 3
        bad = {
            "header": dict(header=HEADER[:-1] + ["item_id_x"]),
            "order": dict(body=[rows[1], rows[0], rows[2]]),
            "duplicate": dict(body=[rows[0][:10] + [rows[0][1]], rows[1], rows[2]]),
            "unknown": dict(body=[rows[0][:10] + ["P999"], rows[1], rows[2]]),
            "extra_column": dict(body=[rows[0] + ["x"], rows[1], rows[2]]),
            "short": dict(body=rows[:2]),
            "long": dict(body=rows + [rows[0]]),
        }
        for name, kwargs in bad.items():
            try:
                check_rows(write(f"{name}.csv", **kwargs), test_ids, catalog)
            except PreflightError as error:
                assert error.code == 7, name
            else:
                raise AssertionError(f"{name} accepted")
        # Copy identity and missing-copy handling on a synthetic layout.
        global OUT, COMPARISONS, ROOT
        saved = (ROOT, OUT, COMPARISONS)
        ROOT, OUT = root, root / "output"
        COMPARISONS = OUT / "kaggle_comparisons"
        try:
            OUT.mkdir()
            spec = {"original": "orig.csv", "method": "synthetic", "script": "none.py", "receipts": [],
                    "checkpoints": ["cache/absent.pt"]}
            shutil.copyfile(root / "ok.csv", OUT / "orig.csv")
            missing = verify_method("m", spec, test_ids, catalog, None, copy_missing=False)
            assert missing["copy_status"] == "missing" and missing["verified"] is False
            assert missing["checkpoints"][0]["exists"] is False
            restored = verify_method("m", spec, test_ids, catalog, None, copy_missing=True)
            assert restored["copy_restored"] and restored["verified"] and restored["copy_sha256"] == restored["original_sha256"]
            with (COMPARISONS / "m" / "2025320605_final.csv").open("a", encoding="utf-8") as handle:
                handle.write("\n")  # copy no longer byte-identical
            try:
                verify_method("m", spec, test_ids, catalog, None, copy_missing=False)
            except PreflightError as error:
                assert error.code == 7
            else:
                raise AssertionError("modified copy accepted")
            (OUT / "orig.csv").unlink()
            try:
                verify_method("m", spec, test_ids, catalog, None, copy_missing=False)
            except PreflightError as error:
                assert error.code == 3
            else:
                raise AssertionError("missing original accepted")
        finally:
            ROOT, OUT, COMPARISONS = saved
    assert METHODS["fine_tuning"]["original"] == "2025320605_finetuned.csv" and "FROZEN" in METHODS["fine_tuning"]["method"]
    print(json.dumps({"self_test_passed": 1, "checks": 4}), flush=True)
    return 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    try:
        if argv == ["self-test"]:
            return self_test()
        parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
        parser.add_argument("--data-dir", type=Path, default=None)
        parser.add_argument("--copy-missing", action="store_true")
        parser.add_argument("--overwrite", action="store_true")
        return run(parser.parse_args(argv))
    except PreflightError as error:
        print(json.dumps({"error_code": error.code}), flush=True)
        return error.code
    except Exception:
        print(json.dumps({"error_code": 1}), flush=True)  # no tracebacks that could echo ids
        return 1


if __name__ == "__main__":
    sys.exit(main())

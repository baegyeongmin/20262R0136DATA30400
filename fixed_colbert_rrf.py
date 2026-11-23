"""Pure fixed rank fusion from COLBERT_FIXED_RRF_PLAN.json64189c2c.

Root's separately reviewed operational runner owns actual DEV lineage/gold/
single-pass evaluation. This module only validates supplied rank arrays and
applies the ONE predeclared rule. No data loader, model, API, grid or fitting.
"""
from __future__ import annotations
import argparse
import json
import sys
import numpy as np

PLAN_SHA = "64189c2c7a55bbc3e8efe1de79d3ed26cf1d5ef4a880c84c843df0ba25df8a8f"
CATALOG_SIZE, PARENT_DEPTH, NEW_DEPTH, TOPK = 50000, 600, 200, 10


class Error(Exception):
    def __init__(self, code=7): self.code = code


def need(value, code=7):
    if not value: raise Error(code)


def validate_ranks(parent_indices, valid_count, new_indices):
    need(isinstance(parent_indices, np.ndarray) and parent_indices.dtype == np.int32
        and parent_indices.ndim == 2 and parent_indices.shape[1] == PARENT_DEPTH and len(parent_indices) > 0)
    rows = len(parent_indices)
    need(isinstance(valid_count, np.ndarray) and valid_count.dtype == np.uint16 and valid_count.shape == (rows,))
    need(isinstance(new_indices, np.ndarray) and new_indices.dtype == np.int32 and new_indices.shape == (rows, NEW_DEPTH))
    need(bool(((valid_count >= TOPK) & (valid_count <= PARENT_DEPTH)).all()))
    need(bool(((new_indices >= 0) & (new_indices < CATALOG_SIZE)).all()))
    for parent, count, new in zip(parent_indices, valid_count, new_indices):
        count = int(count); prefix = parent[:count]
        need(bool(((prefix >= 0) & (prefix < CATALOG_SIZE)).all()) and len(np.unique(prefix)) == count)
        need(bool((parent[count:] == -1).all()) and len(np.unique(new)) == NEW_DEPTH)


def fuse_ranks(parent_indices, valid_count, new_indices, topk=10):
    """int32[N,600]/uint16[N]/int32[N,200] -> int32[N,10]. No weight/offset knobs.

    Valid parent prefix ranks start1; -1 padding contributes nothing. Scores
    use float64: parent1/(60+rank) plus new0.5/(60+rank). Missing source=0.
    Descending score, ascending sealed catalog index for exact ties.
    """
    need(type(topk) is int and topk == TOPK, 2)
    validate_ranks(parent_indices, valid_count, new_indices)
    result = np.empty((len(parent_indices), TOPK), dtype=np.int32)
    new_values = np.float64(.5) / (np.float64(60.) + np.arange(1, NEW_DEPTH + 1, dtype=np.float64))
    for i, (row, count, new) in enumerate(zip(parent_indices, valid_count, new_indices)):
        parent = row[:int(count)]
        union = np.unique(np.concatenate((parent, new)))
        scores = np.zeros(len(union), dtype=np.float64)
        scores[np.searchsorted(union, parent)] += np.float64(1.) / (np.float64(60.) + np.arange(1, len(parent) + 1, dtype=np.float64))
        scores[np.searchsorted(union, new)] += new_values
        result[i] = union[np.lexsort((union, -scores))[:TOPK]]
    return result


def self_test():
    """Fabricated arrays only. Never opens actual rankpacks/gold/results/inputs."""
    checks = 0
    def check(v):
        nonlocal checks
        need(v); checks += 1
    def reject(call):
        nonlocal checks
        try: call()
        except (Error, TypeError, ValueError): checks += 1
        else: raise AssertionError("expected synthetic refusal")
    def reference(parent, count, new):
        scores = {}
        for rank, item in enumerate(parent[:int(count)], 1): scores[int(item)] = 1. / (60. + rank)
        for rank, item in enumerate(new, 1): scores[int(item)] = scores.get(int(item), 0.) + .5 / (60. + rank)
        return np.asarray(sorted(scores, key=lambda item: (-scores[item], item))[:10], np.int32)
    rng = np.random.default_rng(42); rows = 12
    parent = np.full((rows, 600), -1, np.int32); counts = rng.integers(10, 601, size=rows, dtype=np.uint16)
    new = np.empty((rows, 200), np.int32)
    for i, count in enumerate(counts):
        parent[i, :int(count)] = rng.choice(CATALOG_SIZE, int(count), replace=False)
        new[i] = rng.choice(CATALOG_SIZE, 200, replace=False)
    before = (parent.copy(), counts.copy(), new.copy()); actual = fuse_ranks(parent, counts, new)
    for i in range(rows): check(np.array_equal(actual[i], reference(parent[i], counts[i], new[i])))
    check(actual.dtype == np.int32 and actual.shape == (rows, 10))
    check(all(np.array_equal(a, b) for a, b in zip(before, (parent, counts, new))))
    # No outside-parent candidate can beat ten parent scores under this fixed
    # weight: .5/61 <1/70. Overlapping candidates can still change the ranking.
    p = np.tile(np.arange(1000, 1600, dtype=np.int32), (1, 1)); c = np.asarray([600], np.uint16)
    n = np.tile(np.arange(2000, 2200, dtype=np.int32), (1, 1))
    check(np.array_equal(fuse_ranks(p, c, n)[0], p[0, :10]))
    n[0, 0] = p[0, 20]; check(fuse_ranks(p, c, n)[0, 0] == p[0, 20])
    # Exact float64 tie: parentrank62+newrank1 = parentrank1 alone.
    # Catalog3 must beat catalog9 despite its lower parent position.
    p = np.full((1, 600), -1, np.int32); p[0, :62] = np.arange(1000, 1062); p[0, 0] = 9; p[0, 61] = 3
    n = np.arange(2000, 2200, dtype=np.int32)[None, :]; n[0, 0] = 3
    check(1. / 61 == 1. / 122 + .5 / 61)
    tie_result = fuse_ranks(p, np.array([62], np.uint16), n)[0]
    check(tie_result[:2].tolist() == [3, 9])
    check(np.array_equal(tie_result, reference(p[0], 62, n[0])))
    reject(lambda: fuse_ranks(parent.astype(np.int64), counts, new))
    reject(lambda: fuse_ranks(parent, counts.astype(np.int32), new))
    reject(lambda: fuse_ranks(parent, counts, new.astype(np.int64)))
    reject(lambda: fuse_ranks(parent[:, :-1], counts, new))
    reject(lambda: fuse_ranks(parent, counts, new[:, :-1]))
    reject(lambda: fuse_ranks(parent, counts[:-1], new))
    bad = counts.copy(); bad[0] = 9; reject(lambda: fuse_ranks(parent, bad, new))
    bad = counts.copy(); bad[0] = 601; reject(lambda: fuse_ranks(parent, bad, new))
    bad = parent.copy(); bad[0, 1] = bad[0, 0]; reject(lambda: fuse_ranks(bad, counts, new))
    bad = parent.copy(); bad[0, 0] = -1; reject(lambda: fuse_ranks(bad, counts, new))
    bad = parent.copy(); bad[0, 0] = 50000; reject(lambda: fuse_ranks(bad, counts, new))
    row = int(np.flatnonzero(counts < 600)[0]); bad = parent.copy(); bad[row, int(counts[row])] = 0
    reject(lambda: fuse_ranks(bad, counts, new))
    bad = new.copy(); bad[0, 1] = bad[0, 0]; reject(lambda: fuse_ranks(parent, counts, bad))
    bad = new.copy(); bad[0, 0] = -1; reject(lambda: fuse_ranks(parent, counts, bad))
    bad = new.copy(); bad[0, 0] = 50000; reject(lambda: fuse_ranks(parent, counts, bad))
    reject(lambda: fuse_ranks(parent, counts, new, topk=20))
    reject(lambda: fuse_ranks(parent, counts, new, topk=True))
    reject(lambda: fuse_ranks(parent, counts, new, weight=.7))
    return {"self_test_passed": True, "checks": checks, "actual_data_used": False, "network_used": False, "gpu_used": False}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__); p.add_argument("command", choices=["self-test"])
    args = p.parse_args(argv)
    if args.command == "self-test": print(json.dumps(self_test(), sort_keys=True))
    return 0


if __name__ == "__main__": sys.exit(main())

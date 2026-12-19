"""Immutable catalog reuse for the frozen candidate-local evidence prototype.

No data adapters, file/network/model I/O, fitting, labels or evaluation.
The constructor validates/copies/binarizes the full catalog ONCE. Each query
selects only its K rows and ALL active query columns, including unsupported
columns with df_C=0, then delegates the original16 formulas to frozen core203d.
Dropping nonquery columns preserves query support, per-token local DF, K, valid
views, weights and aggregate formulas. Floating computations follow core203d;
parity tests require bitwise equality where possible and tight tolerance otherwise.
"""
from __future__ import annotations
import numpy as np
import candidate_local_evidence as core

FROZEN_CORE_SHA256 = "203d24f6d5c6991464d8de83ad53d1f3457f1a2a2671912495def2d4396917c8"
FEATURE_NAMES = core.FEATURE_NAMES


class CandidateLocalEvidenceBatch:
    """Own an immutable normalized CSR and IDF; expose only new feature arrays.

    The caller's catalog/IDF may be changed after construction without affecting
    this object. No internal sparse buffer or IDF array is exposed by the API.
    K is nonempty and variable;400 is a possible caller choice, not a constant.
    """
    __slots__ = ("__catalog", "__idf")

    def __init__(self, catalog_incidence, global_idf=None):
        catalog = core._presence_copy(catalog_incidence, binary=True)
        if global_idf is None:
            idf = None
        else:
            g = np.asarray(global_idf)
            core._require(g.shape == (catalog.shape[1],) and g.dtype.kind in "biuf", "global IDF must be a real vector over catalog terms")
            core._require(bool(np.isfinite(g).all() and (g >= 0).all()), "global IDF must be finite and nonnegative")
            idf = g.copy(); idf.flags.writeable = False
        for buffer in (catalog.data, catalog.indices, catalog.indptr): buffer.flags.writeable = False
        self.__catalog, self.__idf = catalog, idf

    def features(self, review_counts, candidate_indices):
        """Return the unchanged float32[K,16] feature contract for one query."""
        reviews = core._presence_copy(review_counts, binary=False)
        core._require(reviews.shape[0] == 5 and reviews.shape[1] == self.__catalog.shape[1],
                      "expected five reviews with the catalog term dimension")
        indices = np.asarray(candidate_indices)
        core._require(indices.ndim == 1 and indices.dtype.kind in "iu" and indices.size > 0,
                      "expected a nonempty integer candidate vector")
        core._require(bool((indices >= 0).all() and (indices < self.__catalog.shape[0]).all()),
                      "candidate indices outside catalog bounds")
        core._require(len(np.unique(indices)) == len(indices), "candidate indices must be unique")
        selected = self.__catalog[indices]
        k = len(indices)
        if self.__idf is not None:
            # Core checks ALL candidate-conditioned weights for overflow, even
            # nonquery terms. Preserve that rejection without a full-catalog
            # copy or a dense V-length DF scan: only selected-row tokens matter.
            terms, counts = np.unique(selected.indices, return_counts=True)
            discriminative = counts < k
            weights = np.log((k + 1.) / (counts[discriminative] + 1.))
            with np.errstate(over="ignore", invalid="ignore"):
                weights *= self.__idf[terms[discriminative]]
            core._require(bool(np.isfinite(weights).all()), "weighted evidence overflow")
        active_columns = np.unique(reviews.indices)
        # Do NOT intersect with selected.indices: doing so would erase df0
        # query terms and incorrectly turn unsupported views into empty views.
        local_reviews = reviews[:, active_columns]
        local_catalog = selected[:, active_columns]
        local_idf = None if self.__idf is None else self.__idf[active_columns]
        return core.candidate_local_features(local_reviews, local_catalog, np.arange(k, dtype=np.int64), local_idf)


def self_test():
    """Synthetic parity and allocation-shape instrumentation, not a benchmark."""
    import inspect
    from scipy import sparse
    checks = 0; bitwise_cases = 0; close_cases = 0
    def check(v):
        nonlocal checks
        if not v: raise AssertionError("synthetic batch check failed")
        checks += 1
    def reject(fn):
        try: fn()
        except (ValueError, TypeError): check(True)
        else: raise AssertionError("expected synthetic rejection")
    def snapshot(a):
        return (a.data.copy(), a.indices.copy(), a.indptr.copy(), a.has_sorted_indices, a.has_canonical_format)
    def unchanged(before, a):
        after = snapshot(a)
        return all(np.array_equal(x, y) for x, y in zip(before[:3], after[:3])) and before[3:] == after[3:]
    def parity(q, d, ix, g=None):
        nonlocal bitwise_cases, close_cases
        expected = core.candidate_local_features(q, d, ix, g)
        actual = CandidateLocalEvidenceBatch(d, g).features(q, ix)
        check(actual.dtype == np.float32 and actual.shape == expected.shape)
        check(np.allclose(actual, expected, rtol=1e-6, atol=1e-7))
        close_cases += 1
        if np.array_equal(actual, expected): bitwise_cases += 1
        return actual
    check(FEATURE_NAMES is core.FEATURE_NAMES and len(FEATURE_NAMES) == 16)
    check(tuple(inspect.signature(CandidateLocalEvidenceBatch).parameters) == ("catalog_incidence", "global_idf"))
    check(tuple(inspect.signature(CandidateLocalEvidenceBatch.features).parameters) == ("self", "review_counts", "candidate_indices"))
    d = sparse.csr_matrix([[1, 1, 0, 0, 0], [1, 0, 1, 0, 0], [1, 0, 0, 0, 1], [0, 0, 0, 1, 0]])
    q = sparse.csr_matrix([[1, 2, 0, 4, 0], [0, 0, 1, 0, 0], [0] * 5, [0, 1, 1, 0, 1], [0, 0, 0, 2, 0]])
    ix = np.array([0, 1, 2], np.int32)
    for g in (None, np.ones(5), np.array([1., .2, 2., 20., .4]), np.zeros(5)):
        parity(q, d, ix, g)
    unsupported = sparse.csr_matrix([[0, 0, 0, 1, 0]] * 5)
    got = parity(unsupported, d, ix)
    check((got[:, :15] == 0).all() and (got[:, 15] == 1).all())
    parity(sparse.csr_matrix((5, 5)), d, ix)
    parity(sparse.csr_matrix([[1, 0, 0, 0, 0]] * 5), d, ix)
    parity(q, d, np.array([1], np.int32))
    parity(sparse.csr_matrix((5, 0)), sparse.csr_matrix((3, 0)), [0, 2])
    # Noncanonical query and document coordinate duplicates remain binary union.
    dup_d = sparse.csr_matrix((np.ones(7), np.array([0, 1, 1, 0, 2, 0, 4]), np.array([0, 3, 5, 7, 7])), shape=(4, 5))
    dup_q = sparse.csr_matrix((np.array([1., 2., 4., 1.]), np.array([1, 1, 3, 2]), np.array([0, 3, 4, 4, 4, 4])), shape=(5, 5))
    parity(dup_q, dup_d, ix)
    rng = np.random.default_rng(20261125)
    for n, v, k in ((17, 29, 8), (405, 71, 400), (11, 9, 1), (19, 0, 10)):
        for repetition in range(4):
            dr = (rng.random((n, v)) < .18).astype(np.uint8)
            qr = rng.integers(0, 5, size=(5, v)); qr[rng.random((5, v)) < .65] = 0
            if repetition == 0: qr[2] = 0
            dc, qc = sparse.csr_matrix(dr), sparse.csr_matrix(qr)
            candidates = rng.choice(n, k, replace=False).astype(np.int32)
            g = None if repetition % 2 == 0 else rng.random(v) * 5
            parity(qc, dc, candidates, g)
    adapter = CandidateLocalEvidenceBatch(d, np.arange(5, dtype=np.float64))
    baseline = adapter.features(q, ix)
    cp = np.array([2, 0, 1]); rp = np.array([4, 2, 0, 3, 1])
    check(np.array_equal(adapter.features(q, ix[cp]), baseline[cp]))
    check(np.allclose(adapter.features(q[rp], ix), baseline, rtol=1e-6, atol=1e-7))
    # Verify immutable owned buffers, caller buffers, and independent ownership.
    g = np.arange(5, dtype=np.float64); original_g = g.copy(); before_d, before_q = snapshot(dup_d), snapshot(dup_q)
    adapter = CandidateLocalEvidenceBatch(dup_d, g); owned = adapter._CandidateLocalEvidenceBatch__catalog
    owned_g = adapter._CandidateLocalEvidenceBatch__idf
    check(all(not a.flags.writeable for a in (owned.data, owned.indices, owned.indptr, owned_g)))
    expected = adapter.features(dup_q, ix); adapter.features(dup_q, ix[::-1])
    check(unchanged(before_d, dup_d) and unchanged(before_q, dup_q) and np.array_equal(g, original_g))
    dup_d.data[:] = 0; g[:] = 100
    check(np.array_equal(adapter.features(dup_q, ix), expected))
    # Instrument normalization calls: full N,V happens ONCE, every query uses
    # only five review rows or K candidate rows, with active query width A<=V.
    n, v, k = 405, 71, 400
    dc = sparse.csr_matrix((rng.random((n, v)) < .1).astype(np.uint8))
    qc = sparse.csr_matrix((np.arange(v)[None, :] < 7).repeat(5, axis=0).astype(np.int32))
    calls = []; original_presence = core._presence_copy; original_features = core.candidate_local_features; delegated = []
    def spy_presence(matrix, *, binary):
        calls.append((matrix.shape, binary)); return original_presence(matrix, binary=binary)
    def spy_features(reviews, catalog, indices, global_idf=None):
        delegated.append((reviews.shape, catalog.shape, indices.copy()))
        return original_features(reviews, catalog, indices, global_idf)
    core._presence_copy, core.candidate_local_features = spy_presence, spy_features
    try:
        batch = CandidateLocalEvidenceBatch(dc)
        for offset in range(3): batch.features(qc, np.arange(offset, offset + k, dtype=np.int32))
    finally: core._presence_copy, core.candidate_local_features = original_presence, original_features
    check(calls.count(((n, v), True)) == 1)
    check([shape for shape, binary in calls if binary] == [(n, v), (k, 7), (k, 7), (k, 7)])
    check(len(delegated) == 3 and all(r == (5, 7) and c == (k, 7) and np.array_equal(i, np.arange(k)) for r, c, i in delegated))
    # Preserve overflow rejection even for a selected nonquery column removed
    # by compression. Query-active evidence is otherwise well conditioned.
    overflow_d = sparse.csr_matrix([[1, 0], [0, 1], [1, 0], [1, 0], [1, 0], [1, 0]])
    overflow_q = sparse.csr_matrix([[1, 0]] * 5); overflow_g = np.array([1., np.finfo(np.float64).max])
    reject(lambda: core.candidate_local_features(overflow_q, overflow_d, np.arange(6), overflow_g))
    reject(lambda: CandidateLocalEvidenceBatch(overflow_d, overflow_g).features(overflow_q, np.arange(6)))
    for bad in (d.toarray(), d.tocsc(), d * 2): reject(lambda bad=bad: CandidateLocalEvidenceBatch(bad))
    for bad in (np.ones(4), np.array([1., -1., 1., 1., 1.]), np.array([np.nan] * 5), np.array([np.inf] * 5)):
        reject(lambda bad=bad: CandidateLocalEvidenceBatch(d, bad))
    batch = CandidateLocalEvidenceBatch(d)
    for bad in (q.toarray(), q.tocsc(), sparse.csr_matrix((4, 5)), sparse.csr_matrix((5, 6))):
        reject(lambda bad=bad: batch.features(bad, ix))
    for bad in ([0, 0], [-1], [4], [], [True, False], [.5], np.array([[0, 1]])):
        reject(lambda bad=bad: batch.features(q, bad))
    for value in (-1., np.nan, np.inf):
        bad_q = q.astype(np.float64); bad_q.data[0] = value
        reject(lambda bad_q=bad_q: batch.features(bad_q, ix))
    check(bitwise_cases == close_cases)
    return {"self_test_passed": True, "checks": checks, "parity_cases": close_cases, "bitwise_parity_cases": bitwise_cases,
            "full_catalog_normalizations_in_instrumented_three_query_loop": 1,
            "actual_data_used": False, "benchmark_used": False, "training_used": False, "network_used": False, "gpu_used": False}


if __name__ == "__main__":
    import json
    import sys
    if sys.argv[1:] != ["self-test"]: raise SystemExit("only self-test is available; no data or training CLI")
    print(json.dumps(self_test(), sort_keys=True))

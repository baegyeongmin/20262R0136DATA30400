"""Pure candidate-conditioned lexical evidence; no adapters, fitting or data I/O.

candidate_local_features(review_counts, catalog_incidence, candidate_indices,
                         global_idf=None) -> float32[K,16].

Reviews: CSR[5,V], finite nonnegative counts, converted to per-view presence.
Catalog: CSR[N,V], binary stored incidence (duplicate unit entries unioned).
Candidates: nonempty unique integer vector, in catalog bounds; K is variable.
DF is computed on ALL selected candidate documents BEFORE query matching.

For token t, df_C(t)=number of selected documents containing t. Define
  w_C(t)=log((K+1)/(df_C(t)+1))*g(t) if 0<df_C(t)<K, otherwise0;
  g=global_idf if supplied, otherwise1. g must be finite and nonnegative.
For each nonempty review's term set Q and candidate term set D:
  known={t in Q:df_C(t)>0}; unsupported=Q-known;
  mass=sum(w_C(t) for t in Q intersect D);
  coverage=mass/sum(w_C(t) for t in known), zero if denominator0;
  rare_matched_mass_per_known_term=mass/len(known), zero if no known terms;
  known_unmatched_fraction=len(known-D)/len(known), zero if no known terms.
Each family contributes mean,max,min,population-std,top2-mean across NONEMPTY
review views. One nonempty view uses itself for top2; no views gives zero.
The final column is mean(len(unsupported)/len(Q)) across nonempty views,
CONSTANT across candidates: unsupported query evidence is not contradiction.
This query-constant column alone cannot change a linear within-query ranking;
it is a diagnostic, not a candidate preference.

All-common tokens have zero local weight. Unknown/missing metadata never causes
a hard exclusion; outputs are evidence and diagnostics, not semantic truth.
No label/gold/heldout/order-ID argument, global corpus fitting or model used.
"""
from __future__ import annotations
import math
import numpy as np
from scipy import sparse

AGGREGATES = ("mean", "max", "min", "std", "top2_mean")
FAMILIES = ("local_weighted_coverage", "local_rare_matched_mass_per_known_term", "known_unmatched_fraction")
FEATURE_NAMES = tuple(family + "_" + aggregate for family in FAMILIES for aggregate in AGGREGATES) + ("unsupported_query_fraction_mean_diagnostic",)


def _require(value, message):
    if not value: raise ValueError(message)


def _presence_copy(matrix, *, binary):
    _require(sparse.issparse(matrix) and matrix.format == "csr" and matrix.ndim == 2, "expected a two-dimensional CSR matrix")
    _require(matrix.dtype.kind in "biuf", "expected real numeric sparse values")
    _require(bool(np.isfinite(matrix.data).all() and (matrix.data >= 0).all()), "sparse values must be finite and nonnegative")
    if binary: _require(bool(((matrix.data == 0) | (matrix.data == 1)).all()), "catalog incidence must be binary")
    # check_format/sum_duplicates/sort_indices must never mutate caller buffers.
    result = matrix.astype(np.float64, copy=True)
    result.check_format(full_check=True)
    result.sum_duplicates(); result.eliminate_zeros(); result.sort_indices()
    result.data[:] = 1.
    return result


def _aggregate(values, valid_views):
    selected = values[valid_views]
    if not len(selected): return np.zeros((values.shape[1], len(AGGREGATES)), np.float64)
    best = np.sort(selected, axis=0)[-min(2, len(selected)):].mean(axis=0)
    return np.column_stack((selected.mean(axis=0), selected.max(axis=0), selected.min(axis=0),
                            selected.std(axis=0, ddof=0), best))


def candidate_local_features(review_counts, catalog_incidence, candidate_indices, global_idf=None):
    """Compute the documented fixed16 columns; inputs are never modified.

    Column15 is a shared unsupported-evidence diagnostic, not a per-document
    penalty. This function does not rerank, train, filter, log or access files.
    """
    reviews = _presence_copy(review_counts, binary=False)
    catalog = _presence_copy(catalog_incidence, binary=True)
    _require(reviews.shape[0] == 5 and reviews.shape[1] == catalog.shape[1], "expected five reviews with the catalog term dimension")
    indices = np.asarray(candidate_indices)
    _require(indices.ndim == 1 and indices.dtype.kind in "iu" and indices.size > 0, "expected a nonempty integer candidate vector")
    _require(bool((indices >= 0).all() and (indices < catalog.shape[0]).all()), "candidate indices outside catalog bounds")
    _require(len(np.unique(indices)) == len(indices), "candidate indices must be unique")
    selected = catalog[indices]
    k, vocabulary = selected.shape

    # This background is candidate-conditioned, independent of query matches.
    # Presence_copy made every document/token unique before this count.
    local_df = np.bincount(selected.indices, minlength=vocabulary)
    weights = np.zeros(vocabulary, np.float64)
    discriminative = (local_df > 0) & (local_df < k)
    weights[discriminative] = np.log((k + 1.) / (local_df[discriminative] + 1.))
    if global_idf is not None:
        g = np.asarray(global_idf)
        _require(g.shape == (vocabulary,) and g.dtype.kind in "biuf", "global IDF must be a real vector over catalog terms")
        _require(bool(np.isfinite(g).all() and (g >= 0).all()), "global IDF must be finite and nonnegative")
        with np.errstate(over="ignore", invalid="ignore"): weights *= g
    _require(bool(np.isfinite(weights).all()), "weighted evidence overflow")

    known_mask = (local_df > 0).astype(np.float64)
    known_counts = np.asarray(reviews @ known_mask).reshape(5)
    query_counts = np.asarray(reviews.sum(axis=1)).reshape(5)
    valid_views = query_counts > 0
    matched_mass = (reviews.multiply(weights) @ selected.T).toarray()
    known_match_count = (reviews @ selected.T).toarray()
    denominators = np.asarray(reviews @ weights).reshape(5)
    coverage = np.divide(matched_mass, denominators[:, None], out=np.zeros_like(matched_mass), where=denominators[:, None] > 0)
    rare_match = np.divide(matched_mass, known_counts[:, None], out=np.zeros_like(matched_mass), where=known_counts[:, None] > 0)
    unmatched = np.divide(known_counts[:, None] - known_match_count, known_counts[:, None],
                          out=np.zeros_like(matched_mass), where=known_counts[:, None] > 0)
    unsupported = np.divide(query_counts - known_counts, query_counts, out=np.zeros(5, np.float64), where=valid_views)
    diagnostic = float(unsupported[valid_views].mean()) if valid_views.any() else 0.
    result = np.column_stack((_aggregate(coverage, valid_views), _aggregate(rare_match, valid_views),
                              _aggregate(unmatched, valid_views), np.full(k, diagnostic)))
    with np.errstate(over="ignore", invalid="ignore"): result = result.astype(np.float32)
    _require(result.shape == (k, len(FEATURE_NAMES)) and bool(np.isfinite(result).all()), "feature arithmetic overflow")
    return result


def self_test():
    """Fabricated scalar-reference and invariance checks; no actual data I/O."""
    import inspect
    checks = 0
    def check(v):
        nonlocal checks
        if not v: raise AssertionError("synthetic check failed")
        checks += 1
    def reject(fn):
        try: fn()
        except (ValueError, TypeError): check(True)
        else: raise AssertionError("expected synthetic rejection")
    def scalar_reference(review_rows, document_rows, candidates, idf=None):
        # Independent Python set/scalar implementation, no sparse operations or
        # calls to the implementation's weighting/aggregation helpers.
        qs = [{j for j, value in enumerate(row) if value > 0} for row in review_rows]
        ds = [{j for j, value in enumerate(row) if value > 0} for row in document_rows]
        term_count = len(document_rows[0]); count = len(candidates)
        df = {t: sum(t in ds[d] for d in candidates) for t in range(term_count)}
        w = {t: (math.log((count + 1) / (df[t] + 1)) * (1. if idf is None else idf[t]) if 0 < df[t] < count else 0.) for t in df}
        active = [q for q in qs if q]; result = []
        unsupported = sum(len({t for t in q if df[t] == 0}) / len(q) for q in active) / len(active) if active else 0.
        for d in candidates:
            families = [[], [], []]
            for q in active:
                known = {t for t in q if df[t] > 0}; denominator = sum(w[t] for t in known)
                mass = sum(w[t] for t in q & ds[d])
                families[0].append(mass / denominator if denominator else 0.)
                families[1].append(mass / len(known) if known else 0.)
                families[2].append(len(known - ds[d]) / len(known) if known else 0.)
            row = []
            for values in families:
                if not values: row.extend([0.] * 5); continue
                mean = sum(values) / len(values); best = sorted(values)[-2:]
                row.extend((mean, max(values), min(values), math.sqrt(sum((v - mean) ** 2 for v in values) / len(values)), sum(best) / len(best)))
            row.append(unsupported); result.append(row)
        return np.asarray(result, np.float32)
    # Terms0=common,1/2=discriminative,3=unsupported; unused catalog row3 has
    # term3, proving DF is computed ONLY from selected candidate documents.
    dr = [[1, 1, 0, 0, 0], [1, 0, 1, 0, 0], [1, 0, 0, 0, 1], [0, 0, 0, 1, 0]]
    qr = [[2, 3, 0, 1, 0], [1, 0, 2, 0, 0], [0, 0, 0, 0, 0], [0, 1, 1, 0, 1], [0, 0, 0, 2, 0]]
    q, d, ix = sparse.csr_matrix(qr), sparse.csr_matrix(dr), np.array([0, 1, 2], np.int32)
    check(len(FEATURE_NAMES) == 16 and len(set(FEATURE_NAMES)) == 16)
    check(tuple(inspect.signature(candidate_local_features).parameters) == ("review_counts", "catalog_incidence", "candidate_indices", "global_idf"))
    for g in (None, np.ones(5), np.array([2., .25, 3., 50., 1.]), np.zeros(5)):
        got = candidate_local_features(q, d, ix, g); expected = scalar_reference(qr, dr, ix.tolist(), g)
        check(got.dtype == np.float32 and got.shape == (3, 16) and np.isfinite(got).all())
        check(np.allclose(got, expected, atol=1e-7, rtol=1e-6))
    base = candidate_local_features(q, d, ix)
    for permutation in (np.array([2, 0, 1]), np.array([1, 2, 0])):
        check(np.array_equal(candidate_local_features(q, d, ix[permutation]), base[permutation]))
    for permutation in (np.array([4, 3, 2, 1, 0]), np.array([2, 0, 4, 1, 3])):
        check(np.allclose(candidate_local_features(q[permutation], d, ix), base, atol=1e-7))
    check(np.array_equal(candidate_local_features(q * 7, d, ix), base))
    check(np.all(base[:, -1] == base[0, -1]) and base[0, -1] > 0)
    # Unsupported-only evidence produces NO per-candidate negative/match term.
    unsupported = sparse.csr_matrix([[0, 0, 0, 1, 0]] * 5)
    got = candidate_local_features(unsupported, d, ix)
    check((got[:, :15] == 0).all() and (got[:, -1] == 1).all())
    # Common-only evidence has no local discrimination and no missing term.
    common = sparse.csr_matrix([[1, 0, 0, 0, 0]] * 5)
    check((candidate_local_features(common, d, ix) == 0).all())
    check((candidate_local_features(sparse.csr_matrix((5, 5)), d, ix) == 0).all())
    one_review = sparse.csr_matrix([[0, 1, 0, 0, 0]] + [[0] * 5] * 4)
    got = candidate_local_features(one_review, d, ix)
    check(got[0, 0] == got[0, 1] == got[0, 2] == got[0, 4] == 1 and got[0, 3] == 0)
    check(np.array_equal(candidate_local_features(q, d, [0]), scalar_reference(qr, dr, [0])))
    # A changed candidate background changes token rarity BEFORE aggregate-score
    # normalization. This is not a row permutation or a fixed global-IDF score.
    dr_more = dr + [[1, 1, 0, 0, 0]]
    changed = candidate_local_features(q, sparse.csr_matrix(dr_more), [0, 1, 2, 4])
    check(not np.allclose(changed[:3, :10], base[:, :10]))
    # Noncanonical duplicate catalog unit entries must behave as binary union.
    duplicate = sparse.csr_matrix((np.array([1., 1., 1., 1., 1., 1., 1.]),
        np.array([0, 1, 1, 0, 2, 0, 4]), np.array([0, 3, 5, 7, 7])), shape=(4, 5))
    canonical_doc = sparse.csr_matrix([[1, 1, 0, 0, 0], [1, 0, 1, 0, 0], [1, 0, 0, 0, 1], [0, 0, 0, 0, 0]])
    check(np.array_equal(candidate_local_features(q, duplicate, ix), candidate_local_features(q, canonical_doc, ix)))
    # Snapshot all caller-owned sparse buffers and optional arrays for immutability.
    def snapshot(x): return (x.data.copy(), x.indices.copy(), x.indptr.copy(), x.has_sorted_indices, x.has_canonical_format)
    beforeq, befored = snapshot(q), snapshot(duplicate); g = np.arange(5, dtype=np.float64); beforeg, beforeix = g.copy(), ix.copy()
    candidate_local_features(q, duplicate, ix, g)
    for before, after in ((beforeq, snapshot(q)), (befored, snapshot(duplicate))):
        check(all(np.array_equal(a, b) for a, b in zip(before[:3], after[:3])) and before[3:] == after[3:])
    check(np.array_equal(g, beforeg) and np.array_equal(ix, beforeix))
    for bad in (q.toarray(), q.tocsc(), sparse.csr_matrix((4, 5)), sparse.csr_matrix((5, 6))):
        reject(lambda bad=bad: candidate_local_features(bad, d, ix))
    for bad in (d.toarray(), d.tocsc(), d * 2): reject(lambda bad=bad: candidate_local_features(q, bad, ix))
    for bad in ([0, 0], [-1], [4], [], [True, False], [0.5], np.array([[0, 1]])):
        reject(lambda bad=bad: candidate_local_features(q, d, bad))
    for bad in (np.ones(4), np.array([1., -1., 1., 1., 1.]), np.array([np.nan] * 5), np.array([np.inf] * 5), np.array(["x"] * 5)):
        reject(lambda bad=bad: candidate_local_features(q, d, ix, bad))
    for value in (-1., np.nan, np.inf):
        bad = q.astype(np.float64); bad.data[0] = value
        reject(lambda bad=bad: candidate_local_features(bad, d, ix))
    reject(lambda: candidate_local_features(q.astype(np.complex128), d, ix))
    # V=0 and all-empty rows are valid, finite, no evidence.
    check((candidate_local_features(sparse.csr_matrix((5, 0)), sparse.csr_matrix((2, 0)), [0, 1]) == 0).all())
    # A larger fabricated candidate list proves K is not tied to50 or400.
    rng = np.random.default_rng(7)
    ql = rng.integers(0, 3, size=(5, 19)); dl = (rng.random((405, 19)) < .2).astype(np.uint8)
    selected = np.arange(400, dtype=np.int32)
    check(np.allclose(candidate_local_features(sparse.csr_matrix(ql), sparse.csr_matrix(dl), selected),
                      scalar_reference(ql.tolist(), dl.tolist(), selected.tolist()), atol=1e-7, rtol=1e-6))
    return {"self_test_passed": True, "checks": checks, "actual_data_used": False, "training_used": False, "network_used": False, "gpu_used": False}


if __name__ == "__main__":
    import json
    import sys
    if sys.argv[1:] != ["self-test"]: raise SystemExit("only self-test is available; no data adapter or training CLI")
    print(json.dumps(self_test(), sort_keys=True))

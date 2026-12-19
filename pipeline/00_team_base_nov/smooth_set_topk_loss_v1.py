"""Source-only backup loss; no data, model, training, or API entry point.

Berrada, Zisserman, Kumar (ICLR 2018), equations 9--10, with an
explicit nonnegative margin alpha. For x=s/(k*tau), negative-class
elementary symmetric polynomials E_r, and one literal target y:

    L = tau * softplus(alpha/tau + log(E_k) - log(E_{k-1}) - x_y).

All polynomial coefficients are represented in log space. A balanced
product tree of (1 + exp(x_j)*z), truncated to degree k, avoids both
enumerating subsets and a sequential loop over the catalog. Native
autograd differentiates the tree, rather than the author's alternating
subtraction/approximate backward. This implements the same mathematical
loss, not a claim of identical floating-point values or GPU speed.

Temperature and margin MUST be passed explicitly; this source does not
declare a training experiment. Singleton literal targets only. There is
no alias collapse, sampled-catalog approximation, hard top-k fallback,
or guarantee that every gradient remains nonzero in finite precision.

Primary references:
https://arxiv.org/html/1802.07595v1#S3.SS3
https://github.com/oval-group/smooth-topk/blob/master/topk/functional.py

Run only fabricated, CPU-only checks when the operator allocates a slot:
    python -B smooth_set_topk_loss_v1.py self-test
"""

from __future__ import annotations

import argparse
import itertools
import json
import math

import torch
import torch.nn.functional as F


MAX_K = 32


def _finite_number(value, name, *, positive=False):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(name)
    if value < 0 or (positive and value == 0):
        raise ValueError(name)
    return float(value)


def _safe_logsumexp(terms):
    """Exact -inf for an impossible coefficient, with zero padding gradient.

    logsumexp([-inf,...,-inf]) has undefined derivatives. Dummy factors
    at an odd-width tree level can produce exactly that case. Substitute
    finite constants BEFORE logsumexp, then restore the impossible value.
    """
    supported = torch.isfinite(terms).any(dim=-1)
    safe_terms = torch.where(supported[..., None], terms, torch.zeros_like(terms))
    result = torch.logsumexp(safe_terms, dim=-1)
    return torch.where(supported, result, torch.full_like(result, -math.inf))


def _log_esf_tree(log_weights, degree):
    """Return log elementary symmetric coefficients 0..degree per row.

    Input [batch, negative_classes]. Python iterations are over tree
    depth and <=32 coefficients, never individual catalog classes.
    An odd last node is paired with the identity polynomial (1).
    """
    if degree == 1:
        return torch.stack((torch.zeros_like(log_weights[:, 0]),
                            torch.logsumexp(log_weights, dim=1)), dim=-1)
    nodes = torch.stack((torch.zeros_like(log_weights), log_weights), dim=-1)
    while nodes.shape[1] > 1:
        if nodes.shape[1] % 2:
            dummy = torch.full_like(nodes[:, :1], -math.inf)
            dummy[..., 0] = 0.0
            nodes = torch.cat((nodes, dummy), dim=1)
        left, right = nodes[:, 0::2], nodes[:, 1::2]
        previous_degree = nodes.shape[-1] - 1
        result_degree = min(degree, 2 * previous_degree)
        coefficients = []
        for r in range(result_degree + 1):
            lo = max(0, r - previous_degree)
            hi = min(r, previous_degree)
            terms = torch.stack([left[..., j] + right[..., r - j]
                                 for j in range(lo, hi + 1)], dim=-1)
            coefficients.append(_safe_logsumexp(terms))
        nodes = torch.stack(coefficients, dim=-1)
    return nodes[:, 0]


def smooth_set_topk_loss(scores, targets, *, k, tau, margin, reduction="mean"):
    """Smooth set-top-k classification loss for a complete score catalog.

    scores: finite float32/float64 [B,N], no score mutation.
    targets: int64 [B], same device, exactly one literal class per row.
    1 <= k < N and k <=32. No masked or omitted catalog classes.
    tau>0 and margin>=0 are explicit, prequality experiment choices.
    reduction is 'none', 'sum', or 'mean'.

    Scores may be cosine values OR pre-scaled logits, but that choice and
    tau must be declared consistently. No implicit temperature is added.
    k=1, margin=0 gives tau*CE(scores/tau), hence CE at tau=1.
    """
    if not isinstance(scores, torch.Tensor) or scores.ndim != 2:
        raise ValueError("scores_shape")
    if scores.dtype not in (torch.float32, torch.float64):
        raise ValueError("scores_dtype")
    batch, classes = scores.shape
    if batch == 0 or classes < 2:
        raise ValueError("scores_shape")
    if (not isinstance(targets, torch.Tensor) or targets.shape != (batch,)
            or targets.dtype != torch.int64 or targets.device != scores.device):
        raise ValueError("targets")
    if type(k) is not int or not 1 <= k < classes or k > MAX_K:
        raise ValueError("k")
    tau = _finite_number(tau, "tau", positive=True)
    margin = _finite_number(margin, "margin")
    if reduction not in ("none", "sum", "mean"):
        raise ValueError("reduction")
    if not torch.isfinite(scores).all().item():
        raise ValueError("scores_finite")
    if not ((targets >= 0) & (targets < classes)).all().item():
        raise ValueError("target_range")
    scale = k * tau
    if not math.isfinite(scale) or scale == 0 or not math.isfinite(margin / tau):
        raise ValueError("scale")

    # Common translation cancels exactly in the mathematical ratio. Detach
    # the chosen origin; the true derivative already sums to zero.
    origin = scores.amax(dim=1, keepdim=True).detach()
    scaled = (scores - origin) / scale
    if not torch.isfinite(scaled).all().item():
        raise FloatingPointError("scaled_scores")
    gold = scaled.gather(1, targets[:, None]).squeeze(1)
    non_gold = torch.arange(classes, device=scores.device)[None, :] != targets[:, None]
    negative = scaled.masked_select(non_gold).reshape(batch, classes - 1)
    coefficient = _log_esf_tree(negative, k)
    log_ratio = margin / tau + coefficient[:, k] - coefficient[:, k - 1] - gold
    # Direct two-partition ratio, never log(Z_all - Z_negative).
    losses = tau * F.softplus(log_ratio)
    if not torch.isfinite(losses).all().item():
        raise FloatingPointError("loss_finite")
    return losses if reduction == "none" else getattr(losses, reduction)()


def tree_work_shape(batch, classes, k, itemsize=4):
    """Pure integer operation-shape estimate, NOT measured memory or speed.

    Counts convolution summands before safe-logsumexp. Native autograd
    retains intermediates beyond any single tensor. Allocator, logsumexp,
    backward temporaries, input features, and encoder are NOT covered by
    a single-tensor bound; actual end-to-end profiling is mandatory.
    """
    if (any(type(v) is not int for v in (batch, classes, k, itemsize))
            or batch < 1 or classes < 2 or not 1 <= k < classes
            or k > MAX_K or itemsize not in (4, 8)):
        raise ValueError("shape")
    if k == 1:
        return {"levels": 0, "summands": batch * (classes - 1),
                "largest_stack_bytes": batch * (classes - 1) * itemsize,
                "not_peak_memory": True}
    count, degree = classes - 1, 1
    levels, total, largest = 0, 0, 0
    while count > 1:
        pairs = (count + 1) // 2
        output_degree = min(k, degree * 2)
        for r in range(output_degree + 1):
            terms = min(r, degree) - max(0, r - degree) + 1
            cells = batch * pairs * terms
            total += cells
            largest = max(largest, cells * itemsize)
        count, degree = pairs, output_degree
        levels += 1
    return {"levels": levels, "summands": total,
            "largest_stack_bytes": largest, "not_peak_memory": True}


def _enumeration_reference(scores, targets, *, k, tau, margin):
    """Fabricated-test oracle only: bounded to <=12 classes by design."""
    if scores.shape[1] > 12:
        raise ValueError("reference_tiny_only")
    values = []
    for row, target in zip(scores, targets.tolist()):
        correct, wrong = [], []
        for subset in itertools.combinations(range(row.numel()), k):
            energy = row[list(subset)].sum() / (k * tau)
            (correct if target in subset else wrong).append(energy)
        good = torch.logsumexp(torch.stack(correct), dim=0)
        bad = torch.logsumexp(torch.stack(wrong), dim=0) + margin / tau
        values.append(tau * (torch.logaddexp(good, bad) - good))
    return torch.stack(values)


def self_test():
    """Fabricated CPU checks only; does not import data/model libraries."""
    torch.set_num_threads(1)
    generator = torch.Generator(device="cpu").manual_seed(4281)
    passed = 0
    max_value_error = 0.0
    max_gradient_error = 0.0

    def ok(condition):
        nonlocal passed
        if not condition:
            raise AssertionError("synthetic_check")
        passed += 1

    def rejects(callback):
        try:
            callback()
        except (ValueError, FloatingPointError):
            ok(True)
        else:
            ok(False)

    for classes in (3, 6, 8, 11):
        for k in sorted({1, min(3, classes - 1), classes - 1}):
            scores = (torch.randn(2, classes, generator=generator,
                                  dtype=torch.float64) * 0.4).requires_grad_()
            targets = torch.tensor([0, classes - 1])
            before = scores.detach().clone()
            actual = smooth_set_topk_loss(scores, targets, k=k, tau=0.7,
                                           margin=0.25, reduction="none")
            expected = _enumeration_reference(scores, targets, k=k, tau=0.7, margin=0.25)
            error = (actual - expected).abs().max().item()
            max_value_error = max(max_value_error, error)
            ok(error < 1e-11)
            actual_grad, = torch.autograd.grad(actual.sum(), scores, retain_graph=True)
            expected_grad, = torch.autograd.grad(expected.sum(), scores)
            gradient_error = (actual_grad - expected_grad).abs().max().item()
            max_gradient_error = max(max_gradient_error, gradient_error)
            ok(gradient_error < 1e-11 and torch.isfinite(actual_grad).all().item())
            ok(torch.equal(before, scores.detach()))

    x = torch.randn(3, 7, generator=generator, dtype=torch.float64)
    y = torch.tensor([2, 0, 6])
    for tau in (0.2, 1.0, 2.0):
        actual = smooth_set_topk_loss(x, y, k=1, tau=tau, margin=0.0, reduction="none")
        ok(torch.allclose(actual, tau * F.cross_entropy(x / tau, y, reduction="none"),
                          rtol=1e-11, atol=1e-11))
    perm = torch.randperm(7, generator=generator)
    inverse = torch.argsort(perm)
    params = dict(k=3, tau=0.7, margin=0.25, reduction="none")
    original = smooth_set_topk_loss(x, y, **params)
    ok(torch.allclose(original, smooth_set_topk_loss(x[:, perm], inverse[y], **params),
                      rtol=1e-11, atol=1e-11))
    ok(torch.allclose(original, smooth_set_topk_loss(x + 137.0, y, **params),
                      rtol=1e-11, atol=1e-11))
    ok(torch.allclose(original.sum(), smooth_set_topk_loss(x, y, **{**params, "reduction": "sum"})))
    ok(torch.allclose(original.mean(), smooth_set_topk_loss(x, y, **{**params, "reduction": "mean"})))

    x = torch.zeros(2, 9, dtype=torch.float64, requires_grad=True)
    y = torch.tensor([0, 8])
    loss = smooth_set_topk_loss(x, y, k=3, tau=0.7, margin=0.25, reduction="none")
    ratio = 0.25 / 0.7 + math.log((9 - 3) / 3)
    ok(torch.allclose(loss, torch.full_like(loss, 0.7 * math.log1p(math.exp(ratio))),
                      rtol=1e-11, atol=1e-11))
    gradient, = torch.autograd.grad(loss.sum(), x)
    nongold = torch.arange(9)[None, :] != y[:, None]
    ok((gradient[nongold] > 0).all().item() and (gradient.gather(1, y[:, None]) < 0).all().item())
    ok(gradient.sum(1).abs().max().item() < 1e-12)
    ok(torch.allclose(gradient[0, 1:], gradient[1, :8], rtol=1e-11, atol=1e-11))

    # Odd polynomial widths create dummy identity factors; impossible
    # coefficients must never inject NaN into the backward pass.
    terms = torch.full((2, 3), -math.inf, dtype=torch.float64, requires_grad=True)
    safe = _safe_logsumexp(terms)
    ok(torch.isneginf(safe).all().item())
    padded_grad, = torch.autograd.grad(safe, terms, grad_outputs=torch.zeros_like(safe))
    ok(torch.equal(padded_grad, torch.zeros_like(padded_grad)))
    ok(torch.autograd.gradcheck(
        lambda q: smooth_set_topk_loss(q, torch.tensor([1]), k=3, tau=0.8, margin=0.2),
        (torch.randn(1, 7, generator=generator, dtype=torch.float64, requires_grad=True),),
        eps=1e-6, atol=1e-6, rtol=1e-5))

    for pattern in ([-1000., 1000., 999., -999., 0., 0.], [1e6] * 6):
        huge = torch.tensor([pattern], dtype=torch.float32, requires_grad=True)
        result = smooth_set_topk_loss(huge, torch.tensor([0]), k=3, tau=0.5, margin=0.2)
        g, = torch.autograd.grad(result, huge)
        ok(torch.isfinite(result).item() and torch.isfinite(g).all().item())
    easy = torch.tensor([[20., 0., -1., -2., -3., -4.]], dtype=torch.float64)
    loss1 = smooth_set_topk_loss(easy, torch.tensor([0]), k=2, tau=1.0, margin=0.2)
    loss2 = smooth_set_topk_loss(easy + torch.tensor([[1., 0., 0., 0., 0., 0.]]),
                                 torch.tensor([0]), k=2, tau=1.0, margin=0.2)
    ok((loss2 < loss1).item() and (loss2 > 0).item())

    for change in (dict(k=0), dict(k=True), dict(k=7), dict(tau=0), dict(tau=math.nan),
                   dict(margin=-1), dict(margin=math.inf), dict(reduction="other")):
        rejects(lambda change=change: smooth_set_topk_loss(
            torch.zeros(1, 7), torch.tensor([0]), **{**dict(k=3, tau=1., margin=0.), **change}))
    rejects(lambda: smooth_set_topk_loss(torch.zeros(1, 7).half(), torch.tensor([0]),
                                         k=3, tau=1., margin=0.))
    rejects(lambda: smooth_set_topk_loss(torch.zeros(1, 7), torch.tensor([7]),
                                         k=3, tau=1., margin=0.))
    rejects(lambda: smooth_set_topk_loss(torch.full((1, 7), math.nan), torch.tensor([0]),
                                         k=3, tau=1., margin=0.))
    rejects(lambda: _enumeration_reference(torch.zeros(1, 13), torch.tensor([0]),
                                            k=3, tau=1., margin=0.))

    # Full catalog SHAPE, but only one fabricated CPU row. No wall-time,
    # memory admission, or T4-throughput inference may be made from this.
    full = torch.zeros(1, 50000, dtype=torch.float32, requires_grad=True)
    full_loss = smooth_set_topk_loss(full, torch.tensor([17]), k=10, tau=1., margin=0.)
    full_grad, = torch.autograd.grad(full_loss, full)
    expected_loss = math.log(50000 / 10)
    ok(abs(full_loss.item() - expected_loss) < 5e-5)
    ok(torch.isfinite(full_grad).all().item())
    density = (full_grad != 0).to(torch.float64).mean().item()
    ok(density == 1.0)
    expected_neg_grad = (50000 - 10) / 50000 / (10 * (50000 - 1))
    full_mask = torch.arange(50000) != 17
    ok(torch.allclose(full_grad[0, full_mask], torch.full_like(full_grad[0, full_mask], expected_neg_grad),
                      rtol=2e-3, atol=1e-9))
    ok(full_grad.sum().abs().item() < 5e-5)
    shape = tree_work_shape(64, 50000, 10)
    ok(shape["levels"] == 16 and shape["not_peak_memory"])
    print(json.dumps({"self_test_passed": passed, "max_value_error": max_value_error,
                      "max_gradient_error": max_gradient_error,
                      "fabricated_full_catalog_gradient_density": density,
                      "full64_shape_only": shape}, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fabricated CPU-only loss checks; no training entry point")
    parser.add_argument("command", choices=("self-test",))
    parser.parse_args()
    self_test()

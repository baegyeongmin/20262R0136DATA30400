"""Independent synthetic checks of gpu_e5_dual_continue.py decision logic (CPU, fabricated only).

    python -B -W ignore test_e5_dual_continue.py

Parent gate (selected_parent), run/parent isolation, warm-start loading (strict, SHA before/after,
parameter hash), fresh 500-attempt schedule (25 warm-up, cosine to 0 at 500), warm-start epoch-0
portability receipt (strict policy, integer 4-of-2000 boundary, idempotent / changed refused) and
continuation selection (epochs 0..2, earliest strict max, epoch 0 => rejected). No data or models.
"""
from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path

import torch

import gpu_e5_dual_continue as dc

cp = dc.cp


def code(fn):
    try:
        fn()
    except cp.Error as error:
        return error.code
    return 0


def met(pool):
    return {"full_r1": .2, "full_r10": .5, "full_r200": .9, "pool_r10": pool}


def parent_selection(history, epoch, accepted=True, ck="c" * 64):
    return {"history": history, "selected_epoch": epoch, "accepted": accepted, "checkpoint_sha256": ck,
            "best": {"epoch": epoch, **history[epoch], "checkpoint_sha256": ck}, "audit_used": False,
            "selection_biased_dev": True, "fixed_schedule_updates": 750}


def main():
    checks = 0
    # (1) parent gate: completed accepted selection with the inherited epoch rule
    h3 = [met(.511), met(.52), met(.519)]
    assert dc.selected_parent(parent_selection(h3, 1)) == 1; checks += 1
    h4 = [met(.511), met(.52), met(.521), met(.523)]
    assert dc.selected_parent(parent_selection(h4, 3)) == 3; checks += 1
    for bad in (parent_selection(h3, 0), parent_selection(h3, 1, accepted=False), parent_selection(h3, 2),
                parent_selection([met(.511), met(.52), met(.53)], 2),            # 3 epochs but epoch-3 rule says 4
                {**parent_selection(h3, 1), "audit_used": True}, {**parent_selection(h3, 1), "fixed_schedule_updates": 500}):
        assert code(lambda: dc.selected_parent(bad)) == 7
    checks += 1
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        assert code(lambda: dc.isolated(root / "p", root / "p" / "run")) == 2
        assert code(lambda: dc.isolated(root / "p" / "x", root / "p")) == 2
        assert code(lambda: dc.isolated(root / "p", root / "p")) == 2
        dc.isolated(root / "p", root / "q"); checks += 1
        # (2) warm start: strict load, SHA checked, parameter hash equals the saved state
        model = torch.nn.Sequential(torch.nn.Linear(4, 4))
        torch.save(model.state_dict(), root / "w.pt")
        other = torch.nn.Sequential(torch.nn.Linear(4, 4))
        h = dc.load_warmstart(other, root / "w.pt", cp.sha(root / "w.pt"))
        assert h == cp.parameter_hash(model); checks += 1
        assert code(lambda: dc.load_warmstart(other, root / "w.pt", "0" * 64)) == 7; checks += 1
        # (4) warm-start receipt: strict policy, exact 4-of-2000 boundary, idempotent, changed refused
        good = {"mean_cosine": .99999988, "min_cosine": .99999, "max_abs_diff": .000245}
        identity = {"parent": {"selection_sha256": "s" * 64}}
        r = dc.warmstart_receipt(root, identity, met(.5105), met(.5125), met(.5085), good, good)
        assert dc.warmstart_receipt(root, identity, met(.5105), met(.5125), met(.5085), good, good) == r; checks += 1
        assert code(lambda: dc.warmstart_receipt(root, identity, met(.5105), met(.511), met(.511), good, good)) == 7
        sub = root / "fail"; sub.mkdir()
        assert code(lambda: dc.warmstart_receipt(sub, identity, met(.5105), met(.513), met(.511), good, good)) == 9
        for bad in ({"max_abs_diff": .005}, {"mean_cosine": .9999}, {"min_cosine": .999989}):
            assert code(lambda: dc.warmstart_receipt(sub, identity, met(.5105), met(.511), met(.511), {**good, **bad}, good)) == 9
            assert code(lambda: dc.warmstart_receipt(sub, identity, met(.5105), met(.511), met(.511), good, {**good, **bad})) == 9
        assert not (sub / "warmstart_comparison.json").exists(); checks += 1
    # (3) fresh schedule: 25-step warm-up, cosine horizon 500, starts from parent weights not optimizer
    lin = torch.nn.Linear(2, 2)
    opt, sched, scaler = dc.optimizer_for(lin)
    assert opt.defaults["lr"] == 1e-5 and opt.defaults["weight_decay"] == .01 and opt.state == {}
    rate = sched.lr_lambdas[0]
    assert abs(rate(0) - 1 / 25) < 1e-12 and abs(rate(24) - 1.) < 1e-12 and abs(rate(25) - 1.) < 1e-12
    assert abs(rate(262) - .5 * (1 + math.cos(math.pi * 237 / 475))) < 1e-12 and abs(rate(500)) < 1e-12; checks += 1
    # (5) continuation selection: epochs 0..2, earliest strict max, epoch 0 means rejected
    def state(pools, best):
        h = [met(p) for p in pools]
        return {"history": h, "phase": "done", "best": {"epoch": best, **h[best], "checkpoint_sha256": "b" * 64},
                "warmstart_parity_sha256": "w" * 64}
    sel = dc.selection_for(state([.51, .52, .52], 1), {"x": 1})
    assert sel["selected_epoch"] == 1 and sel["accepted"] is True and sel["fixed_schedule_updates"] == 500; checks += 1
    assert dc.selection_for(state([.52, .52, .51], 0), {"x": 1})["accepted"] is False; checks += 1
    assert code(lambda: dc.selection_for(state([.51, .52, .53], 1), {"x": 1})) == 7; checks += 1
    assert code(lambda: dc.selection_for({**state([.51, .52, .53], 2), "phase": "train"}, {"x": 1})) == 7; checks += 1
    print(json.dumps({"checks": checks, "self_test_passed": 1}))
    return 0


if __name__ == "__main__":
    sys.exit(main())

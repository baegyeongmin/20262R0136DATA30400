"""Residual pair MLP over FROZEN E5 vectors (portable seal only); no score claimed.

    python gpu_e5_pair_rerank.py self-test
    python gpu_e5_pair_rerank.py --seal-dir S --run-dir R train [--resume]
    python gpu_e5_pair_rerank.py --seal-dir S --run-dir R test

Predeclared in GPU_E5_PAIR_PLAN.json (recorded by sha256; no other configuration exists).
Inputs come only from the unedited gpu_e5_adapter.load_seal (manifest signature, file
hashes, E5 identity/order, labels, pools). No raw dataset, no model weights, no audit.

Score(q, d) = 20 * cos(q, d) + MLP([q, d, q*d, |q-d|, cos]) with 4*dim+1 -> 64 -> ReLU ->
dropout .1 -> 1 and the last layer zero-initialised, so epoch 0 ranks exactly like frozen E5.
Training uses ONLY the 16,000 fit pairs: exact frozen-E5 top-64 per fit query (chunked
argpartition, ties to the lower catalog index, cached with a receipt); each epoch 16
leading + 16 seeded random from the next 48, excluding ONLY that fit query's own gold
item (no dev-membership filter: dev labels affect evaluation/selection only); gold forced
into training groups only. Batches of 32 queries x 33 candidates,
listwise softmax CE, AdamW lr .001 wd .01, clip 5, seed 42, CPU 4 threads, max 6 epochs.
Dev: ALL real items of the sealed parent 600 pool are scored (pads -inf, no injection) in
16-query chunks; epoch 0 (baseline) first, then after every epoch. best = highest dev pool
Recall@10 with strict improvement, so the baseline survives unless beaten. last.pt every
100 batches, after each epoch and after each evaluation; best.pt (complete state) is
reconciled if it is ahead of last.pt. Exports {dev,test}_e5_pair_scores.npz in the
standard extra-score schema; checkpoint_sha256 = best.pt sha; identical config for dev
and test. Memory: products in RAM, fit/dev/test query vectors memory-mapped, at most
64 x 50,000 scores or 16 x 600 pair features at a time. Numeric stdout only.
Errors: 1 unexpected, 2 CLI, 3 missing, 4 overwrite, 6 nonfinite, 7 hash/provenance.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import gpu_experiment as ge
import gpu_e5_adapter as adapter
from gpu_experiment import atomic_json, digest, emit, read_json, require, save_arrays, signature

VERSION = 1
SEED = 42
PLAN = {"hidden": 64, "dropout": .1, "scale": 20., "top": 64, "hard": 16, "random": 16, "random_from": 48,
        "batch": 32, "lr": 1e-3, "weight_decay": .01, "clip": 5., "epochs": 6, "save_every": 100,
        "eval_chunk": 16, "negative_chunk": 64, "threads": 4, "seed": SEED,
        "negative_exclusion": "fit_query_gold_only"}
ROOT = Path(__file__).resolve().parent
PLAN_FILE = ROOT / "GPU_E5_PAIR_PLAN.json"


class Interrupted(Exception):
    """Self-test only."""


class PairScorer(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(4 * dim + 1, PLAN["hidden"]), nn.ReLU(), nn.Dropout(PLAN["dropout"]),
                                 nn.Linear(PLAN["hidden"], 1))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, q, d):
        cos = (q * d).sum(-1, keepdim=True)
        x = torch.cat([q, d, q * d, (q - d).abs(), cos], -1)
        return PLAN["scale"] * cos.squeeze(-1) + self.mlp(x).squeeze(-1)


# ---------------------------------------------------------------- pure helpers
def frozen_top(queries, products, k, chunk):
    """Exact top-k by frozen cosine; ties broken to the lower catalog index, also at the k-th boundary."""
    out = np.empty((len(queries), k), np.int32)
    for start in range(0, len(queries), chunk):
        scores = np.asarray(queries[start:start + chunk], np.float32) @ products.T
        kth = -np.partition(-scores, k - 1, axis=1)[:, k - 1]
        for j, row in enumerate(scores):
            above = np.flatnonzero(row > kth[j])
            tied = np.flatnonzero(row == kth[j])[:k - len(above)]
            chosen = np.r_[above, tied]
            out[start + j] = chosen[np.lexsort((chosen, -row[chosen]))]
    return out


def epoch_negatives(top, gold, epoch, catalog):
    """Fit-only: excludes just this fit query's own gold; no other label enters."""
    rng = np.random.default_rng(SEED + 7919 * (epoch + 1))
    out = np.empty((len(top), PLAN["hard"] + PLAN["random"]), np.int32)
    for i, row in enumerate(top):
        row = row[row != gold[i]]
        hard, rest = row[:PLAN["hard"]], row[PLAN["hard"]:PLAN["hard"] + PLAN["random_from"]].tolist()
        while len(rest) < PLAN["random"]:  # unreachable with top-64 minus one gold; kept as a guard
            x = int(rng.integers(catalog))
            if x != gold[i] and x not in rest and x not in hard:
                rest.append(x)
        out[i] = np.r_[hard, rng.choice(np.array(rest), PLAN["random"], replace=False)]
    return out


def score_pool(model, queries, products, pool):
    """All real pool items; pads never scored (-inf)."""
    model.eval()
    out = np.full(pool.shape, -np.inf, np.float32)
    with torch.inference_mode():
        for start in range(0, len(pool), PLAN["eval_chunk"]):
            part = pool[start:start + PLAN["eval_chunk"]]
            qi, ci = np.nonzero(part >= 0)
            q = torch.from_numpy(np.asarray(queries[start:start + PLAN["eval_chunk"]], np.float32)[qi])
            d = torch.from_numpy(products[part[qi, ci]])
            values = model(q, d).numpy()
            require(np.isfinite(values).all(), 6)
            out[start + qi, ci] = values
    return out


def pool_recall(pool, scores, labels, k):
    ranked = np.take_along_axis(pool, np.argsort(-scores, axis=1, kind="stable"), 1)
    return float(np.mean(np.any(ranked[:, :k] == labels[:, None], axis=1)))


# ---------------------------------------------------------------- training engine
class Trainer:
    def __init__(self, root, key, dim, checkpoint=None):
        self.root, self.key = root, key
        root.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(SEED)
        self.model = PairScorer(dim)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=PLAN["lr"], weight_decay=PLAN["weight_decay"])
        self.state = {"epoch": 0, "cursor": 0, "step": 0, "evaluated": -1, "history": [], "best": None}
        if checkpoint is not None:
            self.model.load_state_dict(checkpoint["model"], strict=True)
            self.optimizer.load_state_dict(checkpoint["optimizer"])
            self.state = checkpoint["state"]
            torch.set_rng_state(checkpoint["torch_rng"])

    def payload(self):
        return {"version": VERSION, "key": self.key, "state": self.state, "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(), "torch_rng": torch.get_rng_state()}

    def save(self, name):
        path = self.root / name
        tmp = path.with_name(name + ".tmp")
        torch.save(self.payload(), tmp)
        os.replace(tmp, path)

    def run(self, fit_q, fit_gold, top, products, dev_q, dev_pool, dev_labels, stop_after=None):
        if not (self.root / "last.pt").exists():
            self.save("last.pt")
        state = self.state
        while True:
            if state["evaluated"] < state["epoch"]:  # epoch 0 = frozen-E5 baseline
                scores = score_pool(self.model, dev_q, products, dev_pool)
                record = {"epoch": state["epoch"], "pool_recall_at_10": pool_recall(dev_pool, scores, dev_labels, 10),
                          "pool_recall_at_1": pool_recall(dev_pool, scores, dev_labels, 1)}
                state["history"].append(record)
                state["evaluated"] = state["epoch"]
                if state["best"] is None or record["pool_recall_at_10"] > state["best"]["pool_recall_at_10"]:
                    state["best"] = record
                    self.save("best.pt")
                self.save("last.pt")
                emit(**record, best_epoch=state["best"]["epoch"])
            if state["epoch"] >= PLAN["epochs"]:
                return state
            epoch = state["epoch"]
            negatives = epoch_negatives(top, fit_gold, epoch, len(products))
            order = np.random.default_rng(SEED + 1000 + epoch).permutation(len(top))
            batches = math.ceil(len(order) / PLAN["batch"])
            self.model.train()
            for b in range(state["cursor"], batches):
                ids = order[b * PLAN["batch"]:(b + 1) * PLAN["batch"]]
                candidates = np.concatenate([fit_gold[ids][:, None], negatives[ids]], axis=1)  # gold: training only
                q = torch.from_numpy(np.asarray(fit_q[np.sort(ids)], np.float32)[np.argsort(np.argsort(ids))])
                q = q[:, None, :].expand(-1, candidates.shape[1], -1)
                d = torch.from_numpy(products[candidates])
                loss = F.cross_entropy(self.model(q, d), torch.zeros(len(ids), dtype=torch.long))
                require(torch.isfinite(loss).item(), 6)
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), PLAN["clip"])
                self.optimizer.step()
                state["cursor"], state["step"] = b + 1, state["step"] + 1
                if state["step"] % PLAN["save_every"] == 0:
                    self.save("last.pt")
                    emit(epoch=epoch + 1, step=state["step"], loss=float(loss.detach()))
                    if stop_after is not None and state["step"] >= stop_after:
                        raise Interrupted()
            state["epoch"], state["cursor"] = epoch + 1, 0
            self.save("last.pt")


def load_checkpoint(path, key):
    require(path.is_file(), 7)
    value = torch.load(path, map_location="cpu", weights_only=False)  # own run files only
    require(value["version"] == VERSION and value["key"] == key, 7)
    return value


def resumed(root, key):
    last = load_checkpoint(root / "last.pt", key)
    if (root / "best.pt").exists():
        best = load_checkpoint(root / "best.pt", key)
        if (best["state"]["evaluated"], best["state"]["step"]) > (last["state"]["evaluated"], last["state"]["step"]):
            last = best  # crash between best.pt and last.pt: keep the evaluated state and its history
    return last


# ---------------------------------------------------------------- commands
def plan_sha():
    require(PLAN_FILE.is_file(), 3)
    return digest(PLAN_FILE)


def run_key(manifest):
    return {"seal_fingerprint": manifest["fingerprint"], "e5_fingerprint": manifest["e5_meta"]["fingerprint"],
            "pool_fingerprint": manifest["pool_fingerprint"], "plan": PLAN, "plan_sha256": plan_sha(),
            "code_sha256": digest(Path(__file__)), "adapter_code_sha256": digest(ROOT / "gpu_e5_adapter.py")}


def scoring_config(key, best):
    return {"kind": "e5_pair_residual_mlp", **key, "selected_epoch": best["epoch"],
            "baseline_selected": best["epoch"] == 0, "selection": "dev pool Recall@10; selection-biased"}


def export(path, pool, scores, ids, checkpoint, hashes, config):
    save_arrays(path, pool=pool, scores=scores, query_ids=np.asarray(ids), checkpoint_sha256=np.array(checkpoint),
                data_hashes_json=np.array(json.dumps(hashes, sort_keys=True)),
                scoring_config_json=np.array(json.dumps(config, sort_keys=True)))


def cached_top(run_dir, key, fit_q, products):
    path, receipt = run_dir / "fit_top64.npy", run_dir / "fit_top64.json"
    if receipt.exists():
        saved = read_json(receipt)
        require(saved["key"] == key and digest(path) == saved["sha256"], 7)
        return np.load(path, allow_pickle=False)
    top = frozen_top(fit_q, products, PLAN["top"], PLAN["negative_chunk"])
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as handle:
        np.save(handle, top)
    os.replace(tmp, path)
    atomic_json(receipt, {"key": key, "sha256": digest(path)})
    return top


def sealed(seal_dir):
    require((seal_dir / "seal.json").is_file(), 3)  # clean code for a missing/undownloaded seal
    return adapter.load_seal(seal_dir)


def train(args):
    torch.set_num_threads(PLAN["threads"])
    manifest, vectors, order, labels, pools = sealed(args.seal_dir)
    require("dev" in pools, 3)
    key = run_key(manifest)
    require(not (args.run_dir / "selection.json").exists(), 4)
    if not args.resume:
        require(not args.run_dir.exists() or not any(args.run_dir.iterdir()), 4)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    products = np.ascontiguousarray(vectors["products"], np.float32)
    fit_gold, dev_gold = labels["fit"].astype(np.int64), labels["dev"].astype(np.int64)
    require(not np.intersect1d(fit_gold, dev_gold).size, 7)  # product-disjoint fit/dev
    top = cached_top(args.run_dir, key, vectors["fit"], products)  # labels never used here
    checkpoint = resumed(args.run_dir, key) if args.resume and (args.run_dir / "last.pt").exists() else None
    trainer = Trainer(args.run_dir, key, products.shape[1], checkpoint)
    state = trainer.run(vectors["fit"], fit_gold, top, products, vectors["dev"], pools["dev"], dev_gold)
    best = load_checkpoint(args.run_dir / "best.pt", key)
    model = PairScorer(products.shape[1])
    model.load_state_dict(best["model"], strict=True)
    scores = score_pool(model, vectors["dev"], products, pools["dev"])
    require(abs(pool_recall(pools["dev"], scores, dev_gold, 10) - state["best"]["pool_recall_at_10"]) < 1e-12, 7)
    sha = digest(args.run_dir / "best.pt")
    export(args.run_dir / "dev_e5_pair_scores.npz", pools["dev"], scores, order["dev"], sha, manifest["data_hashes"],
           scoring_config(key, state["best"]))
    atomic_json(args.run_dir / "selection.json", {"key": key, "best": state["best"], "history": state["history"],
                "best_sha256": sha, "selection_biased_dev": True, "audit_used": False, "fit_rows": len(fit_gold)})
    emit(training_complete=1, selected_epoch=state["best"]["epoch"],
         dev_pool_recall_at_10=state["best"]["pool_recall_at_10"], baseline_selected=int(state["best"]["epoch"] == 0))


def test(args):
    torch.set_num_threads(PLAN["threads"])
    target = args.run_dir / "test_e5_pair_scores.npz"
    require(not target.exists(), 4)
    manifest, vectors, order, _, pools = sealed(args.seal_dir)
    require("test" in vectors and "test" in pools, 3)
    key = run_key(manifest)
    selection = read_json(args.run_dir / "selection.json")
    require(selection["key"] == key and digest(args.run_dir / "best.pt") == selection["best_sha256"], 7)
    best = load_checkpoint(args.run_dir / "best.pt", key)
    products = np.ascontiguousarray(vectors["products"], np.float32)
    model = PairScorer(products.shape[1])
    model.load_state_dict(best["model"], strict=True)
    scores = score_pool(model, vectors["test"], products, pools["test"])
    export(target, pools["test"], scores, order["test"], selection["best_sha256"], manifest["data_hashes"],
           scoring_config(key, selection["best"]))
    emit(test_export_complete=1, queries=len(order["test"]))


# ---------------------------------------------------------------- self-test
def self_test(args):
    """Synthetic only: baseline identity, exact top-k, negatives, update, resume, pads, export."""
    torch.set_num_threads(1)
    rng = np.random.default_rng(0)
    checks = 0
    require(json.loads(PLAN_FILE.read_text(encoding="utf-8"))["training"]["max_epochs"] == PLAN["epochs"])
    dim, n_products = 8, 400
    unit = lambda x: (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)
    products = unit(rng.normal(size=(n_products, dim)))
    torch.manual_seed(SEED)
    model = PairScorer(dim)
    q = torch.from_numpy(unit(rng.normal(size=(3, dim))))
    d = torch.from_numpy(products[:3])
    with torch.inference_mode():
        model.eval()
        require(torch.allclose(model(q, d), 20 * (q * d).sum(-1)))  # zero last layer: exactly 20*cos
    checks += 1
    queries = unit(rng.normal(size=(10, dim)))
    products[397] = products[5]  # exact ties straddling rank boundaries
    top = frozen_top(queries, products, 64, chunk=4)
    scores = queries @ products.T
    reference = np.stack([np.lexsort((np.arange(n_products), -row))[:64] for row in scores])
    require(np.array_equal(top, reference))
    checks += 1
    gold = top[np.arange(10), rng.integers(0, 64, 10)].astype(np.int64)  # gold inside its own top-64
    neg = epoch_negatives(top, gold, 0, n_products)
    require(neg.shape == (10, 32) and np.array_equal(neg, epoch_negatives(top, gold, 0, n_products)))
    require(not np.array_equal(neg, epoch_negatives(top, gold, 1, n_products)))
    for i in range(10):
        allowed = top[i][top[i] != gold[i]]  # ONLY the own gold is removed
        require(len(allowed) == 63 and len(set(neg[i].tolist())) == 32 and gold[i] not in neg[i])
        require(np.array_equal(neg[i, :16], allowed[:16]) and set(neg[i, 16:].tolist()) <= set(allowed[16:64].tolist()))
    checks += 1
    pool = np.stack([np.r_[rng.choice(n_products, 20, replace=False), [-1, -1]] for _ in range(6)]).astype(np.int32)
    out = score_pool(model, unit(rng.normal(size=(6, dim))), products, pool)
    require(np.isneginf(out[:, -2:]).all() and np.isfinite(out[:, :-2]).all())
    labels = pool[:, 0].copy()
    labels[-1] = 10_000  # gold outside the pool stays a miss
    require(pool_recall(pool, out, labels, 22) == 5 / 6)
    checks += 1
    fit_q, fit_gold = unit(rng.normal(size=(70, dim))), rng.integers(0, 300, 70)
    fit_top = frozen_top(fit_q, products, 64, chunk=16)
    dev_q, dev_gold = unit(rng.normal(size=(6, dim))), rng.integers(300, 400, 6)
    dev_pool = np.stack([np.r_[dev_gold[i], rng.choice(np.arange(300, 400), 15, replace=False)] for i in range(6)])
    dev_pool = dev_pool.astype(np.int32)
    key = {"synthetic": 1}
    old = dict(PLAN)
    PLAN.update(epochs=2, save_every=1)
    try:
        with tempfile.TemporaryDirectory(prefix="e5_pair_", ignore_cleanup_errors=True) as temporary:
            root = Path(temporary)
            full = Trainer(root / "full", key, dim)
            before = full.model.mlp[-1].weight.detach().clone()
            state = full.run(fit_q, fit_gold, fit_top, products, dev_q, dev_pool, dev_gold)
            require(not torch.equal(before, full.model.mlp[-1].weight) and [h["epoch"] for h in state["history"]] == [0, 1, 2])
            require(state["history"][0]["epoch"] == 0)  # frozen baseline evaluated first
            checks += 1
            part = Trainer(root / "part", key, dim)
            try:
                part.run(fit_q, fit_gold, fit_top, products, dev_q, dev_pool, dev_gold, stop_after=4)
            except Interrupted:
                pass
            else:
                raise AssertionError
            again = Trainer(root / "part", key, dim, resumed(root / "part", key))
            state2 = again.run(fit_q, fit_gold, fit_top, products, dev_q, dev_pool, dev_gold)
            require(all(torch.equal(a, b) for a, b in zip(full.model.state_dict().values(), again.model.state_dict().values()))
                    and state2["history"] == state["history"])
            checks += 1
            # Dev labels must not influence training: other dev labels (here: products that ARE
            # among the fit candidates) give identical negatives and identical trained weights.
            import inspect
            require(list(inspect.signature(epoch_negatives).parameters) == ["top", "gold", "epoch", "catalog"])
            other_dev = fit_top[:6, 0].astype(np.int64)  # dev "gold" now overlapping fit candidates
            changed = Trainer(root / "changed", key, dim)
            changed.run(fit_q, fit_gold, fit_top, products, dev_q, dev_pool, other_dev)
            require(all(torch.equal(a, b) for a, b in zip(full.model.state_dict().values(),
                                                           changed.model.state_dict().values())))
            require(frozen_top(fit_q, products, 64, chunk=16).tobytes() == fit_top.tobytes())  # label-free cache
            checks += 1
            # Crash window: best.pt saved after an evaluation, last.pt still pre-evaluation.
            gap = root / "gap"
            gap.mkdir()
            complete = load_checkpoint(root / "full" / "best.pt", key)
            torch.save(complete, gap / "best.pt")
            stale = {**complete, "state": {**complete["state"], "evaluated": complete["state"]["evaluated"] - 1,
                                           "history": complete["state"]["history"][:-1]}}
            torch.save(stale, gap / "last.pt")
            require(resumed(gap, key)["state"]["history"] == complete["state"]["history"])
            checks += 1
            hashes = {"catalog.json": "c"}
            config = scoring_config({"seal_fingerprint": "s"}, state["best"])
            export(root / "dev.npz", dev_pool, np.zeros(dev_pool.shape, np.float32), [f"q{i}" for i in range(6)],
                   "sha", hashes, config)
            export(root / "test.npz", dev_pool, np.zeros(dev_pool.shape, np.float32), [f"t{i}" for i in range(6)],
                   "sha", hashes, config)
            configs = []
            for name in ("dev.npz", "test.npz"):
                with np.load(root / name, allow_pickle=False) as z:
                    require(set(z.files) == {"pool", "scores", "query_ids", "checkpoint_sha256", "data_hashes_json",
                                             "scoring_config_json"})
                    configs.append(str(z["scoring_config_json"]))
            require(configs[0] == configs[1] and json.loads(configs[0])["selected_epoch"] == state["best"]["epoch"])
            checks += 1
    finally:
        PLAN.clear()
        PLAN.update(old)
    emit(self_test_passed=1, checks=checks)


# ---------------------------------------------------------------- CLI
def parser_for():
    parser = ge.NumericParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    def paths(p, suppress=False):
        default = lambda value: argparse.SUPPRESS if suppress else value
        p.add_argument("--seal-dir", type=Path, default=default(ROOT / "gpu_runs" / "e5_seal_v1"))
        p.add_argument("--run-dir", type=Path, default=default(ROOT / "gpu_runs" / "e5_pair_v1"))

    paths(parser)
    commands = parser.add_subparsers(dest="command", required=True, parser_class=ge.NumericParser)
    for name, func in (("train", train), ("test", test), ("self-test", self_test)):
        p = commands.add_parser(name)
        paths(p, True)
        if name == "train":
            p.add_argument("--resume", action="store_true")
        p.set_defaults(func=func)
    return parser


def main(argv=None):
    try:
        args = parser_for().parse_args(argv)
        args.seal_dir, args.run_dir = args.seal_dir.expanduser().resolve(), args.run_dir.expanduser().resolve()
        inside = lambda a, b: a == b or b in a.parents
        legacy = [ROOT / n for n in ("cache", "output", "models", ".git")]
        require(not any(inside(args.run_dir, p) or inside(p, args.run_dir) for p in [args.seal_dir] + legacy), 2)
        ge.libs()
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=PLAN["threads"]):
            args.func(args)
        return 0
    except ge.ExperimentError as error:
        emit(error_code=error.code)
        return error.code
    except KeyboardInterrupt:
        emit(interrupted=1)
        return 130
    except Exception:
        emit(error_code=1)  # never print tracebacks that could contain dataset text
        return 1


if __name__ == "__main__":
    sys.exit(main())

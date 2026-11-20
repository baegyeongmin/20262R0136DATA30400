"""Prepare a fixed top200 hybrid shortlist for the frozen postrank CE scorer.

Ranks with sparse1 + word1 + category.25 RRF before reading dev labels. All
selection inputs and both split pools are frozen together. No training or CSV.
The preserved sparse prefix is zero: every retained item passes this selector.
"""
import argparse
import copy
import json
from pathlib import Path
import sys
import numpy as np
import gpu_postrank as gp
import gpu_retrieval_fusion as rf

WEIGHTS = {'sparse': 1., 'word': 1., 'category': .25}


def select(pool, ranks, k):
    score = np.zeros(pool.shape, np.float64)
    for name, rank in zip(('sparse', 'word', 'category'), ranks):
        score += WEIGHTS[name] * np.where(rank >= 0, 1. / (31 + np.maximum(rank, 0)), 0.)
    score[pool < 0] = -np.inf
    order = np.argsort(-score, axis=1, kind='stable')[:, :k]
    gp.require((np.take_along_axis(pool, order, 1) >= 0).all(), 3)
    return order


def main():
    p = gp.ge.NumericParser(description=__doc__)
    p.add_argument('stage', choices=['prepare', 'self-test'])
    p.add_argument('--data-dir', type=Path, default=gp.ROOT.parent / 'project_release' / 'project_release')
    p.add_argument('--pool-run', type=Path)
    p.add_argument('--words-run', type=Path)
    p.add_argument('--category-run', type=Path)
    p.add_argument('--run-dir', type=Path)
    p.add_argument('--chunk', type=int, default=64)
    p.add_argument('--k', type=int, default=200)
    args = p.parse_args()
    if args.stage == 'self-test':
        pool = np.array([[7, 8, 9, -1]])
        ranks = (np.array([[0, 1, 2, -1]]),) * 3
        assert select(pool, ranks, 3).tolist() == [[0, 1, 2]]
        tie = (np.array([[0, 0, 0, -1]]),) * 3
        assert select(pool, tie, 2).tolist() == [[0, 1]]
        try: select(pool, ranks, 4)
        except gp.ge.ExperimentError: pass
        else: raise AssertionError()
        print(json.dumps({'self_test_passed': 1, 'checks': 3}))
        return
    gp.require(all(getattr(args, n) is not None for n in ('pool_run', 'words_run', 'category_run', 'run_dir')), 2)
    for name in ('data_dir', 'pool_run', 'words_run', 'category_run', 'run_dir'):
        setattr(args, name, getattr(args, name).resolve())
    for source in (args.data_dir, args.pool_run, args.words_run, args.category_run):
        gp.require(args.run_dir != source and source not in args.run_dir.parents and args.run_dir not in source.parents, 2)
    gp.require(10 <= args.k <= 600 and not (args.run_dir / 'pool.json').exists(), 4)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    gp.ge.libs()
    artifacts, metrics, provenance, parent = {}, {}, None, None
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=4):
        for split in ('dev', 'test'):
            pool, ids, ranks, prov, _ = rf.inputs(args, split)
            old_meta, arrays = gp.load_pool(argparse.Namespace(run_dir=args.pool_run, data_dir=args.data_dir), split)
            gp.require(np.array_equal(pool, arrays['pool']) and arrays['query_ids'].tolist() == list(ids), 7)
            if provenance is None: provenance, parent = prov, old_meta
            else: gp.require(provenance == prov and parent['fingerprint'] == old_meta['fingerprint'], 7)
            order = select(pool, ranks, args.k)
            subset = {name: np.take_along_axis(arrays[name], order, 1)
                      for name in ('pool', 'word_rrf', 'sparse_rank', 'word_rank', 'category_rank')}
            subset['query_ids'] = arrays['query_ids']
            target = args.run_dir / ('pool_' + split + '.npz')
            gp.save_arrays(target, **subset)
            artifacts[target.name] = gp.digest(target)
            metrics[split + '_mean_real_candidates'] = args.k
            if split == 'dev':
                common, catalog, train, _, splits = gp.ge.common_data(args, test=False)
                labels = common.gold_indices(catalog, [train[int(i)] for i in splits[1]])
                metrics['dev_coverage_final'] = float(np.any(subset['pool'] == labels[:, None], 1).mean())
                del common, catalog, train
            gp.emit(subset_built=1 if split == 'dev' else 2, queries=len(pool), width=args.k)
    meta = copy.deepcopy(parent)
    meta.pop('fingerprint')
    meta.update(base=0, budget=args.k, artifacts=artifacts, metrics=metrics,
                parent_pool_fingerprint=parent['fingerprint'],
                candidate_selector={'code_sha256': gp.digest(Path(__file__)), 'weights': WEIGHTS,
                                    'k': args.k, 'provenance': provenance, 'gold_used': False})
    meta['fingerprint'] = gp.signature(meta)
    gp.atomic_json(args.run_dir / 'pool.json', meta)
    gp.emit(subset_prepared=1, **metrics)


if __name__ == '__main__':
    try: main()
    except gp.ge.ExperimentError as error:
        gp.emit(error_code=error.code); sys.exit(error.code)
    except KeyboardInterrupt:
        gp.emit(interrupted=1); sys.exit(130)
    except Exception:
        gp.emit(error_code=1); sys.exit(1)

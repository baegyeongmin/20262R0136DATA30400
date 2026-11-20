"""Development-selected category support for verified sparse/CE candidate pools."""
import argparse
import json
from pathlib import Path
import numpy as np
import gpu_category as category
import gpu_expand as expanded
import gpu_experiment as ge


def inverse_ranks(values, valid):
    order = np.argsort(-np.where(valid, values, -np.inf), axis=1, kind='stable')
    ranks = np.empty_like(order)
    np.put_along_axis(ranks, order, np.broadcast_to(np.arange(order.shape[1]), order.shape), 1)
    return np.where(valid, 1. / (31 + ranks), 0.)


def fuse(pool, sparse_scores, category_scores, ce_scores, weights, word_rrf=None):
    valid = pool >= 0
    scores = weights['sparse'] * inverse_ranks(sparse_scores, valid & (sparse_scores > 0))
    scores += weights['category'] * inverse_ranks(category_scores, valid)
    if ce_scores is not None:
        scores += weights['ce'] * inverse_ranks(ce_scores, valid)
    if word_rrf is not None:
        scores += weights.get('words', 0.) * word_rrf
    scores[~valid] = -np.inf
    order = np.argsort(-scores, axis=1, kind='stable')[:, :10]
    result = np.take_along_axis(pool, order, 1)
    ge.require((result >= 0).all())
    return result


def source_hashes():
    root = Path(__file__).resolve().parent
    return {name: ge.digest(root/name) for name in
            ('gpu_category_blend.py', 'gpu_category.py', 'gpu_expand.py', 'common.py')}


def inputs(args, split):
    cat = category.load_category_run(args.category_run, data_dir=args.data_dir)
    common, catalog, train, test, splits = ge.common_data(args, test=split == 'test')
    ge.require(cat['alignment']['dev_indices'].tolist() == splits[1].tolist(), 7)
    ge.require(cat['alignment']['catalog_item_ids'].tolist() == [str(r['item_id']) for r in catalog], 7)
    sparse_meta = json.loads((args.sparse_run/'sparse.json').read_text())
    ge.require(sparse_meta['source_hashes'] == expanded.data_hashes(args), 7)
    lists = []
    for variant in expanded.VARIANTS:
        name = f'{variant}_{split}.npz'
        path = args.sparse_run/'sparse'/name
        ge.require(ge.digest(path) == sparse_meta['artifacts'][name], 7)
        with np.load(path, allow_pickle=False) as z:
            lists.append(z['idx'])
    expected = len(splits[1]) if split == 'dev' else len(test)
    ge.require(all(len(x) == expected for x in lists), 7)
    if args.ce_scores:
        with np.load(args.ce_scores, allow_pickle=False) as z:
            pool, ce_scores = z['pool'], z['scores']
            word_rrf = z['word_rrf'] if 'word_rrf' in z.files else None
            ce_ids = z['query_ids'].tolist()
            ce_model = str(z['checkpoint_sha256'])
            ce_data = json.loads(str(z['data_hashes_json']))
            ce_config = json.loads(str(z['scoring_config_json']))
        ge.require(len(pool) == expected and pool.shape == ce_scores.shape, 7)
        ge.require(np.isfinite(ce_scores[pool >= 0]).all(), 6)
        ge.require(ce_data == sparse_meta['source_hashes'] and len(ce_model) == 64, 7)
        if word_rrf is not None:
            ge.require(word_rrf.shape == pool.shape and np.isfinite(word_rrf).all()
                       and word_rrf.min() >= 0 and word_rrf.max() <= 1/31 + 1e-7, 7)
    else:
        pool = np.array([expanded.sparse_order([x[i] for x in lists])[:args.candidates]
                         for i in range(expected)], dtype=np.int32)
        ce_scores = None
        word_rrf = None
    sparse_scores = np.zeros(pool.shape, np.float64)
    for i, row in enumerate(pool):
        source = {}
        for values in lists:
            for rank, doc in enumerate(values[i]):
                source[int(doc)] = source.get(int(doc), 0.) + 1./(31+rank)
        sparse_scores[i] = [source.get(int(doc), 0.) for doc in row]
    coherent = category.score_pairs(cat['query_'+split], cat['products'], np.maximum(pool, 0))
    coherent[pool < 0] = -np.inf
    rows = [train[int(i)] for i in splits[1]] if split == 'dev' else test
    if ce_scores is not None:
        ge.require(ce_ids == [str(r['query_id']) for r in rows], 7)
    if split == 'test':
        ge.require(cat['alignment']['test_query_ids'].tolist() == [str(r['query_id']) for r in test], 7)
    else:
        ge.require(cat['alignment']['dev_query_ids'].tolist() == [str(r['query_id']) for r in rows], 7)
    provenance = {'source_hashes': source_hashes(), 'data_hashes': sparse_meta['source_hashes'],
                  'category_fingerprint': cat['manifest']['fingerprint'],
                  'sparse_fingerprint': sparse_meta['fingerprint'],
                  'with_ce': ce_scores is not None}
    if ce_scores is not None:
        provenance.update(ce_checkpoint_sha256=ce_model, ce_scoring_config=ce_config)
    return pool, sparse_scores, coherent, ce_scores, word_rrf, common, catalog, rows, provenance


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=['dev', 'test', 'self-test'])
    p.add_argument('--data-dir', type=Path, default=Path(__file__).parent.parent/'project_release'/'project_release')
    p.add_argument('--category-run', type=Path)
    p.add_argument('--sparse-run', type=Path)
    p.add_argument('--run-dir', type=Path)
    p.add_argument('--ce-scores', type=Path)
    p.add_argument('--candidates', type=int, default=400)
    args = p.parse_args()
    if args.stage == 'self-test':
        pool = np.arange(12)[None, :]
        s = 12 - pool.astype(float)
        c = pool.astype(float)
        assert fuse(pool, s, c, None, {'sparse':1., 'category':0., 'ce':0.}).tolist() == [list(range(10))]
        assert fuse(pool, s, c, None, {'sparse':0., 'category':1., 'ce':0.}).tolist() == [list(range(11,1,-1))]
        words = inverse_ranks(c, pool >= 0)
        assert fuse(pool, s, c, None,
                    {'sparse':0., 'category':0., 'ce':0., 'words':1.}, words).tolist() == [list(range(11,1,-1))]
        padded = np.concatenate([pool, np.array([[-1, -1]])], axis=1)
        pad_scores = np.concatenate([s, np.full((1, 2), 999.)], axis=1)
        assert fuse(padded, pad_scores, pad_scores, pad_scores,
                    {'sparse':1., 'category':1., 'ce':1.}).tolist() == [list(range(10))]
        assert inverse_ranks(np.array([[4., 0., 3.]]), np.array([[True, False, True]])).tolist()[0][1] == 0.
        print(json.dumps({'self_test_passed':1, 'checks':5}))
        return
    ge.require(all(x is not None for x in (args.category_run,args.sparse_run,args.run_dir)), 2)
    args.data_dir = args.data_dir.resolve()
    args.run_dir = args.run_dir.resolve()
    for protected in (args.data_dir, args.category_run.resolve(), args.sparse_run.resolve()):
        ge.require(args.run_dir != protected and protected not in args.run_dir.parents, 2)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    ge.libs()
    pool, sparse_scores, coherent, ce_scores, word_rrf, common, catalog, rows, provenance = inputs(args, args.stage)
    recipe_path = args.run_dir/'recipe.json'
    if args.stage == 'dev':
        ge.require(not recipe_path.exists(), 4)
        labels = common.gold_indices(catalog, rows)
        trials = []
        for ws in ([1.] if ce_scores is None else [0., .25, .5, 1.]):
            for wc in [0., .1, .25, .5, 1.]:
                for ww in ([0.] if word_rrf is None else [0., .1, .25, .5]):
                    weights = {'sparse':ws, 'category':wc, 'ce':float(ce_scores is not None),'words':ww}
                    pred = fuse(pool,sparse_scores,coherent,ce_scores,weights,word_rrf)
                    value = float(np.any(pred == labels[:,None],axis=1).mean())
                    trials.append({'weights':weights,'dev_recall_at_10':value})
                    print(json.dumps({'sparse_weight':ws,'category_weight':wc,'word_weight':ww,
                                      'dev_recall_at_10':value}),flush=True)
        best = max(trials,key=lambda x:x['dev_recall_at_10'])
        ge.atomic_json(recipe_path, {'best':best,'trials':trials,'provenance':provenance,
            'candidate_recall':float(np.any(pool == labels[:,None],axis=1).mean()),
            'candidates':pool.shape[1], 'audit_used':False, 'selection_biased_dev':True})
        ge.save_arrays(args.run_dir/'dev_features.npz',pool=pool,category=coherent,sparse=sparse_scores)
    else:
        recipe = ge.read_json(recipe_path)
        ge.require(recipe['provenance'] == provenance and recipe['candidates'] == pool.shape[1], 7)
        pred = fuse(pool,sparse_scores,coherent,ce_scores,recipe['best']['weights'],word_rrf)
        common.submit(catalog,rows,pred,args.run_dir/'2025320605_final.csv')


if __name__ == '__main__':
    main()

"""Shared local-only data handling. Never print review text to logs."""
import csv
import hashlib
import json
import os
import random
from pathlib import Path

os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY', '1')
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get('PROJECT_DATA', ROOT.parent / 'project_release' / 'project_release'))
CACHE = ROOT / 'cache'
OUT = ROOT / 'output'
for directory in (CACHE, OUT):
    directory.mkdir(exist_ok=True)
SEED = 42

def seed_all():
    random.seed(SEED)
    np.random.seed(SEED)
    import torch
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.set_num_threads(4)

def load_data(include_test=True):
    arrays = [json.loads((DATA / name).read_text(encoding='utf-8'))
              for name in ('catalog.json', 'train_gold.json')]
    arrays.append(json.loads((DATA/'test_queries.json').read_text(encoding='utf-8')) if include_test else [])
    catalog, train, test = arrays
    ids = {r['item_id'] for r in catalog}
    assert len(ids) == len(catalog) == 50000
    assert len(train) == 20000
    assert not include_test or len(test) == 19858
    assert all(r['item_id'] in ids for r in train)
    assert all(len(r['reviews']) == 5 for r in train + test)
    return arrays

def split_indices(train):
    # Whole products held out, so none of their reviews/labels enters supervised training.
    products = np.array(sorted({r['item_id'] for r in train}))
    np.random.default_rng(SEED).shuffle(products)
    dev_products, audit_products = set(products[:2000]), set(products[2000:4000])
    fit = np.array([i for i,r in enumerate(train) if r['item_id'] not in dev_products | audit_products])
    dev = np.array([i for i,r in enumerate(train) if r['item_id'] in dev_products])
    audit = np.array([i for i,r in enumerate(train) if r['item_id'] in audit_products])
    return fit, dev, audit

def query_text(row):
    return ' '.join(r['text'] for r in row['reviews'])

def product_text(row):
    return ' '.join(str(row.get(k, '')) for k in ('title','store','features','description'))

def gold_indices(catalog, rows):
    lookup = {r['item_id']:i for i,r in enumerate(catalog)}
    return np.array([lookup[r['item_id']] for r in rows], dtype=np.int32)

def topk(scores, k=100):
    idx = np.argpartition(-scores, k-1, axis=1)[:,:k]
    values = np.take_along_axis(scores, idx, axis=1)
    order = np.argsort(-values, axis=1, kind='stable')
    return np.take_along_axis(idx, order, axis=1), np.take_along_axis(values, order, axis=1)

def recall(candidates, labels, k=10):
    return float(np.mean(np.any(candidates[:,:k] == labels[:,None], axis=1)))

def save_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')

def submit(catalog, test, predictions, path):
    assert predictions.shape == (len(test), 10)
    assert all(len(set(r.tolist())) == 10 for r in predictions)
    assert predictions.min() >= 0 and predictions.max() < len(catalog)
    columns = ['query_id'] + [f'item_id_{i}' for i in range(1,11)]
    with Path(path).open('w', encoding='utf-8', newline='') as f:
        w = csv.writer(f); w.writerow(columns)
        for row, pred in zip(test, predictions):
            w.writerow([row['query_id']] + [catalog[i]['item_id'] for i in pred])
    with Path(path).open(encoding='utf-8', newline='') as f:
        rows = list(csv.reader(f))
    assert rows[0] == columns and len(rows) == len(test)+1
    assert [r[0] for r in rows[1:]] == [r['query_id'] for r in test]
    print('Verified submission:', Path(path).name, len(test), 'rows', flush=True)

def manifest(catalog, train):
    fit, dev, audit = split_indices(train)
    save_json(OUT / 'data_manifest.json', {
        'sha256': {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in DATA.glob('*.json')},
        'seed':SEED, 'catalog_size':len(catalog),
        'fit_queries':[train[i]['query_id'] for i in fit],
        'dev_queries':[train[i]['query_id'] for i in dev],
        'audit_queries':[train[i]['query_id'] for i in audit],
        'validation_catalog':'all 50000 products',
        'privacy':'All review processing is local; no external inference calls.'})

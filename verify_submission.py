"""Validate every prediction against the release's exact submission contract."""
import argparse
import csv
import hashlib
from pathlib import Path
from common import load_data,save_json,OUT

def verify(path, report_path=None):
    catalog,_,test=load_data();valid={r['item_id'] for r in catalog}
    with Path(path).open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f)
        expected=['query_id']+[f'item_id_{i}' for i in range(1,11)]
        assert reader.fieldnames==expected,reader.fieldnames
        rows=list(reader)
    assert len(rows)==19858
    assert [r['query_id'] for r in rows]==[r['query_id'] for r in test]
    for row in rows:
        ids=[row[f'item_id_{i}'] for i in range(1,11)]
        assert len(set(ids))==10,'Duplicate predicted ID'
        assert set(ids)<=valid,'Unknown product ID'
        assert None not in row,'Extra CSV columns'
    result={'file':str(Path(path).resolve()),'rows':len(rows),'distinct_products_per_query':10,
        'query_order':'matches test_queries.json','catalog_membership':'all valid',
        'sha256':hashlib.sha256(Path(path).read_bytes()).hexdigest()}
    save_json(report_path or OUT/(Path(path).stem+'_verification.json'),result)
    print(result)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('submission');a=p.parse_args();verify(a.submission)

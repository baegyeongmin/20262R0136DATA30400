"""Compute reproducible numeric cases; never emit product/review text or summaries."""
from pathlib import Path
import argparse
import contextlib
import io
import json
import re
import numpy as np
import gpu_multi_fusion as multi
import gpu_experiment as ge

ROOT=Path(__file__).resolve().parent

def tokens(text):return set(re.findall(r'[a-z0-9]+',str(text).lower()))

def main():
    ge.libs()
    args=argparse.Namespace(data_dir=ROOT.parent/'project_release/project_release',
        run_dir=ROOT/'gpu_runs/report_case_work',pool_run=ROOT/'gpu_runs/postrank_nov20_v1',
        words_run=ROOT/'gpu_runs/words_nov20_v1',category_run=ROOT/'gpu_runs/category_nov19_v1',
        ce_scores=ROOT/'output/swc200_score_backup/dev_scores.npz',
        ltr_scores=ROOT/'output/gpu_colab/ltr_rebuild_dev_scores.npz',
        e5_scores=ROOT/'output/gpu_colab/e5_dev_pool_scores.npz',chunk=64)
    recipe_path=ROOT/'gpu_runs/multi_ce200_ltr_e5_nov20_v1/recipe.json'
    recipe=json.loads(recipe_path.read_text())
    from threadpoolctl import threadpool_limits
    with contextlib.redirect_stdout(io.StringIO()),threadpool_limits(limits=4):
        pool,ids,terms,provenance,_=multi.build_terms(args,'dev')
        common,catalog,train,_,splits=ge.common_data(args)
        rows=[train[int(i)] for i in splits[1]]
        assert [str(r['query_id']) for r in rows]==list(ids)
        labels=common.gold_indices(catalog,rows)
    mask=pool==labels[:,None]
    present=mask.any(1)
    position=mask.argmax(1)
    score=sum(recipe['weights'][name]*value for name,value in terms.items())
    score=np.where(pool>=0,score,-np.inf)
    order=np.argsort(-score,axis=1,kind='stable')
    ranks=np.empty_like(order)
    np.put_along_axis(ranks,order,np.broadcast_to(np.arange(pool.shape[1]),pool.shape),axis=1)
    final_rank=np.where(present,ranks[np.arange(len(pool)),position]+1,9999)
    component={}
    for name,value in terms.items():
        at=value[np.arange(len(pool)),position]
        component[name]=np.where(present&(at>0),np.rint(1/np.maximum(at,1e-12)-31).astype(int)+1,9999)
    assert abs(float(np.mean(final_rank<=10))-recipe['dev_recall_at_10'])<1e-12
    success=np.flatnonzero((final_rank<=3)&(component['sparse']>10)&(component['ce']<=10)&(component['e5']<=10))
    failure=np.flatnonzero((final_rank>10)&(final_rank<=60)&((component['ce']<=10)|(component['e5']<=10)))
    assert len(success) and len(failure)
    cases=[]
    for kind,i in [('Success',int(success[0])),('Failure',int(failure[0]))]:
        row=rows[i]
        wrong=int(pool[i,order[i,0]])
        gold_title=tokens(catalog[int(labels[i])]['title'])
        predicted_title=tokens(catalog[wrong]['title'])
        support=lambda title:[len(tokens(review['text'])&title) for review in row['reviews']]
        cases.append({'kind':kind,'gold_final_rank':int(final_rank[i]),
            'gold_source_rank':{k:int(v[i]) if v[i]!=9999 else None for k,v in component.items()},
            'gold_title_token_overlap_per_review':support(gold_title),
            'top_prediction_title_token_overlap_per_review':support(predicted_title)})
    ce=component['ce']<=10
    final=final_rank<=10
    result={'recipe_sha256':ge.digest(recipe_path),'recipe_fingerprint':recipe['fingerprint'],
        'queries':len(pool),'candidate_coverage_count':int(present.sum()),'top10_correct':int(final.sum()),
        'retrieval_failures':int((~present).sum()),'ranking_failures':int((present&~final).sum()),
        'ce_hit_final_hit':int((ce&final).sum()),'ce_miss_final_hit':int((~ce&final).sum()),
        'ce_hit_final_miss':int((ce&~final).sum()),'ce_miss_final_miss':int((~ce&~final).sum()),
        'case_selection':'First dev index satisfying frozen success/failure rank criteria; illustrative, not representative',
        'cases':cases,'contains_original_review_text':False}
    target=ROOT/'output/report_evidence'
    target.mkdir(parents=True,exist_ok=True)
    (target/'numeric_cases.json').write_text(json.dumps(result,indent=2)+'\n')
    lines=[r'\begin{table}[t]',r'\caption{Deterministically selected development cases. A dash denotes an item absent from that component.}',
           r'\label{tab:cases}',r'\centering',r'\begin{tabular}{lrrrrrr}',r'\toprule',
           r'Case & Sparse & Word & CE & Tree & E5 & Final \\',r'\midrule']
    for case in cases:
        values=[case['gold_source_rank'].get(k) for k in ['sparse','word','ce','ltr','e5']]+[case['gold_final_rank']]
        lines.append(case['kind']+' & '+' & '.join('-' if v is None else str(v) for v in values)+r' \\')
    lines += [r'\bottomrule',r'\end{tabular}',r'\end{table}']
    for case in cases:
        gold=case['gold_title_token_overlap_per_review']
        wrong=case['top_prediction_title_token_overlap_per_review']
        lines.append(r'\paragraph{'+case['kind']+r' case.} '+'The gold-item title shares '+str(gold)+
                     ' distinct alphanumeric tokens with reviews 1--5, respectively. The first-ranked candidate shares '+str(wrong)+
                     '. These are diagnostic counts computed locally; common words and repeated attributes can contribute to the counts.')
    lines.append('Across all 2,000 development queries, fusion rescues '+str(result['ce_miss_final_hit'])+
                 ' CE misses and loses '+str(result['ce_hit_final_miss'])+' CE hits. Of '+str(int((~final).sum()))+
                 ' final errors, '+str(result['retrieval_failures'])+' have no gold item in the candidate pool and '+
                 str(result['ranking_failures'])+' retain the gold item below rank 10. Cases were selected by their rank criteria; they are not a random sample.')
    (ROOT/'report_cases.tex').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({'numeric_report_cases_ready':2,'retrieval_errors':result['retrieval_failures'],'ranking_errors':result['ranking_failures']}),flush=True)

if __name__=='__main__':
    try:main()
    except Exception:
        print('{"report_case_error":1}',flush=True)
        raise SystemExit(1)

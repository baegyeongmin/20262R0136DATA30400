"""Reconcile numeric run receipts without opening review datasets."""
from pathlib import Path
import json
root=Path(__file__).resolve().parent
p=root/'GPU_NOV20_RESULTS.json'
value=json.loads(p.read_text())
value['updated_at']='2026-11-20T13:38:00+09:00'
value['new_experiments']['pretrained_ce']['epoch2_dev_recall_at_10']=.550
value['new_experiments']['pretrained_ce']['epoch2']='completed; rejected versus epoch1'
for key,directory in [('ce_sparse_words_category_boundary','late_sweep_ce_epoch1_nov20_v2'),
                      ('ce_sparse_words_category_frozen_e5','late_ce_e5_nov20_v1'),
                      ('ce_sparse_words_category_lgbm','late_ce_ltr_nov20_v1')]:
    data=json.loads((root/'gpu_runs'/directory/'dev_receipt.json').read_text())
    value['new_experiments'][key]={'best':data['best'],'checks':data['checks'],'recipe_fingerprint':data['recipe_fingerprint'],'selection_biased':True}
value['new_experiments']['ce_sparse_words_category_frozen_e5']['component_in_ltr_slot']='frozen E5 cosine, not learned LTR'
value['new_experiments']['e5_frozen_fullcatalog']={'dev_recall_at_1':.2295,'dev_recall_at_10':.4995,'dev_recall_at_200':.909,'fit_test_encoding_complete':True}
value['new_experiments']['lgbm_rebuild']=json.loads((root/'output/gpu_colab/ltr_rebuild_selection.json').read_text())
for key,directory in [('six_source_ce400_lgbm_e5','multi_ce_ltr_e5_nov20_v1'),
                      ('six_source_ce200_lgbm_e5','multi_ce200_ltr_e5_nov20_v1')]:
    data=json.loads((root/'gpu_runs'/directory/'dev_receipt.json').read_text())
    value['new_experiments'][key]={'best':data['best'],'selection_biased':True,'receipt':'gpu_runs/'+directory+'/dev_receipt.json'}
value['new_experiments']['e5_ridge_adapter']={'selected_mix':0,'baseline_dev_recall_at_10':.4995,'adaptation_rejected':True,'receipt':'gpu_runs/e5_adapter_v1/dev_receipt.json'}
value['new_experiments']['nn312']={'state':'training','epoch1_dev_recall_at_10':.6625,'epoch2_dev_recall_at_10':.6675,'fit_only_oof':True}
value['new_primary_dev_best']=.7035
value['new_kaggle_submission']=False
p.write_text(json.dumps(value,indent=2)+'\n')
print('{"results_reconciled":1}')

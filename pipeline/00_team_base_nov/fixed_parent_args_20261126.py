"""Root paths and immutable proof pins for the full incumbent 1502 replay."""
from pathlib import Path
R=Path(__file__).resolve().parent;O=R/'output/kaggle_20261126'
def parent_args():
 return {'root':R,'large-run':R/'output/kaggle_20261125/large_warm_lora_results_v1',
  'large-completion-sha':'7f549c85f595dd21856ec2752d42a25f075f7329c21582b4d1fc923d1f5fe76e',
  'large-decision':R/'output/kaggle_20261125/large_fixed_decision_v1.json',
  'large-decision-sha':'e70d9b90f9b822789de10fa3c4f58007f41f96e670fde098a715a31d9a13c695',
  'large-result':R/'output/kaggle_20261125/large_fixed_replacement_v1/result.json',
  'global-result':R/'output/kaggle_20261125/global_selection_result_v1.json',
  'lambda-run':O/'query_family_lambda_results_v1',
  'lambda-completion-sha':'ca2504a017c60a09d5ff0de51df03adef082d2e45089b242ff985d0c813de974',
  'lambda-plan':R/'PM_QUERY_FAMILY_LAMBDARANK_RUN_20261126.json',
  'lambda-plan-sha':'e100a57fceb9535741d6b8a301c4f99bcfcf88a37a95811767a69b3e0ecc2e39',
  'lambda-decision':O/'query_family_lambda_decision_v1.json',
  'lambda-decision-sha':'1a7310941daf7c5745be6c89fa2676232150507f982ebfd5ac9c22c0d95ac969',
  'incumbent-result':O/'query_family_lambda_fixed_comparison_v1/candidate_eval/result.json',
  'incumbent-top10':O/'query_family_lambda_fixed_comparison_v1/candidate_eval/replacement_dev_top10.npz',
  'incumbent-selection':O/'fixed_lambda_comparison_result_v1.json','wave':R/'PM_FIXED_NEXT_WAVE_20261126.json'}

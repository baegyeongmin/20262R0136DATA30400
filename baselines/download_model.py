"""Download public model weights only; this script never reads project reviews."""
import json
import os
from pathlib import Path
os.environ['HF_HUB_DISABLE_TELEMETRY']='1'
os.environ['HF_HUB_DISABLE_XET']='1'
os.environ['HF_HUB_DOWNLOAD_TIMEOUT']='120'
from huggingface_hub import HfApi, snapshot_download

ROOT=Path(__file__).resolve().parent
MODEL='sentence-transformers/msmarco-MiniLM-L6-cos-v5'
def main():
    destination=ROOT/'models'/'msmarco-MiniLM-L6-cos-v5'
    record=ROOT/'model_provenance.json'
    if record.exists():
        revision=json.loads(record.read_text(encoding='utf-8'))['revision']
    else:
        revision=HfApi().model_info(MODEL).sha
    snapshot_download(MODEL,revision=revision,local_dir=destination,
        allow_patterns=['config.json','model.safetensors','tokenizer.json','tokenizer_config.json',
                        'special_tokens_map.json','vocab.txt','README.md','modules.json',
                        '1_Pooling/config.json','sentence_bert_config.json'],max_workers=2)
    record.write_text(json.dumps({
        'model':MODEL,'revision':revision,
        'source':'https://huggingface.co/'+MODEL,
        'documented_finetuning_data':'500k query-answer pairs from MS MARCO Passages',
        'selection_reason':'Publisher documents MS MARCO training, not Amazon product fine-tuning.',
        'inference':'Local CPU; no review text sent to network services.',
        'additional_training_data':'Only supplied project train_gold.json.'},indent=2),encoding='utf-8')
    print('Model downloaded:',MODEL,'revision',revision,flush=True)
if __name__=='__main__': main()

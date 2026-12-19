"""ColBERT round 2 (pseudo-labelled test) on a Modal A100: same code as the Kaggle kernel data304-colbert2, paths moved to the
data304-q8 volume (/vol/data: catalog/train/test json; /vol/c2in: slim dev_dump/parent_deep pools, train_top30, round-1 model,
round-1 test pool scores, SPLADE-FT dev scores, pseudo_v1). Outputs -> /vol/c2out.  Run: modal run --detach modal_colbert2.py"""
import subprocess, sys
from pathlib import Path
import modal

app = modal.App("data304-colbert2")
vol = modal.Volume.from_name("data304-q8")
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch==2.5.1", "transformers==4.48.3", "numpy", "safetensors", "huggingface_hub", "einops")
         .add_local_file(Path(__file__).with_name("run_colbert2.py"), "/root/run.py"))


@app.function(image=image, volumes={"/vol": vol}, gpu="A100", timeout=3 * 3600)
def main():
    r = subprocess.run([sys.executable, "/root/run.py"]); vol.commit()
    if r.returncode: raise SystemExit(r.returncode)

"""rbl1p = all-roberta-large-v1 (Amazon-free) dual fine-tune + TTA on Modal A100 (2026-12-17; Colab T4 run lost during export).
Run: modal deploy modal_rbl.py, then Function.from_name("data304-rbl", "run").spawn()."""
import os, subprocess, sys
from pathlib import Path
import modal

app = modal.App("data304-rbl")
vol = modal.Volume.from_name("data304-q8")
here = Path(__file__).parent
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch==2.5.1", "transformers==4.48.3", "numpy", "safetensors", "huggingface_hub")
         .add_local_file(here / "run_rbl.py", "/root/run_rbl.py").add_local_file(here / "run_rbltta.py", "/root/run_rbltta.py"))


@app.function(image=image, volumes={"/vol": vol}, gpu="A100", timeout=4500)  # hard stop 75 min (A100-40GB ~$2.6 worst case); Modal cap $28
def run():
    for f in ("run_rbl.py", "run_rbltta.py"):  # commit after each step so a later failure keeps the earlier output
        r = subprocess.run([sys.executable, f"/root/{f}"], env=dict(os.environ)); vol.commit()
        if r.returncode: raise SystemExit(f"{f} failed {r.returncode}")

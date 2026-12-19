"""eraL = DeBERTa-v3-large era regressor (4-fold, catalog text -> item mean review year) on Modal A100 (2026-12-17).
Run: modal deploy modal_eraL.py, then Function.from_name("data304-eraL", "run").spawn()."""
import os, subprocess, sys
from pathlib import Path
import modal

app = modal.App("data304-eraL")
vol = modal.Volume.from_name("data304-q8")
here = Path(__file__).parent
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch==2.5.1", "transformers==4.48.3", "numpy", "sentencepiece", "huggingface_hub")
         .add_local_file(here / "run_eraL.py", "/root/run_eraL.py"))


@app.function(image=image, volumes={"/vol": vol}, gpu="A100", timeout=3300)  # hard stop 55 min (A100-40GB ~$1.9 worst case); cap $30, metered $27.18 before
def run():
    r = subprocess.run([sys.executable, "/root/run_eraL.py"], env=dict(os.environ)); vol.commit()
    if r.returncode: raise SystemExit(f"run_eraL.py failed {r.returncode}")

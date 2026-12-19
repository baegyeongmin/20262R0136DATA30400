"""e5l2a EXPORT ONLY on a Modal L4 (2026-12-16); model trained on Colab T4.
Run: modal deploy modal_e5l2.py, then Function.from_name("data304-e5l2a", "run").spawn() (survives the local client)."""
import os, subprocess, sys
from pathlib import Path
import modal

app = modal.App("data304-e5l2a")
vol = modal.Volume.from_name("data304-q8")
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch==2.5.1", "transformers==4.48.3", "numpy", "safetensors", "huggingface_hub")
         .add_local_file(Path(__file__).with_name("run_e5l2a_export.py"), "/root/run_e5l2a_export.py"))


@app.function(image=image, volumes={"/vol": vol}, gpu="L4", timeout=2700)  # hard stop 45 min (L4 ~$0.60 worst case); Modal cap $20, $19.23 used
def run(phase: str = "all"):
    r = subprocess.run([sys.executable, "/root/run_e5l2a_export.py"], env=dict(os.environ)); vol.commit()
    if r.returncode: raise SystemExit(f"run_e5l2a_export failed {r.returncode}")

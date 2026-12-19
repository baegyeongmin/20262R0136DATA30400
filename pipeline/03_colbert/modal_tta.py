"""Review-order TTA encode-only runs on Modal (2026-12-14). Run: modal run --detach modal_tta.py::main --which e5l|col"""
import subprocess, sys
from pathlib import Path
import modal

app = modal.App("data304-tta")
vol = modal.Volume.from_name("data304-q8")
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch==2.5.1", "transformers==4.48.3", "numpy", "safetensors", "huggingface_hub", "einops")
         .add_local_dir(Path(__file__).parent, "/root/tta", ignore=["__pycache__"]))


@app.function(image=image, volumes={"/vol": vol}, gpu="L4", timeout=5400)
def run(which: str):
    r = subprocess.run([sys.executable, f"/root/tta/run_{which}.py"]); vol.commit()
    if r.returncode: raise SystemExit(r.returncode)


@app.local_entrypoint()
def main(which: str):
    run.remote(which)

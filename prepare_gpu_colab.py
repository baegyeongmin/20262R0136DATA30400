"""Build a private, hash-verified Colab input bundle; never print review text."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parent
DATA_NAMES = ('catalog.json', 'train_gold.json', 'test_queries.json', 'category_taxonomy.txt')
SOURCE_NAMES = ('gpu_experiment.py', 'common.py', 'model_provenance.json', 'verify_submission.py')


def cell(kind, text):
    result = {'cell_type': kind, 'metadata': {}, 'source': text.splitlines(keepends=True)}
    if kind == 'code':
        result.update(execution_count=None, outputs=[])
    return result


def notebook():
    return {
        'nbformat': 4, 'nbformat_minor': 5,
        'metadata': {'colab': {'name': 'Final_GPU_Experiment.ipynb'},
                     'accelerator': 'GPU', 'kernelspec': {'display_name': 'Python 3', 'name': 'python3'}},
        'cells': [
            cell('markdown', '# Final project GPU experiment\n'
                 'Full transformer contrastive learning; supplied project data only. '
                 'No external LLM inference. Scores are unmeasured until this notebook runs.\n\n'
                 'Select a GPU runtime. Upload final_gpu_input.zip from the local package. '
                 'Keep this notebook private: the input archive contains the provided dataset. '
                 'Checkpoints go to /content by default; optionally set RUN to a mounted Drive directory '
                 'before training to survive a runtime reset. Old CPU submission stays preserved. '
                 'Selection uses the existing development split; the previously inspected audit is not used for tuning.'),
            cell('code', 'import sys, subprocess\n'
                 'subprocess.run([sys.executable, "-m", "pip", "install", "-q", '
                 '"transformers==4.57.3", "huggingface-hub==0.36.2", "tokenizers==0.22.2", '
                 '"scikit-learn>=1.4,<2", "scipy>=1.12,<2", "joblib>=1.3,<2"], check=True)\n'
                 'import torch\n'
                 'assert torch.cuda.is_available(), "Select Runtime > Change runtime type > GPU"\n'
                 'print({"torch": torch.__version__, "gpu": torch.cuda.get_device_name(0)})\n'),
            cell('code', 'from google.colab import files\n'
                 'uploaded = files.upload()\n'
                 'assert "final_gpu_input.zip" in uploaded, "Upload final_gpu_input.zip"\n'
                 'del uploaded\n'),
            cell('code', 'from pathlib import Path\nimport zipfile, json, hashlib, os\n'
                 'BASE = Path("/content/final_gpu_experiment")\n'
                 'BASE.mkdir(exist_ok=True)\n'
                 'with zipfile.ZipFile("final_gpu_input.zip") as z:\n'
                 '    for member in z.infolist():\n'
                 '        target = (BASE / member.filename).resolve()\n'
                 '        assert target.is_relative_to(BASE.resolve()), "Unsafe archive member"\n'
                 '    z.extractall(BASE)\n'
                 'manifest = json.loads((BASE / "bundle_manifest.json").read_text())\n'
                 'for name, expected in manifest["sha256"].items():\n'
                 '    assert hashlib.sha256((BASE/name).read_bytes()).hexdigest() == expected, name\n'
                 'DATA = BASE / "data"\n'
                 'RUN = BASE / "runs" / "minilm_full_v1"\n'
                 '# Optional: mount Drive yourself and set RUN to a new private Drive run directory.\n'
                 'os.environ["PROJECT_DATA"] = str(DATA)\n'
                 'os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"\n'
                 'os.chdir(BASE / "source")\n'
                 'def run_stage(stage, *args):\n'
                 '    subprocess.run([sys.executable, "gpu_experiment.py", "--data-dir", str(DATA), '
                 '"--run-dir", str(RUN), stage, *args], check=True)\n'
                 'print({"verified_files": len(manifest["sha256"]), "run_dir": str(RUN)})\n'),
            cell('code', 'run_stage("self-test")\n'
                 'if not (RUN / "prepared.json").exists():\n'
                 '    run_stage("prepare", "--download-model")\n'),
            cell('code', '# Start the first development-selected full-transformer experiment.\n'
                 'run_stage("train", *(["--resume"] if (RUN / "checkpoints" / "last.pt").exists() else []))\n'),
            cell('code', 'run_stage("evaluate")\n'),
            cell('code', '# Predict only after reviewing development results.\n'
                 '# This uses the saved selected checkpoint; do not claim all-label refit unless performed.\n'
                 'run_stage("predict")\n'),
            cell('code', '# Inspect numeric experiment receipts and output locations only.\n'
                 'print("Run artifacts:")\n'
                 'for p in sorted(RUN.rglob("*")):\n'
                 '    if p.is_file() and p.suffix in {".json", ".csv"}:\n'
                 '        print(str(p.relative_to(RUN)), p.stat().st_size)\n'
                 '# To download a chosen CSV, call files.download(str(the_csv_path)).\n'),
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=ROOT.parent/'project_release'/'project_release')
    parser.add_argument('--output-dir', type=Path, default=ROOT/'output'/'gpu_colab')
    args = parser.parse_args()
    sources = [(ROOT/name, 'source/'+name) for name in SOURCE_NAMES]
    sources += [(args.data_dir/name, 'data/'+name) for name in DATA_NAMES]
    for path, _ in sources:
        if not path.is_file():
            raise FileNotFoundError(path)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {'purpose': 'Private Colab training input; do not publish supplied data',
                'sha256': {name: hashlib.sha256(p.read_bytes()).hexdigest() for p, name in sources}}
    archive = args.output_dir/'final_gpu_input.zip'
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for path, name in sources:
            z.write(path, name)
        z.writestr('bundle_manifest.json', json.dumps(manifest, indent=2))
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for name, expected in manifest['sha256'].items():
            assert hashlib.sha256(z.read(name)).hexdigest() == expected
    nbpath = args.output_dir/'Final_GPU_Experiment.ipynb'
    nbpath.write_text(json.dumps(notebook(), ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'archive': str(archive), 'archive_bytes': archive.stat().st_size,
                      'sha256': hashlib.sha256(archive.read_bytes()).hexdigest(),
                      'notebook': str(nbpath), 'verified_files': len(sources)}, indent=2))


if __name__ == '__main__':
    main()

# DATA304 Final Project: Review-to-Product Retrieval

Five reviews identify one unknown product among 50,000 catalog entries. The pipeline returns ten distinct product IDs per query. All review processing happens locally, with no external LLM inference calls.

## Selected result

The selected system combines the learned adapter/category reranker with a singleton-preserving unigram retriever by reciprocal-rank fusion (rare-term weight 0.5, rank offset 30). Development Recall@10 is **58.30%** on 2,000 queries. The previously untouched 2,000-query audit is **56.25%**. These are local scores, not Kaggle leaderboard scores. Selection was frozen before inspecting the audit, and no tuning was performed against its result.

The selected configuration and model hashes are in `final_config.json`. The final ranker is refitted on all 20,000 training labels for test inference. This refitted model is not assigned the pre-refit audit score; that score evaluates the selected recipe with audit labels held out.

## Current implementation

- BM25 over product metadata, title-weighted BM25, and word/bigram TF-IDF.
- Local MS MARCO MiniLM dense retrieval, using CPU dynamic INT8 linear layers and float32 output vectors. Each of the five reviews receives an equal token budget.
- Residual query/document retrieval-head fine-tuning using a contrastive learning-to-rank objective, in-batch negatives, and mined lexical/dense negatives. The pretrained transformer is frozen; this is head/adapter fine-tuning, not full transformer fine-tuning.
- LambdaRank reranking using whole-query and per-review scores, title character similarity, retrieval ranks, and dense similarity.
- Category support features from regularized classifiers fitted only on the 16,000 fitting products and their reviews. Classifier strength is selected on development classification accuracy; the audit labels are not used.
- A separate unigram index retains the 56,837 singleton metadata terms excluded by the original index, then complements the learned ranking with development-selected rank fusion.
- Resumable feature/embedding caches and full submission validation.

## Data and evaluation

Extract the supplied `project_release.zip`. By default the scripts read `../project_release/project_release/`. Set `PROJECT_DATA` to a different directory containing `catalog.json`, `train_gold.json`, `test_queries.json`, and `category_taxonomy.txt` if needed.

No previous-assignment datasets are used. No extra product/review data is downloaded. The public pretrained model's revision and documented training source are recorded in `model_provenance.json`; its publisher documents training on MS MARCO Passages. Model downloads are separated from local, offline review processing.

Training products are split deterministically with seed 42 into 16,000 fit, 2,000 development, and 2,000 final audit products. All 50,000 products remain in the retrieval catalog. Development/audit reviews and labels are excluded from supervised fitting. The audit set is reserved until final method selection. `output/data_manifest.json` records file hashes and split IDs. Local scores are **not Kaggle scores**.

## Setup

Python 3.12 is used locally. `environment.json` records the exact tested package versions. `requirements.txt` specifies compatible dependencies; for exact numerical reproduction match `environment.json` and use the pinned model revision.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export PROJECT_DATA=/absolute/path/to/project_release
bash run_experiments.sh
```

Windows PowerShell:

After installing dependencies and setting `PROJECT_DATA`, `./run_experiments.ps1` runs all stages with error checking. The individual commands are:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:PROJECT_DATA = 'C:\path\to\project_release'
.\.venv\Scripts\python.exe download_model.py
.\.venv\Scripts\python.exe lexical.py --mode all
.\.venv\Scripts\python.exe reviewaware.py --mode all
.\.venv\Scripts\python.exe rerank.py --variant enhanced
.\.venv\Scripts\python.exe dense.py --mode all
.\.venv\Scripts\python.exe adapter.py
.\.venv\Scripts\python.exe category.py
.\.venv\Scripts\python.exe rerank.py --variant adapter
.\.venv\Scripts\python.exe rare.py --mode dev
.\.venv\Scripts\python.exe finalize.py
```

CPU execution takes substantial time. Run large stages sequentially on a 16 GB machine. Embedding/feature stages checkpoint every 512 rows. Completed intermediate caches are reused. Do not alter model, tokenization, or feature settings while reusing their old caches. `dense.py --precision fp32` is an optional alternative and requires separate/cleared embedding caches. Partial FP32 results from the initial benchmark are retained in `cache/fp32_partial_backup/` and never mixed with INT8 results.

## Outputs and submission

`output/` contains local evaluation JSON files and CSV predictions. Model weights, caches, virtual environments, and provided datasets are excluded from Git. The scripts currently use student ID `2025320605`, matching the existing assignment filenames; verify the ID before submission.

The delivery file is `output/2025320605_final.csv`. All 19,858 predictions were independently replayed from the saved final model and cached test features, and matched the CSV exactly. Input/model hashes, all embedding norms, feature finiteness, CSV order and product IDs passed verification. The audit receipt is `output/delivery_audit.json`.

Run `python package_submission.py` after verification to create `output/2025320605_project_bundle.zip`. It contains source code and four comparison submissions (BM25, dense retrieval, retrieval-head fine-tuning and the final method), each named `2025320605_final.csv` in its own method folder. Review datasets, cached models, virtual environments and credentials are excluded. The archive is checked for integrity and every member is hash-verified.

CSV columns are `query_id,item_id_1,...,item_id_10`; all 19,858 rows preserve the release's query order. Validate any selected prediction file using:

```bash
python verify_submission.py output/2025320605_final.csv
```

`finalize.py` selects the highest development Recall@10, freezes the selected model hash, evaluates it once on the untouched audit set, and refits the final ranker on all training labels with the selected iteration count. Reranker training uses one positive, 32 hard negatives and 31 sampled tail negatives per query; evaluation and inference retain all 200 candidates. Early stopping monitors Recall@10 directly. The retrieval adapter remains fitted on the 16,000 fit products. This choice must be stated in the report.

Kaggle submissions and their official scores are pending. The report must compare BM25, dense retrieval, and learning-to-rank fine-tuning using actual Kaggle scores; do not substitute local validation numbers or invent leaderboard results. The English report (maximum eight pages), actual Kaggle submissions, and remote GitHub submission are separate deliverables.

## Source files

| File | Purpose |
| --- | --- |
| `common.py` | Data loading, product-held-out split, metrics and CSV writing |
| `lexical.py` | Sparse indexes and candidate search |
| `reviewaware.py` | Domain-aware IDF and title weighting |
| `download_model.py` | Public model download only |
| `dense.py` | Offline embedding computation and dense retrieval |
| `adapter.py` | Contrastive head fine-tuning |
| `category.py` | Category support from provided training labels |
| `rare.py` | Singleton-preserving retrieval and rank fusion |
| `rerank.py` | Candidate features and LambdaRank |
| `verify_submission.py` | Complete CSV contract checks |
| `finalize.py` | Frozen method selection, held-out audit and final output |
| `check_invariants.py` | Split, sparse scoring and ranking correctness checks |
| `audit_delivery.py` | Input/model hashes, complete embedding checks and full final-prediction replay |
| `package_submission.py` | Source/comparison archive with no review datasets or caches |

Seed settings include Python, NumPy, and PyTorch. LightGBM uses a fixed seed and deterministic column-wise training. Very small platform-dependent floating-point differences can still occur.

# DATA304 Final Project: Review-to-Product Retrieval

Five reviews identify one unknown product among 50,000 catalog entries. The pipeline returns ten distinct product IDs per query. All review processing happens locally, with no external LLM inference calls.

## October 28 candidate

The new recipe reaches **0.6790** development Recall@10 and **0.6790** on the
previously inspected secondary holdout (previous recipe: 0.6390 / 0.6160).
The user reported a Kaggle public score of **0.66018** on October 28, up
**0.02890** from 0.63128. This was not independently fetched; the exact CSV hash
and score provenance are recorded in `kaggle_results.json`. The 0.70 target remains unmet.

See [OCT28_EXPERIMENTS.md](OCT28_EXPERIMENTS.md) for experiments, selection
limits and reproduction. Run `python run_oct28.py` after completing the earlier
pipelines. The separate candidate is `output/oct28/2025320605_final.csv`; older
submissions are preserved. The English report and actual submission are separate.

## Cache management

The original 47,018,418,499 bytes of experimental cache were replaced with a
4,853,338,987-byte active archive: a net saving of **42.17 GB (89.7%)**. The 224
old files were deleted only after all 19,858 reconstructed predictions produced
the exact original CSV hash. `output/cache_cleanup_receipt.json` records removal.

The sections below describe the original full experiment workflow. For the
compacted cache, use the current submission reproduction command below.

`cache/active_submission.zip` retains the two final rankers, candidate IDs,
review-presence rankings and exact float32 test features in losslessly compressed
64-query blocks. `python reproduce_submission.py` streams these blocks, reruns
both models and verifies the complete CSV SHA-256 without expanding large arrays
or persisting duplicate scores. Use `--output PATH` to write the reproduced CSV,
or `python run_oct28.py --reproduce` to verify it without writing another copy.

PowerShell commands:

```powershell
./manage_cache.ps1 -Mode Status   # Display current cache size.
./manage_cache.ps1 -Mode Prepare  # Build if needed, verify all rows, prepare a plan.
./manage_cache.ps1 -Mode Clean    # Remove only the verified, unchanged old snapshot.
```

Cleanup is restricted to concrete files under this project's `cache` directory.
It checks the retained archive hash and all target paths/sizes/timestamps first,
does not delete recursively, and preserves new or changed cache files. The plan
and deletion receipt are stored under `output/`. Dataset, CSVs, source code,
evaluation records, `.venv` and the public pretrained-model directory are kept.

This mode can reproduce the existing test submission. It cannot train new
rankers or generate features for new queries without rebuilding intermediates.
For further experiments, use a fresh experiment directory with the preserved
source/data and rebuild the full pipeline; preserve the frozen historical
selection and evaluation records. The source ZIP excludes the large active
cache, so keep it locally if immediate reproduction is needed.

## Previous stronger retrieval experiments

The selected new ensemble reaches **63.90% development Recall@10**, compared with the previous candidate's 59.25%. It uses the 400-candidate ranker (weight 1) and review-presence retrieval (weight 0.25), with reciprocal-rank offset 30. The ranker has 63 leaves and 309 boosting iterations; it reaches 63.60% alone. Selection is frozen in `output/strong_selection.json`. The selected output location is `output/strong/2025320605_final.csv`; the user subsequently reported a Kaggle public score of **0.63128**, up **0.04381** (4.381 percentage points) from 0.58747. This score was not independently fetched; its provenance and file hash are recorded in `kaggle_results.json`.

After freezing selection, the same recipe reaches **61.60% on the previously inspected holdout**, versus 56.95% for the previous candidate. Both comparisons improve by 4.65 percentage points. This holdout is secondary evidence, not a fresh untouched test; no further tuning follows its evaluation.

The new CSV passed complete verification: all 19,858 predictions match replayed saved-model inference and independently reconstructed rank fusion; every row has ten distinct catalog IDs in the required order. The word encoder was re-encoded from saved weights and local inputs, and cached category features matched the reference exactly on 31,200 query/product pairs. Original CSV hashes are unchanged. See `output/strong_audit.json`; this verifies saved inference, not a second clean end-to-end retraining run.

`learned_words.py` trains a 256-dimensional word-vector dual encoder from the supplied data. Its SVD initializer aligns fitting reviews with their product metadata; contrastive learning then updates the word embeddings and query/document projection heads. The selected one-epoch encoder reaches 41.75% development Recall@10. This is a locally trained word encoder, not pretrained-transformer fine-tuning.

`crossfit_rank.py` replaces in-sample category features with four-fold out-of-fold classifier predictions. Each fitting query and its paired positive product are excluded from the classifiers that generate its training features. This corrects the large train/inference mismatch in the earlier category ablation. The resulting 103-feature ranker reaches 60.65% development Recall@10; fusion with the word encoder reaches 62.60% before candidate expansion.

`word_crossfit.py` also constructs out-of-fold word features and retrieval candidates. `expanded_rank.py` preserves the original 200 candidates and adds 200 from learned-word, rare-word and review-presence retrieval, without inserting the gold product. The expanded pool contains the correct product for 97.20% of development queries. Its 114-feature ranker is compared with the simpler ensemble using development data only.

After the original and first improvement pipelines, run `bash run_strong.sh` or `./run_strong.ps1`. `strong_select.py` freezes development selection before checking the previously inspected holdout. `strong_validate.py` re-encodes test queries with the saved word model, replays selected rankers from cached features, and checks every final CSV row. `package_strong.py` packages source, numeric experiment receipts and the selected prediction file without review datasets or model caches. Large CPU stages should run sequentially on a 16 GB machine.

## October 19 first improvement run

The user reported a Kaggle public Recall@10 of **0.58747** for the original `output/2025320605_final.csv`. The score was not fetched independently; `kaggle_results.json` records its source and the exact original file hash. Historical audit/configuration files predate that submission and remain unchanged.

The new development-selected ensemble reaches **59.25%** on the same 2,000 development queries (original: 58.30%). It combines the original ranker (weight 1), singleton-aware retrieval (0.5), a new ranker (1), and review-presence retrieval (0.5), with reciprocal-rank offset 30. The new ranker adds 38 lexical features: rare-token and title similarities, individual-review statistics, repeated-review evidence, and numeric-title coverage. The review-presence retriever counts a term at most once in each review before combining the five reviews. Every component searches the same full catalog or reranks its documented candidates.

The original CSV is preserved. The improved candidate is written to `output/improved/2025320605_final.csv`; it has no Kaggle score yet. `output/v2/2025320605_final.csv` is an intermediate ablation, not the recommended submission. Sparse category stacking was tried and rejected on development data; its five features are excluded from the final 88-feature ranker. The pretrained transformer remains frozen.

After configuration freeze, the selected ensemble achieved **56.95%** on the previously inspected v1 holdout, compared with the original 56.25% (51 gains and 37 losses). This is secondary evidence, not a new untouched evaluation. Full saved-inference verification is recorded in `output/improvements_audit.json`. Run `python package_improvements.py` after that check to build the updated source/prediction archive under `output/improved/`; it excludes review datasets, models, feature caches and credentials.

After the original pipeline has completed, run `bash run_improvements.sh`, or `./run_improvements.ps1` on Windows. The improvement run reuses v1 embeddings/features, selects only on development queries, freezes its configuration, refits the new ranker on all available training labels, generates predictions, and independently checks saved inference. All experiments use the provided data only. The old 2,000-query audit was already inspected during v1; subsequent results on it are labeled **previously inspected holdout**, not a new untouched audit.

## Original v1 result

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

Training products are split deterministically with seed 42 into 16,000 fit, 2,000 development, and 2,000 final audit products. All 50,000 products remain in the retrieval catalog. Development/audit reviews and labels are excluded from supervised fitting during method selection. The audit set was reserved until original v1 selection; it is a previously inspected holdout for subsequent experiments. Final submission rankers are refitted on all 20,000 labels after selection. `output/data_manifest.json` records file hashes and split IDs. Local scores are **not Kaggle scores**.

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

The original v1 delivery file is `output/2025320605_final.csv`. All 19,858 original predictions were independently replayed from the saved final model and cached test features, and matched the CSV exactly. Input/model hashes, all embedding norms, feature finiteness, CSV order and product IDs passed verification. The original audit receipt is `output/delivery_audit.json`; the stronger candidate uses the separate `output/strong/` directory and `output/strong_audit.json` receipt.

Run `python package_submission.py` after verification to create `output/2025320605_project_bundle.zip`. It contains source code and four comparison submissions (BM25, dense retrieval, retrieval-head fine-tuning and the final method), each named `2025320605_final.csv` in its own method folder. Review datasets, cached models, virtual environments and credentials are excluded. The archive is checked for integrity and every member is hash-verified.

CSV columns are `query_id,item_id_1,...,item_id_10`; all 19,858 rows preserve the release's query order. Validate any selected prediction file using:

```bash
python verify_submission.py output/2025320605_final.csv
```

`finalize.py` selects the highest development Recall@10, freezes the selected model hash, evaluates it once on the untouched audit set, and refits the final ranker on all training labels with the selected iteration count. Reranker training uses one positive, 32 hard negatives and 31 sampled tail negatives per query; evaluation and inference retain all 200 candidates. Early stopping monitors Recall@10 directly. The retrieval adapter remains fitted on the 16,000 fit products. This choice must be stated in the report.

The original final CSV has a user-reported Kaggle public score of 0.58747, and the stronger final CSV has a user-reported score of **0.63128**. The first improved candidate and comparison methods still have no reported Kaggle scores. The report must compare BM25, dense retrieval, and learning-to-rank fine-tuning using actual Kaggle scores; do not substitute local validation numbers or invent leaderboard results. The English report (maximum eight pages), remaining Kaggle submissions, and remote GitHub submission are separate deliverables.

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

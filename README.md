# DATA30400 Final Project: Which Product Are These Reviews About?

Gyeongmin Bae (student ID 2025320605), Kaggle team **korea-dt-65**.

Given five user reviews of one product, the task is to return ten candidate product IDs out of a 50,000-item catalog (metric: Recall@10).
The final submission is `submission/2025320605_final.csv`, which scores **0.90462** on the public leaderboard (notebook version v73).
The report is in `report/report.pdf`.

## Repository layout

| Path | Content |
|---|---|
| `run_all.sh` | Reproduces the final submission (re-runs the final stage on Kaggle and checks the result against `submission/`). |
| `submission/` | The submitted CSV, the exact notebook code that produced it (`kaggle_kernel_run.py`) and its log. |
| `pipeline/00_team_base_nov/` | Base retrieval code from November: sparse/word/category retrievers, the 600-candidate pool, the cross-encoder and LTR rerankers whose scores are fusion features. |
| `pipeline/01_base_inputs/` | Scripts that turn the base pipeline into the fusion inputs (`parent_deep.npz` pool, `dev_dump.npz`, `goldlike_p2.npy`, `mem_time.npz`, `mem_meta.npz`) and `meta_fuse.py` (Stage 4 post-processing). |
| `pipeline/02_splade_ft/` | Fine-tuned SPLADE++ expert and the hard-negative miner (`negs.py` writes `train_top30.npy`). |
| `pipeline/03_colbert/` | jina-ColBERT v1: round 1 (Kaggle notebook), round 2 with pseudo labels, and the test-time augmentation scorer. |
| `pipeline/04_e5_large/` | e5-large v1 bi-encoder: round 1 with pseudo labels; the final expert **e5L** (`e5L_job.py`, same-leaf batches, 384-token product texts, AWS L4); the earlier round 2 (`run_e5l2a*.py`, used up to v69). |
| `pipeline/05_roberta_large/` | all-roberta-large-v1 bi-encoder and its TTA scorer. |
| `pipeline/06_review_memory/` | Review-to-review memory (TF-IDF + SPLADE-FT + a fine-tuned e5-large v1 bundle matcher + metadata). |
| `pipeline/07_era_prior/` | Product-era regressors (DeBERTa-v3 base/large) and the stacked era prior notebook. |
| `pipeline/08_final_fusion/` | The final stage: linear listwise fusion + memory/tier/capacity routing, as a Kaggle CPU notebook. |
| `baselines/` | Course techniques for the results table: BM25, dense retrieval, fine-tuning, LambdaRank (self-contained, runs on CPU). |
| `report/` | Report source (`report.tex`, ACM small template) and PDF. |

The competition data (`catalog.json`, `train_gold.json`, `test_queries.json`, `category_taxonomy.txt`) is not included.

`pipeline/00_team_base_nov/` is the complete November code base, so the replay scripts in `01` can import it. It also contains November experiments that are **not** part of the final submission, for example e5-large-v2, monoT5 and query-LoRA runs; the final pipeline does not use any of them. `pipeline/02_splade_ft/qwen_embed_expert_v1.py` is only imported for its text helpers (`doc_text`, `DEV`, `recall10`). Its Qwen embedding code is never run.

## Pipeline

1. **Stage 1, candidate pool (`00`, `01`)**: reciprocal-rank fusion of BM25/TF-IDF variants, a word-vector encoder and a category classifier keeps 600 candidates per query.
2. **Stage 2, experts (`02`-`07`)**: five experts score every candidate. They are e5-large v1, all-roberta-large-v1, jina-ColBERT v1, SPLADE++ (all fine-tuned) and an era prior that compares the query's review dates with the predicted era of each product.
3. **Stage 3, fusion (`08`)**: per-query z-scores and rank features of the experts are combined by a linear listwise model fitted on 2,000 held-out training queries.
4. **Stage 4, routing (`08`, `01/meta_fuse.py`)**:
   - The review memory boosts train items whose training reviews look like the query (weight 2.0, threshold 6).
   - Train items get a category-tier prior.
   - A capacity Sinkhorn step lets every item be the answer at most once (train-item mass x0.9).
   - A very confident memory partner is re-inserted at slot 10.

## How to reproduce

### Level 1: the final submission (recommended, about 20 minutes)

```bash
PROJECT_DATA=/path/to/project_release bash run_all.sh
```

`PROJECT_DATA` is the folder with the course files `train_gold.json` and `test_queries.json`. They are not redistributed here.

The script does three things:
1. It uploads the two course files to **your** Kaggle account as a **private** dataset (`<you>/data304-course-data-20261219`).
2. It pushes `pipeline/08_final_fusion/kaggle_v73/run.py` as a Kaggle CPU notebook.
3. When the notebook finishes, it downloads the output and compares its MD5 with `submission/2025320605_final.csv`.

The final stage is deterministic (L-BFGS, Sinkhorn, stable sorting), so the file should be identical (MD5 `fd132210ee5ad870497b9657533bf453`).

All other inputs of the notebook are intermediate files that are too large for GitHub (about 1 GB). They are in two Kaggle datasets, which contain **no review text**: [pure30101/data304-final-inputs-20261219](https://www.kaggle.com/datasets/pure30101/data304-final-inputs-20261219) and [pure30101/data304-final-inputs2-20261219](https://www.kaggle.com/datasets/pure30101/data304-final-inputs2-20261219) (the two files added for v73).

| File(s) | Content | Made by |
|---|---|---|
| `parent_deep.npz`, `swc_test.npz`, `ts_ce/ltr/tree.npz`, `dev_dump.npz` | 600-candidate pools with base scores and ranks (test / held-out dev) | `00`, `01/extract_parent.py`, `01/dev_dump.py` |
| `goldlike_p2.npy`, `mem_time.npz`, `mem_meta.npz`, `q_dummy.npz`, `sub_goldlike2.csv` | goldlike prior, reference memory scores, an all-zero channel, a reference submission used for a printed diff | `01` |
| `meta_fuse.py`, `global_catalog_known_prior_v1.py`, `lin_dev*.py`, `lin_test8k.py`, `meta_test.py` | helper code imported by the notebook | `01`, `00` |
| `q8splft_*`, `q8col2d512mix_*`, `q8rbl1pfrcm_*`, `q8e5Lr5_*` (inputs2) | expert scores on the dev and test pools | `02`-`05` |
| `mem_best.npz`, `mem_hand.npz`, `dev_memz_*.npy`, `halves6_metrics.json` | review memory | `06/kaggle_halves6` |
| `q8timetm8_*` (inputs2) | era prior scores | `07/kaggle_timeprior7` |
| `q8e5l2ar5cm_*`, `q8timetm5_*` | the v64 versions of these two experts (not read by v73) | `04/run_e5l2a*`, `07/kaggle_timeprior4` |

The repository copy of the final notebook differs from the submitted code (`submission/kaggle_kernel_run.py`) only in ways that do not change the output:
- it fixes the Python/NumPy seeds at the top;
- it reads the course files from a separate input and the other files from the single dataset above;
- it no longer reads an unused reference CSV;
- it no longer loads the November E5-v2/LoRA score files. In the submitted run they were read only for a printed sanity check; the scores themselves were never used.

The notebook also runs a SIM-N diagnostic after writing the CSV (held-out queries treated as new items). This part only prints dev metrics. The submitted v73 kernel ran a batched version of this diagnostic on half of the dev rows; the repository keeps the simpler single-run version, which does not touch the CSV.

### Level 2: rebuilding the intermediate files

Each expert was trained on free or course GPUs (Kaggle T4, Colab T4/L4, Modal A100/L4). All of them use the same 2,000 held-out training queries ("team dev", `00_team_base_nov/common.py: split_indices`, seed 42) and are trained on the remaining `train[:19000]` rows (17,101), so their dev scores are out-of-sample.

| Step | Script(s) | Platform, runtime | Output |
|---|---|---|---|
| Base pool and ranks | `00/gpu_expand.py prepare-sparse` -> `gpu_words.py fit/predict` -> `gpu_category.py fit` -> `gpu_postrank.py prepare-pool`; `00/prepare_swc_rank_pack.py generate` | CPU | 600-candidate pool, `swc_test.npz` |
| Reranker features | `00/gpu_ce_pretrained.py` + `gpu_postrank.py score-test` (MiniLM-L6 cross-encoder); `00/gpu_neural_rerank.py`; `00/gpu_ltr_rebuild.py` (LightGBM) | Colab T4 / CPU | `ts_ce`, `ts_ltr`, `ts_tree` |
| Fusion inputs | `01/extract_parent.py`, `01/dev_dump.py`, `01/goldlike3.py`, `01/mem_time.py`, `01/mem_meta.py` | CPU, minutes | `parent_deep.npz`, `dev_dump.npz`, `goldlike_p2.npy`, `mem_time.npz`, `mem_meta.npz` |
| SPLADE-FT | `02/docs_step.py` (catalog docs), `02/splade_ft_v1.py` (expert, about 26 min), `02/negs.py` (top-30 hard negatives) | Colab T4 | `q8splft_*`, `train_top30.npy` |
| ColBERT | `03/kaggle_round1/run.py` (59 min) -> `03/run_colbert2.py` (round 2 with pseudo labels) -> `03/run_tta_col.py`, `03/run_tta3_col.py` | Kaggle T4; Modal A100/L4 | `q8col2d512mix_*` |
| e5-large v1 | `04/run_e5lpc.py` (round 1, 46 min) -> `04/e5L_job.sh` + `04/e5L_job.py` (final e5L: 2,843 steps in 2.3 h, then 5-rotation TTA export) | Modal A100; AWS SageMaker L4 | `q8e5Lr5_*` |
| Pseudo labels, round 2 | `01/make_pseudo_v2.py` (v64 top-1 kept when >= 3 of 4 experts agree) | CPU, seconds | `pseudo_v2.npz` |
| all-roberta-large-v1 | `05/run_rbl.py` -> `05/run_rbltta.py` (27 min in total) | Modal A100 | `q8rbl1pfrcm_*` |
| Review memory | `06/kaggle_halves6/run.py` (89 min) | Kaggle T4 | `mem_best.npz`, `mem_hand.npz` |
| Era prior | `07/era_job.py` (DeBERTa-v3-base, 67 min), `07/run_eraL.py` (DeBERTa-v3-large) -> `07/kaggle_timeprior7/run.py` (stack + pseudo_v2 new-item rows, CPU) | Colab T4; Modal A100; Kaggle CPU | `q8timetm8_*` |
| Final stage | `08/kaggle_v73/run.py` | Kaggle CPU, 20 min | `2025320605_final.csv` |

Small inputs that were created with one-line commands:
- `q_dummy.npz`: all-zero scores, shape 19858x600 (an unused channel with weight 0).
- `team_dev.npz`: the rows and pools of `dev_dump.npz`.
- `pr_in.npz`: the dev/test pools of `dev_dump.npz` / `parent_deep.npz`.
- `era_lab.npz`: the mean review year of each training item plus the team-dev mask.
- `pseudo_v1.npz`: the 4,655 test queries where the ColBERT round-1 top-1, the SPLADE-FT top-1 and the top-1 of a 0.86212 fusion submission agree, labeled with that product.

GPU training uses fp16/bf16 and is not bit-for-bit deterministic, so retrained experts give slightly different scores. Level 1 reproduces the submitted file exactly from the saved expert scores.

## Course baselines

`baselines/` is a self-contained CPU implementation of the techniques covered in class (see `baselines/README.md`):

| Method | Script | Dev R@10 | Public R@10 |
|---|---|---|---|
| BM25 over catalog text | `lexical.py` | 0.4150 | 0.43085 |
| Dense retrieval (frozen MS MARCO MiniLM-L6) | `dense.py` | 0.2445 | 0.26729 |
| Fine-tuned retrieval head (contrastive, frozen encoder) | `adapter.py` | 0.3085 | 0.31654 |
| LambdaRank over lexical + dense + fine-tuned + category features | `rerank.py` | 0.5575 | 0.58747 |

Run them with `bash run_all.sh --baselines` or `cd baselines && bash run_experiments.sh` (set `PROJECT_DATA` to the folder with the competition files).

## Models and data

Only the provided competition files are used. All pretrained models have public training-data documentation and were not trained on Amazon data:
- `intfloat/e5-large` (v1): CCPairs, MS MARCO, NQ, NLI.
- `sentence-transformers/all-roberta-large-v1`: sentence-transformers v1 training data.
- `jinaai/jina-colbert-v1-en`: MS MARCO.
- `naver/splade-cocondenser-ensembledistil`: MS MARCO.
- `microsoft/deberta-v3-base` and `microsoft/deberta-v3-large`: MLM pretraining only.
- `cross-encoder/ms-marco-MiniLM-L6-v2` and `sentence-transformers/msmarco-MiniLM-L6-cos-v5`: MS MARCO.

Test reviews are used only without labels (pseudo labels, review memory), which the rules allow.

The pipeline does not call any external LLM API (0 calls), so there are no prompt/output files to submit.

## Seeds

Every script fixes `random`, NumPy, PyTorch and CUDA seeds to 42 at the top (`random.seed(42); np.random.seed(42); torch.manual_seed(42); torch.cuda.manual_seed_all(42)`). Some scripts also set their own split seeds as in the original runs.

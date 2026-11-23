# DATA304 Final Project: Review-to-Product Retrieval

## Verified submission and paused experiments

Work is **paused at the user's explicit request**. No GPU job, queued job or
sub-agent remains active. The latest experiment completed below the incumbent;
no TEST inference or new submission followed. Resume only after a new user
instruction. See `PM_PAUSE_20261123.txt` for the preserved checkpoint.

The verified Kaggle public Recall@10 is **0.76795** for submission **58741490**,
up from **0.76180**, **0.75183**, and the earlier **0.71819**. The delivered file is
`output/submission_20261123_continue/2025320605_final.csv`, SHA-256
`6c08e34e757dfdc954b796cb77a8f6ec8e30331a1cb3d11ed53781990457076d`.
The authenticated official API confirmed the score, and a downloaded server
submission matched the local file hash. The target **0.9** has not been achieved.

The selected development Recall@10 is **0.7465**. The eight fixed sources and
the prior shared-E5 weight2/query-only weight0 stay fixed; E5-large query and
the hard-negative shared-E5 continuation each receive added RRF weight2 from
separate predeclared four-value grids. The recipe and receipts
are in `gpu_runs/continue_e5_kaggle_v1`. Repeated dev selection makes this estimate
selection-biased. Earlier CSVs and unique assets are preserved.

The shared-E5 continuation completed at standalone dev Recall@10 **0.6845**
versus its parent's **0.6545**; its selected fusion was manually submitted once.
A private BGE-base reranker job completed and failed the strict development-gain
gate. Its best nonzero added weight scored 0.7330 against the fixed 0.7395
baseline, so no candidate CSV or public submission was produced.
A separate BGE-large experiment with fixed incumbent top100 candidates ran on
two T4 GPUs. Its fit-only benchmark passed memory/checkpoint checks but stopped
before quality evaluation: estimated 41,260 seconds exceeded the 7-hour budget.
A separately declared 12-hour variant preserves the scientific protocol and
changes only runtime and provenance. Kernel version2 ran through the CLI/API,
with two GPUs confirmed, then stopped before quality evaluation: its fresh
estimate was 43,817 seconds against 42,309 seconds remaining. Memory and full
checkpoint restoration passed, but this GPU pair's slowest inference sample
was below the required rate. No model-quality result or CSV was produced.
A separately reviewed
resource-only amendment replaces the obsolete Base-cancellation requirement
with its verified completion and lowers the extra quota-margin floor to12.25h;
12.3325h was free/unreserved before this single free 12h attempt. The scientific
source, model, candidates, training schedule and measured budget gate are unchanged.
The user requested a fundamentally different strategy. A standalone ColBERTv2
contextual token retrieval route now has frozen source, native token/mask parity
checks, and independently reviewed private packaging. Its fit-only cost probe
started through the CLI/API at 11:19 KST on November 23, as private kernel
`pure30101/data304-colbert-probe-20261123/2`, with a 3600-second outer limit.
The probe completed successfully. It used 32 fit queries and 2048 catalog
documents, replicating vectors to simulate a 50000-item scan without labels,
dev/test data, or quality evaluation. Measured slowest aggregate throughput was
5.0538 queries/second; the fixed extrapolation predicts 7358.66 seconds (2.044
hours) for dev+test inference, including its 1.5 factor and 600-second reserve.
Both T4 GPUs peaked at 3.520 GiB reserved. This is a cost result, not a full true
catalog index, training benchmark or quality result. Independent review passed
59 assertions. The separately frozen one-epoch FIT-internal training protocol
passed source review (preparation117/training49/packaging81 synthetic checks).
Actual private preparation and the trainer's native input loader passed:
14400 training queries and 1600 product-disjoint internal validation queries.
Kernel `pure30101/data304-colbert-train-20261123/2` was launched by the official
CLI/API at 11:57 KST and completed by 12:37 KST. Its child took 1905.79 seconds,
with 1797 applied updates out of 1800 attempts. Internal validation Recall@10
improved from0.324375 to0.555625, selecting epoch1. That checkpoint's one original
dev2000 evaluation scored **0.5140**, below the fixed0.7465 baseline, so this
standalone trial was rejected. Test data was not opened and no selected model,
catalog vectors, predictions, CSV or public submission was exported. This0.5140
is a development metric, not a Kaggle score. The V2 observer completed normally
and collected numeric proofs only; it is no longer an active watcher. The public
best remains0.76795. A new own-model hard-negative trial is implemented and in
independent source review: replay the warmup, mine only FIT-training neighbours
from its independent full-catalog index, then run two fixed hard-negative epochs.
It reuses the same sealed private inputs without relabeling or a new upload.
The first hard-negative job reached its prequality warmup gate but rejected a
forecast dominated by a one-time startup step:2.343s versus subsequent0.456s and
0.355s. No model quality was evaluated. A separate V2 resource protocol retains
all six scheduled initial attempts and forecasts from the maximum duration of
attempts4-6, charging startup only once. Training arithmetic, total attempts,
data, quality criteria and the eight-hour cap stay fixed. The reviewed V2
`pure30101/data304-colbert-hard2-20261123/2` was actually launched at13:34 KST and
was confirmed COMPLETE by16:14 KST. Its2h10m55s child completed both hard epochs:
internal Recall@10 reached0.6500 and originalDEV Recall@10 improved to0.6215,
still below0.7465. It was rejected without TEST/CSV/submission. One selected
model is retained privately on Kaggle and unlabeled DEV ranks were collected;
large model bytes were not downloaded. The separately predeclared single fixed RRF comparison has now completed:
incumbent weight1 plus ColBERT weight0.5, offset60, full600/200 source ranks.
Original DEV recalls reproduced0.7465 and0.6215; fixed fusion reached **0.7335**
and was rejected. No TEST inference, CSV or public submission followed. The
one-configuration decision and exact operational source are preserved under
`gpu_runs/fixed_colbert_rrf_v1`. This reused DEV remains selection-biased;
sealed audit data stays untouched. No new GPU model job is active. Protocols
are recorded in `GPU_COLBERT_HARD_V1_PLAN.json`, `GPU_COLBERT_HARD_V2_PLAN.json`
and `COLBERT_FIXED_RRF_PLAN.json`.
A private Kaggle experiment, `pure30101/data304-five-view-l12-20261123/2`,
remained queued and was explicitly cancelled at the user's request. The official
output-download API's302 redirect exposed the exact session ID; the official
cancel API confirmed cancellation, with no notebook deletion or browser login.
The identical experiment was requeued once as **version3** and has now completed
as a valid negative result. Two T4 GPUs finished899 updates out of900 attempts
(one skipped overflow) in4894.03 child seconds. Internal Recall@10 was0.4550,
0.65125 and0.650625 at epochs0/1/2, selecting epoch1. Its one originalDEV pass
reached **0.6080**, below the incumbent0.7465; candidate recall@50 was0.9255.
It was rejected, exported no model/ranks, and performed no TEST/CSV/submission.
The private input dataset and scientific settings were unchanged on the retry. It scores each of five reviews against a product separately using
MiniLM-L12 cross-attention, with128 review and124 metadata tokens per pair,
then averages valid-view logits. Two fixed epochs use14,400 FIT-training queries;
1,600 product-disjoint internal queries select epoch0/1/2 before one originalDEV
comparison. Training/internal candidates use generic frozen E5 and label-free
lexical ranks; the full-FIT incumbent enters only originalDEV/conditionalTEST.
A fit-only speed gate reserves training plus all conditionalTEST inference before
quality evaluation. The completed private run requested two T4 GPUs and at most9hours,
without paid quota. Input preparation and native loading passed; only93.25MB of
numeric input plus one24.68MB upload archive were added locally, with no new local
model weights. The reviewed read-only observer collected completion and has exited. Its plan,
source and execution receipts are recorded in `GPU_CE_FIVE_VIEW_V1_PLAN.json`
and `gpu_runs/ce_five_view_v1`. No new score, CSV or public submission is claimed.

The fixed 11-feature group-OOF
calibrator is retained as a source-tested fallback and has not processed
features or run OOF. Its original dev2000 becomes meta-training, and constituent
global-dev selection means its eventual OOF estimate remains selection-biased.
No audit or public-score weight tuning is used.
See [PM_STATUS.txt](PM_STATUS.txt) and [PM_TEAM_OPERATION.txt](PM_TEAM_OPERATION.txt).

[README_NOV20.md](README_NOV20.md) and `run_submission.sh` retain the earlier
eight-source saved-score replay (dev0.7110/public0.71819), not the new export.

The notes below describe historical experiments.

## November 20 active experiment

The November 19 Colab VM expired before its final archive was recovered. Its
standalone dense CSV and numeric results survive, but the trained 0.426 dense
and partially trained 0.5575 cross-encoder checkpoints are unavailable. These
are development results and do not replace the user-reported 0.66018 Kaggle best.

`gpu_ce_pretrained.py` starts from the actual pretrained relevance head of
`cross-encoder/ms-marco-MiniLM-L6-v2`, revision
`233902d25c440f23af6f7d6e94d2946bac0bee0a`. Its publisher documents MS MARCO
Passage Ranking training. The downloaded weights were independently checked
against that revision's Hub LFS SHA-256 (`model_provenance_ce.json`). The new
pipeline uses only the supplied project data for additional training.

The new sparse 400-candidate pool has **0.9505 development candidate recall**.
Independent category support reaches 0.659 query / 0.7935 metadata classification
accuracy; sparse/category rank fusion reaches 0.5625 development Recall@10.
These measurements are different metrics and are not Kaggle scores.

```bash
python gpu_ce_pretrained.py --run-dir gpu_runs/ce_v1 download-model
python gpu_ce_pretrained.py --data-dir ../project_release/project_release --run-dir gpu_runs/ce_v1 prepare
python gpu_ce_pretrained.py --data-dir ../project_release/project_release --run-dir gpu_runs/ce_v1 train --epochs 2 --batch-size 2 --grad-accum 8 --eval-batch-size 64
```

Copy and verify the model/prepared archive before training. On this machine,
`colab_checkpoint_sync.py` uses the already authenticated WSL Ubuntu CLI to
mirror checkpoint manifests and model files while the kernel is busy:

```powershell
python colab_checkpoint_sync.py --session final-gpu-20261120 --remote-run /content/final_gpu_20261120/runs/pretrained_ce_v1 --local-dir output/pretrained_ce_v1_backup watch
```

The 340,366,122-byte initial replay archive was downloaded and hash-verified
before the new run started; the live mirror also verified the initial checkpoint.
The run evaluates frozen epoch zero and includes it in selection, then trains on
16,000 fitting queries only. Dev/test pools never contain injected gold items.
Full dev score matrices are exported with ordered query IDs, checkpoint identity,
input hashes and scoring configuration for later category fusion without another
GPU scoring pass. No audit score is used for selection. Epoch 1 measured 0.566
development Recall@10 (0.272 Recall@1); epoch 2 is still running. The epoch-1
checkpoint and score export were downloaded and hash-verified locally.

The isolated CPU word-encoder run `gpu_runs/words_nov20_v1` completed three
epochs: selected epoch 3 reaches **0.513 development Recall@10** and **0.9585
Recall@200**. Its test retrieval was generated with the frozen selection and
verified ordered query IDs and model/data hashes. A separately declared six-epoch
trial selected epoch 5 at 0.5145 Recall@10, but its Recall@200 fell to 0.9445;
candidate expansion therefore uses the three-epoch model. These are component
development results, not a new final system or leaderboard result.

The verified sparse400 + word + category pool reaches 0.987 development candidate
coverage at a 600-candidate budget. Late fusion with the epoch-1 CE scores reaches
0.6735 development Recall@10, still below the historical final 0.679. The new
312-feature, four-fold product-OOF LambdaRank rebuild is running on the separate
Colab CPU session; its synthetic integration checks passed before launch.
`GPU_NOV20_RESULTS.json` records measured components and receipt paths. These
experiments have produced no new Kaggle score or replacement submission yet.

Python source bytes are preserved by `.gitattributes`, so source-hash checks also
work when a repository is cloned on a different platform. Replay archives contain
private derived token arrays and must stay outside the GitHub source submission.
`colab_transport.py` passes native arguments and redacts runtime proxy tokens in
service errors. The current run is tracked in `PM_STATUS.txt`.

## November 19 GPU experiment (unmeasured)

The new target is public Recall@10 above 0.80. The current best remains the
user-reported 0.66018; no new GPU score or improvement is claimed.
`PM_STATUS.txt` tracks the review, and `GPU_EXPERIMENT_PLAN.json` records the
first experiment before training. Historical CSVs and evaluation records are preserved.

The independent `gpu_experiment.py` pipeline updates the full pinned MS MARCO
MiniLM transformer with contrastive learning and lexical hard negatives. It uses
longer, balanced review inputs, development-only checkpoint selection and retrieval
against the entire catalog. This is a new experimental method, not a replacement
for the historical October 28 reproduction chain.

Build the private Colab input package and notebook with:

```bash
python prepare_gpu_colab.py --data-dir ../project_release/project_release
```

Open `output/gpu_colab/Final_GPU_Experiment.ipynb` in a GPU Colab runtime and upload
`output/gpu_colab/final_gpu_input.zip` when prompted. The archive includes supplied
project data and must stay private; it is not the GitHub submission package.
All archived inputs are hash-verified on extraction. The notebook processes reviews
in the user-authorized Colab runtime and makes no external LLM inference calls.
The existing CPU pipeline below processes reviews on the local computer.
Use a mounted private Drive directory for `RUN` if checkpoints must survive runtime
deletion. Capture the actual GPU environment and validation receipts before reporting
performance. The user's existing Colab CLI was found in WSL Ubuntu at
`/home/pure3/.local/bin/colab` (version 0.7.5), with working authentication.
The CLI session `final-gpu-20261119` was provisioned and a Tesla T4 with 14.56 GiB
of memory was verified by remote PyTorch execution. `colab_launch.py` runs the
first one-epoch pilot (two lexical negatives per query), then development
evaluation and prediction. Its artifacts are under
`/content/final_gpu_20261119/runs/minilm_full_pilot_1epoch` on that VM.
`colab sessions`, `colab status -s final-gpu-20261119` and
`colab log -s final-gpu-20261119` inspect execution. Download completed artifacts
before releasing the VM; `/content` is ephemeral. No new Kaggle score is claimed here.

The first GPU pilot completed at **0.426 development Recall@10**, versus its
frozen long-input baseline of **0.287**. Both are local development measurements,
not Kaggle scores; see `GPU_PILOT_RESULTS.json`. The historical final ensemble's
0.679 development score remains higher, so the standalone pilot does not replace it.

`gpu_crossencoder.py` adds a separate joint review/metadata listwise reranker.
It uses the same pinned pretrained checkpoint and reads the completed first-stage
run without changing it. Run `self-test`, then `prepare`, `train`, `evaluate`,
and only a development-improving `predict`, with `--data-dir`, `--retrieval-run`
and `--run-dir`. `colab_ce_launch.py` starts a two-epoch pilot and gates test
prediction on improving the historical development score. Use `colab exec
--timeout 7200` for long jobs; the default reply timeout is 30 seconds.
Cross-encoder measurements are pending. Private replay archives include derived
token arrays and models and must remain outside the GitHub submission.

Five reviews identify one unknown product among 50,000 catalog entries. The pipeline returns ten distinct product IDs per query. The historical CPU pipeline processes reviews locally; the new GPU experiment runs in the user-authorized Colab runtime. Neither pipeline makes external LLM inference calls.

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

## Cache status: purged by user request

On October 28, the user requested deletion of caches only within this course
workspace. The 4.85 GB active archive, local pretrained-model download, older
assignment checkpoints, runtime caches, temporary PDF previews and Python
bytecode were removed. This second cleanup removed 2,593 files / 5,138,035,946
bytes. All 2,940 remaining inventoried source/data/deliverable files passed
before/after hash checks. Supplied BERT embedding datasets were preserved.

The delivered CSV and its user-reported 0.66018 score are unchanged. Immediate
saved-model replay and resumed training are no longer available. Rebuild models
and intermediate features from the preserved source/data in a fresh experiment
workspace if further work is needed; preserve historical evaluation records.
Rebuilding can be slow and does not guarantee byte-identical retrained weights.
The Python environment is retained; its bytecode can regenerate automatically.

`output/cache_purge_receipt.json` records the final deletion. The earlier compact
cache and replay receipts describe verification performed before the later purge,
not a cache that is still present. Cache-management/reproduction source scripts
are retained for possible future use and report clearly when the cache is absent.
No global cache or project outside this course directory was touched.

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


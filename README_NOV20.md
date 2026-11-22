# November 20 reference reproduction

Historical eight-source protocol. Its public score was subsequently verified
as0.71819. The current November23 export reaches0.75183 public/0.7395 dev;
see [README.md](README.md). This document retains the earlier replay interface.

The current selected **primary development Recall@10 is 0.711**, from eight
sources: sparse, words, category, CE200, the selected NN score, frozen E5,
the independent original LGBM score, and query-LoRA E5. Original frozen E5
remains present. The seven-source **0.7075** recipe's weights stayed fixed;
only the added LoRA weight was tested at `{0, .25, .5, 1}`, yielding
`{.7075, .707, .711, .709}` and selecting **.5**. These experiments repeatedly
used development labels, so **0.711 is selection-biased, not a Kaggle score**.
The selected eight-source model's public score is **unmeasured**. The older
Kaggle public best **0.66018 is user-reported**. Earlier six-source NN and tree
fusions measured **0.7065** and **0.7035** on development data respectively.

## Selected eight-source cached-score replay

```bash
cd /path/to/project/final_project
python replay_eight_nov20.py --data-dir /path/to/project_release \
  --artifact-root /path/to/eight_assets --out-dir /path/to/NEW_eight_replay
```

This is **cached-score replay, not model inference or a scratch rebuild**. It
calls the unchanged `gpu_eight_lora_fusion.test` engine and never reruns dev
selection, training, feature creation, or neural encoding. The completed
**original eight-source** `prediction_receipt.json` is mandatory; Root runs
actual replay after creating that original CSV. The replay must match its CSV
SHA256 exactly. No real artifact replay was performed while writing this helper.

Use the portable seven-source layout below, plus these entries under
`eight_assets/`:

| Entry | Required saved content |
| --- | --- |
| `fusion_eight/` | Original `recipe.json`, `dev_receipt.json`, completed `prediction_receipt.json` |
| `selection_receipt.json` | Byte-identical `output/experiments/e5_lora_addition_dev.json`; alternatively pass `--selection-receipt PATH` |
| `lora/` | `adapter_best.pt`, `selection.json`, `dev_e5_lora_pool_scores.npz`, `test_e5_lora_pool_scores.npz`, `checkpoint_manifest.remote.json`, `mirror_state.json` |

Keep `fusion_nn/` and `fusion_seven/` recipes/dev receipts unchanged. For this
eight-source helper, a seven-source prediction receipt is optional; the eight
receipt supplies the required original CSV reference. Every LoRA artifact must
match both the observed remote SHA/size manifest and the actual locally verified
mirror state (`remote_verified=1`). The adapter hash and original selection
key/step must reconstruct the exact score configuration pinned by the dev probe.
The original NN and tree model bytes are hashed too; no checkpoint is loaded.
All eight dev/test source, model, data, pool and query-order identities are
checked by the frozen loaders. No test or audit labels select a recipe.

The 9GB training-feature maps, original CE/E5 weight caches and dataset-derived
training caches outside the saved retrieval manifests are unnecessary for this
cached-score path. Stored word-vector cosine and category coherence still use
their original math. Outputs are a **new** directory containing byte-identical
`predictions.csv` and `2025320605_final.csv`, an evidence receipt, and exact
copies of the three fusion recipes/dev receipts and selection probe. Publication
requires 19,858 release-order query rows, ten distinct valid products each, the
official header, and equality with the original eight-source CSV SHA. Existing
outputs are refused. Logs are numeric JSON only. Artifact links remain pending.

### Optional original-NN model deployment

```bash
python gpu_neural_inference.py --data-dir DATA --ltr-run LTR \
  --run-dir COMPLETED_NN_DEPLOYMENT_COPY predict
```

This optional wrapper performs **model forward inference on full verified test
features**, unlike the cached-score replay above. It calls the unchanged
original NN predictor with only its input-verification provider scoped to a
metadata-only deployment path; the original test verifier, NN/LGBM scoring,
normalization and scoring configuration stay unchanged. It does not build test
features: retain the completed original LTR test arrays, candidate arrays,
scores, CSV, prediction receipt and all test-chunk proofs. The November 21 test
export uses this deployment wrapper after restoring the expired runtime.
Before inference, all 312 features on 32 reference dev queries and the selected
NN scores on 64 original dev feature rows were reproduced with maximum
absolute difference **0**. This numerical parity check makes no new
label-based selection. Do not switch a live job.

The four fit/dev feature/candidate arrays may be omitted. Keep the original
LTR run/prepare/selection/ranker/alignment/dev-score files and four fold JSON
records, plus the original NN run/selection/best checkpoint/normalization/dev
scores in a separate deployment copy. The wrapper reconstructs the exact
training source metadata and checks it against the hash-verified checkpoint.
It checks actual provided catalog/test order inside Python and retains all
original expected training-artifact hashes. Its separate
`inference_attestation.json` explicitly records that **training-array bytes were
not verified**, normalization was not refitted, and dev forward scores were not
recomputed. This optional path requires neither the 9GB fit/dev feature maps nor
new training; it still requires the complete verified test feature maps.

## Prior seven-source cached-score replay

```bash
cd /path/to/project/final_project
python replay_seven_nov20.py --data-dir /path/to/project_release \
  --artifact-root /path/to/seven_assets --out-dir /path/to/NEW_seven_replay
```

This is **cached-score replay, not scratch model inference**. It calls the
unchanged `gpu_seven_fusion` test engine with byte-identical copies of the
selected `gpu_runs/seven_nn_original_tree_v1` recipe and its base NN six-source
recipe. It performs no dev search, training, model forward pass, or downloads.
The completed original seven-source prediction receipt is required, and the
replayed CSV must match its SHA256. Root runs this check after the final CSV
exists; writing this helper did not run real artifacts.

Use the following portable layout under `seven_assets/`; directory names may
change, but receipt, recipe and score bytes must remain unchanged:

| Directory | Required content |
| --- | --- |
| `parent600/` | Original `pool.json`, `pool_dev.npz`, `pool_test.npz` |
| `words3/`, `category/` | Complete verified saved retrieval runs, including artifacts required by their original manifests |
| `swc200/`, `e5/` | Complete `dev_scores.npz` and `test_scores.npz` for each source |
| `ltr312/` | Original tree `dev_scores.npz`, `test_scores.npz`, `ranker.txt`, `selection.json` |
| `nn312/` | Selected NN `dev_scores.npz`, `test_scores.npz`, `best.pt`, `normalization.npz`, `selection.json` |
| `fusion_nn/` | Base NN six-source `recipe.json`, `dev_receipt.json` |
| `fusion_seven/` | Selected original-tree seven-source `recipe.json`, `dev_receipt.json`, completed `prediction_receipt.json` |

Keep the unchanged source bundle whose hashes are recorded in these receipts.
The 9GB LTR fit/dev/test feature maps and original CE/E5 model caches are **not
required for this cached-score path**. The two rankers are hashed as model
evidence; neither is deserialized. Stored word-vector cosine and category
coherence use the original math. All seven score/model/data/source identities,
dev/test ordering and split-specific input hashes must match the frozen recipes
and receipts. No audit or test labels select anything during replay.

The new output contains byte-identical `predictions.csv` and
`2025320605_final.csv`, with 19,858 release-order queries and ten distinct valid
products each, plus `replay_receipt.json` and the copied fusion receipts. An
existing output directory is refused. Logs contain numeric JSON only. Model and
artifact links are still pending; no public download URL is promised here.

## Earlier six-source reference entrypoint

The unchanged `run_nov20.sh` and `replay_nov20_fusion.py` below reproduce the
earlier six-source workflow. They do not claim to reproduce the selected
seven/eight-source results; use the corresponding `replay_seven_nov20.py` or
`replay_eight_nov20.py` helper for those cached-score results.

Use `run_nov20.sh` on Linux. It runs sequentially, takes the supplied data
directory as `PROJECT_DATA`, and keeps every stage in a separate directory under
an isolated artifact root. It contains no authentication, Colab CLI/SSH,
allocation, purchase, Kaggle upload, daemon, or background execution command.
This guide and entrypoint have been checked source-only; no full reproduction
has been run as part of writing them.

## Prefer replay of completed saved artifacts

```bash
cd /path/to/project/final_project
bash run_nov20.sh /path/to/project_release /path/to/nov20_artifacts replay
```

Restore completed runs into this layout **before** replay. Copy whole run trees,
including hidden/private cache files referenced by their manifests. Keep the
frozen numerical source bundle alongside this entrypoint; do not edit source or
re-sign receipts to bypass a mismatch.

| Artifact-root directory | Required saved content |
| --- | --- |
| `sparse400/` | `sparse.json`, its four dev/test sparse NPZ artifacts |
| `category/` | `manifest.json`, alignment/classes, classifiers/distributions and every manifest artifact |
| `words3/` | Complete fit and prediction manifests; selected epoch-3 `best.pt`; index, initialization, vectors and both retrievals |
| `pretrained_ce_v1/` | `prepared.json`, all prepared/sparse artifacts, `model/` receipt/files, selection and selected `checkpoints/best.pt` |
| `parent600/` | `pool.json`, `pool_dev.npz`, `pool_test.npz` |
| `swc200/` | Subset pool manifest and both pools; completed `dev_scores.npz` and `test_scores.npz` |
| `e5/` | Prepared manifest/tokens/labels; model-download receipt; products/fit/dev/test vectors and JSON receipts; both pool-score exports |
| `ltr312/` | Complete prepared fit/dev/test feature maps, candidates, alignment, four fold maps/models/receipts, full category model, ranker, selections, score exports and prediction receipt |
| `nn312/` | Selected model, normalization, run/config, selection, dev/test score exports and prediction receipt; retain last checkpoint for recovery |
| `fusion_ltr/`, `fusion_nn/` | Frozen recipes and dev receipts, if already selected; otherwise the same fixed 108-grid is evaluated per available model |

Current operational directories have different names (for example
`ltr_rebuild_v1`, `neural_rerank_v1`, and
`multi_ce200_ltr_e5_nov20_v1`). The table is the portable entrypoint's layout,
not a claim that a ready public bundle already exists. Restoring directory names
does not change internal receipt bytes. Replay reads completed scores/features;
restarting an old training/prediction stage may also require its original
absolute `words_run` path. The E5 verifier checks model files at the snapshot
path recorded in `model/download.json`; restore that pinned cache too.

Model/run archives currently exist **locally only**. Published trained-model
download links and a Drive URL are **pending**. There is no public trained-weight
link in this guide. The provided course data is required separately; no extra
training dataset or review download is performed.

Replay streams hashes through existing loaders, validates original LTR OOF
receipts and full test-feature chunk hashes, ties CE/E5 exports to their actual
model/prepared/pool identities, and verifies selected NN weights and exports.
Fusion test requires exactly the same checkpoint/config/data provenance as dev.
Completed frozen recipes are reused; no audit or test labels select weights.
The final files are:

```text
nov20_artifacts/nov20_final/predictions.csv
nov20_artifacts/nov20_final/2025320605_final.csv
nov20_artifacts/nov20_final/receipt.json
```

Both CSVs have the same SHA256. Existing different files are refused. Validation
requires 19,858 release-order query rows, ten distinct valid product IDs per row,
and the exact header `query_id,item_id_1,...,item_id_10`. IDs/reviews are never
printed. The receipt links both CSV hashes, selected recipe, component model
hashes, data hashes and source identity. Old October/legacy outputs remain intact.

## Full rebuild from only the provided data

```bash
# A NEW/empty root; this can take many CPU/GPU hours and substantial disk.
bash run_nov20.sh /path/to/project_release /path/to/new_nov20_artifacts scratch

# Continue only supported stages in the SAME root with unchanged source/data/config:
bash run_nov20.sh /path/to/project_release /path/to/new_nov20_artifacts scratch --resume
```

The exact commands/flags are in the shell file and follow the current parsers:

1. Singleton/domain-IDF sparse retrieval (`gpu_expand prepare-sparse`, k400).
   Separate category ridge (`gpu_category fit`, alpha1, temperature .1,
   kernel128, CPU4; no category dev-alpha selection).
2. Download the pinned CE model and prepare its original sparse400 fit/dev/test
   tokens/pools. This preparation must precede words3: a small local tar contains
   the hash-verified `prepared.json` and `prepared/fit.npz`, under the archived
   `runs/pretrained_ce_v1/` names expected by `gpu_words`. No CE fitting is needed
   to create that negative pool.
3. Words3: exact legacy SVD512 + word encoder recipe, three epochs, first100
   archived candidates before exclusions, random-review subsets and title loss.
   Only original fit16k supervise it. Freeze selected weights, then retrieve test
   top200 over all50k products. Build the parent600 from sparse400, words, then
   category candidates; no gold injection.
4. Full pretrained-head CE training: two epochs, fp16, query batch2,
   accumulation8, seven negatives from pool30, lr2e-5, dev checkpoint selection
   including frozen epoch0. **The observed Nov20 winner was epoch1**, not epoch2.
   The script requires reference winners words3/CE1 and stops rather than forcing
   a different dev winner to impersonate the reference. SWC shortlist selection
   uses fixed sparse1 + word1 + category.25, k200, through
   `gpu_postrank_subset.py prepare`; CE scores dev/test on that shortlist with
   64-pair evaluation batches and 64-query resumable shards. Final fusion still
   uses the separate parent600; unscored CE products contribute zero CE evidence.
5. Frozen E5 encode products/dev/fit/test, fp16 batch64, 256-row shards, 512-token
   equal-review/head+tail policy; mean-pool then L2-normalize. Export cosine on
   the parent600 for dev/test. Products are consistently encoded, never assigned
   a gold category. There is no E5 adaptation in this reference.
6. Original-fit four-product-fold OOF word and category evidence, sparse400 union,
   **312 =104 raw +104 full400 z-scores +104 full400 percentile ranks**.
   LambdaRank63 leaves, at most500 trees, full400 dev Recall@10 early stopping.
   No dev/audit supervision enters OOF fitting. Default entrypoint runner is the
   existing `gpu_ltr_memory_runner.py`: it forwards the unchanged LTR CLI/math
   while flushing/dropping shared mmap pages before its memory guard. To use the
   original RSS guard explicitly, set `LTR_RUNNER=gpu_ltr_rebuild.py` on the first
   invocation; do not change runners within this entrypoint's receipt.
7. Frozen `gpu_neural_rerank`: batch64, eval64, max12 epochs (early stopping can
   finish earlier), legacy 64/32 Ranker and signlog global/local normalization,
   fit-covered-only statistics, AdamW .001/WD .03, EMA .995, cosine to .00005,
   hard32 + full400 loss. Dev selects raw/EMA and the predeclared NN/LGBM fusion.
   Test waits for verified completed original LTR test features. No final20k refit.
8. Frozen `gpu_multi_fusion`: sparse1, word {.5,1}, category {.25,.5},
   CE {.5,1,1.5}, LTR-or-NN {0,.5,1}, raw E5 {0,.25,.5}: **108 trials per model**.
   Select the higher measured primary-dev result between LTR and NN recipes;
   exact ties retain LTR. Replay retains the saved .7035 baseline; a new scratch
   environment may measure a different baseline and cannot claim .7035 without
   obtaining it. Apply the winner unchanged to test and validate both final CSVs.

Only CE **train**, LTR **prepare**, and NN **train** receive `--resume`.
E5 encode and CE score shards have their own keyed reuse, without a resume flag.
Sparse/category/word fitting and pool building have no general partial-resume
flag. An incomplete word fit needs a new isolated run/root; the script will not
erase it or borrow an old cache. LTR inner-word fitting restarts an interrupted
fold; completed model/feature chunks are verified and reused. LTR train has no
optimizer continuation and restarts if no final selection exists. Code9/OOM or a
stale/partial final CSV stops execution for review; no blind retries or cleanup.

## Dependencies, model pins and limits

Provide a working CUDA-enabled PyTorch environment before `scratch`; replay may
run on CPU. `PYTHON_BIN=/path/to/python` selects the interpreter. Install the
repository requirements plus `psutil` (needed for meaningful memory checks):

```bash
python -m pip install -r requirements.txt psutil
```

The actual exact repository pins are Transformers **4.57.3**, LightGBM **4.6.0**,
Hugging Face Hub **0.36.2**, Tokenizers **0.22.2**, Safetensors **0.8.0**.
Other constraints in `requirements.txt`: NumPy >=1.26,<3; SciPy >=1.12,<2;
scikit-learn >=1.4,<2; Torch >=2.2,<3; joblib >=1.3,<2; threadpoolctl >=3.1,<4.
No unsupported exact Linux/CUDA package version is invented here. The top-level
`environment.json` is a historical **Python3.12.10/CPU Torch2.13.0+cpu** snapshot,
not the T4 runtime lock. Restore each run's actual `environment.json` for exact
comparisons. This entrypoint records the environment actually used in
`environment_reproduction.json`, including CUDA/GPU and package versions.

| Public base model | Immutable revision | Provenance |
| --- | --- | --- |
| [cross-encoder/ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2/tree/233902d25c440f23af6f7d6e94d2946bac0bee0a) | `233902d25c440f23af6f7d6e94d2946bac0bee0a` | MS MARCO relevance head; `model_provenance_ce.json` |
| [intfloat/e5-base-v2](https://huggingface.co/intfloat/e5-base-v2/tree/f52bf8ec8c7124536f0efb74aca902b2995e5bcd) | `f52bf8ec8c7124536f0efb74aca902b2995e5bcd` | Documented NLI/MS MARCO/NQ fine-tuning; `model_provenance_e5.json` |

The older pinned `msmarco-MiniLM-L6-cos-v5` is documented separately in
`model_provenance.json`; this Nov20 CE/word/E5 reference does not require a new
dual-encoder experiment. Network calls are limited to the explicit public model
download stages; there are no external datasets, API inference or Amazon-trained
product models. Pinned public model cache reuse is hash-verified; legacy project
feature caches are never reused. All review processing stays inside Python.

Historical reference hardware includes a T4 with approximately14.6GiB GPU memory
and a separate 2-vCPU/12.7GiB CPU VM. Actual elapsed time and complete portable
peak RAM have not been benchmarked. Process guards are9GiB for large CPU stages,
3GiB for NN; they are not OS limits. A host with only3GiB free is unsuitable for
rebuilding SVD/word/OOF stages. LTR feature maps alone occupy about19GiB; models,
initializations, sparse indexes, tokens, shards and backups require substantial
additional disk. Hash verification also reads large files in full.

Operational session names `final-cpu-20261120` and
`final-gpu-recover-20261120`, their `/content/final_*_20261120` paths, and Windows
WSL assignment guards belong to the current recovery operation, not a portable
requirement. `colab_final_pipeline.py` is that separate guarded operational
coordinator. **Do not run this reproduction against its active artifact trees.**
This shell entrypoint neither calls those helpers nor allocates/replaces a VM.

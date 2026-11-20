# November 20 reference reproduction

The current measured **primary development Recall@10 is 0.7035**, from the
six-component sparse/word/category/CE200/LGBM/frozen-E5 fusion. This is a
selection-biased development result, **not a Kaggle result**. The Kaggle public
best **0.66018 is user-reported**. PM reported NN epoch 7 development Recall@10
**0.6815 while training was still running**; that is neither its final checkpoint
selection nor a final fusion result. No later score or submission is implied.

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

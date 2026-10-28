# October 28 retrieval improvement

The user reported a Kaggle public score of **0.66018** on October 28 for the new
candidate, compared with **0.63128** for the preserved
`output/strong/2025320605_final.csv`: an increase of 0.02890. This is user-reported
evidence, not an independently fetched result. `kaggle_results.json` records the
exact CSV hash. The requested 0.70 target remains unmet, with a gap of 0.03982.
Local evaluation and pre-submission audit receipts retain their original values.

## Selection and methods

All comparisons use the existing product-disjoint split: 16,000 fitting pairs,
2,000 development queries and the previously inspected 2,000-query secondary
holdout. Retrieval always considers the complete 50,000-product catalog. The
existing 400 candidates are retained without inserting the gold item; development
candidate coverage is 97.2%.

| Development experiment | Recall@10 |
| --- | ---: |
| Previous submitted recipe | 0.6390 |
| New 512-dimensional word encoder, retrieval alone | 0.4720 |
| Ridge category features added to old ranker | 0.6230 |
| New word and category features, tree ranker | 0.6510 |
| Phrase and query-relative context, tree ranker | 0.6530 |
| Refined neural ranker, selected EMA checkpoint | 0.6705 |
| Best normalized score blend | 0.6775 |
| Development meta-ranker, four-fold out-of-fold predictions | 0.6600 |
| Selected three-source reciprocal-rank fusion | **0.6790** |

The word encoder is trained locally from scratch with paired SVD initialization,
random review subsets, title supervision and contrastive negatives. It is not
fine-tuning the frozen pretrained transformer. Sparse ridge classifiers improve
development category accuracy to 65.9% for queries and 77.2% for metadata, but
classification accuracy alone did not improve retrieval. Hierarchical category
and token-to-title matching features use four-fold cross-fitting: each fitting
query's new supervised features are produced without that query/product label.
The fixed full encoders/classifiers retain only the original 16,000 fitting pairs.

Phrase features measure title/store word bigrams and trigrams and character n-grams
against the whole query and each review. Their vocabulary/statistics use only the
provided catalog and unlabelled project reviews. They are unsupervised and shared
between splits. The neural ranker uses 211 features, global and within-query
normalization, hard-negative/full-list cross-entropy, a cosine learning-rate
schedule, and an exponential moving average of model weights. Development
selection chose epoch 12 and the moving-average checkpoint. The context tree has
275 features, 63 leaves and 140 boosting iterations.

The final fusion uses full 400-candidate rankings from the context tree (weight
0.5) and neural model (1.0), plus 200 review-presence retrieval candidates (0.25).
Reciprocal rank offset is 30, with catalog-index tie breaking. The final two
rankers are refitted on all eligible provided training queries with their fixed
selected iteration/epoch counts; descriptor models retain the original fitting
split. Query batches retain all 400 candidates during normalization.

Additional probes included a fixed-document word encoder (best 0.4505), ridge
semantic regression (0.3500), a 181-feature neural ranker, raw and normalized
score blending, a four-fold development meta-ranker, and label-free product score
density correction (best initial probe 0.6630). They did not beat the selected
fusion. No train-product exclusion, one-to-one product assignment, external
dataset, new pretrained download, or external LLM inference was used.

## Evaluation limits

After freezing the recipe, the previously inspected secondary holdout improved
from **0.6160 to 0.6790 Recall@10** (1,358/2,000 queries). Recall@1 was 0.3355.
The new method gained 170 previously missed queries and lost 44 previously
correct ones, a net improvement of 126. A paired query bootstrap gives an
approximate 95% interval of +4.9 to +7.7 percentage points for this local gain;
it does not account for prior selection bias or predict a Kaggle score. No
method selection or further tuning followed this secondary evaluation.

`output/oct28_frozen_config.json` records the recipe and development model hashes
before secondary evaluation. The holdout was inspected in earlier project work;
it is not a fresh untouched test. Many choices used the development split, so its
maximum score is optimistic. The meta-ranker's development cross-validation does
not remove the earlier base-model selection bias. No new tuning is permitted
after this run's frozen secondary evaluation.

## Running and delivery

Current state: the user subsequently requested deletion of all generated caches
inside the course workspace, including the active archive. The compact replay
described below passed before that deletion. Delivered CSVs, source, data and
evaluation records remain intact. Immediate replay now requires rebuilding the
removed models/features; `output/cache_purge_receipt.json` records this change.

After cache compaction, immediate replay uses `python reproduce_submission.py`
or `python run_oct28.py --reproduce`. The lossless active cache contains the
selected final models, existing test candidates and feature blocks, but no
training intermediates. Its full prediction replay must match the existing CSV
byte for byte before old caches are deleted. Cleanup affects neither the score
nor the CSV; this is storage management, not a new model experiment. See the
README cache-management section for commands and the full-retraining limitation.

The following commands describe the original full-cache experiment workflow.

First build the earlier pipeline with `run_experiments.ps1`,
`run_improvements.ps1` and `run_strong.ps1`. Then, using the project virtual
environment, run `python run_oct28.py`. It runs stages sequentially for a 16 GB
CPU machine, preserves an existing frozen selection and resumes completed
feature stages. Do not mix caches across source, data or parameter changes.
Development-only negative ablations are retained as separate source files and
numeric experiment records rather than required production dependencies.

The new candidate is written separately to `output/oct28/2025320605_final.csv`.
Its delivery receipt checks all 19,858 rows, ten unique catalog IDs per query,
query order, source-data hashes, supervised fold provenance, finite new features,
full replay of selected ranker inference and independent dictionary-based rank
fusion. This is inference replay from cached features, not a second clean
end-to-end training run. The three older CSV files remain unchanged.

Review text, summaries and vocabulary are not included in logs or the package.
The package contains source code, numeric evaluation receipts and the new CSV.
Kaggle upload, course report and remote GitHub submission remain separate work.

# Measured local results

Latest October 28 candidate: **67.90% development Recall@10 and 67.90% on the
previously inspected secondary holdout**, compared with 63.90% / 61.60% for the
previous submitted recipe. The secondary comparison gains 170 and loses 44
correct queries out of 2,000. The recipe was frozen before that evaluation.
See [OCT28_EXPERIMENTS.md](OCT28_EXPERIMENTS.md) for experiments and limitations.
The user reported **0.66018** on Kaggle on October 28, versus **0.63128** for the
previous submission: +0.02890 (2.890 percentage points). This public score was
not independently fetched. The requested 0.70 public score remains unmet.

Every retrieval experiment searches the complete 50,000-product catalog. Product-disjoint splits use seed 42: 16,000 fitting products, 2,000 development products and 2,000 final-audit products. The audit was untouched for original v1 selection, and is explicitly a previously inspected holdout in follow-up experiments. Provided test reviews are used without labels for the permitted unsupervised IDF estimation.

| Method | Development Recall@10 |
| --- | ---: |
| BM25 | 41.50% |
| Title-weighted BM25 | 44.55% |
| Word/bigram TF-IDF | 47.30% |
| Review-aware, title-weighted TF-IDF | 52.35% |
| Lexical LambdaRank | 53.40% |
| Frozen MS MARCO MiniLM dense retrieval, dynamic INT8 | 24.45% |
| Contrastive retrieval-head fine-tuning | 30.85% |
| Lexical + dense + fine-tuned + category LambdaRank | 55.75% |
| Singleton-preserving unigram retrieval | 53.60% |
| Selected rank fusion | **58.30%** |

The final selected recipe achieved **56.25% Recall@10 (1,125 of 2,000 queries)** and **24.40% Recall@1** on the previously untouched audit. Its parameters were frozen before this evaluation. Audit results did not determine the selected method, stopping iteration, fusion weights or other hyperparameters.

## Selected recipe

1. Retrieve candidates from BM25, title-weighted BM25, TF-IDF, review-aware TF-IDF, frozen dense retrieval and learned retrieval heads.
2. Rerank 200 candidates using per-review and aggregate lexical scores, title character similarity, dense similarities, retrieval ranks and category support.
3. Fuse this ranking with a separate singleton-preserving unigram index, using reciprocal ranks with offset 30 and unigram weight 0.5.
4. Use the selected 78 boosting iterations to refit the final ranker on all 20,000 available training labels, then predict the 19,858 test queries. Retrieval heads and category classifiers remain fitted on the original 16,000 fitting examples.

## Limits and reporting

- The user reported a Kaggle public score of **0.58747** for the original final CSV on October 19. It has not been independently fetched. Local development/holdout values remain distinct from Kaggle scores. The stronger candidate subsequently received a user-reported public score of **0.63128**; the intermediate improved candidate has no reported score.
- The English course report and remote GitHub/LMS submission remain separate work. The course requires actual Kaggle comparisons for BM25, dense retrieval and learning-to-rank fine-tuning.
- Fine-tuning here trains residual retrieval heads with a contrastive ranking loss; the underlying pretrained transformer is frozen. Do not describe this as full transformer fine-tuning.
- INT8 inference is not lossless. On the first 512 products, average cosine agreement with the partial FP32 reference is 0.9322. The chosen system was evaluated using its actual INT8 representations.
- No review text, review summaries or rewritten reviews from the project dataset were submitted to external LLM services. The only model network operation downloaded public pretrained weights; model inference and all dataset processing ran locally.
- Submitted code uses only the provided project data and the documented public pretrained model. Prior programming-assignment datasets were not used.

Detailed numeric records are generated under `output/`. `final_config.json` records the selected recipe and development-model hashes; `model_provenance.json` pins the public model revision.

## October 19 follow-up experiments

The original submitted CSV received a **user-reported public Recall@10 of 0.58747**. The subsequent experiments used the existing development split, with no additional public-leaderboard feedback.

| Method | Development Recall@10 | Previously inspected 2,000-query holdout |
| --- | ---: | ---: |
| Original final rank fusion | 58.30% | 56.25% |
| Sparse-category stacking ablation, best fusion | 54.10% | Not evaluated |
| New 88-feature ranker alone | 57.30% | Not evaluated alone |
| New ranker + singleton retriever | 57.70% | 55.65% |
| Selected original/new-ranker + singleton + review-presence ensemble | **59.25%** | **56.95%** |

The selected ensemble gained 52 and lost 33 correct development queries relative to v1. On the previously inspected holdout it gained 51 and lost 37. All weights and the ranker configuration were frozen before that secondary evaluation. This set is not a fresh untouched holdout, and these small gains do not guarantee a higher Kaggle score.

The new ranker adds rare-term/title matching, numeric-token coverage and per-review consensus statistics. The separate presence retriever limits a word to one count per review before combining the five reviews, reducing domination by repeated words in one long review. Full 200-item rankings are fused with weights 1 / 0.5 / 1 / 0.5 for the original ranker / rare retriever / new ranker / presence retriever and offset 30. The new ranker has 47 leaves and 36 boosting rounds, selected on development data and then refitted on all 20,000 labels.

Sparse category stacking failed validation and was removed from the selected feature matrix. The cached ablation is retained for transparency. No new pretrained model, outside dataset, or external LLM call was used. The pretrained encoder remains frozen, so this run does not resolve the separate question of whether the course requires encoder-weight fine-tuning.

The first improved candidate is `output/improved/2025320605_final.csv`. The original 0.58747 submission and its bundle remain unchanged. The improved candidate has no measured Kaggle score yet. The stronger candidate below supersedes it for the next submission.

## Delivery verification

All 19,858 final predictions were independently replayed from the saved final model and cached test features, and matched the delivered CSV exactly. Every row has ten distinct catalog product IDs in the required query order. Dataset and selected-model hashes match the recorded versions; all dense/adapter vectors and final feature values are finite, and all embedding vectors have unit norm within tolerance. This verifies the saved inference path; it is not a claim of a second clean end-to-end retraining run.

## Stronger-model methodology

The next experiments train a separate word-vector encoder on the provided 16,000 fitting pairs. Paired-review/metadata SVD initializes 256-dimensional term vectors; a contrastive objective trains those vectors and query/document projection heads. Development early stopping selects epoch 1 (41.75% Recall@10 and 91.85% Recall@200); later epochs are worse. No external pretrained word model or additional dataset is introduced.

Category classifiers are rebuilt using four-fold cross-fitting. In the earlier in-sample ablation, category accuracy on fitting reviews was 84.98%, versus 53.95% on development reviews. Out-of-fold review classification is approximately 53%, making training features more representative of inference. A 103-feature ranker with 31 leaves and 231 iterations reaches 60.65% development Recall@10. Its rank fusion with the word encoder reaches 62.60%, gaining 141 and losing 74 correct queries relative to the previous 59.25% ensemble.

The expanded experiment keeps the original 200 candidates and adds 200 more from word-vector, rare-word and review-presence retrieval. The gold product is never inserted from labels. Candidate coverage increases to 97.20% on development queries. Word-encoder training features also use four-fold cross-fitting, with each fold rebuilding both the paired SVD initializer and contrastive encoder. The legacy encoder remains frozen and is used for negative mining and existing features; this experiment is not transformer-weight fine-tuning.

Development selection compares the stronger rankers and reciprocal-rank fusion weights with offset 30. Only after recording the selected configuration and development-model hashes is the previously inspected holdout evaluated. Final rankers are then used with the fixed word encoder, which remains fitted on the original 16,000 fitting pairs. Repeated development selection can overfit that split; the subsequent user-reported public Kaggle score is **0.63128** and was not used for this selection.

| Stronger experiment | Development Recall@10 |
| --- | ---: |
| Previous selected ensemble | 59.25% |
| Locally trained word encoder alone | 41.75% |
| Cross-fitted category ranker, 200 candidates | 60.65% |
| Category ranker + word-encoder rank fusion | 62.60% |
| Expanded ranker, 31 leaves / 165 iterations | 63.10% |
| Expanded ranker, 63 leaves / 309 iterations | 63.60% |
| Selected expanded ranker + review-presence fusion | **63.90%** |

The selected ensemble gains 179 and loses 86 correct development queries relative to the previous ensemble: a net 93 additional correct queries out of 2,000, or **4.65 percentage points**. Its frozen weights are 1 for the expanded ranker and 0.25 for review-presence retrieval, with offset 30. The final ranker is refitted on all available training labels for 309 iterations. Both old CSV files are preserved; the new file is `output/strong/2025320605_final.csv`.

After selection freeze, the previously inspected holdout reaches **61.60% Recall@10** and **30.45% Recall@1**. Recall@10 was 56.95% for the previous ensemble, so this is also a net gain of 93 correct queries out of 2,000. This evaluation was not used to select weights, features or stopping iterations, and no subsequent tuning was performed. The set had already been inspected in earlier experiments and is not a new untouched test. The user subsequently reported **0.63128** on Kaggle, versus **0.58747** for v1: an increase of **0.04381**, or **4.381 percentage points**. This is user-reported public leaderboard evidence, not an independently fetched result or a private leaderboard score.

The stronger submission passed full replay of all 19,858 predictions. Saved word-model weights reproduce every test retrieval ranking; selected final-ranker predictions reproduce the cached rankings; independent dictionary-based fusion reproduces every CSV row. Category features on 31,200 sampled query/product pairs match the reference implementation exactly. All selected test feature values are finite, the input/model hashes are recorded, and both prior CSV hashes remain unchanged. The receipt is `output/strong_audit.json`; no second clean training run is claimed.

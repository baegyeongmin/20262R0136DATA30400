# Measured local results

Every retrieval experiment searches the complete 50,000-product catalog. Product-disjoint splits use seed 42: 16,000 fitting products, 2,000 development products and 2,000 untouched final-audit products. Provided test reviews are used without labels for the permitted unsupervised IDF estimation.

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

- No Kaggle submission or official leaderboard score has been obtained. Do not label these local numbers as Kaggle results.
- The English course report and remote GitHub/LMS submission remain separate work. The course requires actual Kaggle comparisons for BM25, dense retrieval and learning-to-rank fine-tuning.
- Fine-tuning here trains residual retrieval heads with a contrastive ranking loss; the underlying pretrained transformer is frozen. Do not describe this as full transformer fine-tuning.
- INT8 inference is not lossless. On the first 512 products, average cosine agreement with the partial FP32 reference is 0.9322. The chosen system was evaluated using its actual INT8 representations.
- No review text, review summaries or rewritten reviews from the project dataset were submitted to external LLM services. The only model network operation downloaded public pretrained weights; model inference and all dataset processing ran locally.
- Submitted code uses only the provided project data and the documented public pretrained model. Prior programming-assignment datasets were not used.

Detailed numeric records are generated under `output/`. `final_config.json` records the selected recipe and development-model hashes; `model_provenance.json` pins the public model revision.

## Delivery verification

All 19,858 final predictions were independently replayed from the saved final model and cached test features, and matched the delivered CSV exactly. Every row has ten distinct catalog product IDs in the required query order. Dataset and selected-model hashes match the recorded versions; all dense/adapter vectors and final feature values are finite, and all embedding vectors have unit norm within tolerance. This verifies the saved inference path; it is not a claim of a second clean end-to-end retraining run.

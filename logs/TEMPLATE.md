# Run {RUN_ID}: {short descriptive name}

**Date:** | **Author:** | **Git commit:** | **Status:** planned / running / done / failed

## 1. Goal
One sentence: what question does this run answer? (e.g. "Does MLLM reranking help LinCIR?")

## 2. Method
- Pipeline: [first-stage retriever] → [reranker or none]
- Base model / checkpoint:
- Query fusion (image-only / text-only / early fusion / SLERP / other):
- Multi-image handling (e.g. mean-pool reference embeddings):
- What differs from run {PARENT_RUN_ID}:

## 3. Config
| Param | Value |
|---|---|
| Seed | |
| Batch size | |
| Image resolution / preprocessing | |
| Embedding dim, index type (e.g. FAISS flat IP) | |
| Top-K retrieved / top-N reranked | |
| Prompt (reranker/LLM) | |
| Fine-tuning? (epochs, LR, loss) | |
| Dataset split / # queries used | |

### Data
- Evaluated on: CIRR val / CIRR public test / PinPoint (private test)
- Trained / fine-tuned on: (none, zero-shot) / CIRR train / external: {name, licence, URL}
- Pretrained checkpoints used (and what they were trained on):

## 4. Hardware & runtime
GPU (model, count, VRAM) · CPU/RAM · Platform (Colab/local/cluster) ·
Libraries (torch, transformers, faiss versions) · Total wall time · Latency per query

## 5. Results
Input mode: {image_only | text_only | fusion method}

| Query set | mAP@1 | mAP@5 | mAP@10 | mAP@25 | mAP@50 |
|---|---|---|---|---|---|
| All | | | | | |
| Single-image | | | | | |
| Multi-image | | | | | |

| Query set | Recall@1 | Recall@5 | Recall@10 | Recall@25 | Recall@50 |
|---|---|---|---|---|---|
| All | | | | | |
| Single-image | | | | | |
| Multi-image | | | | | |

Optional breakdowns: by instruction type (Explore/Swap/Negation/Context Fit/Complement), by domain.

## 6. Observations
- What worked / failed, 3 failure examples (query ID + what was retrieved)

## 7. Artifacts
Path to config file, raw metrics JSON, retrieval outputs, logs.

## 8. Next steps
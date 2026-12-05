# Reranker comparison

Same 200 English and 85 Indonesian queries, the same 50 candidates per query (BGE-M3 + Pinecone, retrieved once), the application's own colourway cap and top 10. Metric: share of the top 10 with the requested type and colour. Every model that was run is listed, in a fixed order decided before the run.

Selection rule: open cross-encoders that load with plain `transformers` (sequence classification, no `trust_remote_code`) and fit a 4 GB GPU in fp16.

## Quality

| Reranker | Size | Languages | Precision | English (95% CI) | vs bge-reranker-v2-m3 fp16 | Bahasa Indonesia (95% CI) | vs bge-reranker-v2-m3 fp16 |
|---|---|---|---|---|---|---|---|
| none (vector order) |  |  |  | 76.9% (73.5% to 80.2%) | -11.2 (-14.0 to -8.6), p < 0.001 | 19.6% (13.4% to 26.5%) | -7.2 (-11.2 to -3.5), p < 0.001 |
| cross-encoder/ms-marco-MiniLM-L-6-v2 | 23M | English | fp16 | 90.9% (88.8% to 92.8%) | +2.7 (+1.0 to +4.4), p = 0.001 | 16.0% (10.6% to 22.0%) | -10.8 (-15.2 to -6.7), p < 0.001 |
| cross-encoder/ms-marco-MiniLM-L-12-v2 | 33M | English | fp16 | 91.2% (89.1% to 93.2%) | +3.0 (+1.2 to +4.8), p < 0.001 | 16.6% (11.2% to 22.5%) | -10.2 (-14.8 to -5.9), p < 0.001 |
| BAAI/bge-reranker-v2-m3 | 568M | multilingual | fp16 | 88.1% (86.0% to 90.2%) | reference | 26.8% (19.3% to 34.7%) | reference |
| BAAI/bge-reranker-v2-m3 | 568M | multilingual | fp32 | 88.1% (86.0% to 90.2%) | +0.0 (+0.0 to +0.0), p = 1.000 | 26.8% (19.3% to 34.7%) | +0.0 (+0.0 to +0.0), p = 1.000 |
| bge-reranker-v2-m3 (Pinecone-hosted) | 568M | multilingual | hosted | 89.0% (87.0% to 91.0%) | +0.9 (+0.3 to +1.5), p = 0.005 | 27.5% (not stored per query) | |

Differences are in points, paired over the same queries, with a 95% bootstrap interval and a sign-flip permutation p-value. The no-reranker row equals the main eval's 76.85% query for query (the main report rounds it to 76.8%), and the bge-reranker-v2-m3 fp16 row equals the main local eval's 88.1%, which checks that this harness reproduces the application.

## Speed and memory (RTX 3050 Laptop, 4 GB)

| Reranker | Precision | Queries | Load (s)¹ | Rerank 50 texts, ms: min | mean | median | p90 | p95 | max | GPU peak (GB) |
|---|---|---|---|---|---|---|---|---|---|---|
| cross-encoder/ms-marco-MiniLM-L-6-v2 | fp16 | both | 9.3 | 27 | 39 | 37 | 49 | 53 | 140 | 0.07 |
| cross-encoder/ms-marco-MiniLM-L-12-v2 | fp16 | both | 8.2 | 45 | 63 | 58 | 73 | 99 | 239 | 0.09 |
| BAAI/bge-reranker-v2-m3 | fp16 | both | 9.9 | 223 | 360 | 351 | 456 | 498 | 556 | 1.13 |
| BAAI/bge-reranker-v2-m3 | fp32 | both | 9.0 | 714 | 1254 | 1204 | 1618 | 1823 | 2043 | 2.25 |

¹ Load time includes the download on a first run.

## Selected but not run yet

- `mixedbread-ai/mxbai-rerank-base-v1`
- `mixedbread-ai/mxbai-rerank-large-v1`
- `BAAI/bge-reranker-base`
- `BAAI/bge-reranker-large`

## Excluded, and why

- `jinaai/jina-reranker-v2-base-multilingual`: needs trust_remote_code (runs code downloaded with the model).
- `Alibaba-NLP/gte-multilingual-reranker-base`: needs trust_remote_code.
- `BAAI/bge-reranker-v2-gemma, bge-reranker-v2-minicpm-layerwise`: 2B+ parameters: over 4 GB in fp16.
- `Qwen/Qwen3-Reranker-0.6B, mixedbread-ai/mxbai-rerank-v2`: LLM rerankers scored from yes/no token logits or a separate package; not a sequence-classification head, so LocalReranker cannot run them unchanged.

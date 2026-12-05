# Test plan v2: standard dataset v2 and the multilingual drop

Status: the multilingual study (sections 4 and 5) ran on 2026-12-04; results in
`eval/results/v2/language/REPORT.md`. Section 6 ran on 2026-12-04/05 (`eval/results/v2/REPORT.md`):
photo, recommendations and timing complete. Timing was planned with 1,000 items; the run
stopped at 450 (Pinecone read limit), and the timing set was cut to those 450 on
2026-12-05. Summary: `eval/EVALUATION.md`, section 14.

## 1. The question

English word searches reach about 89 to 91% of the top 10 with the right type and colour;
the same kind of search in Bahasa Indonesia reaches about 16 to 27%, depending on the
reranker (`eval/EVALUATION.md`, sections 3 and 8.4). This plan finds out **where** the drop
happens and **which small reranker holds up in Indonesian**, with the focus on product
type words.

What is already known, from the earlier runs (different Indonesian sample, 85 queries):

| | English | Indonesian |
|---|---|---|
| No reranker (BGE-M3 vector order) | 76.9% | 19.6% |
| ms-marco-MiniLM-L-6-v2 (English-only) | 90.9% | 16.0% |
| bge-reranker-v2-m3 (multilingual) | 88.1% | 26.8% |

So most of the drop already exists **before** reranking, in the vector search; an
English-only reranker then makes Indonesian slightly worse, a multilingual one slightly
better. The experiments below separate these effects.

## 2. Hypotheses

| | Hypothesis | Tested by |
|---|---|---|
| H1 | The vector search (BGE-M3) does not bring the right products into the 50 candidates for Indonesian queries | E1 |
| H2 | An English-only reranker cannot read Indonesian words (they break into meaningless sub-words) | E2, E5 |
| H3 | The type word causes most of the loss, more than the colour word | E3 |
| H4 | Everyday Indonesian words fail and loanwords (hoodie, blazer, sandal) work | E3, E4 |
| H5 | Word order (Indonesian puts the colour after the type) matters | E3 |
| H6 | The catalogue texts are English only, so any Indonesian query is cross-lingual; translating the query first would remove most of the drop | E6 |

## 3. Standard dataset v2 (frozen before any run)

Built once with seed 2026 into `eval/dataset/v2.json`; every test reads it; each report
names the dataset version and hash. Vocabulary and categories: `eval/dataset/taxonomy.py`
(58 product types, 31 categories, 16 colours, the store's 5 departments).

| Part | Size | Notes |
|---|---|---|
| Word queries, part A: type + colour | 367 | every pair with at least 10 exactly matching products (a census, no sampling error) |
| Word queries, part B: type + colour + department | 595 | Women 232, Teens 128, Men 125, Kids 61, Sport 49 |
| Language variants per query | 5 (part A) | see E3; part B has English and Indonesian only |
| Photos | 1,300 | crop, rotation and blur settings stored per photo |
| Recommendations | 1,000 products | |
| Timing items | 450 | one query and one photo each, all distinct (planned 1,000; cut to the 450 measured) |

Scoring, always both, from the same search:

- **Strict**: exact product type (and colour, and department for part B).
- **Category** (as a shopper sees it): same category (and colour, and department).

## 4. Rerankers (small models only)

| Model | Size | Languages | Why |
|---|---|---|---|
| none (vector order) | | | baseline: what the vector search alone does |
| cross-encoder/ms-marco-MiniLM-L-6-v2 | 23M | English | best English score so far |
| cross-encoder/ms-marco-MiniLM-L-12-v2 | 33M | English | |
| cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 | 118M | multilingual (mMARCO, includes Indonesian) | small multilingual candidate |
| unicamp-dl/mMiniLM-L6-v2-mmarco-v2 | 107M | multilingual (mMARCO) | smallest multilingual candidate; included only if it loads as a plain sequence classifier |
| BAAI/bge-reranker-v2-m3, fp16 | 568M | multilingual | reference: the model the app uses (not small) |

Same rule as before: plain `transformers`, no `trust_remote_code`. The fp32 run is
dropped: it was identical to fp16 query for query. A candidate that fails to load is
reported as such, not silently replaced.

## 5. Experiments

All on the same 962 queries, reported per part (A, B), strict and category, with 95%
bootstrap intervals and paired permutation tests.

**E1. Candidate recall (H1).** For each query and language: how many of the right products
are among the 50 vector-search candidates, and is at least one there? This is the ceiling
any reranker can reach. If Indonesian candidates already lack the right products, no
reranker can fix it.

**E2. Swap test (H1 vs H2).** Rerank the **Indonesian candidates** with the **English
query**, and the **English candidates** with the **Indonesian query**. The four
combinations separate the loss of the vector search from the loss of the reranker.

**E3. Word ablation (H3, H4, H5).** Five versions of every query:

| Variant | Example |
|---|---|
| EN | "black sandals" |
| ID | "sandal hitam" |
| ID type, EN colour | "sandal black" |
| EN type, ID colour | "sandals hitam" |
| EN words, Indonesian order | "sandals black" |

The differences show whether the type word or the colour word costs more, and whether
order matters.

**E4. Per word (H4).** Score per type word and per colour word in both languages. Each
Indonesian word carries labels fixed before any run (`eval/dataset/taxonomy.py`):

- **similar to English**: computed: string similarity of at least 0.6 to the English word
  (hoodie, sweter, kardigan, legging, sandal) or not (kemeja, rok, topi, kaos); two chance
  matches were corrected by hand before any run (bando, sepatu kets);
- **compound**: more than one word (merah muda, celana panjang, sepatu kets);
- **ambiguous**: also means something else (cokelat = chocolate, kaos kaki = socks,
  merah muda contains merah = red, atasan = boss, emas and perak = the metals).

The groups are compared with each other. A first look at 8 query pairs (vector search
only) showed colours mostly right and type words confused with neighbouring garments
(kemeja -> t-shirt, rok -> dress, kaos -> trousers), merah muda read as red, and cokelat
missing brown; loanwords (hoodie) matched English exactly. **The full run contradicted
the "colours mostly right" impression** (that sample only had black and white): with each
word isolated, colour words cost more than type words on average (E4 in
`eval/results/v2/language/REPORT.md`).

**E5. Tokens (H2).** How each reranker's tokenizer splits every Indonesian word (number of
sub-words, unknown tokens), next to its per-word score. No search needed.

**E6. Translate first (H6).** Translate each Indonesian query word by word with the
taxonomy's own dictionary, then search in English. This is the upper bound of a simple
"translate the query" step, and a candidate fix if it closes most of the gap.

## 6. Other suites on dataset v2

Run after the multilingual study, with the reranker kept by the app (unless E1 to E6
change that decision):

- Photo search: 1,300 photos, 5 conditions, first result and top 10 at three levels
  (exact product, same design, same category).
- Recommendations: 1,000 products, both rows, exact type and category, own colourways.
- Timing: 450 items (planned 1,000), words (English and Indonesian), photo, photo + words, in process and
  over HTTP, min / mean / median / p90 / p95 / p99 / max per stage.

## 7. Order, cost and safety

| Step | Time (estimate) |
|---|---|
| Build and review dataset v2 | 10 min + review |
| Download models (SigLIP 2, rerankers; BGE-M3 is cached) | 20 to 40 min |
| Cache candidates: 962 queries x 5 variants | 35 min |
| E1, E3, E4, E6 scoring with 6 rerankers | 1 to 1.5 h |
| E2 swap reranking | 30 min |
| E5 tokens | 1 min |
| Photo, recommendations, timing | 3 h |

- Local reranking only: no Pinecone rerank quota is used. Pinecone indexes are read only.
- One model process at a time; each step runs in pieces under 10 minutes and saves its
  results per piece, so a stop for low memory loses at most one piece.
- Models downloaded for the comparison are removed from the cache afterwards, except the
  ones the app uses.
- Every result is reported, including the ones against the current choices; a model or
  query that fails is listed with the reason.

## 8. Added on 2026-12-05: SigLIP 2 as the word retriever

Question raised during the study: why two embedding models, when SigLIP 2 already maps
texts and images into one space? The multilingual study was repeated with SigLIP 2's
text tower in place of BGE-M3 (catalogue texts and queries both embedded by it, local
index), first on 100 queries as a pilot, then on all 962 with no reranker, MiniLM-L-6 and
bge-reranker-v2-m3. Results: `eval/EVALUATION.md`, section 14.7.

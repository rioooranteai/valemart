# Vale Mart: evaluation log

Every evaluation, check and profile run on the rebuilt Vale Mart, on the frozen standard
dataset v2, in one place. All figures were measured on 2026-12-04 and 2026-12-05.

- Machine: laptop with an Intel Tiger Lake CPU (family 6 model 140), 16 GB RAM, NVIDIA GeForce
  RTX 3050 Laptop GPU (4 GB), home internet to Pinecone's cloud.
- Models: SigLIP 2 `google/siglip2-base-patch16-256` (photos, 768-dim), BGE-M3 (words,
  1024-dim, CLS pooling, fp16), reranker `BAAI/bge-reranker-v2-m3` run locally in fp16
  (the same model the app can call on Pinecone).
- Indexes: Pinecone `fashion-image-768` and `fashion-text-1024`, namespace
  "Fashion Product", 29,683 H&M products. Read only: no evaluation writes to them.
- Raw results: `eval/results/v2/` (`language/REPORT.md`,
  `language/retriever-siglip2_text/REPORT.md`, `REPORT.md`).

## Contents

1. [Summary](#1-summary)
2. [Dataset v2 and method](#2-dataset-v2-and-method)
3. [Words in English and Indonesian, six rerankers](#3-words-in-english-and-indonesian-six-rerankers-962-queries)
4. [Why Indonesian drops](#4-why-indonesian-drops)
5. [Tokenizers](#5-tokenizers-e5)
6. [SigLIP 2's text tower in place of BGE-M3](#6-siglip-2s-text-tower-in-place-of-bge-m3-962-queries)
7. [Search with a photo](#7-search-with-a-photo-1300-photos-each-condition-separately)
8. [Recommendations](#8-recommendations-1000-products-5-per-row)
9. [Timing](#9-timing-450-items)
10. [Local vector index](#10-local-vector-index)
11. [Vector parity with the stored indexes](#11-vector-parity-with-the-stored-indexes)
12. [Software checks](#12-software-checks)
13. [Incidents and corrections](#13-incidents-and-corrections)
14. [Not tested yet](#14-not-tested-yet)
15. [How to reproduce](#15-how-to-reproduce)

---

## 1. Summary

### 1.1 Figures

Frozen standard test set (section 2): 962 word queries (the same in English and
Indonesian), 1,300 photos, 1,000 products for recommendations, 450 timing items.
These are the reference figures. 95% intervals in brackets.

**Words, top 10 with the right type and colour (part A, 367 queries, strict).**

| Retriever + reranker | English | Indonesian |
|---|---|---|
| BGE-M3, no reranker | 76.4% (73.8 to 78.9) | 23.0% (19.9 to 26.2) |
| BGE-M3 + bge-reranker-v2-m3 (the app) | 87.1% (85.1 to 88.9) | 30.3% (26.5 to 34.1) |
| BGE-M3 + ms-marco-MiniLM-L-6-v2 | **89.6%** (87.7 to 91.4) | 16.7% (14.0 to 19.5) |
| SigLIP 2 text tower, no reranker | 61.7% (58.8 to 64.6) | 48.6% (45.7 to 51.5) |
| SigLIP 2 text tower + bge-reranker-v2-m3 | 83.5% (81.1 to 85.8) | **52.0%** (48.7 to 55.5) |

With a department as well (part B, 595 queries, strict): the app 82.5% English / 35.2%
Indonesian; BGE-M3 + MiniLM-L-6 84.9% / 16.4%; SigLIP 2 + bge-reranker-v2-m3 70.7% /
50.4%. Scores by category (as a shopper would accept) are 3 to 8 points higher
throughout (sections 3 and 6).

**Photo search (1,300 photos), the same product first / in the top 10.**

| Photo | First | Top 10 |
|---|---|---|
| As in the catalogue | 99.8% | 100.0% |
| Cropped / rotated / blurred | 96.5% / 90.8% / 99.8% | 99.8% / 98.5% / 100.0% |
| Cropped + rotated + blurred | 86.4% (84.5 to 88.2) | 97.4% |

**Recommendations (1,000 products, 5 per row), same product type.** "Looks like this"
75.3% (81.8% same category); "You may also like" 87.7% (91.8%). No product's own
colourways shown.

**Speed (450 items, local reranker), median / p90.** Words 0.65 /
0.84 s, photo 0.32 / 0.55 s, photo + words 0.67 / 0.84 s; English and Indonesian alike.

### 1.2 Main findings

- **English words** reach 87 to 90% with a reranker (+11 to +13 points over the vector
  search). The best is the small English MiniLM-L-6 (23M parameters, 43 ms per rerank),
  ahead of the app's bge-reranker-v2-m3 (568M, 344 ms).
- **Indonesian words fail** with the app's setup (16 to 35%). The vector search already
  misses: for 27% of Indonesian type + colour queries none of the 50 BGE-M3 candidates is
  right (English: 1%). An English reranker makes it worse; the small multilingual ones do
  not help. Native words (kaos, rok, kemeja, dasi, syal) and several colours (merah muda,
  ungu, cokelat, abu-abu, krem) collapse; words close to English (hoodie, jaket) do not.
  Translating the query to English first restores about 90% (an upper bound).
- **Why two embedding models (BGE-M3 and SigLIP 2)?** Measured on the same queries,
  SigLIP 2's text tower in place of BGE-M3 loses 4 to 31 points in English (worst on
  queries with a department: it does not read "for men" or "for kids") and gains 13 to
  26 points in Indonesian (its candidates hold a right product for 98.9% of Indonesian
  queries). Neither alone is best in both languages (section 6).
- **Photo search** is near perfect except under rotation; the three distortions together
  put the right product first for 86.4% and in the top 10 for 97.4%.
- **Time** goes to Pinecone (about 275 ms per index query) and the reranker (about 345 ms
  locally); the models on the GPU take 20 to 45 ms.

---

## 2. Dataset v2 and method

Dataset: `eval/dataset/v2.json` (seed 2026, content `4a30b4c4cc0b`), built by
`eval/dataset/build.py` from the vocabulary in `eval/dataset/taxonomy.py`, frozen before
any run and read by every v2 test. The one change since: the timing set was cut from
1,000 to the 450 items measured (section 9); queries, photos and recommendations are
unchanged (the earlier content hash was `2558ba581e5d`). Raw results and full reports:
`eval/results/v2/language/REPORT.md` (sections 3 to 5) and
`eval/results/v2/REPORT.md` (sections 7 to 9). Measured 2026-12-04 and 2026-12-05.

| Part | Size | Notes |
|---|---|---|
| Word queries, part A: type + colour | 367 | every pair with at least 10 exactly matching products (a census, no sampling error) |
| Word queries, part B: type + colour + department | 595 | Women 232, Teens 128, Men 125, Kids 61, Sport 49 |
| Language variants | EN and ID for all; 5 for part A | see E3 below |
| Photos | 1,300 | crop, rotation and blur settings stored per photo |
| Recommendations | 1,000 products | |
| Timing items | 450 | one query and one photo each, all distinct |

Scoring, always both, from the same search: **strict** (exact product type and colour,
and department in part B) and **category** (one of 31 categories, as a shopper would
accept it).

The multilingual study asks where Indonesian loses against English, in six experiments:

- **E1. Candidates:** are the right products among the 50 vector-search candidates at
  all? This is the ceiling any reranker can reach.
- **E2. Swap:** rerank the Indonesian candidates with the English query and the other way
  round, to separate the loss of the vector search from the loss of the reranker.
- **E3. Word ablation (part A):** EN "black sandals", ID "sandal hitam", ID type + EN colour,
  EN type + ID colour, EN words in Indonesian order; shows whether the type or the colour
  word costs more, and whether order matters.
- **E4. Per word:** score per type and colour word, with labels fixed before the run in
  `taxonomy.py` (similar to English, compound, ambiguous).
- **E5. Tokens:** how each reranker's tokenizer splits the Indonesian words.
- **E6. Translate first:** the Indonesian query translated word by word with the
  taxonomy's dictionary, then searched in English (an upper bound for that fix).

Rerankers, all on the same candidates, plain `transformers` without
`trust_remote_code`: none (vector order), ms-marco-MiniLM-L-6-v2 and -L-12-v2 (English),
mmarco-mMiniLMv2-L12-H384-v1 and mMiniLM-L6-v2-mmarco-v2 (multilingual), and the app's
bge-reranker-v2-m3 (fp16) as the reference.

---

## 3. Words in English and Indonesian, six rerankers (962 queries)

Each Indonesian query is the English one translated with the dictionary of
`eval/dataset/taxonomy.py`. All rerankers reorder the same 50 BGE-M3 candidates per
text, then the app's colourway cap and top 10 apply. **Strict**: exact product type and
colour (and department in part B); **category**: one of 31 categories, as a shopper
would accept it. Part A: 367 type + colour queries; part B: 595 with a department.

| Reranker | Size | EN, A strict | ID, A strict | ID, A category | EN, B strict | ID, B strict | Rerank ms (median) |
|---|---|---|---|---|---|---|---|
| none (vector order) | | 76.4% | 23.0% | 28.1% | 72.2% | 26.4% | |
| ms-marco-MiniLM-L-6-v2 (English) | 23M | **89.6%** | 16.7% | 20.8% | 84.9% | 16.4% | 43 |
| ms-marco-MiniLM-L-12-v2 (English) | 33M | 89.6% | 17.0% | 21.4% | 84.3% | 17.2% | 65 |
| mmarco-mMiniLMv2-L12-H384-v1 (multilingual) | 118M | 84.9% | 23.3% | 28.3% | 83.1% | 27.1% | 69 |
| mMiniLM-L6-v2-mmarco-v2 (multilingual) | 107M | 75.6% | 21.1% | 25.4% | 78.4% | 21.6% | 46 |
| bge-reranker-v2-m3 (multilingual, reference) | 568M | 87.1% | **30.3%** | 35.7% | 82.5% | **35.2%** | 344 |

95% intervals and category scores for every cell are in the language report. Indonesian
minus English is between -45 and -73 points in every configuration (paired, p < 0.001).
No reranker holds up in Indonesian; the small multilingual ones are no better than no
reranker at all.

---

## 4. Why Indonesian drops

- **The vector search (E1).** For 27% of the Indonesian type + colour queries, none of
  the 50 candidates is a right product (English: 1%); the mean number of right products
  among them falls from 24.6 to 8.5.
- **Both stages lose (E2, swap).** The English query on Indonesian candidates reaches
  about 47%; the Indonesian query on English candidates 45 to 59%, depending on the
  reranker.
- **English rerankers make it worse (E5).** MiniLM's English vocabulary splits
  Indonesian words into meaningless pieces (kemeja -> `ke ##me ##ja`); it ranks below the
  vector order (16.7% vs 23.0%). This is where the "16%" came from.
- **Per word, isolated (E3, E4; vector order).** Words close to English cost almost
  nothing (hoodie, jumpsuit, sweter, jaket, blazer: -4 to +6 points); native words
  collapse (sandal jepit, dasi, kalung, rok, kaos, mantel, kupluk, syal, kemeja, topi:
  -50 to -95). Colour words cost more than type words on average: merah muda, ungu,
  toska, kuning, krem, cokelat and abu-abu fall below 7%, while hitam, khaki, putih,
  hijau and merah hold. (An earlier 8-query look had said colours were mostly right;
  that sample only had black and white.)
- **Word order does not matter (E3).** "sandals black" scores like "black sandals".
- **Translating first works (E6).** The same words in English, in Indonesian order,
  reach 90.2% with MiniLM-L-6 and 88.9% with bge-reranker-v2-m3. This is an upper bound
  (the dictionary is the one that made the queries); real queries would use words
  outside it.

---

## 5. Tokenizers (E5)

All multilingual models and BGE-M3 share one SentencePiece vocabulary (about 2 pieces per
word in both languages, no unknown tokens); the English MiniLMs need 1.7 pieces per
English word and 2.9 per Indonesian word. Splitting alone does not explain the drop: the
multilingual models read the words whole and still fail on the native words.

---

## 6. SigLIP 2's text tower in place of BGE-M3 (962 queries)

The question: SigLIP 2 already maps texts and images into one space, so why does the
app need a second embedding model for words? Tested on the text side only: the 29,683
catalogue texts and every query embedded by SigLIP 2's text tower (64 tokens, lower
case, the texts cut after 64 tokens: name, type, audience and colour stay) into a local
index (section 10), then the same study as section 3. Code: `eval/siglip_text.py`,
`eval/language_study.py --retriever siglip2_text`; report:
`eval/results/v2/language/retriever-siglip2_text/REPORT.md`.

Strict, top 10; SigLIP minus BGE-M3, paired over the same queries (p < 0.001 for every
row):

| Reranker | Part | English: BGE-M3 -> SigLIP 2 | Indonesian: BGE-M3 -> SigLIP 2 |
|---|---|---|---|
| none | A | 76.4 -> 61.7 (-14.7, -17.4 to -11.9) | 23.0 -> 48.6 (+25.5, +21.7 to +29.4) |
| none | B | 72.2 -> 40.8 (-31.4, -33.5 to -29.1) | 26.4 -> 39.3 (+12.9, +9.8 to +15.9) |
| ms-marco-MiniLM-L-6-v2 | A | 89.6 -> 84.1 (-5.5) | 16.7 -> 38.2 (+21.5) |
| ms-marco-MiniLM-L-6-v2 | B | 84.9 -> 69.8 (-15.1) | 16.4 -> 29.2 (+12.8) |
| bge-reranker-v2-m3 | A | 87.1 -> 83.5 (-3.6) | 30.3 -> 52.0 (+21.7) |
| bge-reranker-v2-m3 | B | 82.5 -> 70.7 (-11.8) | 35.2 -> 50.4 (+15.3) |

Candidates (E1, at least one right product among the 50, part A strict): English 100.0%
(BGE-M3 99.2%), Indonesian **98.9%** (BGE-M3 72.8%); mean right products 18.4 and 14.5
(BGE-M3 24.6 and 8.5).

Reading:

- SigLIP 2's text tower is far more robust to Indonesian: without a reranker the gap
  between the languages shrinks from about 50 points to 1 to 13.
- It reads type and colour but not the audience: queries with a department lose 31
  points in English without a reranker. Its training paired captions with pictures; a
  catalogue's written attributes ("for men", "sizes 2-8") are not in the picture.
- A reranker narrows the English gap (to -3.6 on part A) but not on part B.
- So the two models are not redundant: BGE-M3 is better in English, SigLIP 2 in
  Indonesian. Not yet tested: both candidate lists merged before the reranker (section 14).

---

## 7. Search with a photo (1,300 photos, each condition separately)

| Photo | Exact product first | Exact in top 10 | Same design first | Same category first |
|---|---|---|---|---|
| As in the catalogue | 99.8% | 100.0% | 99.9% | 100.0% |
| Cropped (75-90% per side) | 96.5% | 99.8% | 96.8% | 99.5% |
| Rotated (5-15 degrees) | 90.8% | 98.5% | 91.3% | 98.8% |
| Blurred (1-2 px) | 99.8% | 100.0% | 99.8% | 100.0% |
| Cropped + rotated + blurred | 86.4% (84.5 to 88.2) | 97.4% | 87.1% | 97.4% |

The combined condition is the only figure below 90%.

---

## 8. Recommendations (1,000 products, 5 per row)

| Row | Same exact type | Same category | Own colourways shown | Rows short of 5 |
|---|---|---|---|---|
| Looks like this (photo vectors) | 75.3% (73.3 to 77.2) | 81.8% | 0 | 0 |
| You may also like (text vectors) | 87.7% (86.3 to 89.1) | 91.8% | 0 | 2 |

---

## 9. Timing (450 items)

450 items, each a distinct query (part A 183, part B 267) with a distinct photo, every
mode on the same items, interleaved. The plan had 1,000 items; the run stopped after 450
when Pinecone refused all reads with `RESOURCE_EXHAUSTED` (the plan's monthly read egress
limit, 1 GB), so dataset v2's timing set was cut to the 450 measured items. Local reranker (the hosted rerank quota was already
used up); no word search went un-reranked.

| Mode | median | p90 | p95 | p99 | max | over HTTP, median |
|---|---|---|---|---|---|---|
| Words, English | 645 | 848 | 936 | 2,244 | 3,944 | 650 |
| Words, Indonesian | 657 | 837 | 900 | 973 | 1,058 | 662 |
| Photo | 317 | 554 | 564 | 1,586 | 1,906 | 337 |
| Photo + words, English | 666 | 836 | 906 | 1,064 | 1,196 | 679 |
| Photo + words, Indonesian | 680 | 848 | 923 | 1,030 | 1,257 | 702 |

ms, in process unless stated. Per stage (median): text encode 19, image encode 38,
Pinecone query 274 to 276 (p90 about 500), local rerank 338 to 356, fusion 1, photo
decode 11, API overhead 5 to 19. The language does not change the time. The two
Pinecone queries and the local reranker (on the GPU) make up about 90% of a search; the
two embedding models take 3 to 10%. In photo + words the branches run in parallel, so stage shares add up to more
than 100%.

---

## 10. Local vector index

`app/tools/vector_index/local.py`: the same `BaseVectorIndex` contract as Pinecone,
exact cosine search in memory, stored as files under `data/local_index/` (not
committed), built with the app's own indexing pipeline (`VECTOR_INDEX_PROVIDER=local
uv run python -m devtools.build_index`). It holds the same 29,683 products. It made
section 6 possible while Pinecone refused reads, and lets the app run without
Pinecone. It writes nothing to Pinecone.

State on 2026-12-05: BGE-M3 text index (29,683, 138 MB) and SigLIP 2 text index (29,683,
108 MB), both complete; section 6 uses only the SigLIP 2 text index. Not yet compared with Pinecone's results query by query; Pinecone
searches approximately, the local index exactly, so small differences are expected.
Timing figures from the local index would not represent the app (no network) and are
not used.

---

## 11. Vector parity with the stored indexes

`uv run pytest -m integration tests/integration/test_parity.py` (reads only). Ten indexed
products: their photo and stored `metadata.text` are re-encoded and compared with the
stored vectors.

| Check | Result |
|---|---|
| Text vectors (BGE-M3, CLS pooling) | identical: cosine 1.0000 (mean pooling, used by the March 2026 code, gave 0.75) |
| Photo vectors (SigLIP 2) | close, not identical: cosine about 0.975, minimum about 0.937 |
| Each catalogue photo finds its product first | 10 of 10 |
| Each catalogue text finds its product first | 10 of 10 |
| Tests | 4 of 4 passed |

Tried without reaching 0.99 for photos: fast and slow SigLIP processor, padding, cropping,
downscaling to 384 to 1024 px with bicubic, Lanczos and bilinear filters, JPEG
re-encoding. The image index was built by the lost portfolio pipeline with an input path
that cannot be recovered.

---

## 12. Software checks

| Check | Command | Result (latest) |
|---|---|---|
| Python unit tests | `uv run pytest` | 231 passed (fakes for models and Pinecone) |
| Web app tests | `node --test tests/web/` | 31 passed |
| Lint and docstrings | `uv run ruff check .` | clean |
| Integration parity | `uv run pytest -m integration` | 4 passed (section 11) |
| Full server, before the portfolio rebuild | uvicorn on the GPU, every endpoint called | all working, searches 1 to 2 s |
| Web app layout | light server (real indexes, stub encoders), headless Chrome screenshots | home, Women and product pages match the portfolio; 4 layout defects found and fixed |
| Docker CPU image | build and run | builds (1.76 GB), connects to Pinecone; stopped before the models finished loading (RAM). GPU image not tested, by request |

---

## 13. Incidents and corrections

| What happened | Effect | Correction |
|---|---|---|
| Pinecone's monthly rerank quota (500 calls for `bge-reranker-v2-m3`) ran out on 2026-12-04, before the v2 runs | hosted reranking unavailable until the quota resets on 1 January; the app falls back to vector order and says so | every v2 run uses the same model run locally (`RERANKER_PROVIDER=local`); the suites refuse un-reranked word searches |
| Early look (8 queries) said Indonesian colours were mostly right | wrong: the sample had only black and white | the full v2 study measured each word isolated (section 4) |
| The 100-query first look at SigLIP 2 as retriever overstated English (67.6% vs 61.7% on all of part A) | the first 100 queries are not a random draw: they follow the alphabetical order of product types | not kept; only the full run is reported (section 6) |
| Pinecone's monthly read egress limit (1 GB) used up during the v2 timing run | 450 of the planned 1,000 timing items measured; reads (and so the app's search) refused until the limit resets | the timing set of dataset v2 was cut to those 450 items (section 9); not continued |

---

## 14. Not tested yet

- A real search through the rebuilt web app in a browser (words, photo, photo + words, the
  balance slider and Rerank box, the "Best match" badge). Its parts are covered by unit
  tests, the eval and screenshots, but not the whole path.
- The full server on the latest code over HTTP on a socket.
- The Docker container until it serves a search, and the GPU image.
- Shoppers' own photos (street or phone photos), as opposed to catalogue photos.
- Rebuilding the image index with the current encoder (needs a write to Pinecone).
- Rerankers on descriptive, non-keyword queries.
- BGE-M3 and SigLIP 2 candidates merged before one reranker (both lists are cached).
- The local index against Pinecone's results, query by query (section 10).
- A translate-first step with a dictionary built independently of the test set (E6 is an
  upper bound only).

---

## 15. How to reproduce

```bash
python -m eval.dataset summary                               # the frozen dataset
python -m eval.language_study candidates                     # BGE-M3 candidates (Pinecone)
python -m eval.language_study run <model|none>               # then: tokens, report
python -m eval.siglip_text build                             # SigLIP 2 text index (local)
python -m eval.language_study --retriever siglip2_text candidates   # then run / report
python -m eval.v2_suites photo | recommendations | timing | report
VECTOR_INDEX_PROVIDER=local python -m devtools.build_index   # the local indexes
uv run pytest -m integration tests/integration/test_parity.py -s
```

Every step is resumable and runs in pieces under 10 minutes. Results go to
`eval/results/v2/`.

Model cache (C:) on 2026-12-05: BGE-M3, SigLIP 2 and bge-reranker-v2-m3; the comparison
rerankers were removed after their runs and download again when needed.

Commits behind these results: `7af1ae0` (multilingual study), `2ed6c52` and `40b3372`
(photo, recommendations, timing), `4d6699c` (local index, SigLIP 2 retriever).

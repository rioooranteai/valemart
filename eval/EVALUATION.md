# Vale Mart: evaluation log

Every evaluation, check and profile run on the rebuilt Vale Mart (branch
`refactor/argos-structure`), in one place, in the order it was done. All figures were
measured on 2026-12-04 and 2026-12-05. **Section 1 gives the current figures (dataset v2,
section 14).** Sections 3 to 8 record the first, smaller samples and the investigations
made with them; section 14 repeats every test on the frozen dataset v2.

- Machine: laptop with an Intel Tiger Lake CPU (family 6 model 140), 16 GB RAM, NVIDIA GeForce
  RTX 3050 Laptop GPU (4 GB), home internet to Pinecone's cloud.
- Models: SigLIP 2 `google/siglip2-base-patch16-256` (photos, 768-dim), BGE-M3 (words,
  1024-dim, CLS pooling, fp16), reranker `bge-reranker-v2-m3` (Pinecone-hosted, or the
  same model `BAAI/bge-reranker-v2-m3` run locally in fp16).
- Indexes: Pinecone `fashion-image-768` and `fashion-text-1024`, namespace
  "Fashion Product", 29,683 H&M products. Read only: no evaluation writes to them.
- Raw results, dataset v2: `eval/results/v2/` (`language/REPORT.md`,
  `language/retriever-siglip2_text/REPORT.md`, `REPORT.md`). First samples:
  `eval/results/2026-12-04.{md,json}` and `eval/results/local-reranker/`.

## Contents

1. [Summary](#1-summary)
2. [Method](#2-method)
3. [Search with words](#3-search-with-words)
4. [Search with a photo](#4-search-with-a-photo)
5. [Recommendations](#5-recommendations)
6. [Speed (median per search)](#6-speed-median-per-search)
7. [Latency profile per stage](#7-latency-profile-per-stage)
8. [Local reranker](#8-local-reranker)
9. [Vector parity with the stored indexes](#9-vector-parity-with-the-stored-indexes)
10. [Software checks](#10-software-checks)
11. [Incidents and corrections](#11-incidents-and-corrections)
12. [Not tested yet](#12-not-tested-yet)
13. [How to reproduce](#13-how-to-reproduce)
14. [Standard dataset v2](#14-standard-dataset-v2)

---

## 1. Summary

### 1.1 Current figures: dataset v2

Frozen standard test set (section 14): 962 word queries (the same in English and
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
throughout (sections 14.1 and 14.7).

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
  queries). Neither alone is best in both languages (section 14.7).
- **Photo search** is near perfect except under rotation; the three distortions together
  put the right product first for 86.4% and in the top 10 for 97.4%.
- **Time** goes to Pinecone (about 275 ms per index query) and the reranker (about 345 ms
  locally); the models on the GPU take 20 to 45 ms.

### 1.3 First samples (2026-12-04, before dataset v2)

Kept for the record; smaller, separately drawn samples (sections 3 to 8).

| Metric | Portfolio (old) | Pinecone reranker | Local reranker |
|---|---|---|---|
| Words, right type and colour, no reranker | 73.5% | 76.8% (73.5 to 80.2) | 76.8% |
| Words, with the reranker | 84.5% | 89.0% (87.0 to 90.9) | 88.1% (86.0 to 90.1) |
| Bahasa Indonesia, with the reranker (85 queries) | 27.4% | 27.5% (19.9 to 36.0) | 26.8% (19.3 to 35.1) |
| Photo first: catalogue / cropped / rotated / blurred | | 99.0 / 96.7 / 90.0 / 99.3% | |
| Photo first: all three distortions | 91.7%¹ | 83.7% (79.3 to 87.7) | |
| "Looks like this" / "You may also like", same type | 78.1% / 88.8% | 74.2% / 87.6% | |
| Median search, photo / words / photo + words | | 0.37 / 0.77 / 0.79 s | 0.34 / 0.85 / 0.88 s |

¹ The portfolio's distortion settings are unknown, so its photo figures are not
directly comparable. The v2 figures agree with these samples within their intervals.

---

## 2. Method

Code: `eval/` (`uv run python -m eval`). It calls the application's own services in process
with the real models and indexes, so it measures exactly what the API serves.

- **Labels are automatic**, from `articles.csv`: product type (`product_type_name`) and
  colour (`colour_group_name`). No hand-judged relevance.
- **Sampling**: seed 2026, from the 29,683 indexed products that have a photo.
- **Uncertainty**: 95% bootstrap confidence intervals (10,000 resamples). With vs without
  the reranker is tested with a paired sign-flip permutation test on the same queries.
- **Sizes**: 200 English queries, 85 Indonesian queries, 300 photos, 200 products for
  recommendations, 30 searches per mode for speed, 50 per mode (in process) and 30 per
  mode (HTTP) for the latency profile.

| Suite | What | Metric |
|---|---|---|
| `text` | 200 "<colour> <type>" queries (e.g. "white hoodie"), only pairs with at least 10 matching products | share of the top 10 with that type and colour; each query run with and without the reranker |
| `indonesian` | 85 Indonesian pairs from the portfolio's word list (e.g. "hoodie putih") | same, with the reranker |
| `photo` | 300 catalogue photos; one random crop (75 to 90% per side), rotation (5 to 15 degrees, either way) and Gaussian blur (1 to 2 px) per photo | same product first, and in the top 10; reported per condition, never averaged |
| `recommendations` | 200 products, 5 per row | share of recommendations with the same product type; own colourways shown |
| `latency` | 30 searches per mode, modes interleaved | median wall time, in process, including Pinecone |
| `profile` | 50 searches per mode in process, 30 over HTTP | min, mean, median, p90, p95, max per stage |

Limits of the method, to keep in mind when quoting the numbers:

1. Queries follow the "<colour> <type>" pattern, and the catalogue texts contain type and
   colour. The words figure measures that kind of search, not every search.
2. Photo queries are distorted catalogue photos, not shoppers' own photos.
3. "Same product type" approximates the relevance of a recommendation; it does not judge
   whether it is a good recommendation.
4. Bahasa Indonesia has 85 queries, so its interval is wide (about plus or minus 8 points).
5. Speed is measured on one laptop over home internet; the HTTP figures use FastAPI in
   process, without a network socket.

---

## 3. Search with words

### 3.1 English, Pinecone reranker (`eval/results/2026-12-04.md`)

| | Share of the top 10 with the right type and colour |
|---|---|
| Without the reranker | 76.8% (73.5 to 80.2) |
| With the reranker | **89.0%** (87.0 to 90.9) |
| Gain | +12.2 points, paired permutation p < 0.001 |

Every reranked query was checked to be reranked: the suite stops if Pinecone returns a
query in vector order (quota or outage). None did.

### 3.2 Bahasa Indonesia (85 queries)

With the Pinecone reranker: **27.5%** (19.9 to 36.0). With the local reranker: 26.8%
(19.3 to 35.1). BGE-M3 handles words borrowed from English and fails on everyday
Indonesian words:

| Type word | Pinecone | Local | Colour word | Pinecone | Local |
|---|---|---|---|---|---|
| sweter (sweater) | 100.0% | 100.0% | hitam (black) | 100.0% | 100.0% |
| blazer | 98.8% | 98.8% | merah (red) | 98.9% | 97.8% |
| hoodie | 92.2% | 92.2% | putih (white) | 93.8% | 93.8% |
| jaket (jacket) | 88.0% | 89.0% | biru (blue) | 76.0% | 76.0% |
| gaun (dress) | 71.0% | 71.0% | hijau (green) | 58.8% | 53.8% |
| rok (skirt) | 17.0% | 15.0% | krem (beige) | 6.7% | 5.6% |
| kaos (t-shirt) | 12.2% | 12.2% | abu-abu (grey) | 4.0% | 3.0% |
| kemeja (shirt) | 2.0% | 2.0% | cokelat (brown) | 2.0% | 2.0% |
| kupluk (beanie) | 1.7% | 3.3% | kuning (yellow) | 1.4% | 2.9% |
| topi (cap) | 0.0% | 0.0% | merah muda (pink) | 1.1% | 1.1% |

### 3.3 Pinecone vs local reranker (same 200 queries, paired)

| | Pinecone | Local |
|---|---|---|
| With the reranker | 89.0% | 88.1% |
| Reranker gain over vector order | +12.2 | +11.3 |
| Paired difference, local minus Pinecone | | **-0.9 points** (CI -1.5 to -0.3), p = 0.004 |
| Queries with an identical score | | 171 of 200 |

The difference is small but statistically real. The most likely cause (not verified) is
precision: the local model runs in fp16 to fit the 4 GB GPU.

---

## 4. Search with a photo

### 4.1 Result per condition (300 catalogue photos)

Each photo gets one random draw of crop, rotation and blur; the same crop is used alone and
in the combination, so the rows can be compared.

| Photo | Same product first | In the top 10 |
|---|---|---|
| As in the catalogue (no distortion) | **99.0%** (97.7 to 100.0) | 99.7% (99.0 to 100.0) |
| Cropped (75 to 90% of each side kept) | **96.7%** (94.7 to 98.7) | 99.7% (99.0 to 100.0) |
| Rotated (5 to 15 degrees) | **90.0%** (86.3 to 93.3) | 98.0% (96.3 to 99.3) |
| Blurred (Gaussian, 1 to 2 px) | **99.3%** (98.3 to 100.0) | 99.7% (99.0 to 100.0) |
| Cropped + rotated + blurred | **83.7%** (79.3 to 87.7) | 97.0% (95.0 to 98.7) |

The first eval reported only the combined row (83.7%), below the portfolio's 91.7%. That
led to the investigation below; the report now lists every condition separately.

### 4.2 Investigation of the drop (read only, 300 photos)

Script: a one-off profiler with the same seed and photos as the suite.

| Question | Finding |
|---|---|
| Which distortion costs first place? | Rotation: 90.0% first alone, against 96.7% for crop and 99.3% for blur |
| What comes first instead? | Another product of the same type in 11.3% of all photos; a colourway of the same design in only 1.0%. The colourway cap is not the cause |
| Do the stored photo vectors matter? | The 50 candidates of each search were re-encoded locally and re-ranked, simulating an image index rebuilt with today's code: combined condition **89.0%** first (+5.3 points), 98.3% in the top 10 |
| Does query-side rotation help (test-time augmentation)? | Averaging or max-fusing vectors of the photo rotated by up to 12 degrees either way: 40 of 50 first became 41 to 42 of 50. The run was stopped by low system memory after 50 photos; inconclusive, and unlikely to close the gap alone |

Conclusion: no single change was shown to reach 90% on the combined condition. Rebuilding
the image index with the current encoder is the largest measured gain (+5.3 points); it
writes to Pinecone and has not been done.

---

## 5. Recommendations

200 products, 5 recommendations per row, 1 colourway per design, the product's own
colourways excluded with a `$ne product_code` filter.

| Row | Same product type | Own colourways shown |
|---|---|---|
| "Looks like this" (photo vectors, SigLIP 2) | 74.2% (69.7 to 78.6) | 0 |
| "You may also like" (text vectors, BGE-M3) | 87.6% (84.1 to 90.8) | 0 |

The rows for product 0176209033 ("Mr Harrington w/hood") match the portfolio screenshot
product for product.

---

## 6. Speed (median per search)

The suite was run three times; the first two had flaws in the measurement itself.

| Run | Photo | Words | Photo + words | Problem |
|---|---|---|---|---|
| 1. Full eval | 0.37 s | 0.97 s | 0.78 s | Photo + words used a single colour word as its text, so its rerank was cheaper |
| 2. Same words for both | 0.32 s | 0.87 s | 0.77 s | Modes run in blocks: the 30 word searches went first, on a cold connection |
| 3. Same words, modes interleaved in a rotating order | **0.37 s** | **0.77 s** | **0.79 s** | None known |

Run 3 is the one to quote. Photo + words runs both branches in parallel, so it costs about
as much as its slower branch (words). The words median varied from 0.77 to 0.97 s between
runs with network conditions; quote it as "about 0.8 s" or "under 1 s".

---

## 7. Latency profile per stage

Code: `eval/suites/profile.py`. Stages come from the application's own timing log
(`app.core.timing.timed`), collected by `eval/stage_log.py`, so the app is not changed to
be measured. "other" is the rest of a search (validation, ranking, colourway cap); for
photo + words, "parallel overhead" is the time beyond the slower branch and the fusion.
Over HTTP, "api overhead" is the request time minus the search time the API reports
(multipart parsing, upload checks, JPEG decode, JSON). All times in ms.

### 7.1 With the Pinecone reranker

#### Words, in process (n = 50)

| Stage | min | mean | median | p90 | p95 | max | share of mean |
|---|---|---|---|---|---|---|---|
| text.encode | 17 | 33 | 24 | 55 | 59 | 99 | 3% |
| text.query | 266 | 449 | 515 | 526 | 582 | 1659 | 44% |
| text.rerank | 365 | 531 | 499 | 649 | 817 | 940 | 52% |
| other | 0 | 1 | 1 | 1 | 1 | 2 | 0% |
| total | 675 | 1014 | 992 | 1189 | 1216 | 2654 | 100% |

#### Photo, in process (n = 50)

| Stage | min | mean | median | p90 | p95 | max | share of mean |
|---|---|---|---|---|---|---|---|
| image.encode | 41 | 102 | 102 | 153 | 162 | 259 | 25% |
| image.query | 261 | 312 | 268 | 311 | 315 | 1647 | 75% |
| other | 0 | 0 | 0 | 1 | 1 | 1 | 0% |
| total | 311 | 414 | 386 | 453 | 528 | 1809 | 100% |

#### Photo + words, in process (n = 50)

| Stage | min | mean | median | p90 | p95 | max | share of mean |
|---|---|---|---|---|---|---|---|
| text.encode | 34 | 63 | 58 | 74 | 126 | 152 | 6% |
| image.encode | 46 | 95 | 69 | 181 | 192 | 203 | 9% |
| text.query | 268 | 423 | 514 | 561 | 569 | 604 | 41% |
| image.query | 262 | 288 | 274 | 310 | 324 | 514 | 28% |
| text.rerank | 385 | 554 | 500 | 730 | 751 | 1218 | 53% |
| branch.image | 315 | 384 | 369 | 451 | 498 | 668 | 37% |
| branch.text | 744 | 1040 | 1056 | 1224 | 1336 | 1566 | 100% |
| fusion | 0 | 1 | 1 | 1 | 1 | 2 | 0% |
| parallel overhead | 0 | 1 | 1 | 1 | 1 | 2 | 0% |
| total | 746 | 1041 | 1058 | 1225 | 1337 | 1570 | 100% |

Photo decode (JPEG, median file 227 KB): median 10 ms, p90 15 ms, max 43 ms.

#### Words, over HTTP (n = 30)

| Stage | min | mean | median | p90 | p95 | max | share of mean |
|---|---|---|---|---|---|---|---|
| request | 656 | 813 | 796 | 1004 | 1048 | 1057 | 100% |
| api overhead | 5 | 12 | 6 | 12 | 57 | 82 | 1% |

#### Photo, over HTTP (n = 30)

| Stage | min | mean | median | p90 | p95 | max | share of mean |
|---|---|---|---|---|---|---|---|
| request | 335 | 588 | 598 | 675 | 700 | 732 | 100% |
| api overhead | 15 | 24 | 22 | 32 | 39 | 53 | 4% |

#### Photo + words, over HTTP (n = 30)

| Stage | min | mean | median | p90 | p95 | max | share of mean |
|---|---|---|---|---|---|---|---|
| request | 706 | 866 | 822 | 1152 | 1173 | 1314 | 100% |
| api overhead | 15 | 26 | 21 | 36 | 45 | 100 | 3% |

Restored from the first run's report (whole ms). Pinecone's monthly rerank quota (500) ran out during the HTTP part: 16 of its 60 word searches were not reranked and are included in those two HTTP tables; the in-process tables are all reranked.

### 7.2 With the local reranker (after the SigLIP memory fix, section 8.2)

#### Words, in process (n = 50)

| Stage | min | mean | median | p90 | p95 | max | share of mean |
|---|---|---|---|---|---|---|---|
| text.encode | 16 | 22 | 18 | 27 | 30 | 84 | 3% |
| text.query | 262 | 482 | 512 | 591 | 820 | 1421 | 57% |
| text.rerank | 224 | 340 | 318 | 414 | 475 | 698 | 40% |
| other | 0 | 1 | 1 | 1 | 1 | 1 | 0% |
| total | 506 | 844 | 847 | 1019 | 1242 | 2204 | 100% |

#### Photo, in process (n = 50)

| Stage | min | mean | median | p90 | p95 | max | share of mean |
|---|---|---|---|---|---|---|---|
| image.encode | 30 | 39 | 38 | 42 | 54 | 76 | 9% |
| image.query | 264 | 404 | 301 | 553 | 566 | 1697 | 91% |
| other | 0 | 0 | 0 | 1 | 1 | 1 | 0% |
| total | 300 | 444 | 340 | 599 | 608 | 1751 | 100% |

#### Photo + words, in process (n = 50)

| Stage | min | mean | median | p90 | p95 | max | share of mean |
|---|---|---|---|---|---|---|---|
| text.encode | 28 | 38 | 37 | 43 | 47 | 54 | 4% |
| image.encode | 36 | 46 | 45 | 49 | 51 | 107 | 5% |
| text.query | 262 | 465 | 508 | 602 | 752 | 991 | 55% |
| image.query | 265 | 409 | 336 | 568 | 582 | 596 | 48% |
| text.rerank | 228 | 339 | 329 | 418 | 445 | 509 | 40% |
| branch.image | 303 | 456 | 387 | 612 | 626 | 658 | 54% |
| branch.text | 528 | 842 | 876 | 982 | 1148 | 1541 | 100% |
| fusion | 0 | 1 | 1 | 1 | 1 | 1 | 0% |
| parallel overhead | 0 | 1 | 0 | 1 | 1 | 19 | 0% |
| total | 553 | 846 | 877 | 983 | 1149 | 1542 | 100% |

Photo decode (JPEG, median file 227 KB): median 11 ms, p90 14 ms, max 31 ms.

#### Words, over HTTP (n = 30)

| Stage | min | mean | median | p90 | p95 | max | share of mean |
|---|---|---|---|---|---|---|---|
| request | 526 | 670 | 622 | 957 | 1036 | 1040 | 100% |
| api overhead | 4 | 6 | 5 | 6 | 8 | 36 | 1% |

#### Photo, over HTTP (n = 30)

| Stage | min | mean | median | p90 | p95 | max | share of mean |
|---|---|---|---|---|---|---|---|
| request | 320 | 490 | 565 | 582 | 639 | 854 | 100% |
| api overhead | 14 | 21 | 19 | 24 | 39 | 51 | 4% |

#### Photo + words, over HTTP (n = 30)

| Stage | min | mean | median | p90 | p95 | max | share of mean |
|---|---|---|---|---|---|---|---|
| request | 569 | 707 | 658 | 976 | 1050 | 1082 | 100% |
| api overhead | 12 | 19 | 18 | 22 | 29 | 31 | 3% |

### 7.3 Where the time goes

| Stage | Pinecone run, median | Local run, median | Notes |
|---|---|---|---|
| Encode words, BGE-M3 (GPU) | 24 | 18 | 3% of a words search |
| Encode photo, SigLIP 2 (GPU) | 102 | 38 | faster after the text tower was dropped (section 8.2) |
| Text index query (Pinecone) | 515 | 512 | bimodal: ~270 or ~515 ms |
| Image index query (Pinecone) | 268 | 301 | |
| Rerank | 499 (hosted) | **318 (local)** | |
| Words search, total | 992 | 847 | |
| Photo search, total | 386 | 340 | |
| Photo + words, total | 1,058 | 877 | equals the words branch: the branches run in parallel |
| API overhead (HTTP) | 6 to 22 | 5 to 19 | 1 to 4% of a request |
| JPEG decode of an upload | 10 | 11 | median file 227 KB |

1. **Pinecone over the network is the bottleneck**, not the models: 75 to 97% of a search
   is index queries and, with the hosted reranker, reranking. A query never takes less than
   about 260 ms, which looks like the network round trip.
2. **The reranker was the slowest stage of a words search** (mean 531 ms, 52%) when hosted.
   Run locally it is 318 ms and the index query becomes the largest stage.
3. **The text index query is about twice as slow as the image one** (515 vs 268 ms median)
   and splits into two groups (about 270 or 515 ms). Hypothesis, not verified: the text
   query returns larger metadata (full description and text) for its 50 candidates.
4. **Maxima of about 1.65 s** are the first queries on a fresh connection; p90 is far lower.

---

## 8. Local reranker

Added in `0c5ff75` as a second provider (`RERANKER_PROVIDER=local`), because Pinecone's
free plan allows 500 rerank calls a month and that quota ran out during the profile
(section 11).

### 8.1 Smoke test, reranker alone on the GPU

| | Result |
|---|---|
| First load | 1,101 s (model download, about 2.3 GB); cached afterwards |
| GPU memory | 1.06 GB after load, 1.08 GB peak (fp16) |
| 50 candidates, 20 runs | median 227 ms, max 720 ms |
| "white hoodie" against hoodies and trousers in 5 colours | top 3 all white hoodies, score 0.994 |

### 8.2 All three models together: a GPU memory problem, found and fixed

The first full eval with the local reranker was stopped by Claude Code at 100 of 200 text
queries because system RAM ran low. It was running at about 14 s per query.

| | Before the fix | After the fix |
|---|---|---|
| GPU memory allocated, three models | 3.51 GB of 4 GB | **2.46 GB** |
| nvidia-smi, used | 3,747 MiB | 2,817 MiB |
| Local rerank, 50 candidates | 11.6 to 13.4 s | **0.34 to 0.39 s** |
| Words search | 12.4 to 14.1 s | 0.66 to 0.73 s (first search 3.3 s, warm-up) |

Cause: the image encoder loaded the whole SigLIP 2 model in fp32, including its text tower
(256k-token vocabulary, about 1 GB) that photo encoding never runs. The GPU was full,
Windows spilled into shared system memory, and everything slowed down and used RAM.

Fix (`70c73b7`): drop the text tower at load. SigLIP 2 on the GPU went from 1.41 GB to
0.36 GB. The photo vectors are bit-identical to the full model's (8 catalogue photos on
CUDA: max difference 0, minimum cosine 1.000000).

### 8.3 Quality and speed

See sections 3.3 and 7.2: 88.1% vs 89.0% on words (-0.9 points, p = 0.004, identical on
171 of 200 queries); rerank 318 vs 499 ms median.

### 8.4 Is bge-reranker-v2-m3 the best local reranker? (partial comparison)

Code: `eval/rerankers.py`; full tables in `eval/results/rerankers/REPORT.md`. The 50
BGE-M3 candidates of each of the 200 English and 85 Indonesian queries were retrieved once
and cached; each reranker then reorders the same candidates and the result goes through the
application's own `SearchService` (colourway cap, top 10). The harness reproduces the main
eval query for query (76.85% without a reranker, 88.1% with bge-reranker-v2-m3).

Selection rule, fixed before any run: open cross-encoders that load with plain
`transformers` (sequence classification, no `trust_remote_code`) and fit a 4 GB GPU in
fp16. Every model that was run is listed below.

| Reranker | Size | English | vs v2-m3 fp16 | Indonesian | vs v2-m3 fp16 | Rerank 50 texts, median / p90 / max (ms) | GPU peak |
|---|---|---|---|---|---|---|---|
| none (vector order) | | 76.9% | -11.2, p < 0.001 | 19.6% | -7.2, p < 0.001 | | |
| ms-marco-MiniLM-L-6-v2 (English) | 23M | 90.9% | **+2.7**, p = 0.001 | 16.0% | **-10.8**, p < 0.001 | 37 / 49 / 140 | 0.07 GB |
| ms-marco-MiniLM-L-12-v2 (English) | 33M | **91.2%** | **+3.0**, p < 0.001 | 16.6% | **-10.2**, p < 0.001 | 58 / 73 / 239 | 0.09 GB |
| bge-reranker-v2-m3, fp16 (in use) | 568M | 88.1% | reference | 26.8% | reference | 351 / 456 / 556 | 1.13 GB |
| bge-reranker-v2-m3, fp32 | 568M | 88.1% | 0.0 (identical per query) | 26.8% | 0.0 | 1,204 / 1,618 / 2,043 | 2.25 GB |
| bge-reranker-v2-m3, Pinecone-hosted | 568M | 89.0% | +0.9, p = 0.005 | 27.5%¹ | | ~500 (section 7) | |

Points are paired differences over the same queries (95% intervals in the report).
¹ Not stored per query, so not paired.

What this shows:

1. For English "<colour> <type>" queries the two MiniLM models are better than
   bge-reranker-v2-m3, by about 3 points, and far lighter.
2. For Indonesian queries they are worse than no reranker at all: they were trained on
   English only. bge-reranker-v2-m3 is the only multilingual model tested.
3. fp32 gives exactly the same ranking as fp16, so precision does not explain the
   0.9-point gap to Pinecone's hosted copy; its cause is unknown.
4. Caveat: the queries are short keyword pairs, which suits MiniLM's MS MARCO training;
   the advantage may not hold for descriptive queries.

Selected but not run: `mixedbread-ai/mxbai-rerank-base-v1`, `mxbai-rerank-large-v1`,
`BAAI/bge-reranker-base`, `bge-reranker-large`. Their download was stopped by low system
memory, and the comparison was then closed as sufficient. Excluded by the rule:
`jina-reranker-v2-base-multilingual` and `gte-multilingual-reranker-base` (need
`trust_remote_code`), bge-reranker-v2-gemma and -minicpm (2B+ parameters), Qwen3-Reranker
and mxbai-rerank-v2 (LLM rerankers that need a different scoring method).

---

## 9. Vector parity with the stored indexes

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
that cannot be recovered. Section 4.2 measures what this costs: about 5 points of "first"
on distorted photos.

---

## 10. Software checks

| Check | Command | Result (latest) |
|---|---|---|
| Python unit tests | `uv run pytest` | 227 passed (fakes for models and Pinecone) |
| Web app tests | `node --test tests/web/` | 31 passed |
| Lint and docstrings | `uv run ruff check .` | clean |
| Integration parity | `uv run pytest -m integration` | 4 passed (section 9) |
| Full server, before the portfolio rebuild | uvicorn on the GPU, every endpoint called | all working, searches 1 to 2 s |
| Web app layout | light server (real indexes, stub encoders), headless Chrome screenshots | home, Women and product pages match the portfolio; 4 layout defects found and fixed |
| Docker CPU image | build and run | builds (1.76 GB), connects to Pinecone; stopped before the models finished loading (RAM). GPU image not tested, by request |

---

## 11. Incidents and corrections

| What happened | Effect | Correction |
|---|---|---|
| Speed runs 1 and 2 were biased (section 6) | words looked slower than photo + words | same words for both modes, modes interleaved (`e0c4f45`) |
| `--only <suite>` replaced the whole day's results file | other suites' results were lost from the file | partial runs now merge into the same day's file (`7ec60b9`) |
| Pinecone's monthly rerank quota (500 calls for `bge-reranker-v2-m3`) ran out during the first profile run | the last 16 word searches of its HTTP part were not reranked; they remain in the two HTTP tables of section 7.1, as the report notes. All in-process tables are fully reranked. Hosted reranking is unavailable until the quota resets on 1 January; the app falls back to vector order and says so | the profile and latency suites now leave out or refuse un-reranked searches; the local reranker was added |
| A second profile run hit the empty quota and saved nothing usable | the results file lost the first run's profile | the profile was restored from the first run's report (whole ms) |
| Rotation test-time augmentation run stopped by low system memory | 50 of 300 photos only | reported as inconclusive (section 4.2) |
| First local-reranker eval stopped by low system memory | no results | cause found and fixed (section 8.2), then run to completion |
| Download of the remaining benchmark rerankers stopped by low system memory | 4 of 7 selected models not run | listed as not run (section 8.4); the comparison was closed there |
| Earlier guess that fp16 caused the -0.9 points to Pinecone | wrong | fp32 measured: identical ranking (section 8.4) |
| Early look (8 queries) said Indonesian colours were mostly right | wrong: the sample had only black and white | the full v2 study measured each word isolated (section 14.2) |
| The 100-query first look at SigLIP 2 as retriever overstated English (67.6% vs 61.7% on all of part A) | the first 100 queries are not a random draw: they follow the alphabetical order of product types | not kept; only the full run is reported (section 14.7) |
| Pinecone's monthly read egress limit (1 GB) used up during the v2 timing run | 450 of the planned 1,000 timing items measured; reads (and so the app's search) refused until the limit resets | the timing set of dataset v2 was cut to those 450 items (section 14.6); not continued |

No committed quality figure was affected by the quota: the text and Indonesian suites stop
on any un-reranked query, and the logs of the full, photo and latency runs show no rerank
failure.

---

## 12. Not tested yet

- A real search through the rebuilt web app in a browser (words, photo, photo + words, the
  balance slider and Rerank box, the "Best match" badge). Its parts are covered by unit
  tests, the eval and screenshots, but not the whole path.
- The full server on the latest code over HTTP on a socket.
- The Docker container until it serves a search, and the GPU image.
- Shoppers' own photos (street or phone photos), as opposed to catalogue photos.
- Rebuilding the image index with the current encoder (needs a write to Pinecone).
- Rerankers on descriptive, non-keyword queries.
- BGE-M3 and SigLIP 2 candidates merged before one reranker (both lists are cached).
- The local index against Pinecone's results, query by query (section 14.8).
- A translate-first step with a dictionary built independently of the test set (E6 is an
  upper bound only).

---

## 13. How to reproduce

```bash
uv run python -m eval                                  # every suite, Pinecone reranker
uv run python -m eval --only text,photo --limit 5      # a quick smoke run
RERANKER_PROVIDER=local uv run python -m eval --only text,indonesian,profile \
    --out eval/results/local-reranker                  # local reranker, no quota used
uv run pytest -m integration tests/integration/test_parity.py -s
```

With the Pinecone reranker, a full run makes about 360 rerank calls against the monthly
quota of 500. Results are written to `eval/results/<date>.{md,json}` after each suite.

Dataset v2 (resumable; each step runs in pieces under 10 minutes):

```bash
python -m eval.dataset summary                               # the frozen dataset
python -m eval.language_study candidates                     # BGE-M3 candidates (Pinecone)
python -m eval.language_study run <model|none>               # then: report
python -m eval.siglip_text build                             # SigLIP 2 text index (local)
python -m eval.language_study --retriever siglip2_text candidates   # then run / report
python -m eval.v2_suites photo | recommendations | timing | report
VECTOR_INDEX_PROVIDER=local python -m devtools.build_index   # the local indexes
```

Model cache (C:) on 2026-12-05: BGE-M3, SigLIP 2 and bge-reranker-v2-m3; the comparison
rerankers were removed after their runs and download again when needed.

Commits behind these results: `1587de2` (eval suites), `7ec60b9` (photo per condition),
`e0c4f45` (fair speed comparison), `76d0278` (latency profile), `0c5ff75` (local
reranker), `70c73b7` (SigLIP memory fix), `6c92413` (local-reranker results), `46ed70b` (reranker
comparison); dataset v2: `7af1ae0` (multilingual study), `2ed6c52` and `40b3372`
(photo, recommendations, timing), `4d6699c` (local index, SigLIP 2 retriever).

---

## 14. Standard dataset v2

Dataset: `eval/dataset/v2.json` (seed 2026, content `4a30b4c4cc0b`), built by
`eval/dataset/build.py` from the vocabulary in `eval/dataset/taxonomy.py`, frozen before
any run and read by every v2 test. The one change since: the timing set was cut from
1,000 to the 450 items measured (section 14.6); queries, photos and recommendations are
unchanged (the earlier content hash was `2558ba581e5d`). Raw results and full reports:
`eval/results/v2/language/REPORT.md` (sections 14.1 to 14.3) and
`eval/results/v2/REPORT.md` (sections 14.4 to 14.6). Measured 2026-12-04 and 2026-12-05.
The figures here replace the earlier samples where they differ: same app, larger and
fixed test sets, the same queries in English and Indonesian.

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

### 14.1 Words in English and Indonesian, six rerankers (962 queries)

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

### 14.2 Why Indonesian drops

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

### 14.3 Tokenizers (E5)

All multilingual models and BGE-M3 share one SentencePiece vocabulary (about 2 pieces per
word in both languages, no unknown tokens); the English MiniLMs need 1.7 pieces per
English word and 2.9 per Indonesian word. Splitting alone does not explain the drop: the
multilingual models read the words whole and still fail on the native words.

### 14.4 Search with a photo (1,300 photos, each condition separately)

| Photo | Exact product first | Exact in top 10 | Same design first | Same category first |
|---|---|---|---|---|
| As in the catalogue | 99.8% | 100.0% | 99.9% | 100.0% |
| Cropped (75-90% per side) | 96.5% | 99.8% | 96.8% | 99.5% |
| Rotated (5-15 degrees) | 90.8% | 98.5% | 91.3% | 98.8% |
| Blurred (1-2 px) | 99.8% | 100.0% | 99.8% | 100.0% |
| Cropped + rotated + blurred | 86.4% (84.5 to 88.2) | 97.4% | 87.1% | 97.4% |

The earlier 300-photo sample (section 4) had 83.7% for the combined condition; on
1,300 photos it is 86.4%, inside the earlier interval. It is the only figure below 90%.

### 14.5 Recommendations (1,000 products, 5 per row)

| Row | Same exact type | Same category | Own colourways shown | Rows short of 5 |
|---|---|---|---|---|
| Looks like this (photo vectors) | 75.3% (73.3 to 77.2) | 81.8% | 0 | 0 |
| You may also like (text vectors) | 87.7% (86.3 to 89.1) | 91.8% | 0 | 2 |

### 14.6 Timing (450 items)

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

### 14.7 SigLIP 2's text tower in place of BGE-M3 (962 queries)

The question: SigLIP 2 already maps texts and images into one space, so why does the
app need a second embedding model for words? Tested on the text side only: the 29,683
catalogue texts and every query embedded by SigLIP 2's text tower (64 tokens, lower
case, the texts cut after 64 tokens: name, type, audience and colour stay) into a local
index (section 14.8), then the same study as 14.1. Code: `eval/siglip_text.py`,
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
  Indonesian. Not yet tested: both candidate lists merged before the reranker (section 12).

### 14.8 Local vector index

`app/tools/vector_index/local.py`: the same `BaseVectorIndex` contract as Pinecone,
exact cosine search in memory, stored as files under `data/local_index/` (not
committed), built with the app's own indexing pipeline (`VECTOR_INDEX_PROVIDER=local
uv run python -m devtools.build_index`). It holds the same 29,683 products. It made
section 14.7 possible while Pinecone refused reads, and lets the app run without
Pinecone. It writes nothing to Pinecone.

State on 2026-12-05: BGE-M3 text index (29,683, 138 MB) and SigLIP 2 text index (29,683,
108 MB), both complete; section 14.7 uses only the SigLIP 2 text index. Not yet compared with Pinecone's results query by query; Pinecone
searches approximately, the local index exactly, so small differences are expected.
Timing figures from the local index would not represent the app (no network) and are
not used.

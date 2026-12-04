# Vale Mart: evaluation log

Every evaluation, check and profile run on the rebuilt Vale Mart (branch
`refactor/argos-structure`), in one place, in the order it was done. All figures were
measured on 2026-12-04 unless stated otherwise. Sections 1 to 13 use the first,
smaller samples; section 14 repeats the tests on the frozen dataset v2.

- Machine: laptop with an Intel Tiger Lake CPU (family 6 model 140), 16 GB RAM, NVIDIA GeForce
  RTX 3050 Laptop GPU (4 GB), home internet to Pinecone's cloud.
- Models: SigLIP 2 `google/siglip2-base-patch16-256` (photos, 768-dim), BGE-M3 (words,
  1024-dim, CLS pooling, fp16), reranker `bge-reranker-v2-m3` (Pinecone-hosted, or the
  same model `BAAI/bge-reranker-v2-m3` run locally in fp16).
- Indexes: Pinecone `fashion-image-768` and `fashion-text-1024`, namespace
  "Fashion Product", 29,683 H&M products. Read only: no evaluation writes to them.
- Raw results: `eval/results/2026-12-04.{md,json}` (Pinecone reranker) and
  `eval/results/local-reranker/2026-12-04.{md,json}` (local reranker).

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
14. [Test plan v2: standard dataset v2](#14-test-plan-v2-standard-dataset-v2)

---

## 1. Summary

| Metric | Portfolio (old) | Now, Pinecone reranker | Now, local reranker |
|---|---|---|---|
| Words, top 10 with right type and colour, no reranker | 73.5% | 76.8% (73.5 to 80.2) | 76.8% |
| Words, same, with the reranker | 84.5% | **89.0%** (87.0 to 90.9) | 88.1% (86.0 to 90.1) |
| Reranker gain | | +12.2 points, p < 0.001 | +11.3 points, p < 0.001 |
| Bahasa Indonesia, with the reranker | 27.4% | 27.5% (19.9 to 36.0) | 26.8% (19.3 to 35.1) |
| Photo, same product first: catalogue photo | | **99.0%** | (no reranker in photo search) |
| Photo, first: cropped / rotated / blurred | | 96.7% / 90.0% / 99.3% | |
| Photo, first: cropped + rotated + blurred | 91.7%¹ | 83.7% (79.3 to 87.7) | |
| Photo, in the top 10 (worst condition) | 99.0%¹ | 97.0% | |
| "Looks like this", same product type | 78.1% | 74.2% (69.7 to 78.6) | |
| "You may also like", same product type | 88.8% | 87.6% (84.1 to 90.8) | |
| Own colourways shown in recommendations | | 0 | |
| Median search, photo / words / photo + words | | 0.37 / 0.77 / 0.79 s | 0.34 / 0.85 / 0.88 s² |

Brackets: 95% confidence interval. ¹ The portfolio's distortion settings are unknown, so
its photo figures are not directly comparable. ² From the latency profile (section 7),
in process.

Main findings:

- The reranker is the largest quality gain for words (+12 points) and the largest single
  stage of a words search.
- Photo search is near perfect on clean, cropped or blurred photos. Rotation is what costs
  first place; the combined distortion drops to 83.7%, though the product stays in the top
  10 for 97%.
- The bottleneck in time is Pinecone over the network (index queries ~300 to 500 ms, the
  hosted reranker ~500 ms), not the models on the GPU (20 to 100 ms).
- The local reranker is as good to within 0.9 points, faster (318 vs 499 ms) and has no
  monthly quota.
- `bge-reranker-v2-m3` is not the best reranker for every query: two small English
  MiniLM cross-encoders score about 3 points higher on English queries and are 6 times
  faster, but about 10 points lower on Indonesian ones (section 8.4).
- On dataset v2 (section 14), Indonesian loses 45 to 73 points with every reranker. The
  vector search already misses the right products for 27% of Indonesian queries, an
  English reranker makes it worse, and the small multilingual rerankers do not help.
  Translating the query to English first restores English-level scores.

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
| Pinecone's monthly read egress limit (1 GB) used up during the v2 timing run | 450 of 1,000 timing items; reads (and so the app's search) refused until the limit resets | reported as partial (section 14.6), not continued |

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
- The remaining 550 items of the v2 timing set (section 14.6).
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

Note: all Hugging Face models were removed from the local cache after the benchmark (to
free disk space); the first start of the app or the eval downloads them again (about 8.5
GB: BGE-M3, SigLIP 2, bge-reranker-v2-m3).

Commits behind these results: `1587de2` (eval suites), `7ec60b9` (photo per condition),
`e0c4f45` (fair speed comparison), `76d0278` (latency profile), `0c5ff75` (local
reranker), `70c73b7` (SigLIP memory fix), `6c92413` (local-reranker results), `46ed70b` (reranker
comparison).

---

## 14. Test plan v2: standard dataset v2

Plan: `eval/TEST_PLAN.md`. Dataset: `eval/dataset/v2.json` (seed 2026, content
`2558ba581e5d`), frozen before any run and read by every v2 test. Raw results and full
reports: `eval/results/v2/language/REPORT.md` (sections 14.1 to 14.3) and
`eval/results/v2/REPORT.md` (sections 14.4 to 14.6). Measured 2026-12-04 and 2026-12-05.
The figures here replace the earlier samples where they differ: same app, larger and
fixed test sets, the same queries in English and Indonesian.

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
  nothing (hoodie, jumpsuit, sweter, jaket, blazer: 0 to -5 points); native words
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

### 14.6 Timing (partial: 450 of 1,000 items)

The timing run stopped after 9 of 20 chunks: Pinecone refused all reads with
`RESOURCE_EXHAUSTED`, the plan's monthly read egress limit (1 GB) being used up. It was
not continued; the figures below are the first 450 items of the frozen set, every mode
on the same items, interleaved. Local reranker (the hosted rerank quota was already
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
Pinecone queries and the reranker make up over 90% of a search; the models on the GPU
under 10%. In photo + words the branches run in parallel, so stage shares add up to more
than 100%.

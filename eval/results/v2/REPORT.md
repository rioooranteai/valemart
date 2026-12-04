# Test plan v2, section 6: photo, recommendations, timing

Dataset v2, content `2558ba581e5d`. Brackets: 95% bootstrap interval.

## Search with a photo (1300 photos, each condition separately)

Three levels: the **exact product**; the **same design** (another colourway counts); the **same category** (31 categories, `eval/dataset/taxonomy.py`).

| Photo | Exact: first | Exact: top 10 | Design: first | Design: top 10 | Category: first | Category: top 10 |
|---|---|---|---|---|---|---|
| As in the catalogue | 99.8% (99.6 to 100.0) | 100.0% (100.0 to 100.0) | 99.9% (99.8 to 100.0) | 100.0% (100.0 to 100.0) | 100.0% (100.0 to 100.0) | 100.0% (100.0 to 100.0) |
| Cropped (75-90% per side) | 96.5% (95.5 to 97.5) | 99.8% (99.6 to 100.0) | 96.8% (95.8 to 97.7) | 99.9% (99.8 to 100.0) | 99.5% (99.2 to 99.8) | 100.0% (100.0 to 100.0) |
| Rotated (5-15 degrees) | 90.8% (89.2 to 92.3) | 98.5% (97.8 to 99.2) | 91.3% (89.8 to 92.8) | 98.8% (98.2 to 99.4) | 98.8% (98.2 to 99.4) | 100.0% (100.0 to 100.0) |
| Blurred (1-2 px) | 99.8% (99.5 to 100.0) | 100.0% (100.0 to 100.0) | 99.8% (99.6 to 100.0) | 100.0% (100.0 to 100.0) | 100.0% (100.0 to 100.0) | 100.0% (100.0 to 100.0) |
| Cropped + rotated + blurred | 86.4% (84.5 to 88.2) | 97.4% (96.5 to 98.2) | 87.1% (85.2 to 88.8) | 97.9% (97.1 to 98.7) | 97.4% (96.5 to 98.2) | 100.0% (100.0 to 100.0) |

## Recommendations (1000 products, 5 per row)

| Row | Same exact type | Same category | Own colourways shown | Rows with fewer than 5 |
|---|---|---|---|---|
| Looks like this (photo vectors) | 75.3% (73.3 to 77.2) | 81.8% (80.0 to 83.4) | 0 | 0 |
| You may also like (text vectors) | 87.7% (86.3 to 89.1) | 91.8% (90.6 to 92.9) | 0 | 2 |

## Timing (450 items, every mode on the same items, modes interleaved)

In process, ms. Un-reranked word searches: 0 (must be 0). Reranker: local BAAI/bge-reranker-v2-m3 (fp16, GPU); the Pinecone rerank quota was used up. **Partial: 450 of 1000 items** (the first 9 chunks of the frozen timing set). The run stopped when Pinecone refused reads (monthly egress limit of the plan) and was not continued.

### Words, English

| Stage | min | mean | median | p90 | p95 | p99 | max | share of mean |
|---|---|---|---|---|---|---|---|---|
| text.encode | 16 | 21 | 19 | 27 | 29 | 46 | 78 | 3% |
| text.query | 256 | 330 | 274 | 499 | 507 | 1423 | 3080 | 47% |
| text.rerank | 236 | 354 | 338 | 439 | 490 | 783 | 823 | 50% |
| total | 527 | 706 | 645 | 848 | 936 | 2244 | 3944 | 100% |

### Words, Indonesian

| Stage | min | mean | median | p90 | p95 | p99 | max | share of mean |
|---|---|---|---|---|---|---|---|---|
| text.encode | 16 | 20 | 19 | 24 | 27 | 32 | 42 | 3% |
| text.query | 257 | 300 | 274 | 495 | 504 | 514 | 587 | 44% |
| text.rerank | 238 | 359 | 355 | 435 | 462 | 526 | 546 | 53% |
| total | 522 | 680 | 657 | 837 | 900 | 973 | 1058 | 100% |

### Photo

| Stage | min | mean | median | p90 | p95 | p99 | max | share of mean |
|---|---|---|---|---|---|---|---|---|
| image.encode | 30 | 40 | 38 | 44 | 49 | 72 | 106 | 10% |
| image.query | 257 | 367 | 276 | 514 | 519 | 1535 | 1856 | 90% |
| total | 290 | 407 | 317 | 554 | 564 | 1586 | 1906 | 100% |

### Photo + words, English

| Stage | min | mean | median | p90 | p95 | p99 | max | share of mean |
|---|---|---|---|---|---|---|---|---|
| text.encode | 25 | 38 | 38 | 43 | 45 | 55 | 75 | 5% |
| image.encode | 34 | 46 | 45 | 49 | 52 | 90 | 111 | 7% |
| text.query | 257 | 301 | 275 | 495 | 505 | 511 | 747 | 43% |
| image.query | 255 | 339 | 275 | 512 | 516 | 578 | 1072 | 49% |
| text.rerank | 220 | 349 | 339 | 433 | 475 | 517 | 536 | 51% |
| branch.image | 289 | 385 | 322 | 557 | 564 | 629 | 1115 | 56% |
| branch.text | 531 | 688 | 664 | 833 | 904 | 1032 | 1194 | 100% |
| fusion | 0 | 1 | 1 | 1 | 1 | 1 | 2 | 0% |
| total | 533 | 692 | 666 | 836 | 906 | 1064 | 1196 | 100% |

### Photo + words, Indonesian

| Stage | min | mean | median | p90 | p95 | p99 | max | share of mean |
|---|---|---|---|---|---|---|---|---|
| text.encode | 25 | 38 | 38 | 42 | 44 | 51 | 57 | 5% |
| image.encode | 35 | 46 | 45 | 49 | 51 | 69 | 135 | 7% |
| text.query | 257 | 301 | 275 | 496 | 505 | 513 | 799 | 43% |
| image.query | 255 | 338 | 276 | 510 | 515 | 550 | 851 | 48% |
| text.rerank | 242 | 358 | 356 | 435 | 454 | 515 | 552 | 51% |
| branch.image | 294 | 384 | 322 | 556 | 562 | 596 | 898 | 55% |
| branch.text | 548 | 697 | 679 | 842 | 921 | 1029 | 1256 | 100% |
| fusion | 0 | 1 | 1 | 1 | 1 | 1 | 2 | 0% |
| total | 549 | 699 | 680 | 848 | 923 | 1030 | 1257 | 100% |

Photo decode (JPEG, median file 248 KB): min 4, mean 12, median 11, p90 15, p95 17, p99 28, max 115 ms.

### Over HTTP (FastAPI in process, no socket)

| Mode | request median | request p90 | request p95 | request p99 | request max | API overhead median |
|---|---|---|---|---|---|---|
| Words, English | 650 | 823 | 891 | 979 | 1264 | 5 |
| Words, Indonesian | 662 | 841 | 896 | 993 | 1207 | 5 |
| Photo | 337 | 571 | 576 | 630 | 1063 | 19 |
| Photo + words, English | 679 | 855 | 920 | 998 | 1162 | 18 |
| Photo + words, Indonesian | 702 | 874 | 942 | 1104 | 2266 | 18 |

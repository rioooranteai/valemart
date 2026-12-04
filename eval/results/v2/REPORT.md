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

Timing: 450 of 1000 items done.

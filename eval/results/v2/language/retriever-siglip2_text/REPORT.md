# Multilingual study (test plan v2, dataset v2)

Dataset v2, content `4a30b4c4cc0b`; 962 queries (A 367 type+colour, B 595 with department), each in English and Indonesian (the same queries translated). Candidates: SigLIP 2 text tower + local index, 50 per text, retrieved once. Every reranker reorders the same candidates; the application's own colourway cap and top 10 follow.

Scores: share of the top 10 that match. **Strict**: exact product type, colour (and department in part B). **Category**: the type's category (31 categories, `eval/dataset/taxonomy.py`), colour (and department). Brackets: 95% bootstrap interval; gaps are paired over the same queries, with a sign-flip permutation p-value.

Not complete or not run: `cross-encoder/ms-marco-MiniLM-L-12-v2`, `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`, `unicamp-dl/mMiniLM-L6-v2-mmarco-v2`

## Part A: type + colour (367 queries)

### Strict

| Reranker | English | Indonesian | Indonesian minus English |
|---|---|---|---|
| none | 61.7% (58.8 to 64.6) | 48.6% (45.7 to 51.5) | -13.2 (-15.3 to -11.1), p < 0.001 |
| cross-encoder/ms-marco-MiniLM-L-6-v2 | 84.1% (81.7 to 86.3) | 38.2% (35.3 to 41.3) | -45.8 (-48.9 to -42.8), p < 0.001 |
| BAAI/bge-reranker-v2-m3 | 83.5% (81.1 to 85.8) | 52.0% (48.7 to 55.5) | -31.4 (-34.4 to -28.4), p < 0.001 |

### Category

| Reranker | English | Indonesian | Indonesian minus English |
|---|---|---|---|
| none | 69.8% (67.1 to 72.5) | 56.9% (53.9 to 59.9) | -12.9 (-15.3 to -10.6), p < 0.001 |
| cross-encoder/ms-marco-MiniLM-L-6-v2 | 88.2% (86.0 to 90.2) | 45.9% (42.8 to 49.1) | -42.3 (-45.4 to -39.2), p < 0.001 |
| BAAI/bge-reranker-v2-m3 | 87.5% (85.3 to 89.5) | 59.1% (55.7 to 62.6) | -28.3 (-31.5 to -25.2), p < 0.001 |

## Part B: type + colour + department (595 queries)

### Strict

| Reranker | English | Indonesian | Indonesian minus English |
|---|---|---|---|
| none | 40.8% (38.8 to 42.9) | 39.3% (37.2 to 41.4) | -1.5 (-2.7 to -0.4), p = 0.009 |
| cross-encoder/ms-marco-MiniLM-L-6-v2 | 69.8% (67.2 to 72.3) | 29.2% (27.2 to 31.2) | -40.6 (-43.0 to -38.2), p < 0.001 |
| BAAI/bge-reranker-v2-m3 | 70.7% (68.3 to 73.0) | 50.4% (47.8 to 53.1) | -20.2 (-22.4 to -18.1), p < 0.001 |

### Category

| Reranker | English | Indonesian | Indonesian minus English |
|---|---|---|---|
| none | 44.8% (42.7 to 46.9) | 43.8% (41.6 to 46.0) | -1.0 (-2.3 to +0.3), p = 0.137 |
| cross-encoder/ms-marco-MiniLM-L-6-v2 | 73.6% (71.1 to 76.1) | 33.0% (30.9 to 35.1) | -40.6 (-43.1 to -38.1), p < 0.001 |
| BAAI/bge-reranker-v2-m3 | 74.3% (72.0 to 76.6) | 54.7% (52.1 to 57.4) | -19.6 (-21.8 to -17.5), p < 0.001 |

## E1. Are the right products among the 50 candidates?

Share of queries with at least one matching product among the candidates, and the mean number of matching products among them (the reranker cannot do better than what is there).

| Part | Score | English: any / mean count | Indonesian: any / mean count |
|---|---|---|---|
| A | strict | 100.0% / 18.4 | 98.9% / 14.5 |
| A | category | 100.0% / 22.7 | 98.9% / 18.4 |
| B | strict | 98.5% / 11.4 | 98.3% / 11.2 |
| B | category | 99.2% / 13.3 | 98.7% / 13.4 |

## E2. Swap: whose fault, the candidates or the reranker? (part A + B, strict)

| Reranker | EN query, EN candidates | EN query, **ID candidates** | ID query, **EN candidates** | ID query, ID candidates |
|---|---|---|---|---|
| cross-encoder/ms-marco-MiniLM-L-6-v2 | 75.3% | 73.0% | 34.6% | 32.7% |
| BAAI/bge-reranker-v2-m3 | 75.6% | 73.5% | 53.9% | 51.0% |

Reading: moving from EN to ID **candidates** with the English query isolates the loss of the vector search; moving from EN to ID **query** on English candidates isolates the loss of the reranker.

## E3. Word ablation, and E6. translate first (part A, strict and category)

| Reranker | Score | EN "black sandals" | EN words, ID order "sandals black" (E6) | ID type + EN colour "sandal black" | EN type + ID colour "sandals hitam" | ID "sandal hitam" |
|---|---|---|---|---|---|---|
| none | strict | 61.7% | 59.1% | 50.8% | 47.6% | 48.6% |
| none | category | 69.8% | 66.3% | 59.4% | 53.9% | 56.9% |
| cross-encoder/ms-marco-MiniLM-L-6-v2 | strict | 84.1% | 83.4% | 54.9% | 46.4% | 38.2% |
| cross-encoder/ms-marco-MiniLM-L-6-v2 | category | 88.2% | 87.3% | 64.0% | 48.7% | 45.9% |
| BAAI/bge-reranker-v2-m3 | strict | 83.5% | 82.9% | 64.9% | 58.7% | 52.0% |
| BAAI/bge-reranker-v2-m3 | category | 87.5% | 87.1% | 74.4% | 62.1% | 59.1% |

## E4. Per word (part A, strict), each word isolated

A type word is measured on "sandal black" (Indonesian type, English colour) against "black sandals"; a colour word on "sandals hitam" (English type, Indonesian colour). The other word stays English, so each gap belongs to one word only.

### none

Type words, mean Indonesian minus English by group: similar to English -5.8 (n = 124); not similar -13.5 (n = 243); compound -9.1 (n = 135); ambiguous -24.2 (n = 38)
Colour words, mean Indonesian minus English by group: similar to English -6.9 (n = 39); not similar -14.9 (n = 328); compound -6.4 (n = 36); ambiguous -17.7 (n = 94)

| Indonesian type word | English | queries | "black sandals" | "sandal black" | gap |
|---|---|---|---|---|---|
| bando | headband | 3 | 56.7% | 10.0% | -46.7 |
| tas | bag | 11 | 57.3% | 20.9% | -36.4 |
| rok | skirt | 14 | 80.0% | 44.3% | -35.7 |
| kaos | t-shirt | 13 | 90.0% | 58.5% | -31.5 |
| sandal rumah | slippers | 2 | 30.0% | 0.0% | -30.0 |
| gaun | dress | 14 | 77.9% | 51.4% | -26.4 |
| topi | cap | 3 | 43.3% | 20.0% | -23.3 |
| kaos polo | polo shirt | 7 | 50.0% | 27.1% | -22.9 |
| gaun tidur | nightgown | 4 | 80.0% | 57.5% | -22.5 |
| dompet | wallet | 1 | 80.0% | 60.0% | -20.0 |
| sandal hak | heeled sandals | 3 | 36.7% | 16.7% | -20.0 |
| rompi | puffer vest | 2 | 25.0% | 5.0% | -20.0 |
| blus | blouse | 13 | 68.5% | 48.5% | -20.0 |
| celana panjang | trousers | 14 | 77.1% | 57.9% | -19.3 |
| sepatu bot | boots | 9 | 64.4% | 45.6% | -18.9 |
| blazer | blazer | 8 | 88.8% | 70.0% | -18.8 |
| syal | scarf | 8 | 82.5% | 66.2% | -16.2 |
| kacamata gelap | sunglasses | 5 | 84.0% | 68.0% | -16.0 |
| sepatu kets | sneakers | 9 | 67.8% | 53.3% | -14.4 |
| sandal | sandals | 9 | 51.1% | 36.7% | -14.4 |
| atasan bikini | bikini top | 10 | 68.0% | 55.0% | -13.0 |
| piyama | pyjamas | 7 | 58.6% | 45.7% | -12.9 |
| baju renang | swimsuit | 7 | 58.6% | 48.6% | -10.0 |
| sepatu flat | flat shoes | 2 | 20.0% | 10.0% | -10.0 |
| anting | earrings | 6 | 63.3% | 53.3% | -10.0 |
| celana bikini | bikini bottoms | 10 | 76.0% | 68.0% | -8.0 |
| atasan | top | 14 | 27.9% | 20.0% | -7.9 |
| legging | leggings | 9 | 52.2% | 44.4% | -7.8 |
| sepatu balet | ballet flats | 4 | 57.5% | 50.0% | -7.5 |
| jaket | jacket | 14 | 42.1% | 37.1% | -5.0 |
| sweter | sweater | 14 | 80.0% | 76.4% | -3.6 |
| dasi | tie | 3 | 50.0% | 46.7% | -3.3 |
| celana pendek | shorts | 12 | 71.7% | 68.3% | -3.3 |
| bodysuit | bodysuit | 6 | 73.3% | 71.7% | -1.7 |
| kardigan | cardigan | 11 | 70.0% | 69.1% | -0.9 |
| celana outdoor | outdoor trousers | 1 | 30.0% | 30.0% | +0.0 |
| gelang | bracelet | 3 | 66.7% | 66.7% | +0.0 |
| ikat pinggang | belt | 3 | 73.3% | 73.3% | +0.0 |
| ikat rambut | hair tie | 2 | 50.0% | 50.0% | +0.0 |
| jumpsuit | jumpsuit | 5 | 60.0% | 60.0% | +0.0 |
| kalung | necklace | 3 | 53.3% | 53.3% | +0.0 |
| overall | dungarees | 2 | 15.0% | 15.0% | +0.0 |
| sarung pantai | sarong | 1 | 30.0% | 30.0% | +0.0 |
| sarung tangan | gloves | 1 | 100.0% | 100.0% | +0.0 |
| set bikini | bikini set | 1 | 0.0% | 0.0% | +0.0 |
| kupluk | beanie | 6 | 91.7% | 93.3% | +1.7 |
| tank top | tank top | 13 | 76.9% | 79.2% | +2.3 |
| mantel | coat | 4 | 45.0% | 47.5% | +2.5 |
| sepatu hak tinggi | heels | 3 | 23.3% | 26.7% | +3.3 |
| sandal jepit | flip flops | 2 | 60.0% | 65.0% | +5.0 |
| hoodie | hoodie | 11 | 48.2% | 54.5% | +6.4 |
| sepatu wedges | wedges | 3 | 13.3% | 20.0% | +6.7 |
| cincin | ring | 2 | 80.0% | 90.0% | +10.0 |
| celana piyama | pyjama bottoms | 4 | 57.5% | 70.0% | +12.5 |
| topi lebar | hat | 3 | 13.3% | 26.7% | +13.3 |
| kemeja | shirt | 13 | 13.1% | 30.0% | +16.9 |

| Indonesian colour word | English | queries | "black sandals" | "sandals hitam" | gap |
|---|---|---|---|---|---|
| abu-abu | grey | 27 | 63.3% | 7.8% | -55.6 |
| perak | silver | 5 | 80.0% | 50.0% | -30.0 |
| krem | beige | 35 | 64.6% | 35.7% | -28.9 |
| toska | turquoise | 12 | 50.8% | 23.3% | -27.5 |
| merah | red | 29 | 67.2% | 51.0% | -16.2 |
| cokelat | brown | 13 | 37.7% | 21.5% | -16.2 |
| oranye | orange | 24 | 65.4% | 50.0% | -15.4 |
| kuning | yellow | 19 | 63.2% | 49.5% | -13.7 |
| emas | gold | 5 | 78.0% | 66.0% | -12.0 |
| biru | blue | 36 | 63.3% | 55.3% | -8.1 |
| ungu | purple | 11 | 69.1% | 61.8% | -7.3 |
| putih | white | 27 | 65.9% | 59.3% | -6.7 |
| merah muda | pink | 36 | 60.6% | 54.2% | -6.4 |
| hitam | black | 54 | 66.5% | 63.9% | -2.6 |
| hijau | green | 19 | 41.1% | 41.6% | +0.5 |
| khaki | khaki | 15 | 46.7% | 53.3% | +6.7 |

### cross-encoder/ms-marco-MiniLM-L-6-v2

Type words, mean Indonesian minus English by group: similar to English -16.9 (n = 124); not similar -35.3 (n = 243); compound -27.9 (n = 135); ambiguous -60.0 (n = 38)
Colour words, mean Indonesian minus English by group: similar to English -25.9 (n = 39); not similar -39.1 (n = 328); compound -33.1 (n = 36); ambiguous -43.3 (n = 94)

| Indonesian type word | English | queries | "black sandals" | "sandal black" | gap |
|---|---|---|---|---|---|
| sandal jepit | flip flops | 2 | 85.0% | 0.0% | -85.0 |
| sandal hak | heeled sandals | 3 | 93.3% | 16.7% | -76.7 |
| celana piyama | pyjama bottoms | 4 | 87.5% | 15.0% | -72.5 |
| kaos | t-shirt | 13 | 95.4% | 23.1% | -72.3 |
| gaun tidur | nightgown | 4 | 97.5% | 30.0% | -67.5 |
| topi | cap | 3 | 96.7% | 30.0% | -66.7 |
| tas | bag | 11 | 84.5% | 18.2% | -66.4 |
| dasi | tie | 3 | 80.0% | 16.7% | -63.3 |
| sandal rumah | slippers | 2 | 60.0% | 0.0% | -60.0 |
| sepatu balet | ballet flats | 4 | 80.0% | 22.5% | -57.5 |
| blus | blouse | 13 | 88.5% | 36.2% | -52.3 |
| sepatu kets | sneakers | 9 | 86.7% | 34.4% | -52.2 |
| gelang | bracelet | 3 | 96.7% | 46.7% | -50.0 |
| rok | skirt | 14 | 93.6% | 47.1% | -46.4 |
| baju renang | swimsuit | 7 | 81.4% | 35.7% | -45.7 |
| atasan | top | 14 | 67.1% | 23.6% | -43.6 |
| mantel | coat | 4 | 80.0% | 37.5% | -42.5 |
| dompet | wallet | 1 | 90.0% | 50.0% | -40.0 |
| kardigan | cardigan | 11 | 91.8% | 52.7% | -39.1 |
| syal | scarf | 8 | 96.2% | 57.5% | -38.7 |
| sepatu bot | boots | 9 | 84.4% | 47.8% | -36.7 |
| celana bikini | bikini bottoms | 10 | 89.0% | 54.0% | -35.0 |
| cincin | ring | 2 | 100.0% | 65.0% | -35.0 |
| jaket | jacket | 14 | 76.4% | 44.3% | -32.1 |
| piyama | pyjamas | 7 | 98.6% | 68.6% | -30.0 |
| gaun | dress | 14 | 95.0% | 67.9% | -27.1 |
| topi lebar | hat | 3 | 40.0% | 13.3% | -26.7 |
| overall | dungarees | 2 | 35.0% | 10.0% | -25.0 |
| anting | earrings | 6 | 91.7% | 71.7% | -20.0 |
| celana pendek | shorts | 12 | 90.0% | 70.0% | -20.0 |
| sarung pantai | sarong | 1 | 60.0% | 40.0% | -20.0 |
| sarung tangan | gloves | 1 | 100.0% | 80.0% | -20.0 |
| kaos polo | polo shirt | 7 | 90.0% | 72.9% | -17.1 |
| atasan bikini | bikini top | 10 | 88.0% | 71.0% | -17.0 |
| sepatu hak tinggi | heels | 3 | 16.7% | 0.0% | -16.7 |
| bando | headband | 3 | 66.7% | 50.0% | -16.7 |
| sepatu wedges | wedges | 3 | 60.0% | 46.7% | -13.3 |
| kupluk | beanie | 6 | 93.3% | 81.7% | -11.7 |
| kemeja | shirt | 13 | 52.3% | 40.8% | -11.5 |
| celana panjang | trousers | 14 | 92.9% | 82.1% | -10.7 |
| sweter | sweater | 14 | 95.0% | 85.0% | -10.0 |
| set bikini | bikini set | 1 | 20.0% | 10.0% | -10.0 |
| ikat rambut | hair tie | 2 | 50.0% | 40.0% | -10.0 |
| sandal | sandals | 9 | 74.4% | 65.6% | -8.9 |
| ikat pinggang | belt | 3 | 96.7% | 90.0% | -6.7 |
| kalung | necklace | 3 | 80.0% | 73.3% | -6.7 |
| kacamata gelap | sunglasses | 5 | 98.0% | 92.0% | -6.0 |
| legging | leggings | 9 | 86.7% | 82.2% | -4.4 |
| jumpsuit | jumpsuit | 5 | 90.0% | 88.0% | -2.0 |
| bodysuit | bodysuit | 6 | 91.7% | 90.0% | -1.7 |
| tank top | tank top | 13 | 80.0% | 78.5% | -1.5 |
| blazer | blazer | 8 | 96.2% | 95.0% | -1.2 |
| celana outdoor | outdoor trousers | 1 | 70.0% | 70.0% | +0.0 |
| rompi | puffer vest | 2 | 15.0% | 15.0% | +0.0 |
| hoodie | hoodie | 11 | 87.3% | 90.0% | +2.7 |
| sepatu flat | flat shoes | 2 | 50.0% | 55.0% | +5.0 |

| Indonesian colour word | English | queries | "black sandals" | "sandals hitam" | gap |
|---|---|---|---|---|---|
| abu-abu | grey | 27 | 83.0% | 13.7% | -69.3 |
| perak | silver | 5 | 98.0% | 34.0% | -64.0 |
| toska | turquoise | 12 | 70.8% | 17.5% | -53.3 |
| merah | red | 29 | 88.6% | 36.6% | -52.1 |
| krem | beige | 35 | 84.6% | 34.0% | -50.6 |
| ungu | purple | 11 | 82.7% | 32.7% | -50.0 |
| cokelat | brown | 13 | 66.2% | 20.8% | -45.4 |
| oranye | orange | 24 | 87.9% | 45.0% | -42.9 |
| kuning | yellow | 19 | 87.9% | 47.4% | -40.5 |
| emas | gold | 5 | 98.0% | 58.0% | -40.0 |
| hijau | green | 19 | 62.6% | 27.9% | -34.7 |
| biru | blue | 36 | 86.9% | 52.2% | -34.7 |
| merah muda | pink | 36 | 84.2% | 51.1% | -33.1 |
| putih | white | 27 | 90.7% | 61.5% | -29.3 |
| hitam | black | 54 | 85.0% | 72.0% | -13.0 |
| khaki | khaki | 15 | 87.3% | 88.7% | +1.3 |

### BAAI/bge-reranker-v2-m3

Type words, mean Indonesian minus English by group: similar to English -1.7 (n = 124); not similar -27.2 (n = 243); compound -15.6 (n = 135); ambiguous -48.9 (n = 38)
Colour words, mean Indonesian minus English by group: similar to English -7.2 (n = 39); not similar -26.9 (n = 328); compound -35.3 (n = 36); ambiguous -37.2 (n = 94)

| Indonesian type word | English | queries | "black sandals" | "sandal black" | gap |
|---|---|---|---|---|---|
| topi | cap | 3 | 100.0% | 0.0% | -100.0 |
| sandal hak | heeled sandals | 3 | 93.3% | 23.3% | -70.0 |
| kaos | t-shirt | 13 | 96.9% | 28.5% | -68.5 |
| sandal jepit | flip flops | 2 | 85.0% | 20.0% | -65.0 |
| syal | scarf | 8 | 95.0% | 33.8% | -61.2 |
| gelang | bracelet | 3 | 96.7% | 40.0% | -56.7 |
| tas | bag | 11 | 84.5% | 33.6% | -50.9 |
| sandal rumah | slippers | 2 | 60.0% | 20.0% | -40.0 |
| dasi | tie | 3 | 80.0% | 40.0% | -40.0 |
| kemeja | shirt | 13 | 50.8% | 12.3% | -38.5 |
| gaun tidur | nightgown | 4 | 100.0% | 67.5% | -32.5 |
| celana bikini | bikini bottoms | 10 | 88.0% | 57.0% | -31.0 |
| cincin | ring | 2 | 100.0% | 70.0% | -30.0 |
| overall | dungarees | 2 | 35.0% | 5.0% | -30.0 |
| baju renang | swimsuit | 7 | 80.0% | 50.0% | -30.0 |
| ikat rambut | hair tie | 2 | 90.0% | 60.0% | -30.0 |
| atasan | top | 14 | 65.0% | 35.7% | -29.3 |
| mantel | coat | 4 | 92.5% | 65.0% | -27.5 |
| bando | headband | 3 | 66.7% | 43.3% | -23.3 |
| kalung | necklace | 3 | 80.0% | 56.7% | -23.3 |
| rok | skirt | 14 | 94.3% | 72.9% | -21.4 |
| gaun | dress | 14 | 92.9% | 72.1% | -20.7 |
| sepatu kets | sneakers | 9 | 85.6% | 65.6% | -20.0 |
| piyama | pyjamas | 7 | 87.1% | 67.1% | -20.0 |
| sarung pantai | sarong | 1 | 60.0% | 40.0% | -20.0 |
| sarung tangan | gloves | 1 | 100.0% | 80.0% | -20.0 |
| kaos polo | polo shirt | 7 | 91.4% | 72.9% | -18.6 |
| celana panjang | trousers | 14 | 92.9% | 75.7% | -17.1 |
| topi lebar | hat | 3 | 23.3% | 6.7% | -16.7 |
| anting | earrings | 6 | 91.7% | 75.0% | -16.7 |
| sepatu wedges | wedges | 3 | 60.0% | 46.7% | -13.3 |
| celana pendek | shorts | 12 | 91.7% | 80.0% | -11.7 |
| sepatu balet | ballet flats | 4 | 85.0% | 75.0% | -10.0 |
| set bikini | bikini set | 1 | 20.0% | 10.0% | -10.0 |
| dompet | wallet | 1 | 90.0% | 80.0% | -10.0 |
| sepatu bot | boots | 9 | 82.2% | 75.6% | -6.7 |
| kupluk | beanie | 6 | 90.0% | 83.3% | -6.7 |
| sandal | sandals | 9 | 77.8% | 71.1% | -6.7 |
| atasan bikini | bikini top | 10 | 86.0% | 81.0% | -5.0 |
| kacamata gelap | sunglasses | 5 | 92.0% | 88.0% | -4.0 |
| legging | leggings | 9 | 88.9% | 85.6% | -3.3 |
| ikat pinggang | belt | 3 | 90.0% | 86.7% | -3.3 |
| celana piyama | pyjama bottoms | 4 | 87.5% | 85.0% | -2.5 |
| blus | blouse | 13 | 88.5% | 86.2% | -2.3 |
| kardigan | cardigan | 11 | 92.7% | 90.9% | -1.8 |
| tank top | tank top | 13 | 80.8% | 80.0% | -0.8 |
| jumpsuit | jumpsuit | 5 | 86.0% | 86.0% | -0.0 |
| celana outdoor | outdoor trousers | 1 | 70.0% | 70.0% | +0.0 |
| rompi | puffer vest | 2 | 0.0% | 0.0% | +0.0 |
| sweter | sweater | 14 | 94.3% | 94.3% | +0.0 |
| bodysuit | bodysuit | 6 | 90.0% | 90.0% | +0.0 |
| blazer | blazer | 8 | 95.0% | 96.2% | +1.3 |
| jaket | jacket | 14 | 72.1% | 75.7% | +3.6 |
| hoodie | hoodie | 11 | 88.2% | 94.5% | +6.4 |
| sepatu hak tinggi | heels | 3 | 13.3% | 23.3% | +10.0 |
| sepatu flat | flat shoes | 2 | 45.0% | 55.0% | +10.0 |

| Indonesian colour word | English | queries | "black sandals" | "sandals hitam" | gap |
|---|---|---|---|---|---|
| abu-abu | grey | 27 | 82.6% | 6.3% | -76.3 |
| perak | silver | 5 | 100.0% | 28.0% | -72.0 |
| toska | turquoise | 12 | 67.5% | 11.7% | -55.8 |
| ungu | purple | 11 | 85.5% | 38.2% | -47.3 |
| cokelat | brown | 13 | 56.9% | 16.2% | -40.8 |
| kuning | yellow | 19 | 86.8% | 46.8% | -40.0 |
| krem | beige | 35 | 82.9% | 47.1% | -35.7 |
| merah muda | pink | 36 | 85.6% | 50.3% | -35.3 |
| hijau | green | 19 | 68.4% | 36.8% | -31.6 |
| emas | gold | 5 | 98.0% | 80.0% | -18.0 |
| oranye | orange | 24 | 87.5% | 75.4% | -12.1 |
| merah | red | 29 | 86.2% | 76.9% | -9.3 |
| putih | white | 27 | 88.5% | 79.3% | -9.3 |
| biru | blue | 36 | 87.2% | 82.5% | -4.7 |
| hitam | black | 54 | 84.3% | 84.1% | -0.2 |
| khaki | khaki | 15 | 88.0% | 88.7% | +0.7 |

## Rerank time (ms, 50 candidates)

| Reranker | Language | min | mean | median | p90 | p95 | max |
|---|---|---|---|---|---|---|---|
| cross-encoder/ms-marco-MiniLM-L-6-v2 | en | 26 | 34 | 32 | 39 | 43 | 156 |
| cross-encoder/ms-marco-MiniLM-L-6-v2 | id | 25 | 34 | 32 | 40 | 42 | 132 |
| BAAI/bge-reranker-v2-m3 | en | 204 | 356 | 344 | 471 | 508 | 636 |
| BAAI/bge-reranker-v2-m3 | id | 198 | 348 | 334 | 461 | 493 | 640 |

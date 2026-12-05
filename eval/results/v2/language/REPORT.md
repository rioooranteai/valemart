# Multilingual study (test plan v2, dataset v2)

Dataset v2, content `4a30b4c4cc0b`; 962 queries (A 367 type+colour, B 595 with department), each in English and Indonesian (the same queries translated). Candidates: BGE-M3 + Pinecone, 50 per text, retrieved once. Every reranker reorders the same candidates; the application's own colourway cap and top 10 follow.

Scores: share of the top 10 that match. **Strict**: exact product type, colour (and department in part B). **Category**: the type's category (31 categories, `eval/dataset/taxonomy.py`), colour (and department). Brackets: 95% bootstrap interval; gaps are paired over the same queries, with a sign-flip permutation p-value.

## Part A: type + colour (367 queries)

### Strict

| Reranker | English | Indonesian | Indonesian minus English |
|---|---|---|---|
| none | 76.4% (73.8 to 78.9) | 23.0% (19.9 to 26.2) | -53.4 (-56.8 to -49.9), p < 0.001 |
| cross-encoder/ms-marco-MiniLM-L-6-v2 | 89.6% (87.7 to 91.4) | 16.7% (14.0 to 19.5) | -72.9 (-76.0 to -69.8), p < 0.001 |
| cross-encoder/ms-marco-MiniLM-L-12-v2 | 89.6% (87.7 to 91.4) | 17.0% (14.4 to 19.8) | -72.6 (-75.7 to -69.5), p < 0.001 |
| cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 | 84.9% (82.7 to 87.0) | 23.3% (20.1 to 26.6) | -61.6 (-65.1 to -58.1), p < 0.001 |
| unicamp-dl/mMiniLM-L6-v2-mmarco-v2 | 75.6% (73.0 to 78.0) | 21.1% (18.2 to 24.1) | -54.4 (-57.7 to -51.2), p < 0.001 |
| BAAI/bge-reranker-v2-m3 | 87.1% (85.1 to 88.9) | 30.3% (26.5 to 34.1) | -56.8 (-60.7 to -52.9), p < 0.001 |

### Category

| Reranker | English | Indonesian | Indonesian minus English |
|---|---|---|---|
| none | 80.6% (78.3 to 82.8) | 28.1% (24.6 to 31.6) | -52.5 (-56.3 to -48.7), p < 0.001 |
| cross-encoder/ms-marco-MiniLM-L-6-v2 | 92.9% (91.4 to 94.3) | 20.8% (17.8 to 23.8) | -72.2 (-75.3 to -68.9), p < 0.001 |
| cross-encoder/ms-marco-MiniLM-L-12-v2 | 93.5% (92.1 to 94.8) | 21.4% (18.4 to 24.5) | -72.1 (-75.3 to -68.8), p < 0.001 |
| cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 | 88.5% (86.6 to 90.3) | 28.3% (24.8 to 31.9) | -60.2 (-64.0 to -56.3), p < 0.001 |
| unicamp-dl/mMiniLM-L6-v2-mmarco-v2 | 79.5% (77.2 to 81.7) | 25.4% (22.1 to 28.7) | -54.1 (-57.4 to -50.8), p < 0.001 |
| BAAI/bge-reranker-v2-m3 | 90.0% (88.4 to 91.5) | 35.7% (31.6 to 39.9) | -54.3 (-58.5 to -49.9), p < 0.001 |

## Part B: type + colour + department (595 queries)

### Strict

| Reranker | English | Indonesian | Indonesian minus English |
|---|---|---|---|
| none | 72.2% (70.0 to 74.3) | 26.4% (23.8 to 29.0) | -45.8 (-48.5 to -43.0), p < 0.001 |
| cross-encoder/ms-marco-MiniLM-L-6-v2 | 84.9% (82.7 to 87.0) | 16.4% (14.5 to 18.4) | -68.5 (-71.1 to -65.8), p < 0.001 |
| cross-encoder/ms-marco-MiniLM-L-12-v2 | 84.3% (82.0 to 86.4) | 17.2% (15.2 to 19.2) | -67.1 (-69.7 to -64.5), p < 0.001 |
| cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 | 83.1% (80.9 to 85.1) | 27.1% (24.5 to 29.7) | -56.0 (-58.8 to -53.1), p < 0.001 |
| unicamp-dl/mMiniLM-L6-v2-mmarco-v2 | 78.4% (76.3 to 80.3) | 21.6% (19.4 to 23.8) | -56.8 (-59.2 to -54.3), p < 0.001 |
| BAAI/bge-reranker-v2-m3 | 82.5% (80.5 to 84.3) | 35.2% (32.2 to 38.2) | -47.3 (-50.4 to -44.2), p < 0.001 |

### Category

| Reranker | English | Indonesian | Indonesian minus English |
|---|---|---|---|
| none | 75.7% (73.6 to 77.8) | 30.1% (27.3 to 32.9) | -45.6 (-48.5 to -42.8), p < 0.001 |
| cross-encoder/ms-marco-MiniLM-L-6-v2 | 87.1% (84.9 to 89.1) | 18.6% (16.6 to 20.7) | -68.5 (-71.1 to -65.7), p < 0.001 |
| cross-encoder/ms-marco-MiniLM-L-12-v2 | 87.2% (85.1 to 89.2) | 19.7% (17.6 to 21.8) | -67.5 (-70.1 to -64.8), p < 0.001 |
| cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 | 85.7% (83.6 to 87.7) | 30.3% (27.6 to 33.0) | -55.4 (-58.4 to -52.5), p < 0.001 |
| unicamp-dl/mMiniLM-L6-v2-mmarco-v2 | 81.3% (79.5 to 83.1) | 24.2% (21.9 to 26.5) | -57.2 (-59.6 to -54.7), p < 0.001 |
| BAAI/bge-reranker-v2-m3 | 84.9% (83.1 to 86.6) | 39.5% (36.4 to 42.7) | -45.4 (-48.5 to -42.1), p < 0.001 |

## E1. Are the right products among the 50 candidates?

Share of queries with at least one matching product among the candidates, and the mean number of matching products among them (the reranker cannot do better than what is there).

| Part | Score | English: any / mean count | Indonesian: any / mean count |
|---|---|---|---|
| A | strict | 99.2% / 24.6 | 72.8% / 8.5 |
| A | category | 100.0% / 27.4 | 77.1% / 10.8 |
| B | strict | 99.8% / 21.1 | 80.0% / 9.3 |
| B | category | 100.0% / 23.5 | 81.7% / 10.8 |

## E2. Swap: whose fault, the candidates or the reranker? (part A + B, strict)

| Reranker | EN query, EN candidates | EN query, **ID candidates** | ID query, **EN candidates** | ID query, ID candidates |
|---|---|---|---|---|
| cross-encoder/ms-marco-MiniLM-L-6-v2 | 86.7% | 47.2% | 44.8% | 16.5% |
| cross-encoder/ms-marco-MiniLM-L-12-v2 | 86.3% | 47.0% | 46.3% | 17.1% |
| cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 | 83.8% | 46.1% | 54.2% | 25.6% |
| unicamp-dl/mMiniLM-L6-v2-mmarco-v2 | 77.3% | 43.1% | 48.9% | 21.4% |
| BAAI/bge-reranker-v2-m3 | 84.2% | 46.5% | 59.0% | 33.3% |

Reading: moving from EN to ID **candidates** with the English query isolates the loss of the vector search; moving from EN to ID **query** on English candidates isolates the loss of the reranker.

## E3. Word ablation, and E6. translate first (part A, strict and category)

| Reranker | Score | EN "black sandals" | EN words, ID order "sandals black" (E6) | ID type + EN colour "sandal black" | EN type + ID colour "sandals hitam" | ID "sandal hitam" |
|---|---|---|---|---|---|---|
| none | strict | 76.4% | 77.5% | 42.5% | 37.2% | 23.0% |
| none | category | 80.6% | 81.9% | 51.4% | 39.2% | 28.1% |
| cross-encoder/ms-marco-MiniLM-L-6-v2 | strict | 89.6% | 90.2% | 40.0% | 31.6% | 16.7% |
| cross-encoder/ms-marco-MiniLM-L-6-v2 | category | 92.9% | 93.2% | 49.2% | 32.5% | 20.8% |
| cross-encoder/ms-marco-MiniLM-L-12-v2 | strict | 89.6% | 89.2% | 40.4% | 31.2% | 17.0% |
| cross-encoder/ms-marco-MiniLM-L-12-v2 | category | 93.5% | 93.0% | 49.7% | 32.2% | 21.4% |
| cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 | strict | 84.9% | 85.8% | 48.2% | 36.5% | 23.3% |
| cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 | category | 88.5% | 89.0% | 57.0% | 38.2% | 28.3% |
| unicamp-dl/mMiniLM-L6-v2-mmarco-v2 | strict | 75.6% | 78.6% | 40.5% | 35.2% | 21.1% |
| unicamp-dl/mMiniLM-L6-v2-mmarco-v2 | category | 79.5% | 82.9% | 48.7% | 37.0% | 25.4% |
| BAAI/bge-reranker-v2-m3 | strict | 87.1% | 88.9% | 53.2% | 48.1% | 30.3% |
| BAAI/bge-reranker-v2-m3 | category | 90.0% | 91.5% | 61.3% | 49.8% | 35.7% |

## E4. Per word (part A, strict), each word isolated

A type word is measured on "sandal black" (Indonesian type, English colour) against "black sandals"; a colour word on "sandals hitam" (English type, Indonesian colour). The other word stays English, so each gap belongs to one word only.

### none

Type words, mean Indonesian minus English by group: similar to English -4.6 (n = 124); not similar -48.8 (n = 243); compound -31.0 (n = 135); ambiguous -52.1 (n = 38)
Colour words, mean Indonesian minus English by group: similar to English -17.2 (n = 39); not similar -41.8 (n = 328); compound -78.9 (n = 36); ambiguous -65.6 (n = 94)

| Indonesian type word | English | queries | "black sandals" | "sandal black" | gap |
|---|---|---|---|---|---|
| sandal jepit | flip flops | 2 | 95.0% | 0.0% | -95.0 |
| dasi | tie | 3 | 93.3% | 0.0% | -93.3 |
| kalung | necklace | 3 | 93.3% | 3.3% | -90.0 |
| rok | skirt | 14 | 91.4% | 3.6% | -87.9 |
| kaos | t-shirt | 13 | 89.2% | 3.8% | -85.4 |
| dompet | wallet | 1 | 90.0% | 10.0% | -80.0 |
| mantel | coat | 4 | 82.5% | 2.5% | -80.0 |
| kupluk | beanie | 6 | 83.3% | 6.7% | -76.7 |
| syal | scarf | 8 | 83.8% | 8.8% | -75.0 |
| anting | earrings | 6 | 93.3% | 23.3% | -70.0 |
| cincin | ring | 2 | 80.0% | 10.0% | -70.0 |
| topi | cap | 3 | 66.7% | 0.0% | -66.7 |
| celana panjang | trousers | 14 | 83.6% | 20.7% | -62.9 |
| celana piyama | pyjama bottoms | 4 | 82.5% | 20.0% | -62.5 |
| gaun tidur | nightgown | 4 | 85.0% | 25.0% | -60.0 |
| celana bikini | bikini bottoms | 10 | 88.0% | 29.0% | -59.0 |
| baju renang | swimsuit | 7 | 91.4% | 32.9% | -58.6 |
| gelang | bracelet | 3 | 66.7% | 10.0% | -56.7 |
| ikat pinggang | belt | 3 | 90.0% | 33.3% | -56.7 |
| overall | dungarees | 2 | 55.0% | 0.0% | -55.0 |
| sandal rumah | slippers | 2 | 55.0% | 0.0% | -55.0 |
| kemeja | shirt | 13 | 50.8% | 0.0% | -50.8 |
| sepatu kets | sneakers | 9 | 83.3% | 34.4% | -48.9 |
| topi lebar | hat | 3 | 46.7% | 0.0% | -46.7 |
| gaun | dress | 14 | 95.0% | 52.9% | -42.1 |
| bando | headband | 3 | 56.7% | 16.7% | -40.0 |
| tas | bag | 11 | 58.2% | 20.0% | -38.2 |
| atasan | top | 14 | 40.0% | 7.9% | -32.1 |
| celana pendek | shorts | 12 | 85.0% | 58.3% | -26.7 |
| atasan bikini | bikini top | 10 | 91.0% | 67.0% | -24.0 |
| piyama | pyjamas | 7 | 90.0% | 67.1% | -22.9 |
| celana outdoor | outdoor trousers | 1 | 90.0% | 70.0% | -20.0 |
| kacamata gelap | sunglasses | 5 | 98.0% | 84.0% | -14.0 |
| kardigan | cardigan | 11 | 88.2% | 74.5% | -13.6 |
| sepatu bot | boots | 9 | 67.8% | 55.6% | -12.2 |
| blus | blouse | 13 | 84.6% | 74.6% | -10.0 |
| bodysuit | bodysuit | 6 | 70.0% | 60.0% | -10.0 |
| sarung tangan | gloves | 1 | 100.0% | 90.0% | -10.0 |
| kaos polo | polo shirt | 7 | 81.4% | 72.9% | -8.6 |
| sandal hak | heeled sandals | 3 | 80.0% | 73.3% | -6.7 |
| sandal | sandals | 9 | 68.9% | 63.3% | -5.6 |
| ikat rambut | hair tie | 2 | 10.0% | 5.0% | -5.0 |
| sweter | sweater | 14 | 87.1% | 82.9% | -4.3 |
| jaket | jacket | 14 | 59.3% | 55.0% | -4.3 |
| tank top | tank top | 13 | 72.3% | 70.8% | -1.5 |
| hoodie | hoodie | 11 | 77.3% | 77.3% | -0.0 |
| jumpsuit | jumpsuit | 5 | 84.0% | 84.0% | +0.0 |
| legging | leggings | 9 | 61.1% | 61.1% | +0.0 |
| rompi | puffer vest | 2 | 0.0% | 0.0% | +0.0 |
| sarung pantai | sarong | 1 | 70.0% | 70.0% | +0.0 |
| sepatu flat | flat shoes | 2 | 80.0% | 80.0% | +0.0 |
| set bikini | bikini set | 1 | 70.0% | 70.0% | +0.0 |
| sepatu hak tinggi | heels | 3 | 13.3% | 16.7% | +3.3 |
| blazer | blazer | 8 | 80.0% | 86.2% | +6.2 |
| sepatu balet | ballet flats | 4 | 72.5% | 82.5% | +10.0 |
| sepatu wedges | wedges | 3 | 56.7% | 80.0% | +23.3 |

| Indonesian colour word | English | queries | "black sandals" | "sandals hitam" | gap |
|---|---|---|---|---|---|
| merah muda | pink | 36 | 81.7% | 2.8% | -78.9 |
| ungu | purple | 11 | 78.2% | 1.8% | -76.4 |
| toska | turquoise | 12 | 75.0% | 2.5% | -72.5 |
| kuning | yellow | 19 | 75.3% | 3.2% | -72.1 |
| krem | beige | 35 | 69.7% | 6.0% | -63.7 |
| biru | blue | 36 | 83.3% | 24.4% | -58.9 |
| cokelat | brown | 13 | 61.5% | 3.1% | -58.5 |
| abu-abu | grey | 27 | 57.0% | 2.6% | -54.4 |
| perak | silver | 5 | 92.0% | 44.0% | -48.0 |
| oranye | orange | 24 | 69.6% | 42.9% | -26.7 |
| emas | gold | 5 | 84.0% | 64.0% | -20.0 |
| merah | red | 29 | 83.4% | 70.7% | -12.8 |
| hijau | green | 19 | 67.4% | 55.8% | -11.6 |
| putih | white | 27 | 78.5% | 72.2% | -6.3 |
| hitam | black | 54 | 83.3% | 81.1% | -2.2 |
| khaki | khaki | 15 | 84.0% | 82.0% | -2.0 |

### cross-encoder/ms-marco-MiniLM-L-6-v2

Type words, mean Indonesian minus English by group: similar to English -13.1 (n = 124); not similar -68.2 (n = 243); compound -51.3 (n = 135); ambiguous -75.5 (n = 38)
Colour words, mean Indonesian minus English by group: similar to English -39.7 (n = 39); not similar -60.2 (n = 328); compound -83.3 (n = 36); ambiguous -80.1 (n = 94)

| Indonesian type word | English | queries | "black sandals" | "sandal black" | gap |
|---|---|---|---|---|---|
| dompet | wallet | 1 | 100.0% | 0.0% | -100.0 |
| sandal jepit | flip flops | 2 | 100.0% | 0.0% | -100.0 |
| celana piyama | pyjama bottoms | 4 | 97.5% | 0.0% | -97.5 |
| dasi | tie | 3 | 96.7% | 0.0% | -96.7 |
| kaos | t-shirt | 13 | 97.7% | 2.3% | -95.4 |
| syal | scarf | 8 | 95.0% | 0.0% | -95.0 |
| cincin | ring | 2 | 100.0% | 5.0% | -95.0 |
| sandal rumah | slippers | 2 | 95.0% | 0.0% | -95.0 |
| rok | skirt | 14 | 97.1% | 2.9% | -94.3 |
| gelang | bracelet | 3 | 96.7% | 3.3% | -93.3 |
| ikat pinggang | belt | 3 | 100.0% | 6.7% | -93.3 |
| kupluk | beanie | 6 | 91.7% | 0.0% | -91.7 |
| topi | cap | 3 | 90.0% | 0.0% | -90.0 |
| kemeja | shirt | 13 | 86.9% | 0.0% | -86.9 |
| sandal hak | heeled sandals | 3 | 100.0% | 13.3% | -86.7 |
| mantel | coat | 4 | 82.5% | 2.5% | -80.0 |
| celana pendek | shorts | 12 | 93.3% | 14.2% | -79.2 |
| celana bikini | bikini bottoms | 10 | 92.0% | 15.0% | -77.0 |
| anting | earrings | 6 | 98.3% | 21.7% | -76.7 |
| kalung | necklace | 3 | 100.0% | 23.3% | -76.7 |
| baju renang | swimsuit | 7 | 97.1% | 21.4% | -75.7 |
| celana panjang | trousers | 14 | 93.6% | 20.7% | -72.9 |
| gaun tidur | nightgown | 4 | 85.0% | 12.5% | -72.5 |
| overall | dungarees | 2 | 70.0% | 0.0% | -70.0 |
| sarung tangan | gloves | 1 | 100.0% | 30.0% | -70.0 |
| tas | bag | 11 | 81.8% | 14.5% | -67.3 |
| atasan | top | 14 | 74.3% | 10.7% | -63.6 |
| sepatu kets | sneakers | 9 | 96.7% | 37.8% | -58.9 |
| sepatu balet | ballet flats | 4 | 87.5% | 35.0% | -52.5 |
| sepatu bot | boots | 9 | 94.4% | 44.4% | -50.0 |
| gaun | dress | 14 | 97.9% | 50.7% | -47.1 |
| topi lebar | hat | 3 | 43.3% | 0.0% | -43.3 |
| kardigan | cardigan | 11 | 91.8% | 51.8% | -40.0 |
| jaket | jacket | 14 | 90.7% | 52.1% | -38.6 |
| atasan bikini | bikini top | 10 | 96.0% | 59.0% | -37.0 |
| blus | blouse | 13 | 95.4% | 60.8% | -34.6 |
| celana outdoor | outdoor trousers | 1 | 100.0% | 70.0% | -30.0 |
| piyama | pyjamas | 7 | 95.7% | 67.1% | -28.6 |
| kacamata gelap | sunglasses | 5 | 100.0% | 76.0% | -24.0 |
| kaos polo | polo shirt | 7 | 92.9% | 72.9% | -20.0 |
| bando | headband | 3 | 66.7% | 50.0% | -16.7 |
| sepatu hak tinggi | heels | 3 | 16.7% | 3.3% | -13.3 |
| sepatu flat | flat shoes | 2 | 100.0% | 90.0% | -10.0 |
| sweter | sweater | 14 | 94.3% | 84.3% | -10.0 |
| legging | leggings | 9 | 88.9% | 85.6% | -3.3 |
| blazer | blazer | 8 | 96.2% | 95.0% | -1.2 |
| bodysuit | bodysuit | 6 | 98.3% | 98.3% | +0.0 |
| rompi | puffer vest | 2 | 0.0% | 0.0% | +0.0 |
| set bikini | bikini set | 1 | 80.0% | 80.0% | +0.0 |
| jumpsuit | jumpsuit | 5 | 94.0% | 96.0% | +2.0 |
| tank top | tank top | 13 | 76.9% | 79.2% | +2.3 |
| hoodie | hoodie | 11 | 88.2% | 90.9% | +2.7 |
| sepatu wedges | wedges | 3 | 96.7% | 100.0% | +3.3 |
| sarung pantai | sarong | 1 | 80.0% | 90.0% | +10.0 |
| ikat rambut | hair tie | 2 | 10.0% | 20.0% | +10.0 |
| sandal | sandals | 9 | 77.8% | 88.9% | +11.1 |

| Indonesian colour word | English | queries | "black sandals" | "sandals hitam" | gap |
|---|---|---|---|---|---|
| kuning | yellow | 19 | 92.6% | 4.7% | -87.9 |
| toska | turquoise | 12 | 90.0% | 2.5% | -87.5 |
| ungu | purple | 11 | 87.3% | 0.9% | -86.4 |
| merah muda | pink | 36 | 89.4% | 6.1% | -83.3 |
| krem | beige | 35 | 89.4% | 6.6% | -82.9 |
| cokelat | brown | 13 | 86.9% | 6.9% | -80.0 |
| abu-abu | grey | 27 | 81.5% | 6.7% | -74.8 |
| perak | silver | 5 | 98.0% | 28.0% | -70.0 |
| biru | blue | 36 | 91.9% | 22.8% | -69.2 |
| oranye | orange | 24 | 90.8% | 26.2% | -64.6 |
| emas | gold | 5 | 98.0% | 50.0% | -48.0 |
| hijau | green | 19 | 75.3% | 30.5% | -44.7 |
| merah | red | 29 | 92.1% | 48.3% | -43.8 |
| putih | white | 27 | 93.7% | 57.4% | -36.3 |
| hitam | black | 54 | 90.0% | 73.0% | -17.0 |
| khaki | khaki | 15 | 96.0% | 96.0% | +0.0 |

### cross-encoder/ms-marco-MiniLM-L-12-v2

Type words, mean Indonesian minus English by group: similar to English -12.7 (n = 124); not similar -67.8 (n = 243); compound -50.9 (n = 135); ambiguous -77.9 (n = 38)
Colour words, mean Indonesian minus English by group: similar to English -39.5 (n = 39); not similar -60.7 (n = 328); compound -81.9 (n = 36); ambiguous -78.1 (n = 94)

| Indonesian type word | English | queries | "black sandals" | "sandal black" | gap |
|---|---|---|---|---|---|
| dasi | tie | 3 | 100.0% | 0.0% | -100.0 |
| dompet | wallet | 1 | 100.0% | 0.0% | -100.0 |
| sandal jepit | flip flops | 2 | 100.0% | 0.0% | -100.0 |
| syal | scarf | 8 | 98.8% | 1.2% | -97.5 |
| gelang | bracelet | 3 | 96.7% | 0.0% | -96.7 |
| sandal hak | heeled sandals | 3 | 100.0% | 3.3% | -96.7 |
| topi | cap | 3 | 96.7% | 0.0% | -96.7 |
| kaos | t-shirt | 13 | 98.5% | 2.3% | -96.2 |
| rok | skirt | 14 | 98.6% | 2.9% | -95.7 |
| celana piyama | pyjama bottoms | 4 | 97.5% | 2.5% | -95.0 |
| sandal rumah | slippers | 2 | 95.0% | 0.0% | -95.0 |
| kupluk | beanie | 6 | 91.7% | 0.0% | -91.7 |
| gaun tidur | nightgown | 4 | 100.0% | 10.0% | -90.0 |
| ikat pinggang | belt | 3 | 100.0% | 10.0% | -90.0 |
| kemeja | shirt | 13 | 86.9% | 0.0% | -86.9 |
| cincin | ring | 2 | 100.0% | 20.0% | -80.0 |
| kalung | necklace | 3 | 100.0% | 20.0% | -80.0 |
| sarung tangan | gloves | 1 | 100.0% | 20.0% | -80.0 |
| celana bikini | bikini bottoms | 10 | 95.0% | 16.0% | -79.0 |
| anting | earrings | 6 | 98.3% | 21.7% | -76.7 |
| tas | bag | 11 | 82.7% | 8.2% | -74.5 |
| mantel | coat | 4 | 77.5% | 5.0% | -72.5 |
| celana panjang | trousers | 14 | 95.7% | 24.3% | -71.4 |
| baju renang | swimsuit | 7 | 95.7% | 24.3% | -71.4 |
| celana pendek | shorts | 12 | 95.0% | 24.2% | -70.8 |
| overall | dungarees | 2 | 70.0% | 0.0% | -70.0 |
| atasan | top | 14 | 70.0% | 6.4% | -63.6 |
| sepatu kets | sneakers | 9 | 96.7% | 35.6% | -61.1 |
| sepatu balet | ballet flats | 4 | 85.0% | 35.0% | -50.0 |
| jaket | jacket | 14 | 92.9% | 46.4% | -46.4 |
| atasan bikini | bikini top | 10 | 94.0% | 49.0% | -45.0 |
| gaun | dress | 14 | 97.9% | 57.9% | -40.0 |
| topi lebar | hat | 3 | 36.7% | 0.0% | -36.7 |
| sepatu bot | boots | 9 | 93.3% | 56.7% | -36.7 |
| kardigan | cardigan | 11 | 92.7% | 57.3% | -35.5 |
| piyama | pyjamas | 7 | 95.7% | 62.9% | -32.9 |
| blus | blouse | 13 | 94.6% | 64.6% | -30.0 |
| kaos polo | polo shirt | 7 | 91.4% | 71.4% | -20.0 |
| sepatu hak tinggi | heels | 3 | 23.3% | 3.3% | -20.0 |
| celana outdoor | outdoor trousers | 1 | 100.0% | 80.0% | -20.0 |
| kacamata gelap | sunglasses | 5 | 100.0% | 80.0% | -20.0 |
| ikat rambut | hair tie | 2 | 25.0% | 15.0% | -10.0 |
| sweter | sweater | 14 | 97.1% | 87.9% | -9.3 |
| blazer | blazer | 8 | 95.0% | 92.5% | -2.5 |
| legging | leggings | 9 | 88.9% | 87.8% | -1.1 |
| hoodie | hoodie | 11 | 91.8% | 90.9% | -0.9 |
| bando | headband | 3 | 50.0% | 50.0% | +0.0 |
| bodysuit | bodysuit | 6 | 98.3% | 98.3% | +0.0 |
| jumpsuit | jumpsuit | 5 | 84.0% | 84.0% | +0.0 |
| rompi | puffer vest | 2 | 0.0% | 0.0% | +0.0 |
| sepatu flat | flat shoes | 2 | 100.0% | 100.0% | +0.0 |
| set bikini | bikini set | 1 | 80.0% | 80.0% | +0.0 |
| tank top | tank top | 13 | 77.7% | 77.7% | +0.0 |
| sepatu wedges | wedges | 3 | 96.7% | 100.0% | +3.3 |
| sarung pantai | sarong | 1 | 80.0% | 90.0% | +10.0 |
| sandal | sandals | 9 | 63.3% | 90.0% | +26.7 |

| Indonesian colour word | English | queries | "black sandals" | "sandals hitam" | gap |
|---|---|---|---|---|---|
| ungu | purple | 11 | 91.8% | 0.0% | -91.8 |
| kuning | yellow | 19 | 93.2% | 5.3% | -87.9 |
| toska | turquoise | 12 | 89.2% | 2.5% | -86.7 |
| merah muda | pink | 36 | 88.6% | 6.7% | -81.9 |
| krem | beige | 35 | 85.7% | 6.3% | -79.4 |
| cokelat | brown | 13 | 84.6% | 6.2% | -78.5 |
| abu-abu | grey | 27 | 81.9% | 7.4% | -74.4 |
| biru | blue | 36 | 91.9% | 21.4% | -70.6 |
| perak | silver | 5 | 98.0% | 34.0% | -64.0 |
| oranye | orange | 24 | 92.9% | 29.2% | -63.7 |
| hijau | green | 19 | 84.7% | 26.3% | -58.4 |
| emas | gold | 5 | 98.0% | 44.0% | -54.0 |
| merah | red | 29 | 91.4% | 49.3% | -42.1 |
| putih | white | 27 | 91.1% | 53.0% | -38.1 |
| hitam | black | 54 | 90.0% | 72.6% | -17.4 |
| khaki | khaki | 15 | 96.0% | 95.3% | -0.7 |

### cross-encoder/mmarco-mMiniLMv2-L12-H384-v1

Type words, mean Indonesian minus English by group: similar to English -1.4 (n = 124); not similar -54.8 (n = 243); compound -35.0 (n = 135); ambiguous -63.9 (n = 38)
Colour words, mean Indonesian minus English by group: similar to English -29.5 (n = 39); not similar -50.6 (n = 328); compound -85.6 (n = 36); ambiguous -76.4 (n = 94)

| Indonesian type word | English | queries | "black sandals" | "sandal black" | gap |
|---|---|---|---|---|---|
| celana outdoor | outdoor trousers | 1 | 100.0% | 0.0% | -100.0 |
| dompet | wallet | 1 | 100.0% | 0.0% | -100.0 |
| sandal jepit | flip flops | 2 | 100.0% | 0.0% | -100.0 |
| dasi | tie | 3 | 96.7% | 0.0% | -96.7 |
| kalung | necklace | 3 | 100.0% | 6.7% | -93.3 |
| kaos | t-shirt | 13 | 93.8% | 3.1% | -90.8 |
| mantel | coat | 4 | 90.0% | 0.0% | -90.0 |
| sandal rumah | slippers | 2 | 90.0% | 0.0% | -90.0 |
| rok | skirt | 14 | 90.0% | 0.7% | -89.3 |
| celana piyama | pyjama bottoms | 4 | 95.0% | 7.5% | -87.5 |
| topi | cap | 3 | 86.7% | 0.0% | -86.7 |
| celana panjang | trousers | 14 | 90.0% | 4.3% | -85.7 |
| syal | scarf | 8 | 87.5% | 3.8% | -83.8 |
| kupluk | beanie | 6 | 85.0% | 3.3% | -81.7 |
| gelang | bracelet | 3 | 96.7% | 16.7% | -80.0 |
| sarung tangan | gloves | 1 | 100.0% | 20.0% | -80.0 |
| kemeja | shirt | 13 | 76.2% | 0.0% | -76.2 |
| overall | dungarees | 2 | 70.0% | 0.0% | -70.0 |
| anting | earrings | 6 | 100.0% | 31.7% | -68.3 |
| celana bikini | bikini bottoms | 10 | 76.0% | 13.0% | -63.0 |
| tas | bag | 11 | 78.2% | 22.7% | -55.5 |
| sepatu kets | sneakers | 9 | 94.4% | 42.2% | -52.2 |
| baju renang | swimsuit | 7 | 92.9% | 44.3% | -48.6 |
| ikat pinggang | belt | 3 | 96.7% | 50.0% | -46.7 |
| atasan | top | 14 | 54.3% | 8.6% | -45.7 |
| gaun | dress | 14 | 92.1% | 47.9% | -44.3 |
| topi lebar | hat | 3 | 43.3% | 0.0% | -43.3 |
| sarung pantai | sarong | 1 | 80.0% | 40.0% | -40.0 |
| cincin | ring | 2 | 35.0% | 0.0% | -35.0 |
| kaos polo | polo shirt | 7 | 91.4% | 62.9% | -28.6 |
| kacamata gelap | sunglasses | 5 | 94.0% | 68.0% | -26.0 |
| gaun tidur | nightgown | 4 | 100.0% | 75.0% | -25.0 |
| kardigan | cardigan | 11 | 88.2% | 65.5% | -22.7 |
| celana pendek | shorts | 12 | 88.3% | 67.5% | -20.8 |
| sandal hak | heeled sandals | 3 | 100.0% | 83.3% | -16.7 |
| atasan bikini | bikini top | 10 | 95.0% | 85.0% | -10.0 |
| sepatu balet | ballet flats | 4 | 87.5% | 77.5% | -10.0 |
| sepatu wedges | wedges | 3 | 96.7% | 86.7% | -10.0 |
| piyama | pyjamas | 7 | 90.0% | 81.4% | -8.6 |
| bando | headband | 3 | 43.3% | 36.7% | -6.7 |
| sepatu bot | boots | 9 | 95.6% | 91.1% | -4.4 |
| blazer | blazer | 8 | 93.8% | 90.0% | -3.7 |
| bodysuit | bodysuit | 6 | 100.0% | 100.0% | +0.0 |
| hoodie | hoodie | 11 | 88.2% | 88.2% | +0.0 |
| rompi | puffer vest | 2 | 0.0% | 0.0% | +0.0 |
| sepatu flat | flat shoes | 2 | 100.0% | 100.0% | +0.0 |
| set bikini | bikini set | 1 | 80.0% | 80.0% | +0.0 |
| tank top | tank top | 13 | 78.5% | 78.5% | +0.0 |
| sweter | sweater | 14 | 93.6% | 93.6% | +0.0 |
| jaket | jacket | 14 | 80.7% | 82.9% | +2.1 |
| sandal | sandals | 9 | 82.2% | 85.6% | +3.3 |
| sepatu hak tinggi | heels | 3 | 3.3% | 6.7% | +3.3 |
| legging | leggings | 9 | 81.1% | 85.6% | +4.4 |
| blus | blouse | 13 | 88.5% | 93.8% | +5.4 |
| jumpsuit | jumpsuit | 5 | 80.0% | 86.0% | +6.0 |
| ikat rambut | hair tie | 2 | 20.0% | 55.0% | +35.0 |

| Indonesian colour word | English | queries | "black sandals" | "sandals hitam" | gap |
|---|---|---|---|---|---|
| ungu | purple | 11 | 87.3% | 0.9% | -86.4 |
| merah muda | pink | 36 | 88.9% | 3.3% | -85.6 |
| toska | turquoise | 12 | 85.8% | 2.5% | -83.3 |
| cokelat | brown | 13 | 85.4% | 3.1% | -82.3 |
| kuning | yellow | 19 | 83.2% | 3.7% | -79.5 |
| krem | beige | 35 | 82.3% | 10.9% | -71.4 |
| abu-abu | grey | 27 | 70.4% | 8.1% | -62.2 |
| biru | blue | 36 | 88.6% | 27.8% | -60.8 |
| emas | gold | 5 | 86.0% | 32.0% | -54.0 |
| perak | silver | 5 | 88.0% | 36.0% | -52.0 |
| oranye | orange | 24 | 86.2% | 38.3% | -47.9 |
| hijau | green | 19 | 62.6% | 24.2% | -38.4 |
| merah | red | 29 | 87.6% | 65.5% | -22.1 |
| hitam | black | 54 | 89.1% | 76.7% | -12.4 |
| putih | white | 27 | 90.0% | 87.8% | -2.2 |
| khaki | khaki | 15 | 93.3% | 93.3% | +0.0 |

### unicamp-dl/mMiniLM-L6-v2-mmarco-v2

Type words, mean Indonesian minus English by group: similar to English -2.5 (n = 124); not similar -51.6 (n = 243); compound -32.3 (n = 135); ambiguous -62.4 (n = 38)
Colour words, mean Indonesian minus English by group: similar to English -17.4 (n = 39); not similar -43.1 (n = 328); compound -74.7 (n = 36); ambiguous -65.7 (n = 94)

| Indonesian type word | English | queries | "black sandals" | "sandal black" | gap |
|---|---|---|---|---|---|
| sarung tangan | gloves | 1 | 100.0% | 0.0% | -100.0 |
| sandal jepit | flip flops | 2 | 90.0% | 0.0% | -90.0 |
| sandal rumah | slippers | 2 | 85.0% | 0.0% | -85.0 |
| mantel | coat | 4 | 87.5% | 2.5% | -85.0 |
| kaos | t-shirt | 13 | 86.9% | 2.3% | -84.6 |
| rok | skirt | 14 | 85.0% | 1.4% | -83.6 |
| anting | earrings | 6 | 91.7% | 8.3% | -83.3 |
| celana piyama | pyjama bottoms | 4 | 92.5% | 10.0% | -82.5 |
| dasi | tie | 3 | 80.0% | 0.0% | -80.0 |
| topi | cap | 3 | 80.0% | 0.0% | -80.0 |
| celana outdoor | outdoor trousers | 1 | 80.0% | 0.0% | -80.0 |
| syal | scarf | 8 | 76.2% | 0.0% | -76.2 |
| cincin | ring | 2 | 75.0% | 0.0% | -75.0 |
| kalung | necklace | 3 | 86.7% | 16.7% | -70.0 |
| celana panjang | trousers | 14 | 84.3% | 17.1% | -67.1 |
| kupluk | beanie | 6 | 70.0% | 3.3% | -66.7 |
| kemeja | shirt | 13 | 65.4% | 0.8% | -64.6 |
| ikat pinggang | belt | 3 | 86.7% | 23.3% | -63.3 |
| atasan | top | 14 | 67.9% | 5.0% | -62.9 |
| gaun tidur | nightgown | 4 | 100.0% | 40.0% | -60.0 |
| gelang | bracelet | 3 | 63.3% | 3.3% | -60.0 |
| baju renang | swimsuit | 7 | 82.9% | 27.1% | -55.7 |
| sandal hak | heeled sandals | 3 | 80.0% | 30.0% | -50.0 |
| dompet | wallet | 1 | 60.0% | 10.0% | -50.0 |
| overall | dungarees | 2 | 50.0% | 0.0% | -50.0 |
| gaun | dress | 14 | 90.0% | 53.6% | -36.4 |
| tas | bag | 11 | 50.0% | 14.5% | -35.5 |
| kardigan | cardigan | 11 | 77.3% | 42.7% | -34.5 |
| bando | headband | 3 | 60.0% | 26.7% | -33.3 |
| atasan bikini | bikini top | 10 | 84.0% | 51.0% | -33.0 |
| sepatu bot | boots | 9 | 82.2% | 50.0% | -32.2 |
| sepatu kets | sneakers | 9 | 90.0% | 58.9% | -31.1 |
| celana pendek | shorts | 12 | 85.0% | 55.0% | -30.0 |
| topi lebar | hat | 3 | 30.0% | 0.0% | -30.0 |
| sepatu hak tinggi | heels | 3 | 23.3% | 0.0% | -23.3 |
| kaos polo | polo shirt | 7 | 75.7% | 57.1% | -18.6 |
| celana bikini | bikini bottoms | 10 | 51.0% | 36.0% | -15.0 |
| jaket | jacket | 14 | 62.1% | 48.6% | -13.6 |
| kacamata gelap | sunglasses | 5 | 86.0% | 74.0% | -12.0 |
| sarung pantai | sarong | 1 | 40.0% | 30.0% | -10.0 |
| legging | leggings | 9 | 65.6% | 56.7% | -8.9 |
| ikat rambut | hair tie | 2 | 5.0% | 0.0% | -5.0 |
| piyama | pyjamas | 7 | 90.0% | 88.6% | -1.4 |
| sweter | sweater | 14 | 84.3% | 83.6% | -0.7 |
| blazer | blazer | 8 | 90.0% | 90.0% | -0.0 |
| rompi | puffer vest | 2 | 0.0% | 0.0% | +0.0 |
| sepatu flat | flat shoes | 2 | 90.0% | 90.0% | +0.0 |
| set bikini | bikini set | 1 | 80.0% | 80.0% | +0.0 |
| bodysuit | bodysuit | 6 | 88.3% | 90.0% | +1.7 |
| sepatu balet | ballet flats | 4 | 67.5% | 70.0% | +2.5 |
| hoodie | hoodie | 11 | 71.8% | 74.5% | +2.7 |
| sandal | sandals | 9 | 78.9% | 82.2% | +3.3 |
| blus | blouse | 13 | 74.6% | 80.0% | +5.4 |
| jumpsuit | jumpsuit | 5 | 70.0% | 78.0% | +8.0 |
| tank top | tank top | 13 | 66.2% | 75.4% | +9.2 |
| sepatu wedges | wedges | 3 | 73.3% | 93.3% | +20.0 |

| Indonesian colour word | English | queries | "black sandals" | "sandals hitam" | gap |
|---|---|---|---|---|---|
| toska | turquoise | 12 | 83.3% | 1.7% | -81.7 |
| ungu | purple | 11 | 77.3% | 0.9% | -76.4 |
| merah muda | pink | 36 | 80.6% | 5.8% | -74.7 |
| cokelat | brown | 13 | 75.4% | 3.1% | -72.3 |
| perak | silver | 5 | 88.0% | 24.0% | -64.0 |
| krem | beige | 35 | 65.4% | 8.3% | -57.1 |
| kuning | yellow | 19 | 61.1% | 4.2% | -56.8 |
| abu-abu | grey | 27 | 55.9% | 9.6% | -46.3 |
| emas | gold | 5 | 84.0% | 38.0% | -46.0 |
| biru | blue | 36 | 82.8% | 48.6% | -34.2 |
| hijau | green | 19 | 60.5% | 27.9% | -32.6 |
| oranye | orange | 24 | 60.8% | 31.3% | -29.6 |
| putih | white | 27 | 87.4% | 62.2% | -25.2 |
| merah | red | 29 | 81.0% | 56.6% | -24.5 |
| hitam | black | 54 | 84.6% | 74.3% | -10.4 |
| khaki | khaki | 15 | 87.3% | 89.3% | +2.0 |

### BAAI/bge-reranker-v2-m3

Type words, mean Indonesian minus English by group: similar to English +1.5 (n = 124); not similar -51.9 (n = 243); compound -28.7 (n = 135); ambiguous -66.6 (n = 38)
Colour words, mean Indonesian minus English by group: similar to English -4.6 (n = 39); not similar -43.0 (n = 328); compound -86.4 (n = 36); ambiguous -76.3 (n = 94)

| Indonesian type word | English | queries | "black sandals" | "sandal black" | gap |
|---|---|---|---|---|---|
| sandal jepit | flip flops | 2 | 100.0% | 0.0% | -100.0 |
| dasi | tie | 3 | 96.7% | 0.0% | -96.7 |
| kalung | necklace | 3 | 100.0% | 3.3% | -96.7 |
| sandal rumah | slippers | 2 | 95.0% | 0.0% | -95.0 |
| kaos | t-shirt | 13 | 93.8% | 0.8% | -93.1 |
| mantel | coat | 4 | 100.0% | 7.5% | -92.5 |
| syal | scarf | 8 | 92.5% | 6.2% | -86.2 |
| topi | cap | 3 | 83.3% | 0.0% | -83.3 |
| kupluk | beanie | 6 | 85.0% | 5.0% | -80.0 |
| rok | skirt | 14 | 90.7% | 12.9% | -77.9 |
| kemeja | shirt | 13 | 73.8% | 0.0% | -73.8 |
| gelang | bracelet | 3 | 100.0% | 26.7% | -73.3 |
| celana bikini | bikini bottoms | 10 | 88.0% | 16.0% | -72.0 |
| cincin | ring | 2 | 100.0% | 30.0% | -70.0 |
| anting | earrings | 6 | 98.3% | 31.7% | -66.7 |
| overall | dungarees | 2 | 65.0% | 0.0% | -65.0 |
| celana panjang | trousers | 14 | 90.0% | 25.7% | -64.3 |
| dompet | wallet | 1 | 100.0% | 40.0% | -60.0 |
| sandal hak | heeled sandals | 3 | 96.7% | 36.7% | -60.0 |
| baju renang | swimsuit | 7 | 94.3% | 37.1% | -57.1 |
| atasan | top | 14 | 65.7% | 10.7% | -55.0 |
| tas | bag | 11 | 79.1% | 29.1% | -50.0 |
| gaun | dress | 14 | 96.4% | 47.9% | -48.6 |
| sepatu kets | sneakers | 9 | 94.4% | 50.0% | -44.4 |
| gaun tidur | nightgown | 4 | 97.5% | 55.0% | -42.5 |
| sarung tangan | gloves | 1 | 100.0% | 60.0% | -40.0 |
| ikat rambut | hair tie | 2 | 85.0% | 50.0% | -35.0 |
| ikat pinggang | belt | 3 | 86.7% | 53.3% | -33.3 |
| celana pendek | shorts | 12 | 95.8% | 68.3% | -27.5 |
| topi lebar | hat | 3 | 20.0% | 0.0% | -20.0 |
| celana piyama | pyjama bottoms | 4 | 92.5% | 72.5% | -20.0 |
| piyama | pyjamas | 7 | 84.3% | 64.3% | -20.0 |
| bando | headband | 3 | 63.3% | 46.7% | -16.7 |
| sepatu hak tinggi | heels | 3 | 13.3% | 0.0% | -13.3 |
| kaos polo | polo shirt | 7 | 92.9% | 87.1% | -5.7 |
| atasan bikini | bikini top | 10 | 85.0% | 80.0% | -5.0 |
| sepatu bot | boots | 9 | 94.4% | 90.0% | -4.4 |
| jumpsuit | jumpsuit | 5 | 86.0% | 84.0% | -2.0 |
| kacamata gelap | sunglasses | 5 | 96.0% | 94.0% | -2.0 |
| blazer | blazer | 8 | 90.0% | 90.0% | -0.0 |
| bodysuit | bodysuit | 6 | 96.7% | 96.7% | +0.0 |
| rompi | puffer vest | 2 | 0.0% | 0.0% | +0.0 |
| set bikini | bikini set | 1 | 100.0% | 100.0% | +0.0 |
| jaket | jacket | 14 | 89.3% | 90.0% | +0.7 |
| blus | blouse | 13 | 93.1% | 93.8% | +0.8 |
| sandal | sandals | 9 | 88.9% | 90.0% | +1.1 |
| sepatu balet | ballet flats | 4 | 90.0% | 92.5% | +2.5 |
| kardigan | cardigan | 11 | 88.2% | 90.9% | +2.7 |
| sepatu wedges | wedges | 3 | 96.7% | 100.0% | +3.3 |
| sweter | sweater | 14 | 95.0% | 99.3% | +4.3 |
| sepatu flat | flat shoes | 2 | 95.0% | 100.0% | +5.0 |
| hoodie | hoodie | 11 | 86.4% | 91.8% | +5.5 |
| legging | leggings | 9 | 83.3% | 90.0% | +6.7 |
| tank top | tank top | 13 | 74.6% | 81.5% | +6.9 |
| celana outdoor | outdoor trousers | 1 | 90.0% | 100.0% | +10.0 |
| sarung pantai | sarong | 1 | 80.0% | 90.0% | +10.0 |

| Indonesian colour word | English | queries | "black sandals" | "sandals hitam" | gap |
|---|---|---|---|---|---|
| ungu | purple | 11 | 89.1% | 1.8% | -87.3 |
| merah muda | pink | 36 | 88.6% | 2.2% | -86.4 |
| kuning | yellow | 19 | 92.6% | 6.8% | -85.8 |
| toska | turquoise | 12 | 85.8% | 2.5% | -83.3 |
| krem | beige | 35 | 87.1% | 11.1% | -76.0 |
| abu-abu | grey | 27 | 75.2% | 1.9% | -73.3 |
| cokelat | brown | 13 | 75.4% | 2.3% | -73.1 |
| perak | silver | 5 | 100.0% | 34.0% | -66.0 |
| hijau | green | 19 | 75.8% | 42.1% | -33.7 |
| emas | gold | 5 | 100.0% | 76.0% | -24.0 |
| biru | blue | 36 | 93.1% | 73.9% | -19.2 |
| oranye | orange | 24 | 87.9% | 80.0% | -7.9 |
| putih | white | 27 | 87.0% | 83.3% | -3.7 |
| hitam | black | 54 | 88.9% | 88.7% | -0.2 |
| khaki | khaki | 15 | 92.7% | 93.3% | +0.7 |
| merah | red | 29 | 85.9% | 88.3% | +2.4 |

## E5. How the tokenizers split the words

Mean sub-word pieces per word, and unknown tokens, for the type and colour words.

| Tokenizer | English pieces | Indonesian pieces | unknown (EN / ID) |
|---|---|---|---|
| BAAI/bge-m3 | 2.05 | 1.99 | 0 / 0 |
| cross-encoder/ms-marco-MiniLM-L-6-v2 | 1.68 | 2.91 | 0 / 0 |
| cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 | 2.05 | 1.99 | 0 / 0 |
| unicamp-dl/mMiniLM-L6-v2-mmarco-v2 | 2.05 | 1.99 | 0 / 0 |
| BAAI/bge-reranker-v2-m3 | 2.05 | 1.99 | 0 / 0 |

Examples:

- `BAAI/bge-m3`: kemeja -> ▁kem eja; kaos -> ▁kao s; rok -> ▁rok; kupluk -> ▁kup luk; celana panjang -> ▁celana ▁panjang; merah muda -> ▁merah ▁muda; cokelat -> ▁cokelat; hoodie -> ▁hoo die
- `cross-encoder/ms-marco-MiniLM-L-6-v2`: kemeja -> ke ##me ##ja; kaos -> ka ##os; rok -> ro ##k; kupluk -> ku ##pl ##uk; celana panjang -> ce ##lana pan ##jan ##g; merah muda -> mer ##ah mud ##a; cokelat -> coke ##lat; hoodie -> hood ##ie
- `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`: kemeja -> ▁kem eja; kaos -> ▁kao s; rok -> ▁rok; kupluk -> ▁kup luk; celana panjang -> ▁celana ▁panjang; merah muda -> ▁merah ▁muda; cokelat -> ▁cokelat; hoodie -> ▁hoo die
- `unicamp-dl/mMiniLM-L6-v2-mmarco-v2`: kemeja -> ▁kem eja; kaos -> ▁kao s; rok -> ▁rok; kupluk -> ▁kup luk; celana panjang -> ▁celana ▁panjang; merah muda -> ▁merah ▁muda; cokelat -> ▁cokelat; hoodie -> ▁hoo die
- `BAAI/bge-reranker-v2-m3`: kemeja -> ▁kem eja; kaos -> ▁kao s; rok -> ▁rok; kupluk -> ▁kup luk; celana panjang -> ▁celana ▁panjang; merah muda -> ▁merah ▁muda; cokelat -> ▁cokelat; hoodie -> ▁hoo die

## Rerank time (ms, 50 candidates)

| Reranker | Language | min | mean | median | p90 | p95 | max |
|---|---|---|---|---|---|---|---|
| cross-encoder/ms-marco-MiniLM-L-6-v2 | en | 27 | 49 | 43 | 71 | 80 | 224 |
| cross-encoder/ms-marco-MiniLM-L-6-v2 | id | 29 | 50 | 44 | 71 | 81 | 237 |
| cross-encoder/ms-marco-MiniLM-L-12-v2 | en | 46 | 70 | 65 | 92 | 105 | 194 |
| cross-encoder/ms-marco-MiniLM-L-12-v2 | id | 47 | 71 | 66 | 92 | 105 | 340 |
| cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 | en | 49 | 72 | 69 | 86 | 94 | 277 |
| cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 | id | 51 | 73 | 70 | 88 | 97 | 247 |
| unicamp-dl/mMiniLM-L6-v2-mmarco-v2 | en | 30 | 49 | 46 | 63 | 73 | 159 |
| unicamp-dl/mMiniLM-L6-v2-mmarco-v2 | id | 31 | 51 | 47 | 65 | 72 | 228 |
| BAAI/bge-reranker-v2-m3 | en | 222 | 353 | 344 | 442 | 465 | 572 |
| BAAI/bge-reranker-v2-m3 | id | 241 | 369 | 366 | 450 | 474 | 556 |

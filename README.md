# Vale Mart: Multimodal Fashion Search

> Search a 29,683-product H&M catalogue by **words**, by **photo**, or **both at once**
> ("this jacket, but in black"). SigLIP 2 + BGE-M3 embeddings in Pinecone, a reranker
> for text, and weighted Reciprocal Rank Fusion for the hybrid mode.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.128-009688?style=flat&logo=fastapi&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.8-EE4C2C?style=flat&logo=pytorch&logoColor=white)
![Pinecone](https://img.shields.io/badge/Pinecone-Vector%20DB-00B388?style=flat)
![uv](https://img.shields.io/badge/uv-locked-DE5FE9?style=flat)
![Docker](https://img.shields.io/badge/Docker-CPU%20%7C%20GPU-2496ED?style=flat&logo=docker&logoColor=white)

---

## Contents

- [What it does](#what-it-does)
- [Quick start](#quick-start)
- [Architecture](#architecture)
- [How a search works](#how-a-search-works)
- [API](#api)
- [Project layout](#project-layout)
- [Data and indexing](#data-and-indexing)
- [Evaluation](#evaluation)
- [Configuration](#configuration)
- [Development](#development)
- [Engineering decisions](#engineering-decisions)
- [Known limitations](#known-limitations)

---

## What it does

| Mode | Input | Pipeline |
|---|---|---|
| **Words** | "black ribbed beanie" | BGE-M3 → text index (top 50) → bge-reranker-v2-m3 |
| **Photo** | an image (upload, drop or Ctrl+V) | SigLIP 2 → image index (top 50) |
| **Photo + words** | image + "black" | both branches at once → weighted RRF (slider, Rerank box) |

Every list keeps **at most two colourways of a design**, then the **top 24**. Department
and category filters apply inside Pinecone. Before any search the shop shows **New in**
(the newest designs). A product page has two rows, both queried with the product's own
stored vectors (no model runs), never showing the product or its other colourways:
**"Looks like this"** (image index) and **"You may also like"** (text index).

---

## Quick start

**You need:** a Pinecone API key with the two indexes (`fashion-image-768`,
`fashion-text-1024`), and the product photos in `data/hm/images/` (see
[Data and indexing](#data-and-indexing)).

```bash
cp .env.example .env            # then set PINECONE_API_KEY
```

### Docker

```bash
docker compose --profile gpu up --build     # NVIDIA GPU: driver >= 575 + NVIDIA Container Toolkit
docker compose --profile cpu up --build     # no GPU
```

### Local (uv)

```bash
uv sync --extra gpu             # or: uv sync --extra cpu
uv run uvicorn app.main:app --port 8000
```

Open **http://localhost:8000** for the shop and **http://localhost:8000/docs** for the API.
The first start downloads the two models (about 3 GB); on an RTX 3050 (4 GB) startup then
takes about 45 s and a search 1 to 2 s.

---

## Architecture

The code follows one dependency rule: **`api → services → tools`**, with `core` shared by
all and `bootstrap` as the only place that builds and wires objects.

```mermaid
flowchart LR
    subgraph web["web-app/ (static, served at /)"]
        UI["shop + product pages<br/>ES modules"]
    end
    subgraph api["app/api"]
        R["routers<br/>search · products · catalog · images · health"]
        H["error handlers<br/>upload checks"]
    end
    subgraph services["app/services"]
        S["SearchService"]
        RS["RecommendationService"]
        PS["ProductService"]
        HS["HealthService"]
    end
    subgraph tools["app/tools (contracts: Base…)"]
        E["encoders<br/>SigLIP 2 · BGE-M3"]
        V["vector_index<br/>Pinecone gRPC"]
        RR["reranker<br/>Pinecone Inference"]
        IS["image_store<br/>local folder"]
    end
    B["app/bootstrap<br/>composition root"]

    UI -->|/api/v1| R
    R --> S & RS & PS & HS
    S --> E & V & RR
    RS --> V
    PS --> V & IS
    HS --> V & IS
    B -. builds .-> tools
    B -. injects into .-> services
```

| Layer | Knows about | Never imports |
|---|---|---|
| `core/` | standard library, pydantic | any other layer |
| `tools/` | vendor SDKs (lazily), `core` | services, api |
| `services/` | tool **contracts** (`tools/*/base.py`), `core` | tool implementations, FastAPI |
| `api/` | services, schemas, FastAPI | tool implementations |
| `bootstrap/` | everything: it builds tools through `tools/factory.py` and passes them to services | n/a |

Tests replace every tool with an in-memory fake that subclasses the same contract
(`tests/fakes.py`), so the full HTTP stack runs without models or network.

---

## How a search works

```mermaid
sequenceDiagram
    participant C as Client
    participant A as API
    participant S as SearchService
    participant I as Image branch
    participant T as Text branch
    C->>A: POST /api/v1/search/image (photo, text_query "black", weight 0.5)
    A->>A: check type, size, pixels; decode
    A->>S: search_hybrid
    par photo
        S->>I: SigLIP 2 → image index (50)
    and words
        S->>T: BGE-M3 → text index (50) → bge-reranker-v2-m3
    end
    S->>S: weighted RRF, ≤ 2 colourways per design, top 24
    S-->>C: products + per-stage timings
```

**Weighted Reciprocal Rank Fusion.** Cosine similarities and reranker scores are on
different scales, so the hybrid mode fuses *positions* instead:

```
score(p) = α / (60 + rank_photo(p))  +  (1 − α) / (60 + rank_words(p))
```

`α` is the "More photo / More words" slider (default 0.5). A product found by both branches rises
to the top.

**Reranker provider.** `RERANKER_PROVIDER=pinecone` (default) calls the model Pinecone
hosts: no local memory, but a network round trip and, on the free plan, 500 rerank calls a
month. `RERANKER_PROVIDER=local` runs the same model, `BAAI/bge-reranker-v2-m3`, on
`MODEL_DEVICE` (about 1.1 GB of GPU memory in fp16, downloaded on first start), with no
quota. Search code does not change: both implement `BaseReranker`.

```bash
RERANKER_PROVIDER=local uv run uvicorn app.main:app      # PowerShell: $env:RERANKER_PROVIDER="local"
```

**Degradation.** If the reranker is down, text results keep the vector order and the
response says `"reranked": false` instead of failing. If Pinecone is down, the API answers
503 with `"retryable": true`, and `/health/ready` reports which index is unreachable.

---

## API

All endpoints are under `/api/v1`. Interactive docs: `/docs`.

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/search/text` | JSON `{query, top_k?, department?, category?, rerank?}` |
| `POST` | `/search/image` | multipart `file`, `top_k?`, `department?`, `category?`; add `text_query`, `image_weight?` (0 to 1), `rerank?` for photo + words |
| `GET` | `/products?department=&limit=` | New in: newest designs first |
| `GET` | `/products/{id}` | product details |
| `GET` | `/products/{id}/recommendations?source=image\|text&top_k=` | "Looks like this" / "You may also like" |
| `GET` | `/departments` | navigation (slug → H&M index group) |
| `GET` | `/images/{id}` | product photo (cached for a day) |
| `GET` | `/health/live` | process is up |
| `GET` | `/health/ready` | both indexes reachable (503 otherwise) |
| `GET` | `/health/stats` | vectors per index, photos, models, devices |

Every error has the same shape, and every response carries an `X-Request-ID` header that
matches the server log:

```json
{"error": {"code": "IMAGE_TOO_LARGE", "message": "The photo is larger than 10 MB.",
           "request_id": "3f2a…", "retryable": false}}
```

---

## Project layout

```
app/
├── main.py                 # ASGI entry point: create_app()
├── app_factory.py          # builds FastAPI: middleware, handlers, routers, web app
├── bootstrap/              # composition root
│   ├── tools.py            #   build tools (indexes before models: a bad key fails fast)
│   ├── services.py         #   wire tools into services (pure; tests use it too)
│   ├── container.py        #   what the API reads; closes the executor
│   ├── warmup.py           #   first forward pass at startup
│   └── lifespan.py         #   build off the event loop, close on shutdown
├── core/                   # shared kernel, imports no other layer
│   ├── config.py           #   Secrets (.env) · Infra (OS env) · AppConfig (constants)
│   ├── errors.py           #   ValemartError hierarchy, no FastAPI
│   ├── concurrency.py      #   ModelExecutor (thread pool owned by the container)
│   ├── timing.py
│   └── observability/logs/ #   current request ID, context fields, text/JSON logs
├── tools/                  # one folder per tool: base.py (contract) + implementations
│   ├── factory.py          #   the only place that picks implementations
│   ├── encoders/           #   SigLIP 2 (photos), BGE-M3 ([CLS], text)
│   ├── vector_index/       #   contract + pinecone/ (index, filters, mapping, errors)
│   ├── reranker/           #   Pinecone Inference or local cross-encoder
│   └── image_store/        #   local folder, product ID only (no paths from clients)
├── services/
│   ├── upstream.py         #   tool errors → domain errors, in one place
│   ├── search/             #   model · retrieval · fusion · ranking · service
│   ├── recommendation/ · product/ · health/
└── api/
    ├── routers/            #   search · products · catalog · images · health
    ├── schemas/            #   Pydantic in/out, with from_domain()
    ├── middleware.py · request_id.py   # CORS, X-Request-ID
    ├── dependencies.py · error_handlers.py · image_upload.py · web_app.py

eval/                       # offline evaluation (python -m eval); results/ holds each run
devtools/                   # offline: never imported by app/
├── download_hm.py          #   articles.csv / photos from the Kaggle zip, by byte range
├── build_index.py          #   incremental index build (--dry-run, --limit, --only, --recreate)
├── kaggle/ · hm/ · indexing/

web-app/                    # static shop, no build step
├── index.html · product.html · css/
└── js/  api/ · domain/ · ui/ · shop/ · product/     (33 modules, none over 85 lines)

tests/
├── fakes.py                # in-memory tools implementing the contracts
├── unit/                   # core · tools · services · api · devtools
├── integration/            # real models + Pinecone (pytest -m integration)
└── web/                    # node --test for the web app
```

---

## Data and indexing

Data comes from the Kaggle competition
[H&M Personalized Fashion Recommendations](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations)
(accept its rules once, then put a Kaggle token in `.env`). The archive is about 30 GB;
`devtools` reads only the files it needs from it, using HTTP range requests.

```bash
uv run python -m devtools.download_hm articles             # articles.csv, 36 MB
uv run python -m devtools.download_hm images --dry-run     # what would be downloaded
uv run python -m devtools.download_hm images               # photos of the indexed products (~8.7 GB)
```

Building or extending the indexes (writes to Pinecone; incremental, resumable):

```bash
uv run python -m devtools.build_index --dry-run            # plan only, loads no model
uv run python -m devtools.build_index --limit 100          # add up to 100 new products per index
uv run python -m devtools.build_index --recreate --confirm fashion-text-1024 --only text
```

Each product is stored twice, as `<id>#img` (SigLIP 2, 768-dim) and `<id>#txt`
(BGE-M3, 1024-dim), with the same metadata. Only products with a photo are indexed. The
embedded text follows a fixed template, for example:

```
Shape Up 30 den 1p Tights. Leggings/Tights for women in dark Black, solid.
Socks and Tights. Tights with built-in support to lift the bottom. ...
```

---

## Evaluation

Measured on the full catalogue against a frozen test set (dataset v2: 962 word queries in
English and Indonesian, 1,300 photos, 1,000 products for recommendations, 450 timing
items), with automatic labels from `articles.csv` and 95% bootstrap intervals. The eval
only reads the indexes. **Every figure, method, profile and correction is in
[`eval/EVALUATION.md`](eval/EVALUATION.md)**; the highlights:

| What | Result |
|---|---|
| Words, English (top 10 with the right type and colour) | **87.1%** with the app's reranker; 76.4% from the vector search alone |
| Words, Indonesian (the same queries, translated) | **30.3%**: the weak spot (see below) |
| Photo, the same product first / in the top 10 | 99.8% / 100% as in the catalogue; 86.4% / 97.4% cropped + rotated + blurred |
| Recommendations, same product type | "Looks like this" 75.3%; "You may also like" 87.7% |
| Speed, median / p90 (local reranker) | words 0.65 / 0.84 s, photo 0.32 / 0.55 s, photo + words 0.67 / 0.84 s |

What the numbers say:

- **The reranker earns its place in English** (+11 points). A 23M English MiniLM scores
  as well (89.6%) at a tenth of the time, but it makes Indonesian worse.
- **Indonesian fails before the reranker.** For 27% of Indonesian queries none of the 50
  BGE-M3 candidates is right (English: 1%). Words close to English (hoodie, jaket) work;
  native ones (kaos, rok, kemeja) and many colours (merah muda, ungu, cokelat) collapse.
  No small multilingual reranker fixes it; translating the query to English first brings
  it back to about 90% (an upper bound).
- **Why two embedding models?** SigLIP 2's text tower in place of BGE-M3 is far better in
  Indonesian (52.0% with the reranker) but worse in English, especially with a department
  ("for men"): neither is best in both languages.
- **Time goes to the network and the reranker**: about 275 ms per Pinecone query and
  about 345 ms per local rerank; the embedding models take 20 to 45 ms.

```bash
uv run python -m eval                               # first-sample suites (text, photo, ...)
uv run python -m eval.language_study candidates     # multilingual study on dataset v2: then run, tokens, report
uv run python -m eval.v2_suites photo | recommendations | timing | report
```

Each rerank on the Pinecone provider counts against the plan's quota;
`RERANKER_PROVIDER=local` uses none.

---

## Configuration

Settings are split by who changes them (`app/core/config.py`):

| Kind | Where | Examples |
|---|---|---|
| **Secrets** | `.env` | `PINECONE_API_KEY`, `ALLOWED_ORIGINS` |
| **Infrastructure** | OS environment (set by Docker) | `DATA_DIR`, `IMAGE_DIR`, `MODEL_DEVICE` (`auto`/`cuda`/`cpu`), `RERANKER_PROVIDER` (`pinecone`/`local`), `VECTOR_INDEX_PROVIDER` (`pinecone`/`local`), `LOCAL_INDEX_DIR`, `WEB_APP_DIR` |
| **Application constants** | code (`AppConfig`) | model and index names, candidates, RRF k, limits |

Constants live in code on purpose: they change with the code that depends on them and are
reviewed like code. The app refuses to start when a required secret is missing.

---

## Development

```bash
uv sync --extra gpu                   # app + dev tools (ruff, pytest) + devtools deps
uv run ruff check .                   # lint, including Google-style docstrings
uv run pytest                         # unit tests: no GPU, no network
uv run pytest -m integration -s       # real models + Pinecone (read-only)
node --test tests/web/                # web app (Node 20+, no dependencies)
```

---

## Engineering decisions

**Contracts between services and tools.** Services depend on `BaseImageEncoder`,
`BaseVectorIndex`, `BaseReranker` and the like, and receive them through constructors.
Swapping Pinecone or the reranker means adding an implementation next to its `base.py`
and one branch in `tools/factory.py`, with no change to any service.

**Two indexes.** SigLIP 2 gives 768-dim image vectors and BGE-M3 gives 1024-dim text
vectors; a Pinecone index has one dimension. Separate indexes also scale independently.

**RRF instead of score blending.** Rank fusion needs no calibration between cosine
similarity and reranker scores.

**Parallel branches.** In a hybrid search the photo and words branches run on a shared
thread pool, so latency is the slower branch rather than the sum.

**"More like this" without a model.** Recommendations query by the product's stored
vector ID; the old version downloaded the photo in the browser and uploaded it again.

**Fail fast at startup.** Indexes are connected before the models load, so a wrong key or
index name fails in seconds, not after a 3 GB download. Models are warmed up before the
API accepts traffic.

**Same origin.** The API serves the web app, so the browser makes no cross-origin calls
and CORS stays closed by default.

---

## Known limitations

- **Demo shop data.** The H&M dataset has no prices, ratings, sizes or stock. The shop
  shows stable demo values derived from the design code; bag and favourites live in the
  browser only.
- **Image index parity.** The image index was built by an earlier pipeline that could not
  be recovered. Re-encoding a catalogue photo gives cosine about 0.975 to its stored vector
  (a photo still finds its own product first). Text vectors are reproduced exactly.
  Rebuilding the image index with `devtools.build_index --recreate --confirm
  fashion-image-768 --only image` makes it exact.
- **Indonesian queries.** Only about 30% of Indonesian searches find the right type and
  colour in the top 10, against 87% in English (see [Evaluation](#evaluation)).
- **Photo + a colour word.** As stated in the portfolio, RRF pulls in the colour but can
  lose the item type; the planned fix is to let the words reorder the photo's own
  candidates.

---

## Author

**Mario Valerian Rante Ta'dung**
- GitHub: [@rioooranteai](https://github.com/rioooranteai)
- LinkedIn: [linkedin.com/in/mario-tadung](https://linkedin.com/in/mario-tadung)
- Email: rantetadungrio@gmail.com

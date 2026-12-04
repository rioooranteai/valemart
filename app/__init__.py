"""Vale Mart: multimodal fashion search API.

Layers (dependencies point inward)::

    bootstrap ─► api ─► services ─► tools (Base… contracts)
                                    core (shared kernel)

- ``bootstrap``  Composition root: builds every tool and service once at startup.
- ``api``        HTTP only: routers, request/response schemas, error handlers.
- ``services``   Use cases (search, recommendation, product); no FastAPI, no vendor SDKs.
- ``tools``      External capabilities behind abstract contracts (encoders, vector index,
                 reranker, image store); implementations are picked in ``tools/factory.py``.
- ``core``       Configuration, errors, concurrency, timing, logging; imports no other layer.
"""

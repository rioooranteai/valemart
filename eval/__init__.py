"""Offline evaluation of Vale Mart's search, on the real models and Pinecone indexes.

Reproduces every number of the portfolio's "How well Vale Mart finds things" figure with
the current code: text search with and without the reranker, Indonesian queries (overall
and word by word), photo search on distorted catalogue photos, the two recommendation
rows, and latency. Labels are automatic (product type and colour from the catalogue).

Run:  uv run python -m eval            (all suites; reads the indexes, never writes)
      uv run python -m eval --only text,photo --limit 20

Results go to ``eval/results/<date>.json`` and ``.md``.
"""

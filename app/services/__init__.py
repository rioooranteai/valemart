"""Use cases: search, recommendation, product details and health.

Each feature lives in ``app/services/<feature>/``: ``model.py`` (domain types) and
``service.py`` (the use cases), plus feature-specific helpers.

Layer rules:

- Services depend on tool contracts (``app/tools/<tool>/base.py``) received through their
  constructors; they never import tool implementations, ``factory.py`` or vendor SDKs.
- Services never import FastAPI or ``app.api``; they raise ``app.core.errors`` exceptions,
  which the API layer turns into HTTP responses.
"""

"""Composition root: the only place that builds tools and wires them into services.

- ``tools.py``      Build every tool through ``app.tools.factory``.
- ``services.py``   Build the services from the tools.
- ``container.py``  ``Container``: what the API layer reads, and how it is closed.
- ``warmup.py``     Run each model once so the first request is not slow.
- ``lifespan.py``   FastAPI lifespan: build, warm up and publish the container; close it.

Nothing outside this package (and ``app.app_factory``) imports it.
"""

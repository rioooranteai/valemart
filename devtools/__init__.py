"""Offline tools: dataset download and index building. Never imported by ``app``.

Run from the project root (the ``devtools`` group is part of the default ``dev`` group)::

    uv run python -m devtools.download_hm articles
    uv run python -m devtools.download_hm images --dry-run
    uv run python -m devtools.build_index --dry-run

devtools reuses the application's tools (encoders, vector indexes, image store) through
``app.tools.factory``, so an index is always built with exactly the code that queries it.
"""

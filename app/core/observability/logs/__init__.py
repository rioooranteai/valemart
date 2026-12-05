"""Logging: setup (formats), the current request ID, and per-request context fields.

- ``setup``       ``configure_logging()``: one stderr handler, text or JSON lines.
- ``request_id``  ``get_request_id()``; the HTTP middleware that sets it is in ``app.api``.
- ``context``     Fields such as ``search_mode`` added to every log line of a request.
"""

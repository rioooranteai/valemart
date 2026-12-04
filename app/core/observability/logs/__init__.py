"""Logging: setup (formats), request ID middleware, and per-request context fields.

- ``setup``       ``configure_logging()``: one stderr handler, text or JSON lines.
- ``request_id``  ``RequestIDMiddleware`` and ``get_request_id()``.
- ``context``     Fields such as ``search_mode`` added to every log line of a request.
"""

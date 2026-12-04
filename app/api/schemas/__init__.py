"""Request and response bodies of the HTTP API (Pydantic).

Schemas mirror the domain types of ``app.services`` but are owned by the API: renaming a
domain field never silently changes the public JSON. Each response model has a
``from_domain`` constructor; routes never build response dicts by hand.
"""

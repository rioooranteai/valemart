"""Build the image and text indexes from the H&M catalogue.

- ``documents.py``  articles.csv row → metadata + the text that is embedded.
- ``pipeline.py``   Plan (what is missing) and run (encode in batches, upsert).
- ``admin.py``      Create an index, or empty its namespace (``--recreate`` only).
"""

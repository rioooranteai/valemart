"""Pinecone implementation of ``BaseVectorIndex``.

- ``index.py``    ``PineconeVectorIndex``: the contract, over the gRPC data-plane client.
- ``filters.py``  ``MetadataFilter`` → Pinecone filter syntax.
- ``mapping.py``  Pinecone responses → ``VectorMatch`` / ``StoredRecord``.
- ``errors.py``   SDK / gRPC exceptions → ``VectorIndexError`` subclasses.
"""

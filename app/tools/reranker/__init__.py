"""Reranker: reorders text-search candidates by relevance to the query.

Two providers: ``pinecone`` (hosted, Pinecone Inference) and ``local`` (the same
cross-encoder on this machine's GPU or CPU). Chosen per machine with ``RERANKER_PROVIDER``.
"""

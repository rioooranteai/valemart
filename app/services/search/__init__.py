"""Search: by words, by photo, or both (hybrid), over the image and text indexes.

- ``model.py``      Request and result types.
- ``retrieval.py``  One branch each: photo → image index; words → text index → reranker.
- ``fusion.py``     Weighted Reciprocal Rank Fusion of the two branches (pure function).
- ``ranking.py``    Turns matches or fused scores into the final ``ProductHit`` list.
- ``service.py``    ``SearchService``: validates, runs the branches, assembles the result.
"""

"""External capabilities behind abstract contracts.

Each tool lives in ``app/tools/<tool>/``:

- ``base.py``      The contract: an abstract base class, its result types and its errors.
                   Services depend on this file only.
- other modules    Implementations (SigLIP 2, BGE-M3, Pinecone, local files, ...).

``app/tools/factory.py`` is the only module that picks an implementation, from the
``*_PROVIDER`` constants in ``app/core/config.py``. To switch a tool: add an
implementation next to its ``base.py``, add a branch in the factory, change the constant.

Layer rule: tools import ``app.core`` and third-party SDKs, never ``services`` or ``api``.
"""

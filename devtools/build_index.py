"""Build (or complete) the Vale Mart image and text indexes from the H&M catalogue.

Incremental by default: only products missing from an index are encoded and upserted,
so an interrupted build is resumed by running it again. Never deletes anything unless
``--recreate`` is given together with the index name to confirm.

Needs data/hm/articles.csv (``python -m devtools.download_hm articles``) and the photos
(``python -m devtools.download_hm images``).

Usage::

    uv run python -m devtools.build_index --dry-run
    uv run python -m devtools.build_index --limit 100
    uv run python -m devtools.build_index --only text
    uv run python -m devtools.build_index --recreate --confirm fashion-text-1024 --only text
"""

from __future__ import annotations

import argparse
import logging
import sys

from app.core.config import app_config, infra, secrets, validate_required_config
from app.core.observability.logs.setup import configure_logging
from devtools.hm import dataset
from devtools.indexing import admin
from devtools.indexing.documents import load_documents
from devtools.indexing.pipeline import IndexBuilder, Kind, plan_build

logger = logging.getLogger("devtools.build_index")

_INDEX_NAME = {Kind.IMAGE: app_config.PINECONE_IMAGE_INDEX, Kind.TEXT: app_config.PINECONE_TEXT_INDEX}
_DIMENSION = {Kind.IMAGE: app_config.IMAGE_EMBEDDING_DIM, Kind.TEXT: app_config.TEXT_EMBEDDING_DIM}


def _parse(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", choices=["image", "text"], help="Build one index only.")
    parser.add_argument("--limit", type=int, help="At most this many new products per index.")
    parser.add_argument("--dry-run", action="store_true", help="Show the plan; load no model, write nothing.")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--recreate", action="store_true", help="Empty the index namespace first (destructive).")
    parser.add_argument("--confirm", action="append", default=[], metavar="INDEX",
                        help="Name of each index --recreate may empty (required with --recreate).")
    parser.add_argument("--cloud", default="aws", help="Cloud for a new index (default aws).")
    parser.add_argument("--region", default="us-east-1", help="Region for a new index (default us-east-1).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    args = _parse(argv)
    configure_logging("text")
    validate_required_config(secrets)
    kinds = [Kind.IMAGE, Kind.TEXT] if args.only is None else [Kind.IMAGE if args.only == "image" else Kind.TEXT]

    if args.recreate:
        unconfirmed = [_INDEX_NAME[k] for k in kinds if _INDEX_NAME[k] not in args.confirm]
        if unconfirmed:
            logger.error("--recreate empties %s; repeat each name with --confirm.", ", ".join(unconfirmed))
            return 2
    if not dataset.ARTICLES_CSV.exists():
        logger.error("%s is missing: run python -m devtools.download_hm articles", dataset.ARTICLES_CSV)
        return 2

    from app.tools import factory

    local = infra.VECTOR_INDEX_PROVIDER.lower() == "local"
    if local and args.recreate:
        logger.error("--recreate is for the hosted index; delete %s to rebuild the local one.", infra.local_index_dir)
        return 2
    for kind in kinds:
        if local:
            break  # a local index is a folder, created by its first upsert
        if not args.dry_run and admin.ensure_index(
            app_config, secrets, _INDEX_NAME[kind], _DIMENSION[kind], args.cloud, args.region
        ):
            continue
        if args.recreate and not args.dry_run:
            admin.clear_namespace(app_config, secrets, _INDEX_NAME[kind])

    indexes = factory.build_vector_indexes(app_config, secrets, infra.VECTOR_INDEX_PROVIDER, infra.local_index_dir)
    logger.info("Vector index provider: %s.", infra.VECTOR_INDEX_PROVIDER)
    image_store = factory.build_image_store(app_config, infra.image_dir)
    documents = load_documents(dataset.ARTICLES_CSV)
    logger.info("%d products in %s.", len(documents), dataset.ARTICLES_CSV.name)

    by_kind = {Kind.IMAGE: indexes.image, Kind.TEXT: indexes.text}
    plan = plan_build(documents, kinds, by_kind, image_store, args.limit)
    logger.info("Plan:\n%s", plan.summary())
    if args.dry_run or not any(plan.todo.values()):
        return 0

    from app.tools.encoders.torch_utils import resolve_device

    device = resolve_device(infra.MODEL_DEVICE)
    builder = IndexBuilder(
        factory.build_image_encoder(app_config, device) if plan.todo.get(Kind.IMAGE) else None,
        factory.build_text_encoder(app_config, device) if plan.todo.get(Kind.TEXT) else None,
        by_kind,
        image_store,
        batch_size=args.batch_size,
    )

    def progress(kind: Kind, done: int, total: int) -> None:
        if done % (args.batch_size * 20) < args.batch_size or done == total:
            logger.info("%s: %d/%d", kind.name.lower(), done, total)

    report = builder.run(plan, progress)
    logger.info("Written: %s", {k.name.lower(): v for k, v in report.written.items()})
    if report.unreadable_photos:
        logger.warning("%d unreadable photos skipped: %s", len(report.unreadable_photos),
                       ", ".join(report.unreadable_photos[:10]))
    return 0


if __name__ == "__main__":
    sys.exit(main())

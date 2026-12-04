"""Download parts of the H&M dataset from Kaggle, without the 30 GB archive.

Commands::

    articles            articles.csv (product metadata, ~36 MB) -> data/hm/articles.csv
    images              photos of the products indexed in Pinecone -> the image store folder
        --all           every photo in the archive instead (~105k, ~30 GB)
        --limit N       at most N photos (for a quick test)
        --dry-run       show what would be downloaded

Photos already on disk are skipped, so an interrupted run can be repeated.

Usage::

    uv run python -m devtools.download_hm articles
    uv run python -m devtools.download_hm images --dry-run
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from app.core.config import app_config, infra, secrets
from app.core.observability.logs.setup import configure_logging
from devtools.hm import dataset
from devtools.kaggle.client import KaggleError, SignedArchiveUrl
from devtools.kaggle.remote_zip import (
    HttpRangeReader,
    RangeReader,
    RemoteZipError,
    extract_entry,
    list_entries,
)
from devtools.settings import DevtoolsSecrets

logger = logging.getLogger("devtools.download_hm")


def _open_archive() -> tuple[RangeReader, dict[str, object]]:
    reader = HttpRangeReader(SignedArchiveUrl(dataset.COMPETITION, DevtoolsSecrets()))
    logger.info("Archive is %.1f GB; reading its table of contents.", reader.size / 1e9)
    entries = {info.filename: info for info in list_entries(reader)}
    return reader, entries


def download_articles(force: bool) -> None:
    """Download ``articles.csv`` unless it is already there."""
    if dataset.ARTICLES_CSV.exists() and not force:
        logger.info("%s already exists (use --force to download it again).", dataset.ARTICLES_CSV)
        return
    reader, entries = _open_archive()
    size = extract_entry(reader, entries[dataset.ARTICLES_ENTRY], dataset.ARTICLES_CSV)
    logger.info("Saved %s (%.1f MB).", dataset.ARTICLES_CSV, size / 1e6)


def indexed_product_ids() -> set[str]:
    """Product IDs that have a vector in the image index."""
    from app.tools.factory import build_vector_indexes

    index = build_vector_indexes(app_config, secrets).image
    return {vector_id.split("#", 1)[0] for vector_id in index.list_ids()}


def download_images(all_photos: bool, limit: int | None, dry_run: bool, workers: int) -> int:
    """Download product photos; returns the number of failures."""
    out = infra.image_dir
    reader, entries = _open_archive()
    by_product = {
        pid: info
        for name, info in entries.items()
        if (pid := dataset.image_entry_product_id(name)) is not None
    }
    wanted = set(by_product) if all_photos else indexed_product_ids()
    missing = sorted(wanted - by_product.keys())
    todo = sorted(p for p in wanted & by_product.keys() if not (out / f"{p}.jpg").exists())
    if limit is not None:
        todo = todo[:limit]
    size = sum(by_product[p].file_size for p in todo)
    logger.info(
        "%d wanted, %d without a photo in the archive, %d to download (%.2f GB) into %s",
        len(wanted), len(missing), len(todo), size / 1e9, out,
    )
    if dry_run or not todo:
        return 0

    failed: list[str] = []
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(extract_entry, reader, by_product[p], out / f"{p}.jpg"): p for p in todo}
        for done, future in enumerate(as_completed(futures), start=1):
            try:
                future.result()
            except (RemoteZipError, OSError) as exc:
                failed.append(f"{futures[future]}\t{exc}")
            if done % 500 == 0 or done == len(todo):
                rate = done / max(time.monotonic() - started, 1e-6)
                logger.info("%d/%d done, %d failed, %.1f photos/s", done, len(todo), len(failed), rate)
    if failed:
        report = dataset.HM_DIR / "failed_images.txt"
        report.write_text("\n".join(failed) + "\n", encoding="utf-8")
        logger.warning("%d failures listed in %s; run again to retry.", len(failed), report)
    return len(failed)


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    articles = commands.add_parser("articles", help="Download articles.csv.")
    articles.add_argument("--force", action="store_true", help="Download even if present.")
    images = commands.add_parser("images", help="Download product photos.")
    images.add_argument("--all", action="store_true", help="Every photo, not only indexed products.")
    images.add_argument("--limit", type=int, help="At most this many photos.")
    images.add_argument("--dry-run", action="store_true")
    images.add_argument("--workers", type=int, default=16)
    args = parser.parse_args(argv)

    configure_logging("text")
    try:
        if args.command == "articles":
            download_articles(args.force)
            return 0
        return 1 if download_images(args.all, args.limit, args.dry_run, args.workers) else 0
    except (KaggleError, RemoteZipError) as exc:
        logger.error("%s", exc)
        return 2


if __name__ == "__main__":
    sys.exit(main())

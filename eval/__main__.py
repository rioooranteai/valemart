"""Command line: ``uv run python -m eval [--only a,b] [--limit N] [--seed S]``."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from app.core.observability.logs.setup import configure_logging
from eval.runner import SUITES, run
from eval.suites.scoring import RerankUnavailable

RESULTS = Path(__file__).parent / "results"


def main(argv: list[str] | None = None) -> int:
    """Parse arguments, run the suites, print the Markdown summary."""
    parser = argparse.ArgumentParser(prog="python -m eval", description=__doc__)
    parser.add_argument("--only", default=",".join(SUITES), help=f"comma-separated: {', '.join(SUITES)}")
    parser.add_argument("--limit", type=int, help="cap every test set (quick smoke run)")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out", type=Path, default=RESULTS)
    args = parser.parse_args(argv)
    only = tuple(s.strip() for s in args.only.split(",") if s.strip())
    if unknown := set(only) - set(SUITES):
        parser.error(f"unknown suites: {', '.join(sorted(unknown))}")

    configure_logging()
    try:
        results = run(only, args.limit, args.seed, args.out)
    except RerankUnavailable as exc:
        logging.getLogger("eval").error("%s Results so far are saved in %s.", exc, args.out)
        return 2
    from eval.report import render

    sys.stdout.write(render(results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

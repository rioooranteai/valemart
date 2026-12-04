"""``python -m eval.dataset build``: build ``eval/dataset/v2.json`` (refuses to overwrite)."""

from __future__ import annotations

import sys

from eval.dataset.build import main

raise SystemExit(main(sys.argv[1:]))

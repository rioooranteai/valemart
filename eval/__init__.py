"""Offline evaluation of Vale Mart's search on the frozen dataset v2.

Uses the real models and indexes and reads only. Labels are automatic (product type,
colour and department from the catalogue). See ``eval/EVALUATION.md``.

Run:  uv run python -m eval.dataset summary          (the frozen dataset)
      uv run python -m eval.language_study candidates   (then run, tokens, report)
      uv run python -m eval.v2_suites photo | recommendations | timing | report

Results go to ``eval/results/v2/``.
"""

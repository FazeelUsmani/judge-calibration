"""Command-line entry point: judge-calibration scores.csv

Exits non-zero when the judge fails calibration, so it can gate CI directly:

    judge-calibration labels.csv --min-spearman 0.80
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from .report import calibrate


def _read_csv(path: Path, judge_col: str, human_col: str) -> tuple[list[float], list[float]]:
    with path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise SystemExit(f"{path}: no rows")
    for col in (judge_col, human_col):
        if col not in rows[0]:
            raise SystemExit(
                f"{path}: no column named '{col}' (found: {', '.join(rows[0])})"
            )
    judge, human = [], []
    for i, row in enumerate(rows, start=2):  # header is line 1
        try:
            judge.append(float(row[judge_col]))
            human.append(float(row[human_col]))
        except (TypeError, ValueError):
            raise SystemExit(f"{path}:{i}: non-numeric score in '{judge_col}'/'{human_col}'")
    return judge, human


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="judge-calibration",
        description="Check whether an LLM judge agrees with human labels.",
    )
    p.add_argument("csv", type=Path, help="CSV with one row per labelled item")
    p.add_argument("--judge-col", default="judge", help="judge score column (default: judge)")
    p.add_argument("--human-col", default="human", help="human label column (default: human)")
    p.add_argument("--categorical", action="store_true", help="labels are categories, not scores")
    p.add_argument(
        "--min-spearman",
        type=float,
        default=None,
        help="fail (exit 1) if rank correlation falls below this",
    )
    args = p.parse_args(argv)

    judge, human = _read_csv(args.csv, args.judge_col, args.human_col)
    result = calibrate(judge, human, categorical=args.categorical)
    print(result.format())

    if args.min_spearman is not None and result.spearman < args.min_spearman:
        print(
            f"\nFAILED: Spearman {result.spearman:.3f} is below the required "
            f"{args.min_spearman:.3f}",
            file=sys.stderr,
        )
        return 1
    if not result.passed():
        print(f"\nFAILED: verdict is '{result.verdict}'", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

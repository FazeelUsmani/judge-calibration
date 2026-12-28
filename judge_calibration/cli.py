"""Command-line entry point: judge-calibration scores.csv

Exits non-zero when the judge fails calibration, so it can gate CI directly:

    judge-calibration labels.csv --min-spearman 0.80
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

from .report import WITHIN_ONE_USABLE, calibrate


def _read_csv(
    path: Path, judge_col: str, human_col: str, categorical: bool
) -> tuple[list, list]:
    try:
        # utf-8-sig: Excel puts an invisible mark before the first column name.
        with path.open(newline="", encoding="utf-8-sig") as fh:
            rows = list(csv.DictReader(fh))
    except OSError as e:
        raise SystemExit(f"{path}: {e.strerror or e}")
    except UnicodeDecodeError:
        raise SystemExit(f"{path}: not UTF-8 text; save it as CSV UTF-8")
    if not rows:
        raise SystemExit(f"{path}: no rows")
    for col in (judge_col, human_col):
        if col not in rows[0]:
            raise SystemExit(
                f"{path}: no column named '{col}' (found: {', '.join(map(str, rows[0]))})"
            )
    pairs = [(row[judge_col] or "", row[human_col] or "") for row in rows]
    judge: list = []
    human: list = []
    for i, pair in enumerate(pairs, start=2):  # header is line 1
        try:
            values = [_number(cell) for cell in pair]
        except ValueError:
            if not categorical:
                raise SystemExit(f"{path}:{i}: non-numeric score in '{judge_col}'/'{human_col}'")
            values = [cell.strip() for cell in pair]
            if not all(values) or any(v.lower() == "nan" for v in values):
                raise SystemExit(f"{path}:{i}: missing label in '{judge_col}'/'{human_col}'")
        judge.append(values[0])
        human.append(values[1])
    if categorical and any(isinstance(v, str) for v in judge + human):
        # Mixed words and numbers: compare the text, so 1 and "1" still match.
        return [a.strip() for a, _ in pairs], [b.strip() for _, b in pairs]
    return judge, human


def _number(cell: str) -> float:
    value = float(cell)
    if not math.isfinite(value):
        raise ValueError(cell)
    return value


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="judge-calibration",
        description="Check whether an LLM judge agrees with human labels.",
    )
    p.add_argument("csv", type=Path, help="CSV with one row per labelled item")
    p.add_argument("--judge-col", default="judge", help="judge score column (default: judge)")
    p.add_argument("--human-col", default="human", help="human label column (default: human)")
    p.add_argument(
        "--categorical",
        action="store_true",
        help="labels are categories (words or numbers), not scores",
    )
    p.add_argument(
        "--min-spearman",
        type=float,
        default=None,
        help="fail (exit 1) if rank correlation falls below this",
    )
    p.add_argument(
        "--min-within-one",
        type=float,
        default=WITHIN_ONE_USABLE,
        help="share of scores that must be within one point of the human "
        "(default: %(default)s); 0 if you only compare responses with each other",
    )
    p.add_argument(
        "--min-kappa",
        type=float,
        default=None,
        help="with --categorical: fail (exit 1) if Cohen's kappa falls below this",
    )
    args = p.parse_args(argv)
    if args.categorical and args.min_spearman is not None:
        p.error("--min-spearman needs scores, not categories; use --min-kappa")
    if not args.categorical and args.min_kappa is not None:
        p.error("--min-kappa needs --categorical")

    judge, human = _read_csv(args.csv, args.judge_col, args.human_col, args.categorical)
    try:
        result = calibrate(
            judge, human, categorical=args.categorical, min_within_one=args.min_within_one
        )
    except ValueError as e:
        raise SystemExit(f"{args.csv}: {e}")
    print(result.format())

    for name, value, needed in (
        ("Spearman", result.spearman, args.min_spearman),
        ("Cohen's kappa", result.kappa, args.min_kappa),
    ):
        if needed is not None and value is not None and value < needed:
            print(
                f"\nFAILED: {name} {value:.3f} is below the required {needed:.3f}",
                file=sys.stderr,
            )
            return 1
    if not result.passed():
        print(f"\nFAILED: verdict is '{result.verdict}'", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

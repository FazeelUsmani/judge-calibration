"""Agreement metrics between an LLM judge and human labels.

Pure standard library — no numpy, no scipy. A calibration check should be
trivial to drop into a CI job without pulling a scientific stack.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Sequence


def _rank(values: Sequence[float]) -> list[float]:
    """Average ranks, so ties do not distort the correlation."""
    indexed = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and values[indexed[j + 1]] == values[indexed[i]]:
            j += 1
        average_rank = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[indexed[k]] = average_rank
        i = j + 1
    return ranks


def spearman(judge: Sequence[float], human: Sequence[float]) -> float:
    """Spearman rank correlation.

    The right default for judge scores: it asks "does the judge order
    responses the way a human does?" rather than demanding identical numbers.
    A judge that is consistently one point harsh still ranks correctly.
    """
    if len(judge) != len(human):
        raise ValueError(f"length mismatch: {len(judge)} judge vs {len(human)} human")
    if len(judge) < 3:
        raise ValueError("need at least 3 paired scores")

    jr, hr = _rank(judge), _rank(human)
    n = len(jr)
    mj, mh = sum(jr) / n, sum(hr) / n
    cov = sum((a - mj) * (b - mh) for a, b in zip(jr, hr))
    vj = math.sqrt(sum((a - mj) ** 2 for a in jr))
    vh = math.sqrt(sum((b - mh) ** 2 for b in hr))
    if vj == 0 or vh == 0:
        # One side gave every item the same score: no ordering to agree with.
        return 0.0
    return cov / (vj * vh)


def exact_agreement(judge: Sequence[float], human: Sequence[float]) -> float:
    """Fraction of items where judge and human gave the identical score."""
    if len(judge) != len(human):
        raise ValueError("length mismatch")
    return sum(1 for a, b in zip(judge, human) if a == b) / len(judge)


def within_one(judge: Sequence[float], human: Sequence[float]) -> float:
    """Fraction agreeing within one point — the practical bar for rubrics.

    Exact agreement is usually too strict for a 1-5 scale: two careful humans
    often differ by a point. If your judge is within one on most items and
    ranks correctly, it is usable.
    """
    if len(judge) != len(human):
        raise ValueError("length mismatch")
    return sum(1 for a, b in zip(judge, human) if abs(a - b) <= 1) / len(judge)


def cohens_kappa(judge: Sequence[int], human: Sequence[int]) -> float:
    """Cohen's kappa for categorical labels (pass/fail, category buckets).

    Use this instead of raw accuracy when classes are imbalanced: a judge
    that always says "pass" on a 90%-pass set scores 0.9 accuracy and 0.0
    kappa. Kappa tells you it learned nothing.
    """
    if len(judge) != len(human):
        raise ValueError("length mismatch")
    n = len(judge)
    observed = sum(1 for a, b in zip(judge, human) if a == b) / n

    jc, hc = Counter(judge), Counter(human)
    expected = sum((jc[k] / n) * (hc[k] / n) for k in set(jc) | set(hc))
    if expected == 1:
        return 1.0 if observed == 1 else 0.0
    return (observed - expected) / (1 - expected)


def bias(judge: Sequence[float], human: Sequence[float]) -> float:
    """Mean signed difference. Positive means the judge scores high.

    A systematic offset is the easy failure to fix — recalibrate the rubric
    anchors. It is also invisible to Spearman, which is why both are reported.
    """
    if len(judge) != len(human):
        raise ValueError("length mismatch")
    return sum(a - b for a, b in zip(judge, human)) / len(judge)

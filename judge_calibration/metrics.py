"""Agreement metrics between an LLM judge and human labels.

Pure standard library — no numpy, no scipy. A calibration check should be
trivial to drop into a CI job without pulling a scientific stack.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Hashable, Sequence


def require_numbers(name: str, values: Sequence[float]) -> None:
    """Reject missing scores instead of averaging or ranking them.

    nan compares false with everything, so a single one silently corrupts the
    ranks and the within-one count without raising anything.
    """
    for i, value in enumerate(values):
        if not math.isfinite(value):
            raise ValueError(
                f"{name} score at position {i} is {value}: drop or relabel items "
                f"without a score before calibrating"
            )


def _check_pairs(judge: Sequence[float], human: Sequence[float]) -> None:
    if len(judge) != len(human):
        raise ValueError(f"length mismatch: {len(judge)} judge vs {len(human)} human")
    if not judge:
        raise ValueError("no scores provided")
    require_numbers("judge", judge)
    require_numbers("human", human)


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
    _check_pairs(judge, human)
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


def spearman_interval(rho: float, n: int, z: float = 1.96) -> tuple[float, float] | None:
    """Approximate confidence interval for a Spearman correlation (95% default).

    Fisher's transform with the Bonett-Wright standard error,
    sqrt((1 + rho^2 / 2) / (n - 3)), which holds up better than the plain
    1 / sqrt(n - 3) when the correlation is strong. Returns None where the
    approximation says nothing: fewer than 5 items, or a perfect correlation.
    """
    if n < 5 or abs(rho) >= 1 - 1e-12:
        return None
    centre = math.atanh(rho)
    half = z * math.sqrt((1 + rho * rho / 2) / (n - 3))
    return math.tanh(centre - half), math.tanh(centre + half)


def exact_agreement(judge: Sequence[float], human: Sequence[float]) -> float:
    """Fraction of items where judge and human gave the identical score or label."""
    if len(judge) != len(human):
        raise ValueError("length mismatch")
    if not judge:
        raise ValueError("no scores provided")
    return sum(1 for a, b in zip(judge, human) if a == b) / len(judge)


def within_one(judge: Sequence[float], human: Sequence[float]) -> float:
    """Fraction agreeing within one point — the practical bar for rubrics.

    Exact agreement is usually too strict for a 1-5 scale: two careful humans
    often differ by a point. If your judge is within one on most items and
    ranks correctly, it is usable.
    """
    _check_pairs(judge, human)
    return sum(1 for a, b in zip(judge, human) if abs(a - b) <= 1) / len(judge)


def cohens_kappa(judge: Sequence[Hashable], human: Sequence[Hashable]) -> float:
    """Cohen's kappa for categorical labels (pass/fail, category buckets).

    Labels can be words or numbers. They are compared as they are: 0.4 and 0.6
    are two different categories, not both 0.

    Use this instead of raw accuracy when classes are imbalanced: a judge
    that always says "pass" on a 90%-pass set scores 0.9 accuracy and 0.0
    kappa. Kappa tells you it learned nothing.
    """
    if len(judge) != len(human):
        raise ValueError("length mismatch")
    if not judge:
        raise ValueError("no labels provided")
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
    _check_pairs(judge, human)
    return sum(a - b for a, b in zip(judge, human)) / len(judge)

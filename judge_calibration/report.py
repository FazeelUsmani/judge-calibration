"""Turn paired judge/human scores into a verdict.

The point of this module is the verdict, not the numbers. A calibration run
that prints 0.71 and stops leaves the reader to decide what 0.71 means; this
one says "not usable yet, and here is the likely reason".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Hashable, Sequence

from .metrics import (
    bias,
    cohens_kappa,
    exact_agreement,
    spearman,
    spearman_interval,
    within_one,
)

# Thresholds. These are defaults, not laws — override them per rubric if your
# domain is more or less forgiving. They are deliberately conservative:
# shipping a judge you have not validated is worse than validating twice.
SPEARMAN_USABLE = 0.70
SPEARMAN_GOOD = 0.85
WITHIN_ONE_USABLE = 0.80
BIAS_TOLERANCE = 0.5


@dataclass
class Calibration:
    """The numbers and the verdict.

    For categorical labels only `exact` and `kappa` are filled in: a rank
    correlation, a distance of one point or a mean bias says nothing about
    labels that have no order.
    """

    n: int
    spearman: float | None
    within_one: float | None
    exact: float
    bias: float | None
    kappa: float | None
    verdict: str
    notes: list[str] = field(default_factory=list)
    spearman_interval: tuple[float, float] | None = None

    def passed(self) -> bool:
        return self.verdict != "not usable"

    def format(self) -> str:
        lines = [f"Judge calibration on n={self.n} human-labelled items", ""]
        if self.spearman is not None:
            interval = ""
            if self.spearman_interval is not None:
                low, high = self.spearman_interval
                interval = f"  (95% interval {low:+.3f} to {high:+.3f})"
            lines.append(f"  Spearman correlation   {self.spearman:+.3f}{interval}")
        if self.within_one is not None:
            lines.append(f"  Agreement within 1     {self.within_one:.1%}")
        lines.append(f"  Exact agreement        {self.exact:.1%}")
        if self.bias is not None:
            lines.append(f"  Mean bias              {self.bias:+.2f}")
        if self.kappa is not None:
            lines.append(f"  Cohen's kappa          {self.kappa:+.3f}")
        lines += ["", f"  VERDICT: {self.verdict.upper()}"]
        for note in self.notes:
            lines.append(f"    - {note}")
        return "\n".join(lines)


def calibrate(
    judge: Sequence[Hashable],
    human: Sequence[Hashable],
    *,
    categorical: bool = False,
    min_within_one: float = WITHIN_ONE_USABLE,
) -> Calibration:
    """Compare judge scores against human labels and return a verdict.

    Set categorical=True for pass/fail or bucket labels, as words or numbers;
    kappa replaces the rank correlation as the headline number there.

    min_within_one is the share of scores that must land within one point of
    the human. Set it to 0 if you only ever compare responses with each other
    and never report the score itself.
    """
    n = len(judge)
    if n < 3:
        raise ValueError("need at least 3 paired scores to say anything")
    notes: list[str] = []
    if n < 30:
        # Not fatal — small pilots are legitimate — but the reader should know
        # the estimate is noisy before quoting it in a deck.
        notes.append(f"only {n} items — treat these numbers as a pilot, not a result")
    if categorical:
        return _categorical(judge, human, notes)
    return _continuous(judge, human, notes, min_within_one)


def _categorical(
    judge: Sequence[Hashable], human: Sequence[Hashable], notes: list[str]
) -> Calibration:
    kappa = cohens_kappa(judge, human)
    ex = exact_agreement(judge, human)
    if kappa >= 0.80:
        verdict = "good"
    elif kappa >= 0.60:
        verdict = "usable with review"
    else:
        verdict = "not usable"
    if not set(judge) & set(human):
        notes.append(
            f"judge and human share no label (judge: {_some(judge)}; human: "
            f"{_some(human)}) — check that both use the same names"
        )
    if ex > 0.85 and kappa < 0.40:
        notes.append(
            "high raw agreement but near-zero kappa: the judge is likely "
            "predicting the majority class rather than discriminating"
        )
    return Calibration(
        n=len(judge), spearman=None, within_one=None, exact=ex, bias=None,
        kappa=kappa, verdict=verdict, notes=notes,
    )


def _some(labels: Sequence[Hashable]) -> str:
    return ", ".join(sorted({str(x) for x in labels})[:4])


def _different_scales(judge: Sequence[float], human: Sequence[float]) -> bool:
    spread_j, spread_h = max(judge) - min(judge), max(human) - min(human)
    return min(spread_j, spread_h) > 0 and max(spread_j, spread_h) >= 2 * min(spread_j, spread_h)


def _continuous(
    judge: Sequence[float], human: Sequence[float], notes: list[str], min_within_one: float
) -> Calibration:
    n = len(judge)
    rho = spearman(judge, human)
    interval = spearman_interval(rho, n)
    w1 = within_one(judge, human)
    bi = bias(judge, human)

    if rho < SPEARMAN_USABLE:
        verdict = "not usable"
        notes.append(
            "the judge does not order responses the way humans do; fix the "
            "rubric before tuning anything else"
        )
    elif w1 < min_within_one:
        verdict = "not usable"
        notes.append(
            f"ranks agree, but only {w1:.0%} of scores land within one point of the "
            f"human ({min_within_one:.0%} needed), so the score itself means "
            f"something else than it does to a person. If you only compare "
            f"responses with each other, set min_within_one to 0 "
            f"(--min-within-one 0)"
        )
    elif rho >= SPEARMAN_GOOD and w1 >= WITHIN_ONE_USABLE:
        verdict = "good"
    else:
        verdict = "usable with review"
        if w1 < WITHIN_ONE_USABLE:
            notes.append(
                "ranks agree but absolute scores drift: usable for comparing "
                "responses, not for reporting an absolute quality number"
            )

    if interval is not None and interval[0] < SPEARMAN_USABLE <= rho:
        notes.append(
            f"the 95% interval reaches down to {interval[0]:+.2f}, below the "
            f"{SPEARMAN_USABLE:.2f} needed: label more items before relying on this"
        )

    if w1 < WITHIN_ONE_USABLE and _different_scales(judge, human):
        # An offset between two different scales is not a bias to recalibrate.
        notes.append(
            f"judge scores run from {min(judge):g} to {max(judge):g} and human scores "
            f"from {min(human):g} to {max(human):g} — check that both use the same scale"
        )
    elif abs(bi) > BIAS_TOLERANCE:
        direction = "high" if bi > 0 else "low"
        notes.append(
            f"systematic {direction} bias of {bi:+.2f} — recalibrate the rubric "
            f"anchors; this is usually the cheapest fix available"
        )
        # A judge that ranks perfectly but is a point off is not "good": its
        # absolute scores are wrong, and someone will quote them as if they
        # were not. Downgrade rather than let the headline verdict hide it.
        if verdict == "good":
            verdict = "usable with review"
        if rho >= SPEARMAN_USABLE:
            notes.append(
                "ordering is sound, so the offset alone is correctable — do not "
                "rewrite the rubric from scratch"
            )

    return Calibration(
        n=n, spearman=rho, within_one=w1, exact=exact_agreement(judge, human), bias=bi,
        kappa=None, verdict=verdict, notes=notes, spearman_interval=interval,
    )

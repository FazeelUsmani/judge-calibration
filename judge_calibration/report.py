"""Turn paired judge/human scores into a verdict.

The point of this module is the verdict, not the numbers. A calibration run
that prints 0.71 and stops leaves the reader to decide what 0.71 means; this
one says "not usable yet, and here is the likely reason".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from .metrics import bias, cohens_kappa, exact_agreement, spearman, within_one

# Thresholds. These are defaults, not laws — override them per rubric if your
# domain is more or less forgiving. They are deliberately conservative:
# shipping a judge you have not validated is worse than validating twice.
SPEARMAN_USABLE = 0.70
SPEARMAN_GOOD = 0.85
WITHIN_ONE_USABLE = 0.80
BIAS_TOLERANCE = 0.5


@dataclass
class Calibration:
    n: int
    spearman: float
    within_one: float
    exact: float
    bias: float
    kappa: float | None
    verdict: str
    notes: list[str] = field(default_factory=list)

    def passed(self) -> bool:
        return self.verdict != "not usable"

    def format(self) -> str:
        lines = [
            f"Judge calibration on n={self.n} human-labelled items",
            "",
            f"  Spearman correlation   {self.spearman:+.3f}",
            f"  Agreement within 1     {self.within_one:.1%}",
            f"  Exact agreement        {self.exact:.1%}",
            f"  Mean bias              {self.bias:+.2f}",
        ]
        if self.kappa is not None:
            lines.append(f"  Cohen's kappa          {self.kappa:+.3f}")
        lines += ["", f"  VERDICT: {self.verdict.upper()}"]
        for note in self.notes:
            lines.append(f"    - {note}")
        return "\n".join(lines)


def calibrate(
    judge: Sequence[float],
    human: Sequence[float],
    *,
    categorical: bool = False,
) -> Calibration:
    """Compare judge scores against human labels and return a verdict.

    Set categorical=True for pass/fail or bucket labels; kappa replaces the
    rank correlation as the headline number there.
    """
    n = len(judge)
    if n < 3:
        raise ValueError("need at least 3 paired scores to say anything")
    if n < 30:
        # Not fatal — small pilots are legitimate — but the reader should know
        # the estimate is noisy before quoting it in a deck.
        small_sample = True
    else:
        small_sample = False

    rho = spearman(judge, human)
    w1 = within_one(judge, human)
    ex = exact_agreement(judge, human)
    bi = bias(judge, human)
    kappa = cohens_kappa([int(x) for x in judge], [int(x) for x in human]) if categorical else None

    notes: list[str] = []
    if small_sample:
        notes.append(f"only {n} items — treat these numbers as a pilot, not a result")

    if categorical:
        assert kappa is not None
        if kappa >= 0.80:
            verdict = "good"
        elif kappa >= 0.60:
            verdict = "usable with review"
        else:
            verdict = "not usable"
        if ex > 0.85 and kappa < 0.40:
            notes.append(
                "high raw agreement but near-zero kappa: the judge is likely "
                "predicting the majority class rather than discriminating"
            )
    else:
        if rho >= SPEARMAN_GOOD and w1 >= WITHIN_ONE_USABLE:
            verdict = "good"
        elif rho >= SPEARMAN_USABLE and w1 >= WITHIN_ONE_USABLE:
            verdict = "usable with review"
        elif rho >= SPEARMAN_USABLE:
            verdict = "usable with review"
            notes.append(
                "ranks agree but absolute scores drift: usable for comparing "
                "responses, not for reporting an absolute quality number"
            )
        else:
            verdict = "not usable"
            notes.append(
                "the judge does not order responses the way humans do; fix the "
                "rubric before tuning anything else"
            )

    if abs(bi) > BIAS_TOLERANCE:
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

    if rho >= SPEARMAN_USABLE and abs(bi) > BIAS_TOLERANCE:
        notes.append(
            "ordering is sound, so the offset alone is correctable — do not "
            "rewrite the rubric from scratch"
        )

    return Calibration(
        n=n, spearman=rho, within_one=w1, exact=ex, bias=bi, kappa=kappa,
        verdict=verdict, notes=notes,
    )

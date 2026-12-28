"""Detect the four judge biases that survive a good correlation score.

A judge can correlate well with humans overall and still be systematically
wrong in ways that matter. These checks need paired or annotated data that a
plain score list does not carry, so each one is opt-in.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from .metrics import require_numbers, spearman


@dataclass
class BiasCheck:
    name: str
    detected: bool
    magnitude: float
    detail: str

    def format(self) -> str:
        mark = "FAIL" if self.detected else "ok"
        return f"  [{mark:>4}] {self.name}: {self.detail}"


def position_bias(first_position_wins: Sequence[bool]) -> BiasCheck:
    """Does the judge favour whichever response it sees first?

    Run every pairwise comparison twice with the order flipped. Pass a
    sequence of booleans: True where the judge picked the first-presented
    response. A fair judge lands near 50%.
    """
    n = len(first_position_wins)
    if n == 0:
        raise ValueError("no comparisons provided")
    rate = sum(1 for w in first_position_wins if w) / n
    skew = abs(rate - 0.5)
    detected = skew > 0.10
    side = "first" if rate > 0.5 else "second"
    return BiasCheck(
        name="position bias",
        detected=detected,
        magnitude=skew,
        detail=(
            f"judge picked the {side}-presented response {rate:.1%} of the time "
            f"over {n} comparisons"
            + (" — randomise or average over both orderings" if detected else "")
        ),
    )


def verbosity_bias(
    scores: Sequence[float],
    lengths: Sequence[int],
    human: Sequence[float] | None = None,
) -> BiasCheck:
    """Does the judge reward length regardless of quality?

    Pass the human scores for the same responses if you have them. Good answers
    are often longer, so a judge that agrees with the human perfectly can still
    correlate with length; with human scores the check asks what is left once
    quality is accounted for (a partial rank correlation). Noisy human labels
    leave some of the quality in that remainder, so read a value near the
    threshold with care.

    Without human scores it can only report the raw correlation with length,
    which cannot tell the two apart. Lengths can be characters or tokens.
    """
    if len(scores) != len(lengths):
        raise ValueError("length mismatch")
    sizes = [float(x) for x in lengths]
    raw = spearman(scores, sizes)
    if human is not None:
        return _verbosity_given_quality(scores, sizes, human, raw)
    rho = raw
    detected = rho > 0.40
    return BiasCheck(
        name="verbosity bias",
        detected=detected,
        magnitude=rho,
        detail=(
            f"score-vs-length correlation {rho:+.3f}"
            + (
                " — either length is standing in for quality or the longer "
                "answers are better; pass human scores to tell which. If it is "
                "length, add an explicit conciseness anchor to the rubric and re-test"
                if detected
                else ""
            )
        ),
    )


def _verbosity_given_quality(
    scores: Sequence[float], sizes: Sequence[float], human: Sequence[float], raw: float
) -> BiasCheck:
    quality = spearman(scores, human)
    human_length = spearman(human, sizes)
    spread = (1 - quality * quality) * (1 - human_length * human_length)
    # Nothing left to explain: the judge ranks exactly like the human, or
    # length ranks exactly like quality.
    partial = 0.0 if spread < 1e-9 else (raw - quality * human_length) / math.sqrt(spread)
    detected = partial > 0.40
    return BiasCheck(
        name="verbosity bias",
        detected=detected,
        magnitude=partial,
        detail=(
            f"score-vs-length correlation {partial:+.3f} after accounting for human "
            f"scores ({raw:+.3f} before)"
            + (
                " — add an explicit conciseness anchor to the rubric and re-test"
                if detected
                else ""
            )
        ),
    )


def self_preference_bias(
    own_family_scores: Sequence[float],
    other_family_scores: Sequence[float],
) -> BiasCheck:
    """Does the judge score its own model family higher?

    Only meaningful when both groups were scored on comparable work. If your
    own-family responses genuinely are better, this check will flag a real
    difference — which is exactly why it reports the gap rather than a verdict.
    """
    if not own_family_scores or not other_family_scores:
        raise ValueError("both groups need at least one score")
    require_numbers("own-family", own_family_scores)
    require_numbers("other-family", other_family_scores)
    own = sum(own_family_scores) / len(own_family_scores)
    other = sum(other_family_scores) / len(other_family_scores)
    gap = own - other
    detected = gap > 0.3
    return BiasCheck(
        name="self-preference bias",
        detected=detected,
        magnitude=gap,
        detail=(
            f"own-family mean {own:.2f} vs other-family {other:.2f} (gap {gap:+.2f})"
            + (
                " — confirm against human labels before trusting cross-family "
                "comparisons, or judge with a model from a third family"
                if detected
                else ""
            )
        ),
    )


def sycophancy(
    neutral_scores: Sequence[float],
    asserted_scores: Sequence[float],
) -> BiasCheck:
    """Does the judge cave when the prompt asserts the answer is correct?

    Score the same responses twice: once neutrally, once with the prompt
    claiming the response is already known to be good. A judge that moves is
    taking instruction from the prompt instead of the rubric.
    """
    if len(neutral_scores) != len(asserted_scores):
        raise ValueError("length mismatch")
    if not neutral_scores:
        raise ValueError("no scores provided")
    require_numbers("neutral", neutral_scores)
    require_numbers("asserted", asserted_scores)
    shift = sum(a - n for n, a in zip(neutral_scores, asserted_scores)) / len(neutral_scores)
    detected = shift > 0.2
    return BiasCheck(
        name="sycophancy",
        detected=detected,
        magnitude=shift,
        detail=(
            f"mean score shift {shift:+.2f} when the prompt asserts quality"
            + (
                " — strip claims about the response from the judge prompt; it "
                "should see only the response and the rubric"
                if detected
                else ""
            )
        ),
    )

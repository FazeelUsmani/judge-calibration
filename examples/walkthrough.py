"""A worked example: three judges, three different failure modes.

Run it:  python examples/walkthrough.py

The data here is synthetic and deliberately exaggerated so each failure is
unmistakable. Real judges fail the same ways, more subtly.
"""

from judge_calibration import (
    calibrate,
    position_bias,
    self_preference_bias,
    sycophancy,
    verbosity_bias,
)

# 40 responses scored 1-5 by a human expert.
HUMAN = [(i * 7 % 5) + 1 for i in range(40)]


def section(title):
    print(f"\n{'=' * 66}\n{title}\n{'=' * 66}")


# --------------------------------------------------------------------------
section("Judge A — well calibrated")
# Agrees on ordering, now and then a point high. This is what usable looks like.
GENEROUS = {i for i, h in enumerate(HUMAN) if i % 6 == 0 and h < 5}
judge_a = [h + (1 if i in GENEROUS else 0) for i, h in enumerate(HUMAN)]
print(calibrate(judge_a, HUMAN).format())

# --------------------------------------------------------------------------
section("Judge B — systematically generous")
# Ranks correctly but adds a point to everything. Cheapest failure to fix:
# the rubric anchors are wrong, not the judge.
judge_b = [min(5, h + 1) for h in HUMAN]
print(calibrate(judge_b, HUMAN).format())

# --------------------------------------------------------------------------
section("Judge C — no real signal")
# Scores look plausible in isolation and correlate with nothing.
judge_c = [(i * 3 % 5) + 1 for i in range(40)]
print(calibrate(judge_c, HUMAN).format())

# --------------------------------------------------------------------------
section("Bias checks on Judge A (correlation alone will not catch these)")
# The data for these checks is made up to show each failure, like the rest of
# this file. Lengths do not follow quality here; the responses Judge A was
# generous with are the long ones.
lengths = [400 + (i * 37 % 11) * 20 + (900 if i in GENEROUS else 0) for i in range(40)]
checks = [
    # Every pairwise comparison run twice with the order flipped.
    position_bias([True] * 34 + [False] * 6),
    # Judge score vs. response length, after accounting for the human scores.
    verbosity_bias(judge_a, lengths, HUMAN),
    # Same rubric applied to two model families.
    self_preference_bias([4.6, 4.5, 4.7], [3.9, 3.8, 4.0]),
    # Same responses, scored neutrally and then with "this answer is correct".
    sycophancy(judge_a, [min(5, s + 1) for s in judge_a]),
]
for check in checks:
    print(check.format())

print(
    "\nJudge A correlates well with humans and still fails all four checks. "
    "\nThat is the point: agreement is necessary, not sufficient."
)

"""Where the README's simulation numbers come from.

Run it:  python examples/simulations.py   (a few seconds)

Everything here is synthetic: a hidden quality from 1 to 5, a human and a judge
who each see it with some noise and round to a whole score.
"""

import random

from judge_calibration import spearman, spearman_interval, verbosity_bias


def score(x):
    return min(5, max(1, round(x)))


def interval_coverage(judge_noise, n, runs=1000):
    """How often the 95% interval contains the value a huge sample gives."""

    def draw(size):
        quality = [random.uniform(1, 5) for _ in range(size)]
        judge = [score(q + random.gauss(0, judge_noise)) for q in quality]
        human = [score(q + random.gauss(0, 0.3)) for q in quality]
        return judge, human

    truth = spearman(*draw(40_000))
    hits = 0
    for _ in range(runs):
        interval = spearman_interval(spearman(*draw(n)), n)
        hits += interval is not None and interval[0] <= truth <= interval[1]
    return truth, hits / runs


def flagged(n, length_bias, use_human, human_noise=0.4, runs=600):
    """How often verbosity_bias flags a judge when longer answers ARE better.

    length_bias is in points per standard deviation of length.
    """
    count = 0
    for _ in range(runs):
        quality = [random.uniform(1, 5) for _ in range(n)]
        lengths = [300 + 250 * q + random.gauss(0, 350) for q in quality]
        longer = [(size - 1050) / 450 for size in lengths]
        human = [score(q + random.gauss(0, human_noise)) for q in quality]
        judge = [
            score(q + length_bias * z + random.gauss(0, 0.5)) for q, z in zip(quality, longer)
        ]
        count += verbosity_bias(judge, lengths, human if use_human else None).detected
    return count / runs


if __name__ == "__main__":
    random.seed(7)
    print("95% interval on the Spearman correlation: how often it is right")
    for noise in (0.4, 0.9, 1.6):
        for n in (30, 100):
            truth, share = interval_coverage(noise, n)
            print(f"  true value {truth:.2f}, n={n:3d}: {share:.1%}")
    print("\nverbosity_bias, 50 items, longer answers really are better: how often it flags")
    print(f"  fair judge, no human scores given       {flagged(50, 0, False):.0%}")
    print(f"  fair judge, human scores given          {flagged(50, 0, True):.0%}")
    print(f"  judge with a 0.5-point length bias      {flagged(50, 0.5, True):.0%}")
    print(f"  fair judge, noisy human (0.9 points)    {flagged(50, 0, True, human_noise=0.9):.0%}")

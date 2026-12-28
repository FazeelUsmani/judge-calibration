# judge-calibration

Check whether your LLM-as-a-judge actually agrees with humans — and catch the
biases that a good correlation score hides.

Zero dependencies, pure standard library, one command. Built to drop into a CI
job without pulling a scientific stack.

```bash
pip install git+https://github.com/FazeelUsmani/judge-calibration
judge-calibration labels.csv --min-spearman 0.80
```

On the example labels in this repository (`examples/labels.csv`):

```
Judge calibration on n=120 human-labelled items

  Spearman correlation   +0.958  (95% interval +0.935 to +0.972)
  Agreement within 1     100.0%
  Exact agreement        82.5%
  Mean bias              +0.07

  VERDICT: GOOD
```

And on a judge that ranks well but scores high (Judge B in the walkthrough):

```
  VERDICT: USABLE WITH REVIEW
    - systematic high bias of +0.80 — recalibrate the rubric anchors; this is
      usually the cheapest fix available
    - ordering is sound, so the offset alone is correctable — do not rewrite
      the rubric from scratch
```

## Why this exists

Teams ship LLM judges without ever comparing them to human labels. The judge
produces numbers, the numbers go in a dashboard, and nobody asks whether they
mean anything. When someone does check, the usual failure is not that the judge
is bad — it is that nobody knows *how* it is bad, so the whole rubric gets
rewritten when a single anchor was off by a point.

This tool answers two questions:

1. **Does the judge order responses the way a human expert does?**
2. **If it disagrees, is that a fixable offset or a broken rubric?**

## Install

```bash
pip install git+https://github.com/FazeelUsmani/judge-calibration
```

Requires Python 3.10+. No other dependencies, ever — that is a design
constraint, not an accident. (Not on PyPI yet — install from git for now.)

## Use it as a library

```python
from judge_calibration import calibrate

result = calibrate(judge_scores, human_scores)
print(result.format())

if not result.passed():
    raise SystemExit("judge failed calibration")
```

For pass/fail or bucketed labels, as words or numbers, pass `categorical=True`
(`--categorical` on the command line, with `--min-kappa` as the gate) — Cohen's
kappa replaces the rank correlation, because raw accuracy lies on imbalanced
classes:

```python
result = calibrate(judge_labels, human_labels, categorical=True)
```

## Use it as a CI gate

```yaml
- name: Judge calibration
  run: judge-calibration eval/human_labels.csv --min-spearman 0.85
```

The command exits non-zero when the judge fails or the file cannot be read, so
it blocks the merge.
Re-run it after **every model version bump** — judge agreement drifts when the
underlying model changes, and a judge that was calibrated six months ago is an
assumption, not a measurement.

Your CSV needs one row per labelled item:

```csv
judge,human
4,4
2,3
5,5
```

Use `--judge-col` / `--human-col` if your columns are named differently. An item
without a score is an error, with its line number, not a zero.

## What the metrics mean

| Metric | Question it answers | When to worry |
|---|---|---|
| **Spearman** | Does the judge rank responses like a human? | Below 0.70, or when its 95% interval reaches below 0.70 |
| **Within-1** | Is it close on a 1-5 scale? | Below 80% the rubric anchors are ambiguous |
| **Exact agreement** | Identical scores? | Low exact + high within-1 is normal, not a problem |
| **Mean bias** | Is it systematically generous or harsh? | Above ±0.5 — but this is the *easy* fix |
| **Cohen's kappa** | For categories: better than guessing the majority? | Below 0.60; near-zero kappa with high accuracy means it learned nothing |

Spearman is the default rather than exact-match on purpose. A judge that is
consistently one point harsh still ranks correctly, and ranking is what you
use a judge for. The bias number tells you about the offset separately.

## The four biases correlation will not catch

A judge can hit 0.90 Spearman and still be unusable. Each check needs data a
plain score list does not carry, so each is a separate call:

```python
from judge_calibration import (
    position_bias, verbosity_bias, self_preference_bias, sycophancy
)

# Run every pairwise comparison twice with the order flipped.
position_bias(judge_picked_first)          # -> ~50% if fair

# Judge scores vs. response length, once human-judged quality is accounted for.
verbosity_bias(scores, lengths, human)     # -> is length a proxy for quality?

# Same rubric, two model families.
self_preference_bias(own_family, others)   # -> does it favour its own kind?

# Same responses scored neutrally, then with "this answer is correct".
sycophancy(neutral_scores, asserted)       # -> does it take the hint?
```

Each returns a `BiasCheck` with a verdict, a magnitude, and the specific fix.

Good answers are often longer, so give `verbosity_bias` the human scores. In a
simulation where longer answers really were better (50 items, 600 runs), a judge
with no length bias was flagged 93% of the time from the raw correlation and 8%
of the time with human scores. A judge with a real length bias (half a point per
standard deviation of length) was caught 93% of the time.

Two limits. Noisy human labels leave part of the quality in the remainder, so
false alarms rise: 39% in the same simulation when labels were off by most of a
point. And the other three checks compare averages against a fixed threshold
without testing significance, so give them more than a handful of items.

To reproduce these numbers: `python examples/simulations.py`.

Run the worked example to see all of it on synthetic data:

```bash
python examples/walkthrough.py
```

It builds three judges — one well calibrated, one systematically generous, one
with no signal — and shows a judge with 0.97 Spearman failing all four bias
checks, on data made up to trigger each one. Agreement is necessary, not
sufficient.

## Thresholds

The defaults are deliberately conservative:

| Verdict | Continuous | Categorical |
|---|---|---|
| good | Spearman ≥ 0.85, within-1 ≥ 80%, bias ≤ 0.5 | kappa ≥ 0.80 |
| usable with review | Spearman ≥ 0.70, within-1 ≥ 80% | kappa ≥ 0.60 |
| not usable | anything lower | kappa < 0.60 |

They are defaults, not laws. Tighten the gate with `--min-spearman` or
`--min-kappa`. If you only ever compare responses with each other and never
report the score itself, `--min-within-one 0` drops the within-1 rule. Whatever
you choose, write down why, because "we lowered the threshold until it passed"
is a real failure mode.

The interval beside the Spearman correlation uses Fisher's transform with the
Bonett-Wright standard error. In simulations on tied 1-5 scores it covered the
true value about 95% to 99% of the time. The verdict uses the point estimate; a note
tells you when the interval reaches below 0.70.

Fewer than 30 labelled items gets you a pilot warning. The numbers are still
computed; they are just too noisy to quote.

## Practical notes

- **Label 100-300 items to start.** Below that, the interval printed beside the
  correlation is usually wider than the difference you are trying to detect.
- **Have one human label a sample twice**, a week apart. Their self-agreement
  is your realistic ceiling — a judge cannot beat the noise floor of the task,
  and if two humans only agree 70% of the time, demanding 0.95 from a judge is
  incoherent.
- **Recalibrate after every model version bump.** This is the single most
  skipped step.
- **A judge that ranks well but scores high is not broken.** Fix the anchors,
  not the rubric.

## Background

Written by [Fazeel Usmani](https://fazeel.ai), who builds evaluation systems
and agent benchmark harnesses. The thresholds and bias checks here come from
running LLM-judge pipelines at 100K+ judgments a day, where a well-calibrated
judge reached about 0.89 Spearman with expert human labels.

Longer write-ups:

- [LLM-as-a-Judge: When It Works and When It Lies](https://fazeel.ai/blog/llm-as-a-judge-when-it-works-and-when-it-lies)
- [The AI Agent Evaluation Handbook](https://fazeel.ai/ai-agent-evaluation-handbook)

Related open-source work: 5 merged PRs in
[inspect_ai](https://github.com/UKGovernmentBEIS/inspect_ai) (UK AI Security
Institute) and a fail-fast guard in EleutherAI's
[lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness/pull/3734).

## Contributing

Issues and PRs welcome. Two rules: no runtime dependencies, and every metric
gets a test against a hand-computed value rather than against itself.

```bash
git clone https://github.com/FazeelUsmani/judge-calibration
cd judge-calibration
pip install -e ".[dev]"
pytest
```

## License

MIT

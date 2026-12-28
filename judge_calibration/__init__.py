"""judge-calibration — check whether your LLM judge agrees with humans.

Usage:
    from judge_calibration import calibrate
    print(calibrate(judge_scores, human_scores).format())
"""

from .biases import (
    BiasCheck,
    position_bias,
    self_preference_bias,
    sycophancy,
    verbosity_bias,
)
from .metrics import (
    bias,
    cohens_kappa,
    exact_agreement,
    spearman,
    spearman_interval,
    within_one,
)
from .report import Calibration, calibrate

__version__ = "0.2.0"

__all__ = [
    "calibrate",
    "Calibration",
    "spearman",
    "spearman_interval",
    "exact_agreement",
    "within_one",
    "cohens_kappa",
    "bias",
    "BiasCheck",
    "position_bias",
    "verbosity_bias",
    "self_preference_bias",
    "sycophancy",
]

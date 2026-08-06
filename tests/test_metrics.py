"""Metrics are checked against hand-computed values, not against themselves."""

import math

import pytest

from judge_calibration.metrics import (
    bias,
    cohens_kappa,
    exact_agreement,
    spearman,
    within_one,
)


class TestSpearman:
    def test_perfect_positive(self):
        assert spearman([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]) == pytest.approx(1.0)

    def test_perfect_negative(self):
        assert spearman([1, 2, 3, 4, 5], [5, 4, 3, 2, 1]) == pytest.approx(-1.0)

    def test_monotonic_but_not_identical(self):
        # Rank correlation ignores scale: a judge one point harsh still ranks right.
        assert spearman([2, 3, 4, 5, 6], [1, 2, 3, 4, 5]) == pytest.approx(1.0)

    def test_known_value(self):
        # rho = 1 - 6*sum(d^2)/(n(n^2-1)); d = [0,0,1,-1,0] -> 1 - 12/120 = 0.9
        assert spearman([1, 2, 3, 4, 5], [1, 2, 4, 3, 5]) == pytest.approx(0.9)

    def test_ties_use_average_ranks(self):
        # Both middle items tie; correlation stays perfect rather than breaking.
        assert spearman([1, 2, 2, 3], [1, 5, 5, 9]) == pytest.approx(1.0)

    def test_constant_judge_is_zero_not_nan(self):
        result = spearman([3, 3, 3, 3], [1, 2, 3, 4])
        assert result == 0.0
        assert not math.isnan(result)

    def test_rejects_length_mismatch(self):
        with pytest.raises(ValueError, match="length mismatch"):
            spearman([1, 2, 3], [1, 2])

    def test_rejects_tiny_sample(self):
        with pytest.raises(ValueError, match="at least 3"):
            spearman([1, 2], [1, 2])


class TestAgreement:
    def test_exact(self):
        assert exact_agreement([1, 2, 3, 4], [1, 2, 3, 5]) == pytest.approx(0.75)

    def test_within_one_is_looser_than_exact(self):
        judge, human = [1, 2, 3, 4], [2, 3, 4, 5]
        assert exact_agreement(judge, human) == 0.0
        assert within_one(judge, human) == pytest.approx(1.0)

    def test_within_one_counts_both_directions(self):
        assert within_one([5, 1], [4, 2]) == pytest.approx(1.0)


class TestKappa:
    def test_perfect(self):
        assert cohens_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == pytest.approx(1.0)

    def test_majority_class_judge_scores_zero(self):
        # The headline case: 90% accuracy, learned nothing.
        judge = [1] * 10
        human = [1] * 9 + [0]
        assert exact_agreement(judge, human) == pytest.approx(0.9)
        assert cohens_kappa(judge, human) == pytest.approx(0.0)

    def test_worse_than_chance_is_negative(self):
        assert cohens_kappa([1, 1, 0, 0], [0, 0, 1, 1]) < 0

    def test_all_same_label_both_sides(self):
        assert cohens_kappa([1, 1, 1], [1, 1, 1]) == pytest.approx(1.0)


class TestBias:
    def test_high_judge_is_positive(self):
        assert bias([4, 5, 4], [3, 4, 3]) == pytest.approx(1.0)

    def test_low_judge_is_negative(self):
        assert bias([2, 2], [3, 4]) == pytest.approx(-1.5)

    def test_offsetting_errors_cancel(self):
        # Deliberate: mean bias measures systematic offset, not total error.
        assert bias([1, 5], [3, 3]) == pytest.approx(0.0)

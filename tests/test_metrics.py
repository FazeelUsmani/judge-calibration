"""Metrics are checked against hand-computed values, not against themselves."""

import math

import pytest

from judge_calibration.metrics import (
    bias,
    cohens_kappa,
    exact_agreement,
    spearman,
    spearman_interval,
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


class TestSpearmanInterval:
    def test_hand_computed(self):
        # atanh(0.5) = 0.549306; sqrt((1 + 0.125) / 25) = 0.212132; x 1.96 = 0.415779
        low, high = spearman_interval(0.5, 28)
        assert low == pytest.approx(0.13274, abs=1e-4)
        assert high == pytest.approx(0.74654, abs=1e-4)

    def test_narrows_with_more_items(self):
        small, large = spearman_interval(0.8, 30), spearman_interval(0.8, 300)
        assert large[1] - large[0] < small[1] - small[0]

    def test_says_nothing_when_it_cannot(self):
        assert spearman_interval(0.9, 4) is None
        assert spearman_interval(1.0, 40) is None


class TestMissingScores:
    @pytest.mark.parametrize("metric", [spearman, within_one, bias])
    def test_nan_is_an_error_not_a_score(self, metric):
        with pytest.raises(ValueError, match="position 1 is nan"):
            metric([1, float("nan"), 3], [1, 2, 3])

    def test_infinity_is_rejected(self):
        with pytest.raises(ValueError, match="human score at position 2"):
            spearman([1, 2, 3], [1, 2, float("inf")])

    @pytest.mark.parametrize("metric", [within_one, bias, exact_agreement, cohens_kappa])
    def test_empty_is_a_clear_error(self, metric):
        with pytest.raises(ValueError, match="no (scores|labels) provided"):
            metric([], [])


class TestKappaLabels:
    def test_words(self):
        # observed 3/4; expected (2/4 * 3/4) + (2/4 * 1/4) = 0.5; kappa = 0.5
        judge = ["pass", "fail", "pass", "fail"]
        human = ["pass", "pass", "pass", "fail"]
        assert cohens_kappa(judge, human) == pytest.approx(0.5)

    def test_fractions_are_not_cut_to_whole_numbers(self):
        assert cohens_kappa([0.4, 0.6], [0.6, 0.4]) == pytest.approx(-1.0)

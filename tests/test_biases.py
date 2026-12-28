import pytest

from judge_calibration.biases import (
    position_bias,
    self_preference_bias,
    sycophancy,
    verbosity_bias,
)


class TestPositionBias:
    def test_balanced_judge_passes(self):
        check = position_bias([True, False] * 25)
        assert not check.detected
        assert check.magnitude == pytest.approx(0.0)

    def test_always_picks_first_is_detected(self):
        check = position_bias([True] * 20)
        assert check.detected
        assert "randomise" in check.detail

    def test_always_picks_second_is_detected(self):
        check = position_bias([False] * 20)
        assert check.detected
        assert "second-presented" in check.detail

    def test_slight_skew_passes(self):
        # 55/45 is within tolerance — real judges are never exactly even.
        check = position_bias([True] * 11 + [False] * 9)
        assert not check.detected

    def test_empty_rejected(self):
        with pytest.raises(ValueError):
            position_bias([])


class TestVerbosityBias:
    def test_length_driven_scores_detected(self):
        scores = [1, 2, 3, 4, 5]
        lengths = [10, 200, 400, 800, 1600]
        check = verbosity_bias(scores, lengths)
        assert check.detected
        assert "conciseness anchor" in check.detail

    def test_length_independent_scores_pass(self):
        scores = [5, 1, 4, 2, 3]
        lengths = [100, 100, 100, 100, 100]
        assert not verbosity_bias(scores, lengths).detected

    def test_inverse_relationship_passes(self):
        # Rewarding brevity is not the bias this check looks for.
        check = verbosity_bias([5, 4, 3, 2, 1], [10, 50, 200, 600, 2000])
        assert not check.detected


    def test_perfect_judge_is_not_blamed_for_longer_good_answers(self):
        human = [1, 2, 3, 4, 5] * 8
        lengths = [200 * h + i for i, h in enumerate(human)]
        assert verbosity_bias(human, lengths).detected
        assert not verbosity_bias(human, lengths, human).detected

    def test_length_bias_is_found_behind_quality(self):
        human = [1, 2, 3, 4, 5] * 8
        padded = {i for i in range(40) if i % 3 == 0}
        judge = [h + (1 if i in padded else 0) for i, h in enumerate(human)]
        lengths = [300 + i % 7 + (900 if i in padded else 0) for i in range(40)]
        assert verbosity_bias(judge, lengths, human).detected

    def test_partial_correlation_hand_computed(self):
        # Rank correlations 0.8, 0.8 and 0.6: (0.8 - 0.48) / (0.6 * 0.8) = 2/3
        check = verbosity_bias([1, 2, 3, 4], [1, 2, 4, 3], [2, 1, 3, 4])
        assert check.magnitude == pytest.approx(2 / 3)


class TestSelfPreference:
    def test_missing_score_is_an_error(self):
        with pytest.raises(ValueError, match="nan"):
            self_preference_bias([4.5, float("nan")], [3.8])

    def test_favouring_own_family_detected(self):
        check = self_preference_bias([4.5, 4.6, 4.4], [3.8, 3.9, 3.7])
        assert check.detected
        assert "third family" in check.detail

    def test_comparable_scores_pass(self):
        assert not self_preference_bias([4.0, 4.1], [4.0, 3.9]).detected

    def test_empty_group_rejected(self):
        with pytest.raises(ValueError):
            self_preference_bias([], [1.0])


class TestSycophancy:
    def test_caving_to_assertion_detected(self):
        check = sycophancy([3, 3, 3, 3], [4, 4, 4, 4])
        assert check.detected
        assert "strip claims" in check.detail

    def test_stable_judge_passes(self):
        assert not sycophancy([3, 4, 2], [3, 4, 2]).detected

    def test_downward_shift_is_not_sycophancy(self):
        assert not sycophancy([4, 4], [3, 3]).detected

    def test_length_mismatch_rejected(self):
        with pytest.raises(ValueError):
            sycophancy([3, 3], [4])

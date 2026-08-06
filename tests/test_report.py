import pytest

from judge_calibration.report import calibrate


def _paired(n=40, offset=0.0):
    """n items with perfect ordering and an optional constant offset."""
    human = [(i % 5) + 1 for i in range(n)]
    judge = [h + offset for h in human]
    return judge, human


class TestVerdicts:
    def test_perfect_agreement_is_good(self):
        judge, human = _paired()
        result = calibrate(judge, human)
        assert result.verdict == "good"
        assert result.passed()

    def test_reversed_judge_is_not_usable(self):
        human = [(i % 5) + 1 for i in range(40)]
        judge = [6 - h for h in human]
        result = calibrate(judge, human)
        assert result.verdict == "not usable"
        assert not result.passed()

    def test_constant_offset_is_flagged_but_not_fatal(self):
        judge, human = _paired(offset=1.0)
        result = calibrate(judge, human)
        # Ordering is perfect, so the judge is still usable for comparisons —
        # but a one-point offset must not be reported as "good".
        assert result.passed()
        assert result.verdict == "usable with review"
        assert result.bias == pytest.approx(1.0)
        assert any("systematic high bias" in n for n in result.notes)
        assert any("offset alone is correctable" in n for n in result.notes)

    def test_low_bias_judge_still_reaches_good(self):
        # Guard the downgrade above from swallowing every verdict.
        judge, human = _paired(offset=0.0)
        assert calibrate(judge, human).verdict == "good"

    def test_small_sample_is_noted(self):
        judge, human = _paired(n=10)
        result = calibrate(judge, human)
        assert any("pilot" in n for n in result.notes)

    def test_large_sample_has_no_pilot_note(self):
        judge, human = _paired(n=40)
        result = calibrate(judge, human)
        assert not any("pilot" in n for n in result.notes)

    def test_rejects_tiny_sample(self):
        with pytest.raises(ValueError, match="at least 3"):
            calibrate([1, 2], [1, 2])


class TestCategorical:
    def test_majority_class_judge_is_caught(self):
        # 90% raw agreement, zero discrimination. The whole reason kappa exists.
        judge = [1] * 20
        human = [1] * 18 + [0, 0]
        result = calibrate(judge, human, categorical=True)
        assert result.verdict == "not usable"
        assert any("majority class" in n for n in result.notes)

    def test_perfect_categorical_is_good(self):
        judge = [1, 0] * 15
        human = [1, 0] * 15
        result = calibrate(judge, human, categorical=True)
        assert result.verdict == "good"
        assert result.kappa == pytest.approx(1.0)

    def test_kappa_absent_for_continuous(self):
        judge, human = _paired()
        assert calibrate(judge, human).kappa is None


class TestFormatting:
    def test_format_includes_headline_numbers(self):
        judge, human = _paired()
        out = calibrate(judge, human).format()
        assert "Spearman correlation" in out
        assert "VERDICT: GOOD" in out
        assert "n=40" in out

    def test_format_includes_kappa_only_when_categorical(self):
        judge = [1, 0] * 15
        assert "kappa" in calibrate(judge, judge, categorical=True).format()
        j, h = _paired()
        assert "kappa" not in calibrate(j, h).format()

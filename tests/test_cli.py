import pytest

from judge_calibration.cli import main


def _write(tmp_path, rows, header="judge,human"):
    p = tmp_path / "scores.csv"
    p.write_text(header + "\n" + "\n".join(rows) + "\n", encoding="utf-8")
    return p


def test_good_judge_exits_zero(tmp_path, capsys):
    rows = [f"{(i % 5) + 1},{(i % 5) + 1}" for i in range(30)]
    assert main([str(_write(tmp_path, rows))]) == 0
    assert "VERDICT: GOOD" in capsys.readouterr().out


def test_bad_judge_exits_one(tmp_path):
    rows = [f"{5 - (i % 5)},{(i % 5) + 1}" for i in range(30)]
    assert main([str(_write(tmp_path, rows))]) == 1


def test_min_spearman_gate_fails(tmp_path, capsys):
    rows = [f"{(i % 5) + 1},{(i % 5) + 1}" for i in range(30)]
    path = str(_write(tmp_path, rows))
    assert main([path, "--min-spearman", "1.5"]) == 1
    assert "below the required" in capsys.readouterr().err


def test_custom_column_names(tmp_path):
    rows = [f"{(i % 5) + 1},{(i % 5) + 1}" for i in range(30)]
    path = _write(tmp_path, rows, header="model_score,expert")
    assert main([str(path), "--judge-col", "model_score", "--human-col", "expert"]) == 0


def test_missing_column_reports_available(tmp_path):
    path = _write(tmp_path, ["1,1", "2,2", "3,3"])
    with pytest.raises(SystemExit, match="no column named 'nope'"):
        main([str(path), "--judge-col", "nope"])


def test_non_numeric_reports_line_number(tmp_path):
    path = _write(tmp_path, ["1,1", "2,oops", "3,3"])
    with pytest.raises(SystemExit, match="scores.csv:3"):
        main([str(path)])


def test_empty_file_rejected(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("judge,human\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="no rows"):
        main([str(path)])


def test_file_saved_by_excel(tmp_path):
    path = tmp_path / "excel.csv"
    rows = "\n".join(f"{(i % 5) + 1},{(i % 5) + 1}" for i in range(30))
    path.write_text("judge,human\n" + rows + "\n", encoding="utf-8-sig")
    assert main([str(path)]) == 0


@pytest.mark.parametrize("cell", ["nan", "", "inf"])
def test_missing_score_reports_line_number(tmp_path, cell):
    path = _write(tmp_path, ["1,1", f"{cell},2", "3,3"])
    with pytest.raises(SystemExit, match="scores.csv:3"):
        main([str(path)])


def test_missing_file_is_a_message_not_a_traceback(tmp_path):
    with pytest.raises(SystemExit, match="No such file"):
        main([str(tmp_path / "nothing.csv")])


def test_too_few_rows_is_a_message_not_a_traceback(tmp_path):
    with pytest.raises(SystemExit, match="at least 3"):
        main([str(_write(tmp_path, ["1,1", "2,2"]))])


def test_categorical_words(tmp_path, capsys):
    path = str(_write(tmp_path, ["pass,pass", "fail,fail", "pass, pass"] * 11))
    assert main([path, "--categorical"]) == 0
    assert "kappa" in capsys.readouterr().out


def test_categorical_numbers_match_across_formats(tmp_path):
    path = str(_write(tmp_path, ["1,1.0", "0,0", "1.0,1"] * 11))
    assert main([path, "--categorical"]) == 0


def test_categorical_missing_label(tmp_path):
    with pytest.raises(SystemExit, match="scores.csv:3: missing label"):
        main([str(_write(tmp_path, ["pass,pass", ",fail", "fail,fail"])), "--categorical"])


def test_min_kappa_gate(tmp_path, capsys):
    path = str(_write(tmp_path, ["a,a", "b,b", "a,b"] * 11 + ["a,a", "b,b"] * 20))
    assert main([path, "--categorical"]) == 0
    assert main([path, "--categorical", "--min-kappa", "0.95"]) == 1
    assert "below the required" in capsys.readouterr().err


@pytest.mark.parametrize(
    "flags", [["--categorical", "--min-spearman", "0.8"], ["--min-kappa", "0.8"]]
)
def test_gate_that_does_not_fit_the_labels_is_refused(tmp_path, flags):
    # Silently ignoring a gate would let a judge through unchecked.
    with pytest.raises(SystemExit) as e:
        main([str(_write(tmp_path, ["1,1", "2,2", "3,3"])), *flags])
    assert e.value.code == 2


def test_min_within_one_gate(tmp_path):
    path = str(_write(tmp_path, [f"{((i % 5) + 1) * 10},{(i % 5) + 1}" for i in range(30)]))
    assert main([path]) == 1
    assert main([path, "--min-within-one", "0"]) == 0

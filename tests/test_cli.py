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

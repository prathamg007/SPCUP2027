"""Tests of the comparison of evaluation runs with subject-level bootstrap intervals."""

import csv

import numpy as np
import pytest

from chromapulse.eval.cli import main as eval_main
from chromapulse.eval.compare import compare, load_group, parse_group, to_markdown

FIELDS = ["dataset", "record", "subject", "key", "condition", "method", "t", "est", "ref"]


def write_run(path, errors, method="network", extra_method=None, seed=0):
    """Write a run directory with a ``windows.csv`` of known errors.

    ``errors`` maps a condition to the absolute error in bpm of each subject. Every subject
    has five windows; the sign of the error alternates and a little noise is added. One
    extra row without an estimate is appended, which the comparison has to ignore.
    """
    rng = np.random.default_rng(seed)
    path.mkdir(parents=True)
    methods = [method] + ([extra_method] if extra_method else [])
    rows = []
    for condition, subject_errors in errors.items():
        for subject, error in enumerate(subject_errors):
            for window in range(5):
                ref = 70.0 + window
                sign = 1 if (subject + window) % 2 else -1
                for name in methods:
                    rows.append({"dataset": "ubfc", "record": f"s{subject}",
                                 "subject": f"s{subject}", "key": f"ubfc/s{subject}",
                                 "condition": condition, "method": name, "t": window,
                                 "est": ref + sign * (error + rng.normal(0, 0.01)),
                                 "ref": ref})
    rows.append({**rows[0], "est": "nan"})
    with open(path / "windows.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_parse_group():
    """A group specification gives a label, run directories and an optional method."""
    group = parse_group("sep=a,b@network")
    assert group.label == "sep" and [p.name for p in group.runs] == ["a", "b"]
    assert group.method == "network"
    assert parse_group("x=a").method is None
    with pytest.raises(ValueError):
        parse_group("noequals")


def test_point_mae_matches_and_seeds_pool(tmp_path):
    """The runs of a group are pooled and a large paired difference is significant."""
    n = 30
    run_a0 = write_run(tmp_path / "a0", {"clean": [4.0] * n, "fps10": [8.0] * n})
    run_a1 = write_run(tmp_path / "a1", {"clean": [6.0] * n, "fps10": [10.0] * n}, seed=1)
    run_b = write_run(tmp_path / "b", {"clean": [3.0] * n, "fps10": [20.0] * n},
                      extra_method="chrom")
    group_a = load_group(parse_group(f"a={run_a0},{run_a1}"))
    group_b = load_group(parse_group(f"b={run_b}@network"))
    result = compare([group_a, group_b], n_boot=200)
    # The error of group a is the mean of its two runs.
    assert result.point["a"]["clean"] == pytest.approx(5.0, abs=0.05)
    assert result.point["a"]["degraded mean"] == pytest.approx(9.0, abs=0.05)
    difference, _, upper = result.diff[("a", "b")]["fps10"]
    assert difference == pytest.approx(-11.0, abs=0.1) and upper < 0
    assert [round(r["clean"]) for r in result.per_run["a"]] == [4, 6]
    markdown = to_markdown(result)
    assert "degraded mean" in markdown and "*" in markdown and "seed spread" in markdown


def test_noise_level_difference_is_not_significant(tmp_path):
    """A difference at noise level has an interval that contains zero."""
    rng = np.random.default_rng(3)
    n = 40
    # The spread between subjects is large compared with the difference between the runs.
    base = rng.uniform(2, 30, n)
    run_a = write_run(tmp_path / "a", {"c5_full": list(base + rng.normal(0, 1, n))})
    run_b = write_run(tmp_path / "b", {"c5_full": list(base + rng.normal(0, 1, n))})
    result = compare([load_group(parse_group(f"a={run_a}")),
                      load_group(parse_group(f"b={run_b}"))], n_boot=500)
    _, lower, upper = result.diff[("a", "b")]["c5_full"]
    assert lower < 0 < upper


def test_method_must_be_chosen_when_ambiguous(tmp_path):
    """A run that scored several methods requires an explicit method."""
    run = write_run(tmp_path / "r", {"clean": [1.0] * 5}, extra_method="chrom")
    with pytest.raises(ValueError, match="pick one"):
        load_group(parse_group(f"x={run}"))


def test_cli(tmp_path, capsys):
    """The ``compare`` command prints the table and writes it to the output file."""
    run_a = write_run(tmp_path / "a", {"clean": [2.0] * 10, "c7": [12.0] * 10})
    run_b = write_run(tmp_path / "b", {"clean": [3.0] * 10, "c7": [15.0] * 10})
    out = tmp_path / "comparison.md"
    assert eval_main(["compare", "--group", f"a={run_a}", "--group", f"b={run_b}",
                      "--boot", "100", "--out", str(out)]) == 0
    assert "a - b" in out.read_text(encoding="utf-8")
    assert "c7" in capsys.readouterr().out

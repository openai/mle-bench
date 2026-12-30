import json
from dataclasses import asdict

import pytest

from experiments import aggregate_grading_reports as reports


def test_complexity_breakdown_uses_the_same_seeds(tmp_path, capsys):
    # The low split has a second, perfect run. Medium and high have one run.
    all_ids = reports.load_competition_ids("split75")
    low = reports.load_competition_ids("low")
    rows = [asdict(reports.zero_report(cid)) for cid in all_ids]
    for cid in low:
        row = asdict(reports.zero_report(cid))
        row.update(
            gold_medal=True, above_median=True, submission_exists=True, valid_submission=True
        )
        rows.append(row)
    path = tmp_path / "grades.json"
    path.write_text(json.dumps({"competition_reports": rows}))

    reports.main([str(path)], -1, "split75", False, by_complexity=True)
    result = json.loads(capsys.readouterr().out)
    assert set(result) == {"low", "medium", "high", "split75"}
    for name, summary in result.items():
        assert summary["num_seeds_averaged"] == 1
        assert summary["num_competitions_per_seed"] == len(reports.load_competition_ids(name))
        assert summary["metrics"]["any_medal_percentage"]["mean"] == 0

    # With padding the second seed also contributes to every column.
    reports.main([str(path)], -1, "split75", True, by_complexity=True)
    padded = json.loads(capsys.readouterr().out)
    assert all(summary["num_seeds_averaged"] == 2 for summary in padded.values())
    low_score = padded["low"]["metrics"]["any_medal_percentage"]
    assert low_score["mean"] == 50
    assert low_score["standard_error"] == pytest.approx(50)
    assert padded["split75"]["metrics"]["any_medal_percentage"]["mean"] == pytest.approx(
        50 * len(low) / len(all_ids)
    )


def test_complexity_breakdown_respects_requested_seed_count(tmp_path, capsys):
    rows = [asdict(reports.zero_report(cid)) for cid in reports.load_competition_ids("split75")]
    path = tmp_path / "grades.json"
    path.write_text(json.dumps({"competition_reports": rows * 2}))

    reports.main([str(path)], 1, "split75", False, by_complexity=True)
    result = json.loads(capsys.readouterr().out)
    assert all(summary["num_seeds_averaged"] == 1 for summary in result.values())

    with pytest.raises(ValueError, match="Requested 3 seeds"):
        reports.main([str(path)], 3, "split75", False, by_complexity=True)

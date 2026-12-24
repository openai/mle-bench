import json
from types import SimpleNamespace

import pandas as pd
import pytest

from mlebench.grade import validate_submission
from mlebench.grade_helpers import Grader


def score_submission(submission, answers):
    assert isinstance(answers, (list, pd.DataFrame))
    return submission["score"].iloc[0]


@pytest.mark.parametrize(
    "score, expected",
    [(0.5, True), (float("nan"), False), (float("inf"), False), (float("-inf"), False)],
)
@pytest.mark.parametrize("answers_format", ["csv", "jsonl"])
def test_validation_loads_answers_and_rejects_nonfinite_scores(
    tmp_path, monkeypatch, score, expected, answers_format
):
    monkeypatch.setattr(
        "mlebench.grade.is_dataset_prepared", lambda *args, **kwargs: True
    )
    submission = tmp_path / "submission.csv"
    pd.DataFrame({"score": [score]}).to_csv(submission, index=False)
    answers = tmp_path / f"answers.{answers_format}"
    if answers_format == "csv":
        answers.write_text("answer\n1\n", encoding="utf-8")
    else:
        answers.write_text(json.dumps({"answer": 1}) + "\n", encoding="utf-8")

    competition = SimpleNamespace(
        id="synthetic",
        grader=Grader("synthetic", f"{__name__}:score_submission"),
        answers=answers,
    )
    valid, _ = validate_submission(submission, competition)

    assert valid is expected

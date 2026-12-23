from types import SimpleNamespace

import pandas as pd
import pytest

from mlebench.grade import validate_submission
from mlebench.grade_helpers import Grader


def score_from_submission(submission, answers):
    return submission["score"].iloc[0]


@pytest.fixture
def grader():
    return Grader("test", f"{__name__}:score_from_submission")


@pytest.mark.parametrize("score", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_scores_are_invalid(grader, score):
    assert grader(pd.DataFrame({"score": [score]}), pd.DataFrame()) is None


@pytest.mark.parametrize("score", [0.0, -0.123456])
def test_finite_scores_are_rounded(grader, score):
    assert grader(pd.DataFrame({"score": [score]}), pd.DataFrame()) == round(score, 5)


def test_validation_rejects_nonfinite_score(grader, tmp_path, monkeypatch):
    monkeypatch.setattr("mlebench.grade.is_dataset_prepared", lambda *args, **kwargs: True)
    submission = tmp_path / "submission.csv"
    submission.write_text("score\ninf\n")
    answers = tmp_path / "answers.csv"
    answers.write_text("score\n1\n")
    competition = SimpleNamespace(grader=grader, answers=answers)

    valid, message = validate_submission(submission, competition)

    assert not valid
    assert "non-finite" in message

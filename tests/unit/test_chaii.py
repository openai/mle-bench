from io import StringIO

import pandas as pd
import pytest

from mlebench.grade_helpers import InvalidSubmissionError
from mlebench.utils import import_fn, read_csv

grade = import_fn("mlebench.competitions.chaii-hindi-and-tamil-question-answering.grade:grade")


def test_single_word_vocabulary():
    answers = pd.DataFrame({"id": [1, 2], "PredictionString": ["भारत", "भारत"]})
    submission = pd.DataFrame({"id": [1, 2], "PredictionString": ["भारत भारत", None]})

    assert grade(submission, answers) == 0.5


def test_numeric_predictions_from_csv():
    answers = pd.DataFrame({"id": [1, 2], "PredictionString": ["1947", "சென்னை"]})
    submission = read_csv(StringIO("id,PredictionString\n2,2023\n1,1947\n"))

    assert grade(submission, answers) == 0.5


def test_mean_word_jaccard():
    answers = pd.DataFrame({"id": [1, 2, 3], "PredictionString": ["New दिल्ली", "தமிழ்", None]})
    submission = pd.DataFrame(
        {"id": [2, 1, 3], "PredictionString": ["தமிழ்", "new  new city", None]}
    )

    assert grade(submission, answers) == pytest.approx((1 / 3 + 1 + 0) / 3)


def test_mismatched_ids():
    answers = pd.DataFrame({"id": [1], "PredictionString": ["भारत"]})
    submission = pd.DataFrame({"id": [2], "PredictionString": ["भारत"]})

    with pytest.raises(InvalidSubmissionError, match="IDs"):
        grade(submission, answers)

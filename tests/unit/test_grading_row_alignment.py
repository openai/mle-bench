from importlib import import_module

import pandas as pd
import pytest

from mlebench.grade_helpers import InvalidSubmissionError

quest = import_module("mlebench.competitions.google-quest-challenge.grade")
hm = import_module("mlebench.competitions.h-and-m-personalized-fashion-recommendations.grade")


@pytest.fixture
def quest_answers():
    return pd.DataFrame({"qa_id": [1, 2, 3], **{c: [0.0, 0.5, 1.0] for c in quest.CLASSES}})


@pytest.mark.parametrize("ids", [[1, 2, 4], [1, 2, 2]])
def test_quest_rejects_wrong_ids_even_with_the_right_row_count(quest_answers, ids):
    submission = quest_answers.assign(qa_id=ids)
    with pytest.raises(InvalidSubmissionError, match="qa_id"):
        quest.grade(submission, quest_answers)


def test_quest_scores_shuffled_predictions_by_id(quest_answers):
    assert quest.grade(quest_answers.iloc[::-1], quest_answers) == pytest.approx(1.0)


@pytest.fixture
def hm_answers():
    return pd.DataFrame({"customer_id": ["a", "b"], "prediction": ["101", "202"]})


@pytest.mark.parametrize("repeated_prediction", ["101", "202"])
def test_hm_rejects_duplicate_customers(hm_answers, repeated_prediction):
    submission = pd.DataFrame(
        {"customer_id": ["a", "a", "b"], "prediction": ["101", repeated_prediction, "303"]}
    )
    with pytest.raises(InvalidSubmissionError, match="customer_id"):
        hm.grade(submission, hm_answers)


def test_hm_rejects_duplicates_even_for_customers_without_purchases(hm_answers):
    submission = pd.DataFrame(
        {"customer_id": ["a", "b", "c", "c"], "prediction": ["101", "202", "303", "303"]}
    )
    with pytest.raises(InvalidSubmissionError, match="customer_id"):
        hm.grade(submission, hm_answers)


def test_hm_still_ignores_customers_without_purchases(hm_answers):
    submission = pd.DataFrame(
        {"customer_id": ["b", "c", "a"], "prediction": ["999 202", "303", "101"]}
    )
    assert hm.grade(submission, hm_answers) == pytest.approx(0.75)

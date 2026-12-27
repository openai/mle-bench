import pandas as pd
import pytest

from mlebench.grade_helpers import Grader, InvalidSubmissionError
from mlebench.utils import import_fn

grade = import_fn("mlebench.competitions.uw-madison-gi-tract-image-segmentation.grade:grade")


def make_answers() -> pd.DataFrame:
    # Two slices with two classes each, on 4x4 images. Every mask is a
    # single distinct pixel so a misaligned pairing changes the score.
    return pd.DataFrame(
        {
            "id": [
                "case1_day1_slice_0001",
                "case1_day1_slice_0001",
                "case1_day1_slice_0002",
                "case1_day1_slice_0002",
            ],
            "class": ["large_bowel", "stomach", "large_bowel", "stomach"],
            "predicted": ["1 1", "2 1", "15 1", "16 1"],
            "image_height": [4, 4, 4, 4],
            "image_width": [4, 4, 4, 4],
        }
    )


def make_perfect_submission(answers: pd.DataFrame) -> pd.DataFrame:
    return answers[["id", "class", "predicted"]].copy()


def test_perfect_submission_scores_one():
    answers = make_answers()
    assert grade(make_perfect_submission(answers), answers.copy()) == pytest.approx(1.0)


def test_row_order_does_not_change_score():
    answers = make_answers()
    submission = make_perfect_submission(answers).iloc[::-1].reset_index(drop=True)
    assert grade(submission, answers.copy()) == pytest.approx(1.0)


def test_row_order_with_mixed_image_dimensions():
    # Two case-days with different image shapes (2x3 and 4x2). Reordering
    # either frame must not pair a mask with the other case-day's
    # dimensions when the RLE strings are decoded.
    answers = pd.DataFrame(
        {
            "id": [
                "case1_day1_slice_0001",
                "case1_day1_slice_0001",
                "case2_day1_slice_0001",
                "case2_day1_slice_0001",
            ],
            "class": ["large_bowel", "stomach", "large_bowel", "stomach"],
            "predicted": ["1 1", "6 1", "2 1", "8 1"],
            "image_height": [2, 2, 4, 4],
            "image_width": [3, 3, 2, 2],
        }
    )
    submission = make_perfect_submission(answers)
    reversed_answers = answers.iloc[::-1].reset_index(drop=True)
    reversed_submission = submission.iloc[::-1].reset_index(drop=True)
    assert grade(submission.copy(), reversed_answers) == pytest.approx(1.0)
    assert grade(reversed_submission, answers.copy()) == pytest.approx(1.0)


def test_missing_rows_are_rejected():
    answers = make_answers()
    submission = make_perfect_submission(answers).iloc[:2]
    with pytest.raises(InvalidSubmissionError):
        grade(submission, answers.copy())


def test_extra_rows_are_rejected():
    answers = make_answers()
    submission = make_perfect_submission(answers)
    extra = submission.iloc[[0]].copy()
    extra["id"] = "case1_day1_slice_0003"
    submission = pd.concat([submission, extra], ignore_index=True)
    with pytest.raises(InvalidSubmissionError):
        grade(submission, answers.copy())


def test_duplicate_rows_are_rejected():
    answers = make_answers()
    submission = make_perfect_submission(answers)
    submission = pd.concat([submission, submission.iloc[[0]]], ignore_index=True)
    with pytest.raises(InvalidSubmissionError):
        grade(submission, answers.copy())


def test_duplicate_replacing_another_row_is_rejected():
    answers = make_answers()
    submission = make_perfect_submission(answers)
    submission.loc[3, ["id", "class", "predicted"]] = submission.loc[
        0, ["id", "class", "predicted"]
    ].values
    with pytest.raises(InvalidSubmissionError):
        grade(submission, answers.copy())


def test_wrong_class_label_is_rejected():
    answers = make_answers()
    submission = make_perfect_submission(answers)
    submission.loc[3, "class"] = "small_bowel"
    with pytest.raises(InvalidSubmissionError):
        grade(submission, answers.copy())


def test_missing_id_is_rejected():
    answers = make_answers()
    submission = make_perfect_submission(answers)
    submission.loc[0, "id"] = None
    with pytest.raises(InvalidSubmissionError):
        grade(submission, answers.copy())


def test_grader_returns_none_for_subset_submission():
    answers = make_answers()
    submission = make_perfect_submission(answers).iloc[:1]
    grader = Grader(
        "dice-hausdorff-combo",
        "mlebench.competitions.uw-madison-gi-tract-image-segmentation.grade:grade",
    )
    assert grader(submission, answers.copy()) is None


def test_grading_does_not_mutate_inputs():
    answers = make_answers()
    submission = make_perfect_submission(answers).iloc[::-1].reset_index(drop=True)
    submission_before = submission.copy(deep=True)
    answers_before = answers.copy(deep=True)
    grade(submission, answers)
    pd.testing.assert_frame_equal(submission, submission_before)
    pd.testing.assert_frame_equal(answers, answers_before)

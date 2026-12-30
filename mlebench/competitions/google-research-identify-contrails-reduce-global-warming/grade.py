import numpy as np
from pandas import DataFrame

from mlebench.competitions.utils import rle_decode
from mlebench.grade_helpers import InvalidSubmissionError


def grade(submission: DataFrame, answers: DataFrame) -> float:
    expected_answer_columns = ["record_id", "encoded_pixels", "height", "width"]
    expected_submission_columns = ["record_id", "encoded_pixels"]

    assert set(answers.columns) == set(
        expected_answer_columns
    ), f"Expected answers to have columns {expected_answer_columns}, but got {answers.columns} instead!"

    if not set(expected_submission_columns).issubset(set(submission.columns)):
        raise InvalidSubmissionError(
            f"Expected submission to have columns {expected_submission_columns}, but got {submission.columns} instead!"
        )

    if len(submission) != len(answers):
        raise InvalidSubmissionError(
            f"Expected submission to have {len(answers)} rows, but got {len(submission)} instead!"
        )

    submission = submission.sort_values(by="record_id")
    answers = answers.sort_values(by="record_id")

    if (submission["record_id"].values != answers["record_id"].values).any():
        raise InvalidSubmissionError(
            f"Expected submission to have the same record_id's as answers, but got a different set of record_id's!"
        )

    # Replace "-" in "encoded_pixels" with ""
    submission["encoded_pixels"] = submission["encoded_pixels"].replace("-", "")
    answers["encoded_pixels"] = answers["encoded_pixels"].replace("-", "")

    y_preds_rle = submission["encoded_pixels"].values
    y_trues_rle, y_true_height, y_true_width = (
        answers["encoded_pixels"].values,
        answers["height"].values,
        answers["width"].values,
    )

    # Global Dice weights pixels across the whole test set. Accumulate its
    # numerator and denominator before dividing, keeping only one pair of masks.
    intersection = 0
    foreground = 0
    for pred_rle, true_rle, height, width in zip(
        y_preds_rle, y_trues_rle, y_true_height, y_true_width
    ):
        height, width = int(height), int(width)
        true_mask = rle_decode(true_rle, height=height, width=width)
        try:
            pred_mask = rle_decode(pred_rle, height=height, width=width)
        except (AssertionError, ValueError) as e:
            raise InvalidSubmissionError(f"Error decoding RLE masks: {e}") from e

        intersection += np.count_nonzero(pred_mask & true_mask)
        foreground += np.count_nonzero(pred_mask) + np.count_nonzero(true_mask)

    return 2 * intersection / foreground if foreground else np.nan

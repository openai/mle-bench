from math import fsum

from pandas import DataFrame

from mlebench.grade_helpers import InvalidSubmissionError


def word_jaccard(prediction: str, answer: str) -> float:
    """Compute the competition's word-level score for a single question."""
    predicted = set(prediction.lower().split())
    expected = set(answer.lower().split())
    common = len(predicted & expected)
    total = len(predicted) + len(expected) - common
    # Preserve the previous zero score for a pair of empty answers.
    return common / total if total else 0.0


def prepare_for_grading(
    submission: DataFrame, answers: DataFrame, target_column: str
) -> tuple[list[str], list[str]]:
    """Validate and align answer strings by question ID."""

    if len(submission) != len(answers):
        raise InvalidSubmissionError("Submission should be the same length as the answers")
    if target_column not in submission.columns:
        raise InvalidSubmissionError(f"Submission must have a `{target_column}` column")
    if "id" not in submission.columns:
        raise InvalidSubmissionError("Submission must have an `id` column")
    assert target_column in answers.columns, f"Answers must have a `{target_column}` column"
    assert "id" in answers.columns, "Answers must have an `id` column"

    submission = submission.sort_values("id")
    answers = answers.sort_values("id")

    if (submission["id"].values != answers["id"].values).any():
        raise InvalidSubmissionError("Submission does not contain same IDs as test")

    # CSV parsing can infer a numeric dtype for predictions consisting entirely of dates or counts.
    predictions = submission[target_column].astype("string").fillna("").tolist()
    targets = answers[target_column].astype("string").fillna("").tolist()
    return predictions, targets


def grade(submission: DataFrame, answers: DataFrame) -> float:
    predictions, targets = prepare_for_grading(submission, answers, "PredictionString")
    return fsum(word_jaccard(p, t) for p, t in zip(predictions, targets)) / len(targets)

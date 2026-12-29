from bisect import bisect
from typing import Any

import pandas as pd

from mlebench.grade_helpers import InvalidSubmissionError


def kendall_tau(ground_truth: list[list[Any]], predictions: list[list[Any]]) -> float:
    """
    Computes the Kendall Tau correlation between
    - `ground_truth`: a list of lists, where each sublist contains the ground truth order of items
    - `predictions`: a list of lists, where each sublist contains the predicted order of items

    See: https://www.kaggle.com/code/ryanholbrook/competition-metric-kendall-tau-correlation
    """

    # Actually O(N^2), but fast in practice for our data
    def count_inversions(a):
        inversions = 0
        sorted_so_far = []
        for i, u in enumerate(a):  # O(N)
            j = bisect(sorted_so_far, u)  # O(log N)
            inversions += i - j
            sorted_so_far.insert(j, u)  # O(N)
        return inversions

    total_inversions = 0  # total inversions in predicted ranks across all instances
    total_2max = 0  # maximum possible inversions across all instances
    for gt, pred in zip(ground_truth, predictions):
        # Each cell must occur exactly once. Consume its rank as we read the prediction.
        positions = {cell: i for i, cell in enumerate(gt)}
        try:
            ranks = [positions.pop(cell) for cell in pred]
        except KeyError as e:
            raise InvalidSubmissionError(f"Unknown or repeated cell id: {e}") from e
        total_inversions += count_inversions(ranks)
        n = len(gt)
        total_2max += n * (n - 1)
    return 1 - 4 * total_inversions / total_2max


def prepare_for_metric(submission: pd.DataFrame, answers: pd.DataFrame) -> dict:
    if len(submission) != len(answers):
        raise InvalidSubmissionError("Submission and answers must have the same length")
    if "id" not in submission.columns or "cell_order" not in submission.columns:
        raise InvalidSubmissionError("Submission must have 'id' and 'cell_order' columns")
    if set(submission["id"]) != set(answers["id"]):
        raise InvalidSubmissionError("Submission and answers must have the same ids")

    # Align notebooks by id and split the space-separated cell ids in each column.
    ground_truth = answers.sort_values("id")["cell_order"].astype(str).str.split().tolist()
    predictions = (
        submission.sort_values("id")["cell_order"].astype(str).fillna("").str.split().tolist()
    )
    for gt, pred in zip(ground_truth, predictions):
        if len(gt) != len(pred):
            raise InvalidSubmissionError("Ground truth and predictions must have the same length")
    return {
        "ground_truth": ground_truth,
        "predictions": predictions,
    }


def grade(submission: pd.DataFrame, answers: pd.DataFrame) -> float:
    kendall_tau_inputs = prepare_for_metric(submission, answers)
    return kendall_tau(**kendall_tau_inputs)

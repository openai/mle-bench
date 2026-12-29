from itertools import permutations

import pandas as pd
import pytest

from mlebench.competitions.AI4Code.grade import grade, kendall_tau, prepare_for_metric
from mlebench.grade_helpers import InvalidSubmissionError


def test_prepare_for_metric_aligns_notebooks_and_keeps_answer_order():
    answers = pd.DataFrame({"id": ["a", "b"], "cell_order": ["x y z", "p q"]})
    submission = pd.DataFrame({"id": ["b", "a"], "cell_order": ["q p", "y x z"]})

    assert prepare_for_metric(submission, answers) == {
        "ground_truth": [["x", "y", "z"], ["p", "q"]],
        "predictions": [["y", "x", "z"], ["q", "p"]],
    }
    # Two inversions across four pairs, not the mean of the two notebook scores.
    assert grade(submission, answers) == 0


@pytest.mark.parametrize("order", ["x x z", "x y other", "x y", None])
def test_rejects_non_permutations(order):
    answers = pd.DataFrame({"id": ["a"], "cell_order": ["x y z"]})
    submission = pd.DataFrame({"id": ["a"], "cell_order": [order]})

    with pytest.raises(InvalidSubmissionError):
        grade(submission, answers)


def test_kendall_tau_matches_pairwise_disagreements():
    cells = ["d", "b", "a", "c"]
    for prediction in permutations(cells):
        disagreements = sum(
            prediction.index(x) > prediction.index(y)
            for i, x in enumerate(cells)
            for y in cells[i + 1 :]
        )
        assert kendall_tau([cells], [list(prediction)]) == pytest.approx(1 - 2 * disagreements / 6)

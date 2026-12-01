import math

import pandas as pd
import pytest

from mlebench.grade_helpers import Grader, InvalidSubmissionError


@pytest.fixture
def grader():
    return Grader(
        "mean-column-wise-rmsle",
        "mlebench.competitions.nomad2018-predict-transparent-conductors.grade:grade",
    )


@pytest.fixture
def answers():
    return pd.DataFrame(
        {"id": [30, 10, 20], "formation_energy_ev_natom": [0, 1, 3], "bandgap_energy_ev": [7, 3, 1]}
    )


def test_nomad_score_follows_material_ids(grader, answers):
    submission = answers.copy()
    submission.loc[0, "formation_energy_ev_natom"] = 1
    expected = math.log(2) / (2 * math.sqrt(3))
    for order in ([0, 1, 2], [2, 0, 1]):
        reordered = submission.iloc[order].reset_index(drop=True)
        assert grader(reordered, answers) == round(expected, 5)


@pytest.mark.parametrize("ids", [[30, 30, 20], [30, 10, 99], [30, 10, None], None])
def test_nomad_rejects_invalid_material_ids(grader, answers, ids):
    submission = answers.drop(columns="id")
    if ids is not None:
        submission["id"] = ids
    with pytest.raises(InvalidSubmissionError):
        grader.grade_fn(submission, answers)

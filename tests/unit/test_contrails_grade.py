from importlib import import_module

import numpy as np
import pandas as pd
import pytest

from mlebench.grade_helpers import InvalidSubmissionError

contrails = import_module(
    "mlebench.competitions.google-research-identify-contrails-reduce-global-warming.grade"
)


def frames(truth, predictions):
    answers = pd.DataFrame(
        {"record_id": range(len(truth)), "height": 2, "width": 3, "encoded_pixels": truth}
    )
    submission = pd.DataFrame({"record_id": range(len(predictions)), "encoded_pixels": predictions})
    return submission.iloc[::-1], answers


def test_global_dice_counts_pixels_across_records():
    # One perfect single-pixel mask, one five-pixel miss and one false positive.
    # Averaging per-image scores would give 1/3.
    submission, answers = frames(["1 1", "2 5", "-"], ["1 1", "-", "4 1"])
    assert contrails.grade(submission, answers) == 2 / 8


def test_no_foreground_preserves_undefined_score():
    assert np.isnan(contrails.grade(*frames(["-", ""], ["", "-"])))


def test_grades_different_image_sizes_without_stacking():
    submission, answers = frames(["1 2", "8 1"], ["2 1", "8 1"])
    answers.loc[1, "width"] = 4
    assert contrails.grade(submission, answers) == 4 / 5


@pytest.mark.parametrize("invalid", ["1 3 2 2", "invalid"])
def test_decode_errors_are_attributed_to_the_submission(invalid):
    with pytest.raises(InvalidSubmissionError, match="Error decoding RLE"):
        contrails.grade(*frames(["1 1"], [invalid]))


def test_bad_reference_is_not_a_submission_error():
    with pytest.raises(AssertionError, match="Overlapping"):
        contrails.grade(*frames(["1 3 2 2"], ["1 1"]))

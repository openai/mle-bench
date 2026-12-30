from importlib import import_module
from itertools import product

import numpy as np
import pandas as pd
import pytest

from mlebench.competitions.utils import rle_decode
from mlebench.grade_helpers import InvalidSubmissionError


@pytest.mark.parametrize("rle", ["1", "1 1 4", "1 1 3 1 5", "6 2", "7 1", f"2 {2**63 - 1}"])
def test_reject_incomplete_or_out_of_bounds_runs(rle):
    with pytest.raises(AssertionError):
        rle_decode(rle, height=2, width=3)


@pytest.mark.parametrize("height,width", [(2, 3), (3, 2)])
def test_all_small_masks_as_single_pixel_runs(height, width):
    # Include adjacent runs and the last pixel in both orientations.
    for bits in product((False, True), repeat=height * width):
        rle = " ".join(f"{i} 1" for i, active in enumerate(bits, 1) if active)
        expected = np.array(bits).reshape((height, width), order="F")
        np.testing.assert_array_equal(rle_decode(rle, height, width), expected)


def test_run_ending_at_last_pixel():
    mask = rle_decode("2 5", height=2, width=3)
    np.testing.assert_array_equal(mask, [[False, True, True], [True, True, True]])


@pytest.mark.parametrize("rle", ["1 1 4", "10201 2"])
def test_tgs_reports_invalid_submission(rle):
    tgs = import_module("mlebench.competitions.tgs-salt-identification-challenge.grade")
    answers = pd.DataFrame({"id": ["sample"], "rle_mask": ["1 1"]})
    with pytest.raises(InvalidSubmissionError, match="Error decoding RLE masks"):
        tgs.grade(answers.assign(rle_mask=rle), answers)

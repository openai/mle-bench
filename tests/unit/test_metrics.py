import pytest

from mlebench.metrics import average_precision_at_k, mean_average_precision_at_k


def test_mean_average_precision_at_k_rejects_length_mismatch():
    with pytest.raises(ValueError, match="same length"):
        mean_average_precision_at_k([{1}, {2}], [[1]], k=5)

    with pytest.raises(ValueError, match="same length"):
        mean_average_precision_at_k([{1}], [[1], [2]], k=5)


def test_mean_average_precision_at_k_still_scores_matching_inputs():
    assert mean_average_precision_at_k([{1}, {2}], [[1], [3]], k=5) == 0.5


def test_average_precision_at_k_rejects_non_positive_k():
    with pytest.raises(ValueError, match="k must be at least 1"):
        average_precision_at_k({1}, [1], k=0)

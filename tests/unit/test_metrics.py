import pytest

from mlebench.metrics import mean_average_precision_at_k


@pytest.mark.parametrize(
    "actual,predicted",
    [
        ([{"a"}, {"b"}], [["a"]]),
        ([{"a"}], [["a"], ["b"]]),
    ],
)
def test_map_rejects_unpaired_rows(actual, predicted):
    with pytest.raises(ValueError):
        mean_average_precision_at_k(actual, predicted, k=2)


def test_map_averages_all_paired_rows():
    actual = [{"a"}, {"b"}]
    predicted = [["a"], ["c", "b"]]
    assert mean_average_precision_at_k(actual, predicted, k=2) == pytest.approx(0.75)

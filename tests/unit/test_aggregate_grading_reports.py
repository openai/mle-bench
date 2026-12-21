import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

_SCRIPT = Path(__file__).resolve().parents[2] / "experiments" / "aggregate_grading_reports.py"
_spec = importlib.util.spec_from_file_location("aggregate_grading_reports", _SCRIPT)
agg = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = agg
_spec.loader.exec_module(agg)


def _seeds(per_comp_medal: list[list[bool]]) -> list[list[agg.CompetitionReport]]:
    """per_comp_medal[seed][competition] -> gold medal flag."""
    return [
        [
            agg.CompetitionReport(
                competition_id=f"c{j}",
                gold_medal=bool(m),
                silver_medal=False,
                bronze_medal=False,
                above_median=bool(m),
                submission_exists=True,
                valid_submission=True,
            )
            for j, m in enumerate(seed)
        ]
        for seed in per_comp_medal
    ]


def test_seed_sem_is_zero_but_competition_se_is_not_when_seeds_agree():
    # Three identical seeds: half the competitions always medal, half never.
    seeds = _seeds([[1] * 37 + [0] * 38] * 3)
    seed_metrics = [agg.calculate_metrics_for_a_seed(s) for s in seeds]
    result = agg.average_metrics_across_seeds(seed_metrics, 75, seeds=seeds)

    gold = result.metrics["gold_medal_percentage"]
    assert gold.standard_error == 0.0  # "± 0.00": the seeds agreed
    # Bernoulli(p = 37/75) over 75 competitions: SE = 100 * sqrt(p (1 - p) / 75) ~ 5.8
    expected = 100 * np.sqrt((37 / 75) * (38 / 75) / 75)
    assert gold.competition_standard_error == pytest.approx(expected, rel=0.05)


def test_competition_se_matches_binomial_for_independent_seeds():
    rng = np.random.default_rng(0)
    seeds = _seeds((rng.random((3, 75)) < 0.6).astype(int).tolist())
    ses = agg.competition_bootstrap_standard_errors(seeds, n_bootstrap=5000)
    per_comp = np.mean([[r.gold_medal for r in s] for s in seeds], axis=0)
    expected = 100 * per_comp.std(ddof=0) / np.sqrt(75)
    assert ses["gold_medal_percentage"] == pytest.approx(expected, rel=0.05)


def test_competition_se_is_optional():
    seeds = _seeds([[1, 0, 1, 0]] * 2)
    seed_metrics = [agg.calculate_metrics_for_a_seed(s) for s in seeds]
    result = agg.average_metrics_across_seeds(seed_metrics, 4)
    assert result.metrics["gold_medal_percentage"].competition_standard_error is None

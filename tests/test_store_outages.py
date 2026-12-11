from dataclasses import replace
import json

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pandas as pd
import pytest

from sheaf_consistency.forecasting.aggregation import aggregation_sheaf
from sheaf_consistency.forecasting.data import METADATA, grouped_sales_panel, synthetic_sales
from sheaf_consistency.forecasting.experiment import run_backtest
from sheaf_consistency.forecasting.outages import (
    GAP_FRACTIONS,
    estimate_constraint_weights,
    item_subtraction,
    matched_gap_scores,
    store_outage_masks,
)
from sheaf_consistency.forecasting.reconciliation import soft_reconcile


def test_outage_hides_every_store_only_row_across_all_leads():
    panel = synthetic_sales(items=3, stores=3, days=28)
    hidden = store_outage_masks(panel)["store_1"]
    hidden_bottom = panel.metadata["store_id"].to_numpy() == "store_1"
    assert_array_equal(hidden[:panel.sheaf.n_bottom], hidden_bottom)
    assert hidden[np.asarray(panel.levels) == "state"].sum() == 1
    assert not hidden[np.asarray(panel.levels) == "item"].any()
    forecasts = panel.sales[:, -7:].astype(float)
    observed = np.where(hidden[:, None], np.nan, forecasts)

    assert_allclose(item_subtraction(panel, observed, hidden), forecasts)


def test_item_subtraction_preserves_unrecoverable_bottom_forecasts_as_missing():
    metadata = pd.DataFrame([
        ("shared", "dept", "cat", "A", "state"),
        ("only_A_1", "dept", "cat", "A", "state"),
        ("only_A_2", "dept", "cat", "A", "state"),
        ("shared", "dept", "cat", "B", "state"),
    ], columns=METADATA)
    panel = grouped_sales_panel(metadata, np.array([[1, 3], [2, 4], [5, 6], [7, 8]]))
    hidden = store_outage_masks(panel)["A"]
    observed = np.where(hidden[:, None], np.nan, panel.sales)
    ambiguity = np.array([0.0, 1.0, -1.0, 0.0])
    assert_allclose((panel.sheaf.summing @ ambiguity)[~hidden], 0.0)

    recovered = item_subtraction(panel, observed, hidden)

    assert_allclose(recovered[[0, 3]], panel.sales[[0, 3]])
    assert np.isnan(recovered[[1, 2]]).all()


def test_constraint_weights_shrink_and_normalize_training_disagreement():
    sheaf = aggregation_sheaf(3, [(0, 1), (0, 1, 2)])
    errors = np.array([[0.0, 0.0, 0.0, 1.0, 10.0], [0.0, 0.0, 0.0, -1.0, -10.0]])
    weights, gap = estimate_constraint_weights(sheaf, errors)

    assert_allclose(weights.mean(), 1.0)
    assert weights[0] > weights[1] > 0
    assert_allclose(gap, np.sqrt(np.mean((sheaf.normalized_constraints @ errors.T) ** 2)))
    zero_weights, zero_gap = estimate_constraint_weights(sheaf, np.zeros_like(errors))
    assert_array_equal(zero_weights, [1.0, 1.0])
    assert zero_gap == 0.0


@pytest.mark.parametrize("normalize", [False, True])
def test_weighted_soft_fit_uses_the_same_tie_break_in_underdetermined_case(normalize):
    sheaf = aggregation_sheaf(3, [(0, 1, 2), (0,), (2,)])
    y = np.array([np.nan, np.nan, 3.0, 11.0, np.nan, 6.0])
    present = np.isfinite(y)
    relative_weights = np.array([0.2, 1.0, 1.8])
    normalized = sheaf.normalized_constraints.toarray()
    raw = sheaf.constraints.toarray()
    constraints = normalized if normalize else raw / np.sqrt(np.mean(np.sum(raw ** 2, axis=1)))
    reference_norms = np.sqrt(present + np.sum(normalized ** 2, axis=0))
    design = np.vstack((np.eye(len(y))[present], np.sqrt(2 * relative_weights[:, None]) * constraints))
    target = np.concatenate((y[present], np.zeros(len(relative_weights))))
    expected = np.linalg.lstsq(design / reference_norms, target, rcond=None)[0] / reference_norms

    fitted = soft_reconcile(
        sheaf, y, 2.0, normalize_rows=normalize, constraint_weights=relative_weights, common_scaling=True
    )

    assert_allclose(fitted, expected, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("normalize", [False, True])
def test_soft_elimination_matches_stacked_fit_for_identified_bottoms(normalize):
    sheaf = aggregation_sheaf(3, [(0, 1), (1, 2), (0, 1, 2)])
    forecasts = np.array([
        [np.nan, 1.0], [3.0, 2.0], [7.0, np.nan],
        [5.0, np.nan], [8.0, 9.0], [13.0, 15.0],
    ])
    precision = np.array([2.0, 3.0, 2.0, 1.0, 0.1, 0.3])
    options = dict(normalize_rows=normalize, constraint_weights=np.array([0.25, 1.0, 1.75]))

    stacked = soft_reconcile(sheaf, forecasts, 0.1, precision, **options)
    reduced = soft_reconcile(sheaf, forecasts, 0.1, precision, common_scaling=True, **options)

    assert_allclose(reduced, stacked, rtol=1e-9, atol=1e-9)


def test_matched_gaps_use_only_bracketed_targets():
    rows = [
        {"method": f"{variant} {strength}", "normalized_rms_gap": gap, "masked_bottom_rmsse": score}
        for variant in ("Soft", "Raw", "Reliability")
        for strength, gap, score in [(0.1, 0.4, 4.0), (1.0, 0.15, 1.5)]
    ]
    matched, = matched_gap_scores(rows, 1.0)
    assert matched["target_fraction"] == GAP_FRACTIONS[1]
    assert_allclose([score["masked_bottom_rmsse"] for score in matched["methods"].values()], 2.5)


def test_store_outage_backtest_uses_only_training_to_prepare_runs():
    panel = synthetic_sales(items=3, stores=2, days=70)
    origin = 63
    settings = dict(compare_store_outages=True, regularizations=(0.1, 1, 10), noise_scale=0.5)
    baseline = run_backtest(panel, [origin], 7, **settings)
    modified = panel.sales.copy()
    modified[:, origin:] += 20
    changed = run_backtest(replace(panel, sales=modified), [origin], 7, **settings)
    json.dumps(baseline, allow_nan=False)

    assert baseline["diagnostics"] == changed["diagnostics"]
    assert {r["scenario"] for r in baseline["results"]} == {"clean", "noise only", "store outage"}
    assert {r["store"] for r in baseline["results"] if r["scenario"] == "store outage"} == {"store_0", "store_1"}
    for left, right in zip(baseline["results"], changed["results"], strict=True):
        assert left["max_abs_gap"] == right["max_abs_gap"]
        if left["scenario"] == "store outage":
            assert left["masked_bottom_forecast_coverage"] == 1
            assert left["masked_bottom_mae"] != right["masked_bottom_mae"]
        if left["method"] == "Bounded MinT":
            assert left["negative_forecasts"] == 0
            assert_allclose(left["max_abs_gap"], 0, atol=1e-9)


def test_outage_checkpoint_resumes_failed_fit_and_reuses_selected_store(tmp_path, monkeypatch):
    from sheaf_consistency.forecasting import experiment

    panel = synthetic_sales(items=3, stores=2, days=70)
    settings = dict(
        compare_store_outages=True,
        regularizations=(1.0,),
        noise_scale=0,
        outage_checkpoint=tmp_path,
    )
    measure = experiment._measure
    attempts = 0

    def fail_second_fit(solve, profile_memory):
        nonlocal attempts
        attempts += 1
        if attempts == 2:
            raise RuntimeError("Fixture did not converge")
        return measure(solve, profile_memory)

    monkeypatch.setattr(experiment, "_measure", fail_second_fit)
    partial = run_backtest(panel, [63], 7, outage_stores=("store_0",), **settings)
    assert attempts == 7
    assert len(partial["outage_failures"]) == 1
    assert partial["outage_failures"][0]["method"] == "Bounded MinT"
    assert partial["outage_cases"][0]["methods_completed"] == 6
    assert not partial["matched_gaps"]
    assert len(list(tmp_path.glob("*/*.failed.json"))) == 1

    attempts = 0

    def record_fit(solve, profile_memory):
        nonlocal attempts
        attempts += 1
        return measure(solve, profile_memory)

    monkeypatch.setattr(experiment, "_measure", record_fit)
    resumed = run_backtest(panel, [63], 7, **settings)
    assert attempts == 14
    assert not resumed["outage_failures"]
    assert resumed["outage_checkpoint_run"] == partial["outage_checkpoint_run"]
    assert [case["methods_completed"] for case in resumed["outage_cases"]] == [6, 7, 7]
    assert {r.get("store") for r in resumed["results"]} == {None, "store_0", "store_1"}
    for row in partial["results"]:
        assert row in resumed["results"]


def test_outage_checkpoint_uses_a_new_run_for_changed_sales(tmp_path):
    panel = synthetic_sales(items=3, stores=2, days=70)
    settings = dict(
        compare_store_outages=True,
        regularizations=(1.0,),
        noise_scale=0,
        outage_stores=("store_0",),
        outage_checkpoint=tmp_path,
    )
    first = run_backtest(panel, [63], 7, **settings)
    again = run_backtest(panel, [63], 7, **settings)
    assert first["results"] == again["results"]

    modified = panel.sales.copy()
    modified[:, 63:] += 1
    changed = run_backtest(replace(panel, sales=modified), [63], 7, **settings)
    assert first["outage_checkpoint_run"] != changed["outage_checkpoint_run"]
    assert first["results"][0]["mae"] != changed["results"][0]["mae"]

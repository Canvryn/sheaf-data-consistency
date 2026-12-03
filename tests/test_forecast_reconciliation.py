from dataclasses import replace
import json

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest
from scipy.optimize import nnls

from sheaf_consistency.forecasting.aggregation import aggregation_sheaf
from sheaf_consistency.forecasting.data import synthetic_sales
from sheaf_consistency.forecasting.experiment import (
    _mint_objective,
    backtest_origins,
    fit_base_forecasts,
    run_backtest,
)
from sheaf_consistency.forecasting.reconciliation import (
    ForecastErrorCovariance,
    estimate_covariance,
    exact_reconcile,
    mint_reconcile,
    soft_reconcile,
)


def test_sum_relation_has_an_incidence_coboundary():
    sheaf = aggregation_sheaf(2, [(0, 1)])
    delta = np.array([
        [1, 0, 0, -1, 0],
        [0, 1, 0, 0, -1],
        [0, 0, 1, -1, -1],
    ])
    assert_array_equal(sheaf.coboundary.toarray(), delta)
    assert_array_equal(sheaf.constraints.toarray(), [[1, 1, -1]])
    assert_array_equal(sheaf.coboundary @ sheaf.lift([10, 14, 30]), [0, 0, 6])
    coherent = sheaf.lift([10, 14, 24])
    assert_array_equal(sheaf.coboundary @ coherent, [0, 0, 0])
    assert_array_equal(sheaf.laplacian() @ coherent, np.zeros(5))
    arbitrary = np.array([10, 14, 30, 11, 13])
    assert_array_equal(sheaf.laplacian() @ arbitrary, delta.T @ delta @ arbitrary)


@pytest.mark.parametrize("group", [(), (0, 0), (0, 2), (-1, 1)])
def test_aggregation_rejects_invalid_groups(group):
    with pytest.raises(ValueError):
        aggregation_sheaf(2, [group])


def test_overlapping_groups_share_the_same_coherent_subspace():
    sheaf = aggregation_sheaf(3, [(0, 1), (1, 2), (0, 1, 2)])
    summing = sheaf.summing.toarray()
    constraints = sheaf.constraints.toarray()
    assert_array_equal(constraints @ summing, np.zeros((3, 3)))
    assert np.linalg.matrix_rank(constraints) == 3
    assert np.linalg.matrix_rank(sheaf.coboundary.toarray()) == sheaf.coboundary.shape[1] - 3
    assert_array_equal(summing @ [2, 3, 7], [2, 3, 7, 5, 10, 12])


def test_eliminating_relation_stalks_gives_the_normalized_penalty():
    sheaf = aggregation_sheaf(3, [(0, 1), (1, 2), (0, 1, 2)])
    y = np.array([2, 3, 7, 8, 11, 18])
    delta = sheaf.coboundary.toarray()
    residual = delta[:, :len(y)] @ y
    local = np.linalg.lstsq(delta[:, len(y):], -residual, rcond=None)[0]
    assert np.linalg.norm(delta @ np.concatenate((y, local))) ** 2 == pytest.approx(
        np.linalg.norm(sheaf.normalized_constraints @ y) ** 2
    )


def test_ols_and_soft_reconciliation_have_hand_computed_solutions():
    sheaf = aggregation_sheaf(2, [(0, 1)])
    forecasts = np.array([10, 14, 30])
    assert_allclose(exact_reconcile(sheaf, forecasts), [12, 16, 28], atol=1e-10)
    assert_allclose(soft_reconcile(sheaf, forecasts, 0), forecasts)
    assert_allclose(soft_reconcile(sheaf, forecasts, 1), [11, 15, 29], atol=1e-10)
    assert_allclose(soft_reconcile(sheaf, forecasts, 100_000), [12, 16, 28], atol=3e-5, rtol=0)


def test_weighted_exact_matches_a_dense_constraint_projection():
    sheaf = aggregation_sheaf(3, [(0, 1), (1, 2), (0, 1, 2)])
    y = np.array([[2, 6], [3, 7], [7, 2], [8, 4], [11, 5], [18, 30]])
    precision = np.array([1e-5, 2, 1, 1.5, 3e5, 3])
    cov = np.diag(1 / precision)
    constraints = sheaf.constraints.toarray()
    adjustment = cov @ constraints.T @ np.linalg.solve(constraints @ cov @ constraints.T, constraints @ y)
    x = exact_reconcile(sheaf, y, precision)
    assert_allclose(x, y - adjustment, atol=2e-8, rtol=2e-8)
    assert_allclose(constraints @ x, np.zeros((3, 2)), atol=1e-10)


@pytest.mark.parametrize(
    ("forecast_scale", "precision_scale"), [(1.0, 1.0), (1e-12, 1e-20), (1e12, 1e20)]
)
def test_nonnegative_bound_changes_weighted_solution(forecast_scale, precision_scale):
    sheaf = aggregation_sheaf(2, [(0, 1)])
    forecasts = forecast_scale * np.array([1, 10, 2])
    precision = precision_scale * np.array([2, 3, 1])

    assert exact_reconcile(sheaf, forecasts, precision)[0] < 0
    x = exact_reconcile(sheaf, forecasts, precision, nonnegative=True)

    # At the active lower bound for A, B minimizes 3(B - 10)^2 + (B - 2)^2.
    assert_allclose(x / forecast_scale, [0, 8, 8], atol=1e-9, rtol=0)
    assert (x >= 0).all()
    assert_allclose(sheaf.constraints @ (x / forecast_scale), [0], atol=1e-10)


def test_nonnegative_bound_preserves_feasible_unconstrained_solution():
    sheaf = aggregation_sheaf(2, [(0, 1)])
    forecasts = np.array([[10, 2], [14, 3], [30, 5]])
    expected = exact_reconcile(sheaf, forecasts)

    assert (expected >= 0).all()
    x = exact_reconcile(sheaf, forecasts, nonnegative=True)

    assert_allclose(x, expected, atol=1e-10, rtol=0)


def test_nonnegative_reconciliation_with_a_missing_forecast():
    sheaf = aggregation_sheaf(2, [(0, 1)])
    forecasts = np.array([10, np.nan, 3])
    precision = np.array([2, 5, 1])

    x = exact_reconcile(sheaf, forecasts, precision, nonnegative=True)

    # Only A and the total contribute to the objective. At B=0, A=(2*10+3)/3.
    assert_allclose(x, [23 / 3, 0, 23 / 3], atol=1e-9, rtol=0)
    assert (x >= 0).all()
    assert_allclose(sheaf.constraints @ x, [0], atol=1e-10)


def test_nonnegative_reconciliation_can_release_an_initially_active_bound():
    sheaf = aggregation_sheaf(3, [(0, 1), (1, 2)])
    forecasts = np.array([4, 61, 22, 0, 0])

    assert_allclose(exact_reconcile(sheaf, forecasts)[:3], [-10, 24, -1])
    x = exact_reconcile(sheaf, forecasts, nonnegative=True)

    # The constrained minimizer makes C positive even though unconstrained C is negative.
    assert_allclose(x, [0, 20, 1, 20, 21], atol=1e-10)


def test_missing_forecast_can_be_inferred_from_observed_values():
    sheaf = aggregation_sheaf(2, [(0, 1)])
    y = np.array([10, np.nan, 30])
    assert_allclose(exact_reconcile(sheaf, y), [10, 20, 30], atol=1e-10)
    assert_allclose(soft_reconcile(sheaf, y, 1), [10, 20, 30], atol=1e-10)
    with pytest.raises(ValueError, match="positive precision"):
        exact_reconcile(sheaf, np.full(3, np.nan))


def test_scale_matched_raw_penalty_changes_relative_fanout_weights():
    sheaf = aggregation_sheaf(3, [(0,), (0, 1, 2)])
    forecast = np.array([2, 3, 7, 8, 18])
    raw = sheaf.constraints.toarray()
    scaled = raw / np.sqrt(3.0)
    normalized = sheaf.normalized_constraints.toarray()
    assert np.linalg.norm(scaled) == pytest.approx(np.linalg.norm(normalized))
    expected = np.linalg.solve(np.eye(sheaf.n_series) + scaled.T @ scaled, forecast)
    fitted = soft_reconcile(sheaf, forecast, 1, normalize_rows=False)
    assert_allclose(fitted, expected, atol=1e-10)
    assert not np.allclose(fitted, soft_reconcile(sheaf, forecast, 1))


@pytest.mark.parametrize("missing", [False, True])
def test_mint_matches_dense_generalized_least_squares(missing):
    sheaf = aggregation_sheaf(3, [(0, 1), (1, 2), (0, 1, 2)])
    rng = np.random.default_rng(21)
    factors = rng.normal(size=(20, 2))
    errors = factors @ rng.normal(size=(2, sheaf.n_series)) + rng.normal(size=(20, sheaf.n_series))
    alpha = 0.4
    estimated = estimate_covariance(errors, alpha)
    sample = np.cov(errors, rowvar=False)
    shrinkage_cov = (1 - alpha) * sample + alpha * np.diag(np.diag(sample))
    assert_allclose(np.diag(estimated.diagonal) + estimated.factors @ estimated.factors.T, shrinkage_cov)
    y = np.array([2, 3, 7, 8, 11, 18], dtype=float)
    if missing:
        y[[1, 4]] = np.nan
    observed = np.isfinite(y)
    summing = sheaf.summing.toarray()
    cholesky = np.linalg.cholesky(shrinkage_cov[np.ix_(observed, observed)])
    design = np.linalg.solve(cholesky, summing[observed])
    target = np.linalg.solve(cholesky, y[observed])
    expected = summing @ np.linalg.lstsq(design, target, rcond=None)[0]
    assert_allclose(mint_reconcile(sheaf, y, estimated), expected, atol=1e-8, rtol=1e-8)


@pytest.mark.parametrize("forecasts", ([1.0, 10.0, 2.0], [10.0, np.nan, 3.0]), ids=["complete", "missing"])
def test_nonnegative_mint_matches_dense_bounded_reference(forecasts):
    sheaf = aggregation_sheaf(2, [(0, 1)])
    y = np.asarray(forecasts)
    diagonal = np.array([0.25, 2.0, 0.5])
    factors = np.array([[1.0, 1.0], [0.5, -0.2], [-2.0, 0.8]])
    covariance = ForecastErrorCovariance(diagonal + (factors**2).sum(axis=1), diagonal, factors)

    observed = np.isfinite(y)
    observed_factors = factors[observed]
    observed_covariance = np.diag(diagonal[observed]) + observed_factors @ observed_factors.T
    summing = sheaf.summing.toarray()[observed]
    cholesky = np.linalg.cholesky(observed_covariance)
    design = np.linalg.solve(cholesky, summing)
    target = np.linalg.solve(cholesky, y[observed])
    expected_bottom, _ = nnls(design, target)
    expected_auxiliary = observed_factors.T @ np.linalg.solve(
        observed_covariance, summing @ expected_bottom - y[observed]
    )
    # This fixture exercises both an active forecast bound and signed auxiliary variables.
    assert np.any(mint_reconcile(sheaf, y, covariance)[:sheaf.n_bottom] < 0)
    assert np.any(expected_auxiliary < 0)

    reconciled = mint_reconcile(sheaf, y, covariance, nonnegative=True)

    assert_allclose(reconciled, sheaf.summing @ expected_bottom, atol=1e-8, rtol=1e-8)
    assert np.all(reconciled >= 0)
    assert_allclose(sheaf.constraints @ reconciled, [0.0], atol=1e-10)


def test_nonnegative_mint_preserves_feasible_unconstrained_forecasts():
    sheaf = aggregation_sheaf(2, [(0, 1)])
    diagonal = np.array([0.25, 2.0, 0.5])
    factors = np.array([[1.0, 1.0], [0.5, -0.2], [-2.0, 0.8]])
    covariance = ForecastErrorCovariance(diagonal + (factors**2).sum(axis=1), diagonal, factors)
    forecasts = np.array([[10, 4], [14, 7], [30, 11]])
    expected = mint_reconcile(sheaf, forecasts, covariance)

    assert np.all(expected > 0)
    assert_allclose(
        mint_reconcile(sheaf, forecasts, covariance, nonnegative=True), expected, atol=1e-8, rtol=1e-8
    )


def test_nonnegative_mint_matches_bounded_wls_with_diagonal_covariance():
    sheaf = aggregation_sheaf(2, [(0, 1)])
    diagonal = np.array([0.5, 1 / 3, 1.0])
    covariance = ForecastErrorCovariance(diagonal, diagonal, np.empty((sheaf.n_series, 0)))
    forecasts = np.array([[1.0, 10.0], [10.0, np.nan], [2.0, 3.0]])

    assert_array_equal(
        mint_reconcile(sheaf, forecasts, covariance, nonnegative=True),
        exact_reconcile(sheaf, forecasts, 1.0 / diagonal, nonnegative=True),
    )


@pytest.mark.parametrize("missing", [False, True])
def test_mint_objective_matches_dense_covariance(missing):
    diagonal = np.array([0.25, 2.0, 0.5])
    factors = np.array([[1.0, 1.0], [0.5, -0.2], [-2.0, 0.8]])
    dense = np.diag(diagonal) + factors @ factors.T
    covariance = ForecastErrorCovariance(np.diag(dense), diagonal, factors)
    observations = np.array([[1.0, 4.0], [10.0, 7.0], [2.0, 11.0]])
    forecast = np.array([[0.0, 4.0], [5.0, 6.0], [5.0, 10.0]])
    if missing:
        observations[1, 0] = np.nan
        observations[2, 1] = np.nan

    expected = 0.0
    for fitted, base in zip(forecast.T, observations.T):
        mask = np.isfinite(base)
        residual = fitted[mask] - base[mask]
        expected += residual @ np.linalg.solve(dense[np.ix_(mask, mask)], residual)
    assert_allclose(_mint_objective(forecast, observations, covariance), expected, rtol=1e-12)


def test_mint_bounds_comparison_clips_bottom_and_scores_all_leads():
    panel = synthetic_sales(days=120)
    horizon = 14
    origin, = backtest_origins(panel.sales.shape[1], horizon, folds=1)
    sheaf = panel.sheaf
    base = fit_base_forecasts(panel.sales[:, :origin], horizon)
    covariance = estimate_covariance(base.calibration_errors)
    unconstrained = mint_reconcile(sheaf, base.forecasts, covariance)
    clipped = sheaf.summing @ np.maximum(unconstrained[:sheaf.n_bottom], 0.0)
    truth = panel.sales[:, origin:]

    report = run_backtest(panel, [origin], horizon, missing_rate=0, noise_scale=0, compare_mint_bounds=True)
    baseline, bounded, heuristic = report["results"]
    assert [row["method"] for row in report["results"]] == ["MinT", "Bounded MinT", "Clipped MinT"]
    assert baseline["negative_forecasts"] == np.count_nonzero(unconstrained < 0) > 0
    assert bounded["negative_forecasts"] == heuristic["negative_forecasts"] == 0
    assert_allclose(heuristic["mae"], np.abs(clipped - truth).mean(), rtol=1e-10)
    assert_allclose([row["max_abs_gap"] for row in report["results"]], 0, atol=1e-9)
    assert baseline["mint_objective"] < bounded["mint_objective"] < heuristic["mint_objective"]


def test_holdout_values_change_scores_without_changing_forecast_diagnostics():
    panel = synthetic_sales(items=3, stores=2, days=100)
    origin, = backtest_origins(panel.sales.shape[1], horizon=7, folds=1)
    report = run_backtest(panel, [origin], 7, regularizations=(1.0,), missing_rate=1)
    json.dumps(report, allow_nan=False)
    modified = panel.sales.copy()
    modified[:, origin:] += 100
    changed = run_backtest(replace(panel, sales=modified), [origin], 7, regularizations=(1.0,), missing_rate=1)
    assert report["diagnostics"] == changed["diagnostics"]
    for left, right in zip(report["results"], changed["results"]):
        assert left["max_abs_gap"] == right["max_abs_gap"]
        if left["mae"] is not None:
            assert left["mae"] != right["mae"]
        else:
            assert left["method"] == "Base" and left["scenario"] == "damaged"
            assert 0 < left["forecast_coverage"] < 1

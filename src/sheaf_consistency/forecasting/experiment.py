"""Leakage-free rolling backtests for grouped forecast reconciliation."""

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter
import tracemalloc

import numpy as np

from sheaf_consistency.forecasting.data import SalesPanel
from sheaf_consistency.forecasting.reconciliation import (
    ForecastErrorCovariance,
    estimate_covariance,
    exact_reconcile,
    mint_reconcile,
    soft_reconcile,
)


@dataclass(frozen=True)
class BaseForecasts:
    forecasts: np.ndarray
    calibration_errors: np.ndarray
    methods: np.ndarray


BASE_METHODS = ("weekly naive", "7-day mean", "28-day mean", "4-week weekday mean")


def fit_base_forecasts(training: np.ndarray, horizon: int) -> BaseForecasts:
    """Select a model per series and estimate errors on later training blocks."""
    training = np.asarray(training)
    if horizon < 1 or training.ndim != 2 or training.shape[1] < 28 + 4 * horizon:
        raise ValueError("Each split needs 28 history days and four training blocks of horizon length.")
    last_train_day = training.shape[1]
    first_block = last_train_day - 4 * horizon
    validation_loss = np.zeros((len(BASE_METHODS), len(training)))
    series = np.arange(len(training))

    for cutoff in (first_block, first_block + horizon):
        candidates = _candidate_forecasts(training[:, :cutoff], horizon)
        actual = training[:, cutoff:cutoff + horizon]
        validation_loss += np.mean(np.abs(candidates - actual), axis=2)
    selected = np.argmin(validation_loss, axis=0)

    errors = []
    for cutoff in (first_block + 2 * horizon, first_block + 3 * horizon):
        candidates = _candidate_forecasts(training[:, :cutoff], horizon)
        actual = training[:, cutoff:cutoff + horizon]
        errors.append((actual - candidates[selected, series]).T)
    forecasts = _candidate_forecasts(training, horizon)[selected, series]
    return BaseForecasts(forecasts, np.concatenate(errors), np.asarray(BASE_METHODS)[selected])


def _candidate_forecasts(training: np.ndarray, horizon: int) -> np.ndarray:
    weekdays = np.arange(horizon) % 7
    recent = training[:, -28:]
    weekday_means = recent.reshape(len(training), 4, 7).mean(axis=1, dtype=float)
    return np.stack((
        recent[:, -7:][:, weekdays],
        np.repeat(recent[:, -7:].mean(axis=1, keepdims=True, dtype=float), horizon, axis=1),
        np.repeat(recent.mean(axis=1, keepdims=True, dtype=float), horizon, axis=1),
        weekday_means[:, weekdays],
    ))


def backtest_origins(days: int, horizon: int, folds: int) -> list[int]:
    """Return disjoint holdouts, with the final one ending on the last day."""
    if horizon < 1 or folds < 1 or days < 28 + (folds + 4) * horizon:
        raise ValueError("Use positive folds and horizon with enough days for training and holdouts.")
    return [days - remaining * horizon for remaining in range(folds, 0, -1)]


def run_backtest(
    panel: SalesPanel,
    origins: list[int],
    horizon: int,
    regularizations: tuple[float, ...] = (0.1, 1.0, 10.0),
    shrinkage: float = 0.5,
    missing_rate: float = 0.15,
    noise_scale: float = 0.5,
    seed: int = 42,
    revenue_weights: dict[int, np.ndarray] | None = None,
    profile_memory: bool = False,
    compare_raw_penalty: bool = False,
    compare_wls_bounds: bool = False,
    compare_mint_bounds: bool = False,
) -> dict:
    if compare_mint_bounds and (compare_wls_bounds or compare_raw_penalty):
        raise ValueError("The MinT bounds comparison requires its own run.")
    if not 0 <= missing_rate <= 1 or not np.isfinite(noise_scale) or noise_scale < 0:
        raise ValueError("Missing rate must be in [0, 1] and noise scale must be finite and nonnegative.")
    if horizon < 1 or not origins or min(origins) < 28 + 4 * horizon or max(origins) + horizon > panel.sales.shape[1]:
        raise ValueError("Every origin must have enough training days and a complete holdout.")
    regularizations = tuple(sorted(set(regularizations)))
    if any(not np.isfinite(value) or value < 0 for value in regularizations):
        raise ValueError("Regularization values must be finite and nonnegative.")

    sheaf = panel.sheaf
    rng = np.random.default_rng(seed)
    rows = []
    diagnostics = []
    for origin in origins:
        training = panel.sales[:, :origin]
        truth = panel.sales[:, origin:origin + horizon]
        base = fit_base_forecasts(training, horizon)
        covariance = estimate_covariance(base.calibration_errors, shrinkage)
        precision = 1.0 / covariance.variances
        relative_precision = precision / np.median(precision)
        rmsse_scale = _rmsse_scale(training)
        weights = revenue_weights[origin] if revenue_weights is not None else None
        recent_volume = training[:sheaf.n_bottom, -28:].sum(axis=1, dtype=float)
        if recent_volume.sum() == 0:
            recent_volume.fill(1)
        shares = recent_volume / recent_volume.sum()

        cases = {"clean": base.forecasts}
        if missing_rate or noise_scale:
            damaged = base.forecasts.copy()
            # Preserve the total and the bottom forecasts needed by the two simple baselines.
            internal = damaged[panel.total_index + 1:]
            internal += rng.normal(size=internal.shape) * (
                noise_scale * np.sqrt(covariance.variances[panel.total_index + 1:, None])
            )
            internal[rng.random(internal.shape) < missing_rate] = np.nan
            cases["damaged"] = damaged

        diagnostics.append({
            "origin": origin,
            "base_methods": dict(Counter(base.methods.tolist())),
            "largest_base_gaps": _largest_gaps(panel, base.forecasts, origin),
            "covariance_mib": (covariance.diagonal.nbytes + covariance.factors.nbytes) / 2**20,
        })
        for scenario, observations in cases.items():
            def wls() -> np.ndarray:
                return exact_reconcile(sheaf, observations, relative_precision)

            methods: dict[str, Callable[[], np.ndarray]]
            if compare_wls_bounds:
                methods = {
                    "WLS": wls,
                    "Bounded WLS": lambda: exact_reconcile(
                        sheaf, observations, relative_precision, nonnegative=True
                    ),
                    "Clipped WLS": lambda: sheaf.summing @ np.maximum(wls()[:sheaf.n_bottom], 0.0),
                }
            elif compare_mint_bounds:
                distinct, restore = _distinct_forecast_columns(observations)

                def mint(nonnegative: bool = False) -> np.ndarray:
                    return mint_reconcile(sheaf, distinct, covariance, nonnegative=nonnegative)

                def clipped_mint() -> np.ndarray:
                    bottom = mint()[:sheaf.n_bottom]
                    return (sheaf.summing @ np.maximum(bottom, 0.0))[:, restore]

                methods = {
                    "MinT": lambda: mint()[:, restore],
                    "Bounded MinT": lambda: mint(nonnegative=True)[:, restore],
                    "Clipped MinT": clipped_mint,
                }
            else:
                methods = {
                    "Base": lambda: observations,
                    "Bottom-up": lambda: sheaf.summing @ observations[:sheaf.n_bottom],
                    "Top-down": lambda: sheaf.summing @ (shares[:, None] * observations[panel.total_index]),
                    "OLS": lambda: exact_reconcile(sheaf, observations),
                    "WLS": wls,
                    "MinT": lambda: mint_reconcile(sheaf, observations, covariance),
                }
                for strength in regularizations:
                    methods[f"Soft {strength:.12g}"] = (
                        lambda penalty=strength: soft_reconcile(sheaf, observations, penalty, relative_precision)
                    )
                    if compare_raw_penalty:
                        methods[f"Raw {strength:.12g}"] = (
                            lambda penalty=strength: soft_reconcile(
                                sheaf, observations, penalty, relative_precision, normalize_rows=False
                            )
                        )
            for method, solve in methods.items():
                forecast, elapsed, peak = _measure(solve, profile_memory)
                scores = _score(panel, forecast, truth, rmsse_scale, weights)
                if compare_wls_bounds:
                    residual = np.where(np.isfinite(observations), forecast - observations, 0.0)
                    scores["wls_objective"] = float(np.sum(relative_precision[:, None] * residual ** 2))
                elif compare_mint_bounds:
                    scores["mint_objective"] = _mint_objective(forecast, observations, covariance)
                rows.append({
                    "origin": origin,
                    "through": origin + horizon,
                    "scenario": scenario,
                    "method": method,
                    "seconds": elapsed,
                    "peak_traced_mib": peak,
                    **scores,
                })

    matrices = (sheaf.summing, sheaf.constraints, sheaf.normalized_constraints, sheaf.coboundary)
    operator_bytes = sum(
        matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes for matrix in matrices
    )
    return {
        "seed": seed,
        "bottom_series": sheaf.n_bottom,
        "series": sheaf.n_series,
        "days": panel.sales.shape[1],
        "levels": dict(Counter(panel.levels)),
        "coboundary_shape": list(sheaf.coboundary.shape),
        "coboundary_nnz": sheaf.coboundary.nnz,
        "operator_mib": operator_bytes / 2**20,
        "horizon": horizon,
        "shrinkage": shrinkage,
        "missing_rate": missing_rate,
        "noise_scale": noise_scale,
        "diagnostics": diagnostics,
        "results": rows,
    }


def _distinct_forecast_columns(forecasts: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """Solve identical leads once and retain the indices to restore their order."""
    indices = []
    restore = []
    positions: dict[bytes, int] = {}
    for day, column in enumerate(forecasts.T):
        key = column.tobytes()
        if key not in positions:
            positions[key] = len(indices)
            indices.append(day)
        restore.append(positions[key])
    return forecasts[:, indices], restore


def _mint_objective(
    forecast: np.ndarray, observations: np.ndarray, covariance: ForecastErrorCovariance
) -> float:
    """Sum covariance-weighted squared residuals over observed series per lead."""
    residuals = forecast - observations
    observed = np.isfinite(observations)

    def score(block: np.ndarray, mask: np.ndarray) -> float:
        scale = np.sqrt(covariance.diagonal[mask, None])
        target = block[mask] / scale
        factors = covariance.factors[mask] / scale
        gram = np.eye(factors.shape[1]) + factors.T @ factors
        auxiliary = np.linalg.solve(gram, factors.T @ target)
        return float(np.sum((target - factors @ auxiliary) ** 2) + np.sum(auxiliary ** 2))

    if np.all(observed == observed[:, :1]):
        return score(residuals, observed[:, 0])
    return sum(score(residuals[:, day:day + 1], mask) for day, mask in enumerate(observed.T))


def _rmsse_scale(training: np.ndarray) -> np.ndarray:
    """Training mean squared first difference, beginning at the first sale."""
    scales = np.zeros(len(training))
    day_positions = np.arange(training.shape[1] - 1)
    for start in range(0, len(training), 1024):
        block = training[start:start + 1024]
        active = block > 0
        first_sale = np.argmax(active, axis=1)
        differences = np.diff(block.astype(float), axis=1)
        np.square(differences, out=differences)
        count = differences.shape[1] - first_sale
        total = np.sum(differences, axis=1, where=day_positions >= first_sale[:, None])
        scales[start:start + len(block)] = np.divide(
            total, count, out=np.zeros(len(block)), where=(count > 0) & active.any(axis=1)
        )
    return scales


def _score(
    panel: SalesPanel, forecast: np.ndarray, truth: np.ndarray,
    rmsse_scale: np.ndarray, weights: np.ndarray | None,
) -> dict:
    raw = panel.sheaf.constraints @ forecast
    normalized = panel.sheaf.normalized_constraints @ forecast
    valid_gaps = np.isfinite(raw)
    observed = np.isfinite(forecast)
    score = {
        "mae": None,
        "rmse": None,
        "mean_rmsse": None,
        "wrmsse": None,
        "rmsse_series": int(np.count_nonzero(rmsse_scale > 0)),
        "rmsse_weight_coverage": float(weights[rmsse_scale > 0].sum()) if weights is not None else None,
        "normalized_rms_gap": float(np.sqrt(np.mean(normalized[valid_gaps] ** 2))) if valid_gaps.any() else None,
        "max_abs_gap": float(np.max(np.abs(raw[valid_gaps]))) if valid_gaps.any() else None,
        "constraint_coverage": float(valid_gaps.mean()),
        "forecast_coverage": float(observed.mean()),
        "negative_forecasts": int(np.count_nonzero(forecast < 0)),
    }
    if not observed.all():
        return score

    errors = forecast - truth
    mean_square = np.mean(errors ** 2, axis=1)
    score["mae"] = float(np.mean(np.abs(errors)))
    score["rmse"] = float(np.sqrt(mean_square.mean()))
    eligible = rmsse_scale > 0
    if eligible.any():
        rmsse = np.sqrt(mean_square[eligible] / rmsse_scale[eligible])
        score["mean_rmsse"] = float(rmsse.mean())
        if weights is not None and not np.any(weights[~eligible] > 0):
            score["wrmsse"] = float(weights[eligible] @ rmsse)
    return score


def _measure(
    solve: Callable[[], np.ndarray], profile_memory: bool
) -> tuple[np.ndarray, float, float | None]:
    if profile_memory:
        tracemalloc.start()
    started = perf_counter()
    try:
        forecast = solve()
        elapsed = perf_counter() - started
        peak = tracemalloc.get_traced_memory()[1] / 2**20 if profile_memory else None
    finally:
        if profile_memory:
            tracemalloc.stop()
    return forecast, elapsed, peak


def _largest_gaps(panel: SalesPanel, forecasts: np.ndarray, origin: int) -> list[dict]:
    residuals = panel.sheaf.constraints @ forecasts
    largest = np.argsort(-np.abs(residuals).ravel(), kind="stable")[:3]
    return [
        {
            "aggregate": panel.labels[panel.sheaf.n_bottom + row],
            "day": int(origin + column + 1),
            "children_minus_parent": float(residuals[row, column]),
        }
        for row, column in zip(*np.unravel_index(largest, residuals.shape))
    ]

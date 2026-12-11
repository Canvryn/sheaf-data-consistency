"""Leakage-free rolling backtests for grouped forecast reconciliation."""

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
import logging
from pathlib import Path
from time import perf_counter
import tracemalloc

import numpy as np

from sheaf_consistency.forecasting.data import SalesPanel
from sheaf_consistency.forecasting.outage_checkpoints import OutageCheckpoint
from sheaf_consistency.forecasting.outages import (
    SOFT_VARIANTS,
    estimate_constraint_weights,
    item_subtraction,
    masked_bottom_scores,
    matched_gap_scores,
    store_outage_masks,
)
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
logger = logging.getLogger(__name__)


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
    compare_store_outages: bool = False,
    outage_stores: tuple[str, ...] | None = None,
    outage_checkpoint: Path | None = None,
) -> dict:
    if compare_mint_bounds and (compare_wls_bounds or compare_raw_penalty):
        raise ValueError("The MinT bounds comparison requires its own run.")
    if compare_store_outages and (compare_mint_bounds or compare_wls_bounds or compare_raw_penalty):
        raise ValueError("The store outage comparison requires its own run.")
    if not compare_store_outages and (outage_stores is not None or outage_checkpoint is not None):
        raise ValueError("Store selection and outage checkpoints require the store outage comparison.")
    if not 0 <= missing_rate <= 1 or not np.isfinite(noise_scale) or noise_scale < 0:
        raise ValueError("Missing rate must be in [0, 1] and noise scale must be finite and nonnegative.")
    if horizon < 1 or not origins or min(origins) < 28 + 4 * horizon or max(origins) + horizon > panel.sales.shape[1]:
        raise ValueError("Every origin must have enough training days and a complete holdout.")
    regularizations = tuple(sorted(set(regularizations)))
    if any(not np.isfinite(value) or value < 0 for value in regularizations):
        raise ValueError("Regularization values must be finite and nonnegative.")
    if compare_store_outages and (not regularizations or regularizations[0] == 0):
        raise ValueError("Store outage comparisons require positive regularization strengths.")

    sheaf = panel.sheaf
    rng = np.random.default_rng(seed)
    outages = store_outage_masks(panel) if compare_store_outages else {}
    if outage_stores is not None:
        unknown = sorted(set(outage_stores) - set(outages))
        if unknown or not outage_stores:
            raise ValueError(f"Select one or more available outage stores. Available stores include {', '.join(outages)}.")
        outages = {store: mask for store, mask in outages.items() if store in outage_stores}
    if compare_store_outages:
        missing_rate = 0.0
    checkpoint = None
    if outage_checkpoint is not None:
        settings = {
            "origins": origins,
            "horizon": horizon,
            "regularizations": regularizations,
            "seed": seed,
            "shrinkage": shrinkage,
            "noise_scale": noise_scale,
            "profile_memory": profile_memory,
        }
        checkpoint = OutageCheckpoint(outage_checkpoint, panel, settings, revenue_weights)
        logger.info("Outage checkpoint run %s", checkpoint.run_id)
    rows = []
    diagnostics = []
    matched = []
    outage_failures = []
    outage_cases = []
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
            cases["noise only" if compare_store_outages else "damaged"] = damaged

        if compare_store_outages:
            constraint_weights, training_gap = estimate_constraint_weights(sheaf, base.calibration_errors)
            history_mean = training[:, -28:].mean(axis=1, dtype=float)

        diagnostics.append({
            "origin": origin,
            "base_methods": dict(Counter(base.methods.tolist())),
            "largest_base_gaps": _largest_gaps(panel, base.forecasts, origin),
            "covariance_mib": (covariance.diagonal.nbytes + covariance.factors.nbytes) / 2**20,
        })
        if compare_store_outages:
            diagnostics[-1].update({
                "training_gap": training_gap,
                "minimum_constraint_weight": float(constraint_weights.min()),
                "maximum_constraint_weight": float(constraint_weights.max()),
            })
        scenarios = [(name, None) for name in cases] if outage_stores is None else []
        scenarios.extend(("store outage", store) for store in outages)
        for scenario, store in scenarios:
            hidden = outages.get(store)
            observations = cases[scenario] if hidden is None else np.where(hidden[:, None], np.nan, base.forecasts)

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
            elif compare_store_outages:
                distinct, restore = _distinct_forecast_columns(observations)
                methods = {
                    "Exact WLS": lambda: exact_reconcile(sheaf, distinct, relative_precision)[:, restore],
                    "Bounded MinT": lambda: mint_reconcile(sheaf, distinct, covariance, nonnegative=True)[:, restore],
                }
                if hidden is None:
                    methods["Base"] = lambda: observations
                else:
                    methods["History fill"] = lambda: np.where(hidden[:, None], history_mean[:, None], observations)
                    methods["Item subtraction"] = lambda: item_subtraction(panel, distinct, hidden)[:, restore]

                def soft(penalty: float, variant: str) -> np.ndarray:
                    return soft_reconcile(
                        sheaf, distinct, penalty, relative_precision,
                        normalize_rows=variant != "Raw",
                        constraint_weights=constraint_weights if variant == "Reliability" else None,
                        common_scaling=True,
                    )[:, restore]

                for strength in regularizations:
                    for variant in SOFT_VARIANTS:
                        methods[f"{variant} {strength:.12g}"] = (
                            lambda penalty=strength, kind=variant: soft(penalty, kind)
                        )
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
            case_rows = []
            for method, solve in methods.items():
                if checkpoint is not None:
                    cached = checkpoint.load(origin, scenario, store, method)
                    if cached is not None:
                        case_rows.append(cached)
                        continue
                    logger.info("d_%d %s | %s started", origin, store or scenario, method)
                try:
                    forecast, elapsed, peak = _measure(solve, profile_memory)
                except RuntimeError as error:
                    if checkpoint is None:
                        raise
                    failure = {"origin": origin, "scenario": scenario, "store": store, "method": method, "error": str(error)}
                    checkpoint.save_failure(failure)
                    outage_failures.append(failure)
                    logger.error("d_%d %s | %s failed. %s", origin, store or scenario, method, error)
                    continue
                scores = _score(panel, forecast, truth, rmsse_scale, weights)
                if compare_wls_bounds:
                    residual = np.where(np.isfinite(observations), forecast - observations, 0.0)
                    scores["wls_objective"] = float(np.sum(relative_precision[:, None] * residual ** 2))
                elif compare_mint_bounds:
                    scores["mint_objective"] = _mint_objective(forecast, observations, covariance)
                if hidden is not None:
                    scores.update(masked_bottom_scores(
                        forecast, truth, rmsse_scale, hidden[:sheaf.n_bottom]
                    ))
                    scores["store"] = store
                row = {
                    "origin": origin,
                    "through": origin + horizon,
                    "scenario": scenario,
                    "method": method,
                    "seconds": elapsed,
                    "peak_traced_mib": peak,
                    **scores,
                }
                if checkpoint is not None:
                    checkpoint.save(row)
                    logger.info("d_%d %s | %s completed in %.2f s", origin, store or scenario, method, elapsed)
                case_rows.append(row)
            rows.extend(case_rows)
            if checkpoint is not None:
                outage_cases.append({
                    "origin": origin,
                    "through": origin + horizon,
                    "scenario": scenario,
                    "store": store,
                    "methods_completed": len(case_rows),
                    "methods_expected": len(methods),
                })
            if compare_store_outages and len(case_rows) == len(methods):
                matched.extend(
                    {"origin": origin, "scenario": scenario, "store": store, **match}
                    for match in matched_gap_scores(case_rows, training_gap)
                )

    matrices = (sheaf.summing, sheaf.constraints, sheaf.normalized_constraints, sheaf.coboundary)
    operator_bytes = sum(
        matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes for matrix in matrices
    )
    report = {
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
    if compare_store_outages:
        report["store_outages"] = [
            {
                "store": store,
                "masked_series": int(mask.sum()),
                "masked_bottom_series": int(mask[:sheaf.n_bottom].sum()),
            }
            for store, mask in outages.items()
        ]
        report["matched_gaps"] = matched
    if checkpoint is not None:
        report["outage_checkpoint_run"] = checkpoint.run_id
        report["outage_cases"] = outage_cases
        report["outage_failures"] = outage_failures
    return report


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

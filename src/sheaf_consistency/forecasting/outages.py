"""Store forecast outages and controls for the soft-penalty comparison."""

from itertools import pairwise

import numpy as np

from sheaf_consistency.forecasting.aggregation import AggregationSheaf
from sheaf_consistency.forecasting.data import SalesPanel


OUTAGE_REGULARIZATIONS = (0.01, 0.1, 1.0, 10.0, 100.0)
GAP_FRACTIONS = (0.1, 0.25, 0.5)
SOFT_VARIANTS = ("Soft", "Raw", "Reliability")


def store_outage_masks(panel: SalesPanel) -> dict[str, np.ndarray]:
    """Hide the forecasts whose entire summing row belongs to one store."""
    stores = panel.metadata["store_id"].to_numpy()
    unique_stores = np.unique(stores)
    if len(unique_stores) < 2:
        raise ValueError("A store outage needs forecasts from at least two stores.")
    summing = panel.sheaf.summing
    size = np.diff(summing.indptr)
    return {
        str(store): (summing @ (stores == store)) == size
        for store in unique_stores
    }


def estimate_constraint_weights(
    sheaf: AggregationSheaf, calibration_errors: np.ndarray
) -> tuple[np.ndarray, float]:
    """Estimate constraint weights and the unweighted gap scale from training."""
    gaps = sheaf.normalized_constraints @ calibration_errors.T
    mean_square = np.mean(gaps ** 2, axis=1)
    positive = mean_square[mean_square > 0]
    if not positive.size:
        return np.ones_like(mean_square), 0.0
    typical = np.median(positive)
    # Shrink each mean square halfway toward the typical positive value.
    inverse = 2.0 / (mean_square + typical)
    return inverse / inverse.mean(), float(np.sqrt(mean_square.mean()))


def item_subtraction(panel: SalesPanel, observations: np.ndarray, hidden: np.ndarray) -> np.ndarray:
    """Recover each hidden bottom forecast with a surviving one-gap item total."""
    sheaf = panel.sheaf
    n_bottom = sheaf.n_bottom
    bottom = observations[:n_bottom].copy()
    hidden_bottom = hidden[:n_bottom]
    item_rows = (np.asarray(panel.levels) == "item") & ~hidden
    item_groups = sheaf.summing[item_rows]
    one_gap = (item_groups @ hidden_bottom) == 1
    hidden_columns = item_groups[one_gap].multiply(hidden_bottom).tocsr()
    recovered = np.asarray(hidden_columns.sum(axis=0)).ravel() == 1
    if recovered.any():
        known_bottom = np.where(hidden_bottom[:, None], 0.0, bottom)
        residuals = observations[item_rows][one_gap] - item_groups[one_gap] @ known_bottom
        bottom[recovered] = (hidden_columns.T @ residuals)[recovered]
    return sheaf.summing @ bottom


def masked_bottom_scores(
    forecast: np.ndarray, truth: np.ndarray, scales: np.ndarray, hidden_bottom: np.ndarray
) -> dict:
    """Evaluate the missing bottom forecasts separately from the full panel."""
    indices = np.flatnonzero(hidden_bottom)
    hidden_forecast = forecast[indices]
    complete = np.isfinite(hidden_forecast)
    eligible = scales[indices] > 0
    scores = {
        "masked_bottom_forecast_coverage": float(complete.mean()),
        "masked_bottom_mae": None,
        "masked_bottom_rmsse": None,
        "masked_bottom_rmsse_series": int(eligible.sum()),
    }
    if complete.all():
        residuals = hidden_forecast - truth[indices]
        scores["masked_bottom_mae"] = float(np.abs(residuals).mean())
        if eligible.any():
            mse = np.mean(residuals[eligible] ** 2, axis=1)
            scores["masked_bottom_rmsse"] = float(np.sqrt(mse / scales[indices][eligible]).mean())
    return scores


def matched_gap_scores(rows: list[dict], training_gap: float) -> list[dict]:
    """Compare sweeps at preset training-relative gaps without extrapolation."""
    if training_gap <= 0:
        return []
    curves = {
        variant: [row for row in rows if row["method"].startswith(f"{variant} ")]
        for variant in SOFT_VARIANTS
    }
    matched = []
    for fraction in GAP_FRACTIONS:
        target = fraction * training_gap
        comparisons = {
            variant: _first_gap_crossing(curve, target)
            for variant, curve in curves.items()
        }
        if all(score is not None for score in comparisons.values()):
            matched.append({
                "target_fraction": fraction,
                "normalized_rms_gap": target,
                "methods": comparisons,
            })
    return matched


def _first_gap_crossing(curve: list[dict], target: float) -> dict | None:
    for left, right in pairwise(curve):
        a = left["normalized_rms_gap"]
        b = right["normalized_rms_gap"]
        if not min(a, b) <= target <= max(a, b):
            continue
        fraction = (target - a) / (b - a) if a != b else 0.0
        interpolated = {}
        for key in ("masked_bottom_rmsse", "masked_bottom_mae", "wrmsse", "mean_rmsse"):
            low, high = left.get(key), right.get(key)
            interpolated[key] = None if low is None or high is None else low + fraction * (high - low)
        return interpolated
    return None

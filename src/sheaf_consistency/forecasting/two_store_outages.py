"""Identify and score missing item/store forecasts for two-store outages."""

from collections.abc import Iterable
from dataclasses import dataclass
import logging

import numpy as np
from scipy.sparse import csr_matrix

from sheaf_consistency.forecasting.data import SalesPanel
from sheaf_consistency.forecasting.experiment import (
    _distinct_forecast_columns, _measure, _rmsse_scale, _score, fit_base_forecasts,
)
from sheaf_consistency.forecasting.outages import masked_bottom_scores
from sheaf_consistency.forecasting.reconciliation import estimate_covariance, mint_reconcile


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TwoStoreOutage:
    stores: tuple[str, str]
    states: tuple[str, str]
    hidden: np.ndarray
    bottom_indices: np.ndarray
    state_item_rows: np.ndarray
    membership: csr_matrix
    item_subtotals: csr_matrix
    identified_bottom: int
    indistinguishable_pairs: int


def two_store_outage(panel: SalesPanel, stores: tuple[str, str]) -> TwoStoreOutage:
    """Check single missing values and identical columns in the observed sums."""
    store_states = panel.metadata.drop_duplicates("store_id").set_index("store_id")["state_id"]
    if len(stores) != 2 or stores[0] == stores[1] or any(store not in store_states for store in stores):
        raise ValueError("Choose two distinct store IDs from the panel.")
    stores = tuple(sorted(stores))
    states = tuple(str(store_states[store]) for store in stores)
    summing = panel.sheaf.summing
    missing_bottom = panel.metadata["store_id"].isin(stores).to_numpy()
    bottom_indices = np.flatnonzero(missing_bottom)
    missing_count = summing @ missing_bottom
    hidden = missing_count == np.diff(summing.indptr)
    if hidden.all():
        raise ValueError("A two-store outage needs surviving forecasts.")

    state_item_rows = np.flatnonzero((np.asarray(panel.levels) == "state/item") & ~hidden & (missing_count > 0))
    membership = summing[state_item_rows][:, bottom_indices].tocsr()
    sizes = np.diff(membership.indptr)
    identified = int(np.count_nonzero(sizes == 1))

    # A transfer between two equal columns leaves every observed forecast unchanged.
    pairs = membership.indptr[:-1][sizes == 2]
    indistinguishable = 0
    if pairs.size:
        observed = summing[~hidden][:, bottom_indices]
        difference = observed[:, membership.indices[pairs]] - observed[:, membership.indices[pairs + 1]]
        difference.eliminate_zeros()
        indistinguishable = int(np.count_nonzero(np.diff(difference.tocsc().indptr) == 0))

    items = panel.metadata["item_id"].to_numpy()[bottom_indices]
    unique_items, item_indices = np.unique(items, return_inverse=True)
    item_subtotals = csr_matrix(
        (np.ones(len(items)), (item_indices, np.arange(len(items)))),
        shape=(len(unique_items), len(items)),
    )
    return TwoStoreOutage(
        stores, states, hidden, bottom_indices, state_item_rows, membership,
        item_subtotals, identified, indistinguishable,
    )


def allocate_state_item_residuals(
    panel: SalesPanel, outage: TwoStoreOutage, observations: np.ndarray, recent_volume: np.ndarray,
) -> np.ndarray:
    """Allocate retained state/item residuals using pre-outage sales shares."""
    sheaf = panel.sheaf
    bottom = np.array(observations[:sheaf.n_bottom], dtype=float, copy=True)
    bottom[outage.bottom_indices] = np.nan
    known = np.where(outage.hidden[:sheaf.n_bottom, None], 0.0, bottom)
    rows = outage.state_item_rows
    residuals = observations[rows] - sheaf.summing[rows] @ known

    membership = outage.membership
    transpose = membership.T
    covered = np.asarray(membership.sum(axis=0)).ravel() > 0
    # Retained state/item groups are disjoint on the affected bottom forecasts.
    size = transpose @ np.diff(membership.indptr)
    volume = recent_volume[outage.bottom_indices]
    total_volume = transpose @ (membership @ volume)
    equal_share = np.divide(1.0, size, out=np.zeros_like(volume, dtype=float), where=size > 0)
    share = np.divide(volume, total_volume, out=equal_share, where=total_volume > 0)
    bottom[outage.bottom_indices[covered]] = ((transpose @ residuals) * share[:, None])[covered]
    return sheaf.summing @ bottom


def run_two_store_outages(
    panel: SalesPanel,
    origins: list[int],
    horizon: int,
    pairs: Iterable[tuple[str, str]],
    *,
    shrinkage: float = 0.5,
    revenue_weights: dict[int, np.ndarray] | None = None,
    profile_memory: bool = False,
) -> dict:
    """Compare the subtotal allocation with bounded MinT in the same outages."""
    if horizon < 1 or not origins or min(origins) < 28 + 4 * horizon or max(origins) + horizon > panel.sales.shape[1]:
        raise ValueError("Every origin needs enough training days and a complete holdout.")
    outages = [two_store_outage(panel, pair) for pair in dict.fromkeys(tuple(sorted(pair)) for pair in pairs)]
    if not outages:
        raise ValueError("Choose at least one pair of stores.")

    sheaf = panel.sheaf
    results = []
    for origin in origins:
        training = panel.sales[:, :origin]
        truth = panel.sales[:, origin:origin + horizon]
        base = fit_base_forecasts(training, horizon)
        covariance = estimate_covariance(base.calibration_errors, shrinkage)
        scales = _rmsse_scale(training)
        volume = training[:sheaf.n_bottom, -28:].sum(axis=1, dtype=float)
        weights = revenue_weights[origin] if revenue_weights is not None else None
        for outage in outages:
            scenario = " + ".join(outage.stores)
            observed = np.where(outage.hidden[:, None], np.nan, base.forecasts)
            distinct, restore = _distinct_forecast_columns(observed)
            indices = outage.bottom_indices
            subtotals = outage.item_subtotals
            subtotal_truth = subtotals @ truth[indices]
            subtotal_scale = _rmsse_scale(subtotals @ training[indices])
            methods = {
                "Subtotal allocation": lambda: allocate_state_item_residuals(panel, outage, observed, volume),
                "Bounded MinT": lambda: mint_reconcile(sheaf, distinct, covariance, nonnegative=True)[:, restore],
            }
            for method, solve in methods.items():
                logger.info("d_%d %s | %s started", origin, scenario, method)
                forecast, elapsed, peak = _measure(solve, profile_memory)
                scores = _score(panel, forecast, truth, scales, weights)
                scores.update(masked_bottom_scores(forecast, truth, scales, outage.hidden[:sheaf.n_bottom]))
                subtotal_scores = masked_bottom_scores(
                    subtotals @ forecast[indices], subtotal_truth, subtotal_scale,
                    np.ones(len(subtotal_truth), dtype=bool),
                )
                scores.update({key.replace("masked_bottom_", "subtotal_"): value for key, value in subtotal_scores.items()})
                if method == "Subtotal allocation":
                    scores["negative_state_item_residuals"] = int(np.count_nonzero(outage.membership @ forecast[indices] < 0))
                results.append({
                    "origin": origin, "through": origin + horizon, "scenario": scenario, "method": method,
                    "seconds": elapsed, "peak_traced_mib": peak, **scores,
                })
                logger.info("d_%d %s | %s completed in %.2f s", origin, scenario, method, elapsed)
    return {
        "bottom_series": sheaf.n_bottom,
        "series": sheaf.n_series,
        "horizon": horizon,
        "shrinkage": shrinkage,
        "outage_pairs": [
            {
                "stores": list(outage.stores),
                "states": list(outage.states),
                "masked_series": int(outage.hidden.sum()),
                "masked_bottom_series": len(outage.bottom_indices),
                "affected_items": outage.item_subtotals.shape[0],
                "retained_state_item_totals": len(outage.state_item_rows),
                "identified_bottom_series": outage.identified_bottom,
                "indistinguishable_item_splits": outage.indistinguishable_pairs,
                "unclassified_bottom_series": (
                    len(outage.bottom_indices) - outage.identified_bottom - 2 * outage.indistinguishable_pairs
                ),
            }
            for outage in outages
        ],
        "results": results,
    }

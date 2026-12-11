"""Least-squares reconciliation on the coherent subspace of an aggregation sheaf."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import lsq_linear
from scipy.sparse import csr_matrix, diags, vstack
from scipy.sparse.linalg import LinearOperator, aslinearoperator, lsmr

from sheaf_consistency.forecasting.aggregation import AggregationSheaf


_LSMR_CONVERGED = (0, 1, 2, 4, 5)


@dataclass(frozen=True)
class ForecastErrorCovariance:
    """Shrinkage estimate represented as diag(diagonal) + factors @ factors.T."""

    variances: np.ndarray
    diagonal: np.ndarray
    factors: np.ndarray


def estimate_covariance(
    errors: np.ndarray, shrinkage: float = 0.5
) -> ForecastErrorCovariance:
    """Estimate a positive definite forecast-error covariance from past errors."""
    errors = np.asarray(errors, dtype=float)
    if errors.ndim != 2 or len(errors) < 2 or not np.isfinite(errors).all():
        raise ValueError("Expected at least two finite rows of calibration errors.")
    if not 0.0 < shrinkage <= 1.0:
        raise ValueError("Covariance shrinkage must be in (0, 1].")

    centered = (errors - errors.mean(axis=0)).T / np.sqrt(len(errors) - 1)
    sample_variances = np.einsum("ij,ij->i", centered, centered)
    positive = sample_variances[sample_variances > 0]
    typical = np.median(positive) if positive.size else 1.0
    variances = np.maximum(sample_variances, max(typical * 1e-6, np.finfo(float).tiny))
    factors = centered * np.sqrt(1 - shrinkage) if shrinkage < 1 else centered[:, :0]
    return ForecastErrorCovariance(variances, shrinkage * variances, factors)


def exact_reconcile(
    sheaf: AggregationSheaf,
    forecasts: np.ndarray,
    precision: np.ndarray | None = None,
    *,
    nonnegative: bool = False,
) -> np.ndarray:
    """Fit bottom forecasts with optional diagonal precision and a zero lower bound.

    Return coherent forecasts via the summing matrix. NaN forecasts are
    unobserved. Set nonnegative=True to impose the bound on the bottom forecasts.
    """
    values, weights, was_vector = _observations(sheaf.n_series, forecasts, precision)
    result = np.empty_like(values)
    for day in range(values.shape[1]):
        scale = weights[:, day]
        if nonnegative:
            # A common precision factor has no effect on the minimizer.
            scale = scale / scale.max()
        design = sheaf.summing.multiply(scale[:, None]).tocsr()
        bottom = _least_squares(design, scale * values[:, day], nonnegative=nonnegative)
        result[:, day] = sheaf.summing @ bottom
    return result[:, 0] if was_vector else result


def soft_reconcile(
    sheaf: AggregationSheaf,
    forecasts: np.ndarray,
    regularization: float,
    precision: np.ndarray | None = None,
    *,
    normalize_rows: bool = True,
    constraint_weights: np.ndarray | None = None,
    common_scaling: bool = False,
) -> np.ndarray:
    """Fit to the observations and penalize disagreement on the sum constraints.

    With common_scaling, use the same minimum-norm convention for tied fits.
    When surviving observations determine the bottoms, eliminate the aggregate
    variables and solve the smaller, uniquely determined problem.
    """
    if not np.isfinite(regularization) or regularization < 0:
        raise ValueError("Regularization must be finite and nonnegative.")
    if constraint_weights is not None:
        constraint_weights = np.asarray(constraint_weights, dtype=float)
        if (constraint_weights.shape != (sheaf.constraints.shape[0],)
                or not np.isfinite(constraint_weights).all() or (constraint_weights <= 0).any()):
            raise ValueError("Expected one positive finite weight per constraint.")
    values, weights, was_vector = _observations(sheaf.n_series, forecasts, precision)
    if regularization == 0:
        result = np.where(weights > 0, values, 0.0)
        return result[:, 0] if was_vector else result
    constraints = sheaf.normalized_constraints
    if not normalize_rows:
        raw = sheaf.constraints
        mean_squared_row_norm = np.dot(raw.data, raw.data) / raw.shape[0]
        constraints = raw / np.sqrt(mean_squared_row_norm)
    penalty = np.sqrt(regularization) * constraints
    if constraint_weights is not None:
        penalty = penalty.multiply(np.sqrt(constraint_weights)[:, None]).tocsr()
    if common_scaling and _bottoms_identified(sheaf, weights):
        strength = penalty[:, sheaf.n_bottom:].diagonal() ** 2
        if np.isfinite(strength).all() and np.all(strength > 0):
            result = _soft_fit_via_bottoms(sheaf, values, weights, strength)
            return result[:, 0] if was_vector else result
    reference_norms = _column_norms(sheaf.normalized_constraints) if common_scaling else None
    zeros = np.zeros(penalty.shape[0])
    result = np.empty_like(values)
    for day in range(values.shape[1]):
        scale = weights[:, day]
        design = vstack((diags(scale), penalty), format="csr")
        norms = np.hypot(scale, reference_norms) if reference_norms is not None else None
        result[:, day] = _least_squares(design, np.concatenate((scale * values[:, day], zeros)), norms)
    return result[:, 0] if was_vector else result


def _bottoms_identified(sheaf: AggregationSheaf, weights: np.ndarray) -> bool:
    """Check if each missing bottom is the sole unknown in an observed sum."""
    missing = weights[:sheaf.n_bottom] == 0
    if not missing.any():
        return True
    aggregates = sheaf.summing[sheaf.n_bottom:]
    single_gap = (weights[sheaf.n_bottom:] > 0) & (aggregates @ missing == 1)
    return bool(np.all(~missing | (aggregates.T @ single_gap > 0)))


def _soft_fit_via_bottoms(
    sheaf: AggregationSheaf, values: np.ndarray, weights: np.ndarray, strength: np.ndarray
) -> np.ndarray:
    n_bottom = sheaf.n_bottom
    precision = np.max(weights, axis=1) ** 2
    aggregate_precision = precision[n_bottom:]
    # Minimize over each aggregate z in w(z - y)^2 + t(z - sum(b))^2.
    # The remaining penalty on sum(b) - y has precision wt/(w + t).
    aggregate_precision *= strength / (aggregate_precision + strength)
    observations = np.where(weights > 0, values, np.nan)
    result = exact_reconcile(sheaf, observations, precision)
    observed_precision = weights[n_bottom:] ** 2
    data_share = observed_precision / (observed_precision + strength[:, None])
    result[n_bottom:] += data_share * (values[n_bottom:] - result[n_bottom:])
    return result


def mint_reconcile(
    sheaf: AggregationSheaf,
    forecasts: np.ndarray,
    covariance: ForecastErrorCovariance,
    *,
    nonnegative: bool = False,
) -> np.ndarray:
    """Reconcile with a shrinkage covariance and optional nonnegative forecasts.

    The matrix-free solve bounds the bottom forecasts when requested. The
    auxiliary variables representing correlated errors are unconstrained.
    """
    diagonal = np.asarray(covariance.diagonal, dtype=float)
    factors = np.asarray(covariance.factors, dtype=float)
    if (diagonal.shape != (sheaf.n_series,) or factors.ndim != 2
            or factors.shape[0] != sheaf.n_series or not np.isfinite(diagonal).all()
            or not np.isfinite(factors).all() or np.any(diagonal <= 0)):
        raise ValueError("Covariance must have the correct shape and a positive finite diagonal.")
    if not factors.shape[1]:
        return exact_reconcile(sheaf, forecasts, 1.0 / diagonal, nonnegative=nonnegative)

    # The auxiliary forecast errors have a unit quadratic penalty. Eliminating
    # them gives the precision of the observed block of diag(diagonal) + U U.T.
    values, weights, was_vector = _observations(sheaf.n_series, forecasts, 1.0 / diagonal)
    result = np.empty_like(values)
    n_factors = factors.shape[1]
    zeros = np.zeros(n_factors)
    for day in range(values.shape[1]):
        scale = weights[:, day]
        scaled_sum = sheaf.summing.multiply(scale[:, None]).tocsr()
        scaled_factors = factors * scale[:, None]
        bottom = _mint_bottom(
            scaled_sum, scaled_factors, scale * values[:, day], zeros, nonnegative=nonnegative
        )
        result[:, day] = sheaf.summing @ bottom
    return result[:, 0] if was_vector else result


def _mint_bottom(
    summing: csr_matrix,
    factors: np.ndarray,
    observations: np.ndarray,
    zeros: np.ndarray,
    *,
    nonnegative: bool,
) -> np.ndarray:
    n_series, n_bottom = summing.shape
    n_factors = factors.shape[1]

    def matvec(vector: np.ndarray) -> np.ndarray:
        auxiliary = vector[n_bottom:]
        return np.concatenate((summing @ vector[:n_bottom] - factors @ auxiliary, auxiliary))

    def rmatvec(vector: np.ndarray) -> np.ndarray:
        series = vector[:n_series]
        return np.concatenate((summing.T @ series, vector[n_series:] - factors.T @ series))

    design = LinearOperator(
        (n_series + n_factors, n_bottom + n_factors),
        matvec=matvec, rmatvec=rmatvec, dtype=float,
    )
    column_norms = np.concatenate((
        _column_norms(summing),
        np.sqrt(1 + np.einsum("ij,ij->j", factors, factors)),
    ))
    solution = _least_squares(
        design,
        np.concatenate((observations, zeros)),
        column_norms,
        nonnegative=nonnegative,
        unconstrained_tail=n_factors,
    )
    return solution[:n_bottom]


def _observations(
    n_series: int, forecasts: np.ndarray, precision: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray, bool]:
    values = np.asarray(forecasts, dtype=float)
    was_vector = values.ndim == 1
    if was_vector:
        values = values[:, None]
    if values.ndim != 2 or values.shape[0] != n_series or not values.shape[1]:
        raise ValueError("Expected one row per series and at least one horizon.")
    if np.isinf(values).any():
        raise ValueError("Forecasts must be finite or NaN for missing values.")
    precision = np.ones(n_series) if precision is None else np.asarray(precision, dtype=float)
    if precision.shape != (n_series,) or not np.isfinite(precision).all() or (precision < 0).any():
        raise ValueError("Expected one nonnegative finite precision per series.")

    observed = np.isfinite(values)
    weights = observed * np.sqrt(precision[:, None])
    if not np.all(np.any(weights > 0, axis=0)):
        raise ValueError("Each horizon needs at least one forecast with positive precision.")
    return np.where(observed, values, 0.0), weights, was_vector


def _column_norms(matrix: csr_matrix) -> np.ndarray:
    return np.sqrt(np.asarray(matrix.power(2).sum(axis=0)).ravel())


def _least_squares(
    design: csr_matrix | LinearOperator,
    rhs: np.ndarray,
    norms: np.ndarray | None = None,
    *,
    nonnegative: bool = False,
    unconstrained_tail: int = 0,
) -> np.ndarray:
    """Apply the optional zero lower bound before the unconstrained tail."""
    if norms is None:
        norms = _column_norms(design)
    scale = np.divide(1.0, norms, out=np.ones_like(norms), where=norms > 0)
    scaled = aslinearoperator(design) @ aslinearoperator(diags(scale, format="csr"))
    maxiter = min(10_000, max(100, 4 * scaled.shape[1]))
    rhs_scale = 1.0
    if nonnegative:
        # Scale the target so the solver tolerance is independent of forecast units.
        rhs_scale = np.max(np.abs(rhs))
        if rhs_scale == 0:
            return np.zeros_like(scale)
        target = rhs / rhs_scale
        lower_bound: float | np.ndarray = 0.0
        if unconstrained_tail:
            lower_bound = np.zeros(scaled.shape[1])
            lower_bound[-unconstrained_tail:] = -np.inf
        fast_design = design.multiply(scale).tocsr() if isinstance(design, csr_matrix) else scaled
        candidate = _try_bounded_fit(fast_design, target, maxiter, unconstrained_tail)
        if candidate is not None:
            return (scale * candidate) * rhs_scale
        bounded = lsq_linear(
            scaled, target, bounds=(lower_bound, np.inf),
            tol=1e-12, lsq_solver="lsmr", lsmr_tol=1e-13, lsmr_maxiter=maxiter,
        )
        if not bounded.success:
            raise RuntimeError(f"Nonnegative least squares did not converge. {bounded.message}")
        if bounded.status != 3:
            return (scale * bounded.x) * rhs_scale
        # SciPy takes a shortcut when the initial LSMR fit is already feasible.
        result = bounded.unbounded_sol
    else:
        result = lsmr(scaled, rhs, atol=1e-10, btol=1e-10, conlim=1e10, maxiter=maxiter)
    if result[1] not in _LSMR_CONVERGED:
        raise RuntimeError(f"LSMR stopped with status {result[1]} after {result[2]} iterations.")
    return (scale * result[0]) * rhs_scale


def _try_bounded_fit(
    design: csr_matrix | LinearOperator, target: np.ndarray, maxiter: int, unconstrained_tail: int
) -> np.ndarray | None:
    """Try restricted fits and accept only a feasible, stationary candidate."""
    solver_options = dict(atol=1e-13, btol=1e-13, conlim=1e10, maxiter=maxiter)
    initial, status, *_ = lsmr(design, target, **solver_options)
    if status not in _LSMR_CONVERGED:
        return None

    transpose = design.T
    gradient_tolerance = 1e-10 * max(1.0, float(np.max(np.abs(transpose @ target))))
    # MinT's trailing covariance variables are free to take either sign.
    bounded = np.arange(design.shape[1]) < design.shape[1] - unconstrained_tail
    if (initial[bounded] >= 0).all():
        gradient = transpose @ (design @ initial - target)
        return initial if np.max(np.abs(gradient)) <= gradient_tolerance else None

    columns = design.tocsc() if isinstance(design, csr_matrix) else None
    free = ~bounded | (initial > 0)
    point = initial
    for _ in range(12):
        start = point[free] if columns is None else None
        point.fill(0.0)
        if free.any():
            if columns is None:
                subproblem = _restrict_columns(design, free)
            else:
                subproblem = columns[:, free].tocsr()
            restricted, status, *_ = lsmr(subproblem, target, x0=start, **solver_options)
            if status not in _LSMR_CONVERGED:
                return None
            point[free] = restricted
        # Free coordinates need zero gradient. At a zero bound the gradient
        # must be nonnegative, since an increase is the only feasible move.
        gradient = transpose @ (design @ point - target)
        pivot = (free & bounded & (point < 0)) | (~free & (gradient < -gradient_tolerance))
        if not pivot.any():
            stationarity = np.max(np.abs(gradient[free]), initial=0.0)
            return point if stationarity <= gradient_tolerance else None
        free ^= pivot
    return None


def _restrict_columns(design: LinearOperator, free: np.ndarray) -> LinearOperator:
    """Expose only the free variables to the matrix-free least-squares solver."""
    def matvec(vector: np.ndarray) -> np.ndarray:
        point = np.zeros(design.shape[1])
        point[free] = vector.ravel()
        return design @ point

    def rmatvec(vector: np.ndarray) -> np.ndarray:
        return (design.T @ vector)[free]

    return LinearOperator(
        (design.shape[0], int(np.count_nonzero(free))), matvec=matvec, rmatvec=rmatvec, dtype=design.dtype
    )

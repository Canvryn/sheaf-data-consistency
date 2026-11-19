"""A cellular sheaf on the incidence graph of forecast sum constraints."""

from collections.abc import Iterable
from dataclasses import dataclass
from operator import index

import numpy as np
from scipy.sparse import csr_matrix, eye, vstack
from scipy.sparse.linalg import LinearOperator, aslinearoperator


@dataclass(frozen=True)
class AggregationSheaf:
    """Series are ordered with bottom series first, then one per aggregation.

    For each aggregation, a relation vertex stores a local copy of its child
    forecasts. Its restriction to a child incidence selects that child's copy.
    Its restriction to the parent incidence sums those copies. All other vertex
    and edge stalks are scalar, and series vertices have identity restrictions.
    """

    summing: csr_matrix
    constraints: csr_matrix
    normalized_constraints: csr_matrix
    coboundary: csr_matrix
    child_series: np.ndarray

    @property
    def n_series(self) -> int:
        return self.summing.shape[0]

    @property
    def n_bottom(self) -> int:
        return self.summing.shape[1]

    def lift(self, forecasts: np.ndarray) -> np.ndarray:
        """Fill each relation stalk with the corresponding bottom forecasts."""
        forecasts = np.asarray(forecasts)
        if forecasts.ndim not in (1, 2) or forecasts.shape[0] != self.n_series:
            raise ValueError("Expected one row per series, with optional horizon columns.")
        return np.concatenate((forecasts, forecasts[self.child_series]), axis=0)

    def laplacian(self) -> LinearOperator:
        """Apply the cellular sheaf Laplacian without forming a dense product."""
        delta = aslinearoperator(self.coboundary)
        return delta.T @ delta


def aggregation_sheaf(
    n_bottom: int, groups: Iterable[Iterable[int]]
) -> AggregationSheaf:
    """Build a sheaf for possibly overlapping sums of distinct bottom series."""
    n_bottom = index(n_bottom)
    if n_bottom < 1:
        raise ValueError("At least one bottom series is required.")
    groups = [tuple(index(child) for child in group) for group in groups]
    if not groups:
        raise ValueError("At least one aggregation is required.")
    for group in groups:
        if not group or len(set(group)) != len(group):
            raise ValueError("Each aggregation must have distinct bottom series.")
        if min(group) < 0 or max(group) >= n_bottom:
            raise ValueError("Aggregation contains an out-of-range bottom index.")

    n_groups = len(groups)
    n_series = n_bottom + n_groups
    group_sizes = np.array([len(group) for group in groups])
    children = np.concatenate(groups)
    relation_rows = np.repeat(np.arange(n_groups), group_sizes)
    child_ones = np.ones(len(children))
    parent_ones = np.ones(n_groups)
    parents = n_bottom + np.arange(n_groups)

    aggregate = csr_matrix(
        (child_ones, (relation_rows, children)), shape=(n_groups, n_bottom)
    )
    summing = vstack((eye(n_bottom, format="csr"), aggregate), format="csr")
    constraints = csr_matrix(
        (
            np.concatenate((child_ones, -parent_ones)),
            (np.concatenate((relation_rows, np.arange(n_groups))),
             np.concatenate((children, parents))),
        ),
        shape=(n_groups, n_series),
    )
    normalized = constraints.multiply(1.0 / np.sqrt(group_sizes[:, None] + 1)).tocsr()

    # Edge rows come in two blocks: child incidences, then parent incidences.
    child_edges = np.arange(len(children))
    parent_edges = len(children) + np.arange(n_groups)
    copies = n_series + child_edges
    coboundary = csr_matrix(
        (
            np.concatenate((child_ones, -child_ones, parent_ones, -child_ones)),
            (np.concatenate((child_edges, child_edges, parent_edges, parent_edges[relation_rows])),
             np.concatenate((children, copies, parents, copies))),
        ),
        shape=(len(children) + n_groups, n_series + len(children)),
    )
    return AggregationSheaf(summing, constraints, normalized, coboundary, children)

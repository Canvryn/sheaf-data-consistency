"""Minimal graph-sheaf computations for local consistency checks."""

from dataclasses import dataclass
from typing import Callable

import networkx as nx
import numpy as np


RestrictionMap = Callable[[np.ndarray], np.ndarray]
Node = str
Edge = tuple[Node, Node]


@dataclass(frozen=True)
class EdgeDiscrepancy:
    """The disagreement measured across one graph edge."""

    edge: Edge
    left_value: np.ndarray
    right_value: np.ndarray
    discrepancy: float


class GraphSheaf:
    """A small sheaf-like structure on an undirected graph.

    Each node has a local value space. Each edge has a comparison space. For
    every incident node-edge pair, a restriction map sends the node value into
    the edge comparison space.
    """

    def __init__(self, graph: nx.Graph):
        self.graph = graph.copy()
        self._restrictions: dict[tuple[Node, Edge], RestrictionMap] = {}

    def set_restriction(
        self, node: Node, edge: Edge, restriction: RestrictionMap
    ) -> None:
        canonical_edge = self._canonical_edge(edge)
        if node not in canonical_edge:
            raise ValueError(f"Node {node!r} is not incident to edge {edge!r}.")
        self._restrictions[(node, canonical_edge)] = restriction

    def edge_discrepancies(
        self, section: dict[Node, float | list[float] | np.ndarray]
    ) -> list[EdgeDiscrepancy]:
        discrepancies = []

        for edge in self._ordered_edges():
            u, v = edge
            left = self._apply_restriction(u, edge, section[u])
            right = self._apply_restriction(v, edge, section[v])
            discrepancies.append(
                EdgeDiscrepancy(
                    edge=edge,
                    left_value=left,
                    right_value=right,
                    discrepancy=float(np.linalg.norm(left - right)),
                )
            )

        return discrepancies

    def total_discrepancy(
        self, section: dict[Node, float | list[float] | np.ndarray]
    ) -> float:
        return sum(item.discrepancy for item in self.edge_discrepancies(section))

    def is_global_section(
        self,
        section: dict[Node, float | list[float] | np.ndarray],
        tolerance: float = 1e-9,
    ) -> bool:
        return all(
            item.discrepancy <= tolerance for item in self.edge_discrepancies(section)
        )

    def _apply_restriction(
        self, node: Node, edge: Edge, value: float | list[float] | np.ndarray
    ) -> np.ndarray:
        restriction = self._restrictions.get((node, edge))
        if restriction is None:
            raise ValueError(f"Missing restriction map for node {node!r}, edge {edge!r}.")
        return np.asarray(restriction(np.asarray(value, dtype=float)), dtype=float)

    def _canonical_edge(self, edge: Edge) -> Edge:
        u, v = edge
        if not self.graph.has_edge(u, v):
            raise ValueError(f"Edge {edge!r} is not in the graph.")
        return tuple(sorted((u, v)))

    def _ordered_edges(self) -> list[Edge]:
        return sorted(tuple(sorted(edge)) for edge in self.graph.edges)


def identity_restriction(value: np.ndarray) -> np.ndarray:
    """Use the local value directly as the edge comparison value."""

    return value

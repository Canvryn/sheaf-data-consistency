"""Hand-built examples for the introductory sheaf consistency project."""

import networkx as nx

from sheaf_consistency.sheaf import GraphSheaf, identity_restriction


def sensor_agreement_sheaf() -> GraphSheaf:
    """Create a four-sensor sheaf with scalar stalks and identity restrictions."""

    graph = nx.Graph()
    graph.add_edges_from(
        [
            ("A", "B"),
            ("B", "C"),
            ("C", "D"),
            ("A", "D"),
        ]
    )

    sheaf = GraphSheaf(graph)
    for edge in graph.edges:
        for node in edge:
            sheaf.set_restriction(node, edge, identity_restriction)

    return sheaf


def compatible_sensor_section() -> dict[str, float]:
    """A section where every local reading agrees exactly."""

    return {
        "A": 20.0,
        "B": 20.0,
        "C": 20.0,
        "D": 20.0,
    }


def inconsistent_sensor_section() -> dict[str, float]:
    """A section where one plausible reading disagrees with its neighborhood."""

    return {
        "A": 20.0,
        "B": 20.2,
        "C": 20.1,
        "D": 25.0,
    }

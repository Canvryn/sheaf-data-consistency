"""Visualization helpers for graph-sheaf discrepancies."""

from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx

from sheaf_consistency.sheaf import EdgeDiscrepancy, GraphSheaf


def draw_discrepancy_network(
    sheaf: GraphSheaf,
    section: dict[str, float],
    output_path: str | Path,
) -> None:
    """Save a graph image with edges colored by local incompatibility."""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    discrepancies = sheaf.edge_discrepancies(section)
    by_edge = {item.edge: item for item in discrepancies}
    max_discrepancy = max((item.discrepancy for item in discrepancies), default=0.0)
    max_discrepancy = max(max_discrepancy, 1e-9)

    positions = {
        "A": (0.0, 1.0),
        "B": (1.8, 1.0),
        "C": (3.6, 1.0),
        "D": (1.8, 0.0),
    }

    graph = sheaf.graph
    edge_colors = [
        by_edge[tuple(sorted(edge))].discrepancy / max_discrepancy
        for edge in graph.edges
    ]
    edge_widths = [
        2.0 + 5.0 * by_edge[tuple(sorted(edge))].discrepancy / max_discrepancy
        for edge in graph.edges
    ]

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.set_title("Local compatibility in a tiny sheaf", fontsize=16, pad=16)

    nx.draw_networkx_edges(
        graph,
        positions,
        edge_color=edge_colors,
        edge_cmap=plt.cm.OrRd,
        edge_vmin=0.0,
        edge_vmax=1.0,
        width=edge_widths,
        ax=ax,
    )
    nx.draw_networkx_nodes(
        graph,
        positions,
        node_color="#f7fbff",
        edgecolors="#273043",
        linewidths=1.8,
        node_size=2200,
        ax=ax,
    )
    nx.draw_networkx_labels(
        graph,
        positions,
        labels={node: f"{node}\n{section[node]:.1f}" for node in graph.nodes},
        font_size=12,
        font_weight="bold",
        ax=ax,
    )

    edge_labels = {
        item.edge: f"d={item.discrepancy:.1f}"
        for item in discrepancies
    }
    nx.draw_networkx_edge_labels(
        graph,
        positions,
        edge_labels=edge_labels,
        font_size=10,
        font_color="#4b5563",
        bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "none", "alpha": 0.85},
        ax=ax,
    )

    _add_caption(ax, discrepancies)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _add_caption(ax: plt.Axes, discrepancies: list[EdgeDiscrepancy]) -> None:
    largest = max(discrepancies, key=lambda item: item.discrepancy)
    ax.text(
        0.5,
        -0.08,
        (
            "Darker, thicker edges mark larger incompatibility. "
            f"The largest disagreement is on {largest.edge[0]}-{largest.edge[1]}."
        ),
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=10,
        color="#374151",
    )

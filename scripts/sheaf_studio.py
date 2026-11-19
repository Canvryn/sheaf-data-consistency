"""Interactive sliders for exploring the first sheaf consistency example."""

from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import matplotlib.pyplot as plt
from matplotlib.widgets import Button, Slider
import networkx as nx

from sheaf_consistency.toy_examples import (
    inconsistent_sensor_section,
    sensor_agreement_sheaf,
)


POSITIONS = {
    "A": (0.0, 1.0),
    "B": (1.8, 1.0),
    "C": (3.6, 1.0),
    "D": (1.8, 0.0),
}


def main() -> None:
    sheaf = sensor_agreement_sheaf()
    initial_section = inconsistent_sensor_section()
    section = dict(initial_section)

    fig = plt.figure(figsize=(10, 7))
    graph_ax = fig.add_axes([0.08, 0.32, 0.84, 0.62])
    slider_axes = {
        "A": fig.add_axes([0.16, 0.22, 0.68, 0.03]),
        "B": fig.add_axes([0.16, 0.17, 0.68, 0.03]),
        "C": fig.add_axes([0.16, 0.12, 0.68, 0.03]),
        "D": fig.add_axes([0.16, 0.07, 0.68, 0.03]),
    }
    reset_ax = fig.add_axes([0.84, 0.015, 0.08, 0.035])

    sliders = {
        node: Slider(
            ax=axis,
            label=f"{node} stalk",
            valmin=15.0,
            valmax=30.0,
            valinit=value,
            valstep=0.1,
        )
        for node, axis, value in (
            (node, slider_axes[node], initial_section[node])
            for node in ("A", "B", "C", "D")
        )
    }
    reset_button = Button(reset_ax, "Reset")

    def redraw() -> None:
        graph_ax.clear()
        discrepancies = sheaf.edge_discrepancies(section)
        by_edge = {item.edge: item for item in discrepancies}
        color_scale = max(5.0, max(item.discrepancy for item in discrepancies))

        edge_colors = [
            by_edge[tuple(sorted(edge))].discrepancy / color_scale
            for edge in sheaf.graph.edges
        ]
        edge_widths = [
            2.0 + 5.0 * by_edge[tuple(sorted(edge))].discrepancy / color_scale
            for edge in sheaf.graph.edges
        ]

        nx.draw_networkx_edges(
            sheaf.graph,
            POSITIONS,
            edge_color=edge_colors,
            edge_cmap=plt.cm.OrRd,
            edge_vmin=0.0,
            edge_vmax=1.0,
            width=edge_widths,
            ax=graph_ax,
        )
        nx.draw_networkx_nodes(
            sheaf.graph,
            POSITIONS,
            node_color="#f7fbff",
            edgecolors="#273043",
            linewidths=1.8,
            node_size=2200,
            ax=graph_ax,
        )
        nx.draw_networkx_labels(
            sheaf.graph,
            POSITIONS,
            labels={node: f"{node}\n{section[node]:.1f}" for node in sheaf.graph.nodes},
            font_size=12,
            font_weight="bold",
            ax=graph_ax,
        )
        nx.draw_networkx_edge_labels(
            sheaf.graph,
            POSITIONS,
            edge_labels={item.edge: f"d={item.discrepancy:.1f}" for item in discrepancies},
            font_size=10,
            font_color="#4b5563",
            bbox={
                "boxstyle": "round,pad=0.2",
                "fc": "white",
                "ec": "none",
                "alpha": 0.85,
            },
            ax=graph_ax,
        )

        total = sheaf.total_discrepancy(section)
        global_status = "yes" if sheaf.is_global_section(section, tolerance=0.25) else "no"
        graph_ax.set_title(
            f"Sheaf Studio: total discrepancy = {total:.2f}, approximately global = {global_status}",
            fontsize=14,
            pad=14,
        )
        graph_ax.text(
            0.5,
            -0.04,
            "Each slider changes one local stalk value. Edges darken when neighboring values stop agreeing.",
            transform=graph_ax.transAxes,
            ha="center",
            va="top",
            fontsize=10,
            color="#374151",
        )
        graph_ax.axis("off")
        fig.canvas.draw_idle()

    def update(node: str) -> None:
        section[node] = sliders[node].val
        redraw()

    def reset(_event) -> None:
        for node, slider in sliders.items():
            section[node] = initial_section[node]
            slider.reset()
        redraw()

    for node, slider in sliders.items():
        slider.on_changed(lambda _value, node=node: update(node))
    reset_button.on_clicked(reset)

    redraw()
    plt.show()


if __name__ == "__main__":
    main()

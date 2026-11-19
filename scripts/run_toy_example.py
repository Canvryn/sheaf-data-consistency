"""Run the first sheaf consistency example and save a visualization."""

from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from sheaf_consistency.toy_examples import (
    inconsistent_sensor_section,
    sensor_agreement_sheaf,
)
from sheaf_consistency.visualize import draw_discrepancy_network


def main() -> None:
    output_path = PROJECT_ROOT / "results" / "toy_network_discrepancy.png"

    sheaf = sensor_agreement_sheaf()
    section = inconsistent_sensor_section()
    discrepancies = sheaf.edge_discrepancies(section)

    print("Local readings:")
    for node, value in section.items():
        print(f"  {node}: {value:.1f}")

    print("\nEdge discrepancies:")
    for item in discrepancies:
        u, v = item.edge
        print(f"  {u}-{v}: {item.discrepancy:.2f}")

    print(f"\nTotal discrepancy: {sheaf.total_discrepancy(section):.2f}")
    print(f"Global section? {sheaf.is_global_section(section)}")

    draw_discrepancy_network(sheaf, section, output_path)
    print(f"\nSaved visualization to {output_path}")


if __name__ == "__main__":
    main()

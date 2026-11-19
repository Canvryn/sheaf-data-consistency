import pytest

from sheaf_consistency.toy_examples import (
    compatible_sensor_section,
    inconsistent_sensor_section,
    sensor_agreement_sheaf,
)


def test_compatible_section_has_zero_discrepancy():
    sheaf = sensor_agreement_sheaf()
    section = compatible_sensor_section()

    assert sheaf.is_global_section(section)
    assert sheaf.total_discrepancy(section) == 0.0


def test_inconsistent_section_has_large_discrepancy_near_d():
    sheaf = sensor_agreement_sheaf()
    section = inconsistent_sensor_section()

    discrepancies = {
        item.edge: item.discrepancy
        for item in sheaf.edge_discrepancies(section)
    }

    assert not sheaf.is_global_section(section)
    assert discrepancies[("A", "B")] == pytest.approx(0.2)
    assert discrepancies[("A", "D")] == pytest.approx(5.0)
    assert discrepancies[("B", "C")] == pytest.approx(0.1)
    assert discrepancies[("C", "D")] == pytest.approx(4.9)

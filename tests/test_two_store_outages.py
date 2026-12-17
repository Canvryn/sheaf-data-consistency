import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest

from sheaf_consistency.forecasting.data import METADATA, grouped_sales_panel, synthetic_sales
from sheaf_consistency.forecasting.two_store_outages import allocate_state_item_residuals, two_store_outage


@pytest.fixture
def panel():
    stores = (("A", "CA"), ("B", "CA"), ("C", "CA"), ("X", "TX"), ("Y", "TX"))
    metadata = pd.DataFrame(
        [(item, "dept", "cat", store, state) for item in ("item_1", "item_2") for store, state in stores],
        columns=METADATA,
    )
    sales = [[2, 4], [6, 4], [10, 8], [7, 1], [9, 5], [2, 2], [4, 4], [11, 11], [5, 2], [3, 4]]
    return grouped_sales_panel(metadata, np.array(sales))


def test_cross_state_retained_totals_determine_each_missing_forecast(panel):
    outage = two_store_outage(panel, ("A", "X"))
    observations = np.where(outage.hidden[:, None], np.nan, panel.sales)
    visible = panel.sheaf.summing[~outage.hidden][:, outage.bottom_indices]

    assert outage.identified_bottom == 4
    assert outage.indistinguishable_pairs == 0
    assert np.linalg.matrix_rank(visible.toarray()) == len(outage.bottom_indices)
    assert_allclose(
        allocate_state_item_residuals(panel, outage, observations, np.zeros(panel.sheaf.n_bottom)),
        panel.sales,
    )


def test_same_state_pair_has_equal_columns_in_every_retained_sum(panel):
    outage = two_store_outage(panel, ("A", "B"))
    transfer = np.zeros(panel.sheaf.n_bottom)
    transfer[outage.bottom_indices[:2]] = [1, -1]
    change = panel.sheaf.summing @ transfer

    assert outage.identified_bottom == 0
    assert outage.indistinguishable_pairs == 2
    assert change[outage.bottom_indices[0]] == 1
    assert_allclose(change[~outage.hidden], 0)


def test_subtotal_allocation_uses_sales_shares_and_preserves_negative_residuals(panel):
    outage = two_store_outage(panel, ("A", "B"))
    observations = np.where(outage.hidden[:, None], np.nan, panel.sales)
    first_total = panel.labels.index("state/item: CA | item_1")
    observations[first_total] = 2
    volume = np.zeros(panel.sheaf.n_bottom)
    volume[outage.bottom_indices] = [1, 3, 0, 0]

    forecast = allocate_state_item_residuals(panel, outage, observations, volume)

    assert_allclose(forecast[outage.bottom_indices], [[-2, -1.5], [-6, -4.5], [3, 3], [3, 3]])
    assert_allclose(outage.item_subtotals @ forecast[outage.bottom_indices], [[-8, -6], [6, 6]])
    assert_allclose(panel.sheaf.constraints @ forecast, 0)


def test_allocation_leaves_values_missing_when_their_state_item_total_is_hidden():
    panel = synthetic_sales(items=2, stores=4, days=28)
    outage = two_store_outage(panel, ("store_0", "store_3"))
    observations = np.where(outage.hidden[:, None], np.nan, panel.sales)
    forecast = allocate_state_item_residuals(panel, outage, observations, np.ones(panel.sheaf.n_bottom))

    assert not len(outage.state_item_rows)
    assert np.isnan(forecast[outage.bottom_indices]).all()

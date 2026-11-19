from zipfile import ZipFile

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pandas as pd
import pytest

from sheaf_consistency.forecasting.data import (
    METADATA,
    grouped_sales_panel,
    load_m5,
    m5_revenue_weights,
)
from sheaf_consistency.forecasting.experiment import _rmsse_scale


def test_archive_loading_aligns_the_holdout_and_weights_each_level(tmp_path):
    metadata = pd.DataFrame([
        ("I1", "D1", "C1", "S1", "R1"),
        ("I2", "D2", "C2", "S1", "R1"),
    ], columns=METADATA)
    train = metadata.assign(**{f"d_{d}": [2, 5] for d in range(1, 36)})
    following = metadata.iloc[::-1].assign(**{f"d_{d}": [7, 3] for d in range(36, 64)})
    calendar = pd.DataFrame({
        "date": pd.date_range(start="2011-01-29", periods=63).strftime("%Y-%m-%d"),
        "wm_yr_wk": [1] * 35 + [2] * 28,
    })
    prices = pd.DataFrame([
        ("I1", "S1", 1, 5), ("I2", "S1", 1, 6),
        ("I1", "S1", 2, 100), ("I2", "S1", 2, 100),
    ], columns=["item_id", "store_id", "wm_yr_wk", "sell_price"])
    archive_path = tmp_path / "m5.zip"
    with ZipFile(archive_path, "w") as archive:
        for name, frame in (
            ("sales_train_evaluation.csv", train), ("sales_test_evaluation.csv", following),
            ("calendar.csv", calendar), ("sell_prices.csv", prices),
        ):
            archive.writestr(f"datasets/{name}", frame.to_csv(index=False))

    panel = load_m5(archive_path, items_per_category=None, competition_holdout=True)
    assert panel.sales.shape[1] == 63
    assert_array_equal(panel.sales[:2, 35], [3, 7])
    assert panel.sales[panel.total_index, -1] == 10
    weights = m5_revenue_weights(archive_path, panel, [35])[35]
    assert_allclose(weights[:2], np.array([1/4, 3/4]) / 12)
    for level in set(panel.levels):
        assert weights[np.array(panel.levels) == level].sum() == pytest.approx(1/12)


def test_loader_rejects_nonconsecutive_days(tmp_path):
    (tmp_path / "sales_train_evaluation.csv").write_text(
        ",".join([*METADATA, "d_1", "d_3"]) + "\nI,D,C,S,R,1,2\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="consecutive"):
        load_m5(tmp_path)


def test_panel_rejects_duplicate_item_store_rows():
    metadata = pd.DataFrame([("I", "D", "C", "S", "R")] * 2, columns=METADATA)
    with pytest.raises(ValueError, match="one sales series"):
        grouped_sales_panel(metadata, np.ones((2, 5)))


def test_rmsse_scale_starts_at_first_nonzero_sale():
    history = np.array([[0, 0, 3, 5, 4], [0, 0, 0, 0, 0], [0, 0, 0, 0, 1]])
    assert_allclose(_rmsse_scale(history), [2.5, 0, 0])

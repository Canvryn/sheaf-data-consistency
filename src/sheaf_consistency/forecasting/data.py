"""Deterministic synthetic data and a loader for the M5 grouped sales panel."""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
import re
from typing import BinaryIO
from zipfile import ZipFile

import numpy as np
import pandas as pd

from sheaf_consistency.forecasting.aggregation import AggregationSheaf, aggregation_sheaf


SERIES_KEY = ["item_id", "store_id"]
METADATA = ["item_id", "dept_id", "cat_id", "store_id", "state_id"]
AGGREGATION_LEVELS = (
    ("state", ["state_id"]),
    ("store", ["store_id"]),
    ("category", ["cat_id"]),
    ("department", ["dept_id"]),
    ("state/category", ["state_id", "cat_id"]),
    ("state/department", ["state_id", "dept_id"]),
    ("store/category", ["store_id", "cat_id"]),
    ("store/department", ["store_id", "dept_id"]),
    ("item", ["item_id"]),
    ("state/item", ["state_id", "item_id"]),
)
SALES_FILE = "sales_train_evaluation.csv"
EVALUATION_FILE = "sales_test_evaluation.csv"


@dataclass(frozen=True)
class SalesPanel:
    """Sales have shape (all series, chronological days), with bottom rows first."""

    sheaf: AggregationSheaf
    metadata: pd.DataFrame
    sales: np.ndarray
    labels: tuple[str, ...]
    levels: tuple[str, ...]

    @property
    def total_index(self) -> int:
        return self.sheaf.n_bottom


def grouped_sales_panel(metadata: pd.DataFrame, bottom_sales: np.ndarray) -> SalesPanel:
    """Use M5's group definitions to sum a panel of item/store sales."""
    metadata = metadata.loc[:, METADATA].reset_index(drop=True)
    _validate_metadata(metadata)
    bottom_sales = np.asarray(bottom_sales, dtype=np.float32)
    if bottom_sales.ndim != 2 or bottom_sales.shape[0] != len(metadata) or not bottom_sales.shape[1]:
        raise ValueError("Expected one bottom-sales row per item/store pair and at least one day.")
    if not np.isfinite(bottom_sales).all() or (bottom_sales < 0).any():
        raise ValueError("Sales must be finite and nonnegative.")

    labels = [
        "item/store: " + " | ".join(key)
        for key in metadata[SERIES_KEY].itertuples(index=False, name=None)
    ]
    levels = ["item/store"] * len(metadata)
    groups = [range(len(metadata))]
    labels.append("total")
    levels.append("total")
    for level, keys in AGGREGATION_LEVELS:
        for group_key, members in metadata.groupby(keys, sort=True).indices.items():
            labels.append(f"{level}: " + " | ".join(np.atleast_1d(group_key)))
            groups.append(members)
            levels.append(level)

    sheaf = aggregation_sheaf(len(metadata), groups)
    sales = sheaf.summing.astype(bottom_sales.dtype) @ bottom_sales
    return SalesPanel(sheaf, metadata, sales, tuple(labels), tuple(levels))


def synthetic_sales(
    items: int = 9, stores: int = 4, days: int = 392, seed: int = 42
) -> SalesPanel:
    """Generate counts with heterogeneous trends, weekly patterns, and intermittency."""
    if min(items, stores, days) < 1:
        raise ValueError("Items, stores, and days must be positive.")
    rows = [
        (f"item_{item}", f"dept_{item % 6}", f"cat_{item % 3}",
         f"store_{store}", f"state_{store % 3}")
        for item in range(items) for store in range(stores)
    ]
    rng = np.random.default_rng(seed)
    time = np.arange(days)
    volume = rng.lognormal(mean=1.0, sigma=0.9, size=(len(rows), 1))
    trend = rng.uniform(-0.8, 1.4, size=(len(rows), 1))
    weekly_phase = rng.integers(0, 7, size=(len(rows), 1))
    weekly_strength = rng.uniform(0, 0.65, size=(len(rows), 1))
    rate = volume * np.exp(trend * (time / days))
    rate *= 1 + weekly_strength * np.cos(2 * np.pi * (time - weekly_phase) / 7)
    rate *= np.where((time % 61) < 5, 1.5, 1.0)
    sales = rng.poisson(rate)
    sales[rng.random(sales.shape) < rng.uniform(0, 0.35, size=(len(rows), 1))] = 0
    return grouped_sales_panel(pd.DataFrame(rows, columns=METADATA), sales)


def load_m5(
    source: str | Path,
    items_per_category: int | None = 2,
    seed: int = 42,
    competition_holdout: bool = False,
) -> SalesPanel:
    """Read M5 sales from the archive or from a directory of extracted tables."""
    source = Path(source)
    with _m5_table(source, SALES_FILE) as table:
        columns = pd.read_csv(table, nrows=0).columns
    days = _day_columns(columns)
    with _m5_table(source, SALES_FILE) as table:
        metadata = pd.read_csv(table, usecols=METADATA, dtype=str)
    _validate_metadata(metadata)

    skiprows = None
    if items_per_category is not None:
        if items_per_category < 1:
            raise ValueError("items_per_category must be positive or None for the full panel.")
        rng = np.random.default_rng(seed)
        picked = []
        for _, group in metadata.groupby("cat_id", sort=True):
            items = sorted(group.item_id.unique())
            picked.extend(rng.choice(items, min(items_per_category, len(items)), replace=False))
        keep = metadata.item_id.isin(picked).to_numpy()
        skip = set(np.flatnonzero(~keep) + 1)
        skiprows = skip.__contains__
        metadata = metadata.loc[keep]

    with _m5_table(source, SALES_FILE) as table:
        sales = pd.read_csv(table, usecols=days, skiprows=skiprows, dtype=np.float32)
    bottom_sales = sales[days].to_numpy(copy=False)
    if competition_holdout:
        holdout = _load_evaluation(source, metadata, len(days) + 1)
        bottom_sales = np.concatenate((bottom_sales, holdout), axis=1)
    return grouped_sales_panel(metadata, bottom_sales)


def _load_evaluation(source: Path, metadata: pd.DataFrame, first_day: int) -> np.ndarray:
    with _m5_table(source, EVALUATION_FILE) as table:
        columns = pd.read_csv(table, nrows=0).columns
    days = _day_columns(columns, first_day)
    if len(days) != 28:
        raise ValueError("The M5 competition evaluation file must supply 28 days.")
    with _m5_table(source, EVALUATION_FILE) as table:
        types = {**dict.fromkeys(METADATA, str), **dict.fromkeys(days, np.float32)}
        evaluation = pd.read_csv(table, usecols=METADATA + days, dtype=types)
    _validate_metadata(evaluation)
    keys = pd.MultiIndex.from_frame(metadata[SERIES_KEY])
    evaluation = evaluation.set_index(SERIES_KEY).reindex(keys)
    static = [column for column in METADATA if column not in SERIES_KEY]
    if not np.array_equal(evaluation[static].to_numpy(), metadata[static].to_numpy()):
        raise ValueError("M5 evaluation metadata does not match the training series.")
    return evaluation[days].to_numpy(copy=False)


def m5_revenue_weights(
    source: str | Path, panel: SalesPanel, origins: list[int]
) -> dict[int, np.ndarray]:
    """Use prices and sales from the 28 days before each origin for WRMSSE."""
    source = Path(source)
    if not origins or min(origins) < 28 or max(origins) > panel.sales.shape[1]:
        raise ValueError("Each origin needs 28 preceding days for revenue weights.")
    with _m5_table(source, "calendar.csv") as table:
        calendar = pd.read_csv(table, usecols=lambda column: column in {"d", "date", "wm_yr_wk"})
    if "d" not in calendar:
        if "date" not in calendar:
            raise ValueError("M5 calendar needs a day column or dates.")
        # The competition CSV has d labels. The public mirror supplies dates.
        dates = pd.to_datetime(calendar["date"], format="%Y-%m-%d")
        day_numbers = (dates - pd.Timestamp("2011-01-29")).dt.days + 1
        if day_numbers.isna().any() or (day_numbers < 1).any():
            raise ValueError("M5 calendar dates must be on or after 2011-01-29.")
        calendar["d"] = "d_" + day_numbers.astype(str)
    calendar = calendar.set_index("d")
    if "wm_yr_wk" not in calendar or not calendar.index.is_unique:
        raise ValueError("M5 calendar must provide a sales week and one row per day.")

    days = {origin: [f"d_{day}" for day in range(origin - 27, origin + 1)] for origin in origins}
    weeks = {origin: calendar["wm_yr_wk"].reindex(labels).to_numpy() for origin, labels in days.items()}
    all_weeks = np.unique(np.concatenate(list(weeks.values())))
    if pd.isna(all_weeks).any():
        raise ValueError("M5 calendar must provide a sales week for every required day.")

    columns = SERIES_KEY + ["wm_yr_wk", "sell_price"]
    selected = panel.metadata[SERIES_KEY]
    matches = []
    with _m5_table(source, "sell_prices.csv") as table:
        with pd.read_csv(table, usecols=columns, chunksize=250_000) as chunks:
            for chunk in chunks:
                relevant = chunk.loc[chunk.wm_yr_wk.isin(all_weeks)]
                matches.append(relevant.merge(selected, on=SERIES_KEY, how="inner"))
    prices = pd.concat(matches, ignore_index=True) if matches else pd.DataFrame(columns=columns)
    if prices.duplicated(SERIES_KEY + ["wm_yr_wk"]).any():
        raise ValueError("M5 prices must be unique for each item, store, and week.")
    if not np.isfinite(prices["sell_price"].to_numpy(dtype=float)).all() or (prices.sell_price < 0).any():
        raise ValueError("Selected M5 prices must be finite and nonnegative.")
    weekly = prices.pivot(index=SERIES_KEY, columns="wm_yr_wk", values="sell_price")
    weekly = weekly.reindex(pd.MultiIndex.from_frame(selected))

    weights = {}
    for origin, price_weeks in weeks.items():
        daily_prices = weekly.reindex(columns=price_weeks).to_numpy(dtype=float)
        units = panel.sales[:panel.sheaf.n_bottom, origin - 28:origin]
        if np.any((units > 0) & ~np.isfinite(daily_prices)):
            raise ValueError("M5 prices are missing where positive sales were recorded.")
        revenue = np.sum(units * np.nan_to_num(daily_prices), axis=1)
        total = revenue.sum()
        if total <= 0:
            raise ValueError("M5 revenue weights require positive total historical revenue.")
        weights[origin] = (panel.sheaf.summing @ revenue) / (total * len(set(panel.levels)))
    return weights


def _day_columns(columns: pd.Index, first_day: int = 1) -> list[str]:
    found = {}
    for column in columns:
        if column.startswith("d_"):
            match = re.fullmatch(r"d_([1-9]\d*)", column)
            if not match:
                raise ValueError(f"Invalid M5 day column {column!r}.")
            found[int(match[1])] = column
    if not found or sorted(found) != list(range(first_day, first_day + len(found))):
        raise ValueError(f"M5 day columns must be consecutive starting at d_{first_day}.")
    return [found[day] for day in sorted(found)]


def _validate_metadata(metadata: pd.DataFrame) -> None:
    fields = metadata[METADATA]
    if fields.empty or fields.isna().any().any() or fields.eq("").any().any():
        raise ValueError("M5 metadata must be complete and nonempty.")
    if fields.duplicated(SERIES_KEY).any():
        raise ValueError("Each item/store pair must have one sales series.")
    for key, values in (
        ("item_id", ["cat_id", "dept_id"]),
        ("dept_id", ["cat_id"]),
        ("store_id", ["state_id"]),
    ):
        if (fields.groupby(key)[values].nunique() > 1).any().any():
            raise ValueError(f"Inconsistent aggregation metadata for {key}.")


@contextmanager
def _m5_table(source: Path, filename: str) -> Iterator[Path | BinaryIO]:
    if source.is_dir():
        yield source / filename
    else:
        with ZipFile(source) as archive:
            matches = [name for name in archive.namelist() if PurePosixPath(name).name == filename]
            if len(matches) != 1:
                raise ValueError(f"Expected exactly one {filename} in {source.name}.")
            with archive.open(matches[0]) as table:
                yield table

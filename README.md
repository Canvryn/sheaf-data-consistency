# Sheaf Data Consistency

This project uses cellular sheaves to check local-to-global consistency. The
four-sensor demo introduces the idea. The forecasting benchmark applies it to
overlapping demand aggregates and compares the results with standard
reconciliation methods.

> How can locally defined data and compatibility relationships be used to
> determine whether observations fit together into a coherent global
> description?

## Retail forecast recovery

What can we recover when a store's forecast feed goes offline? The M5 case
study tests 40 outages on item samples and 20 on the full panel of 42,840
series. It compares historical fill, subtraction from item totals, and
exact and soft reconciliation. On the full panel, training-based constraint
weights lowered hidden-forecast RMSSE by 3.7% in each window at the same
aggregation-gap target as uniform weights. Bounded MinT produced coherent,
nonnegative forecasts in every full-panel outage.

[Case study, figures, and reproduction commands](docs/store_outage_case_study.md)

## Run the forecasting benchmark

Use Python 3.10 or later. Run these commands from the project root.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe scripts/run_forecast_reconciliation.py
```

The default experiment generates synthetic sales and fits a base forecast for
each series. It runs two 28-day backtests and compares bottom-up, top-down,
OLS, weighted least squares, MinT, and a sweep of soft consistency penalties.
Each method receives the same base forecasts. The benchmark also repeats the
comparison after corrupting some intermediate forecasts.

The sheaf places a separate vertex at each sum constraint. Its restriction
maps compare local copies of the children and their sum with the reported
series. This construction makes exact global sections correspond to coherent
forecasts. With the same precision matrix, exact reconciliation computes the
same projection as standard least squares or MinT. The soft formulation
exposes how a chosen penalty trades off agreement against fidelity to the base
forecasts.

- [Mathematical formulation](docs/forecasting_theory.md)
- [M5 data and experiment commands](docs/forecasting_experiments.md)
- [Results and limitations](docs/forecasting_results.md)

## Four-sensor proof of concept

The introductory example is a small sensor agreement network.

```text
A -- B -- C
|         |
D --------
```

Each vertex represents a sensor. Its stalk is the space of possible readings.

```text
F(A) = F(B) = F(C) = F(D) = R
```

Each edge has a comparison stalk.

```text
F(e) = R
```

The restriction maps are identity maps. For an edge `e = (u, v)`,
the discrepancy is the norm of the difference in the edge stalk.

```text
d_e = ||rho_{u,e}(x_u) - rho_{v,e}(x_v)||
```

With identity restrictions and scalar stalks, this reduces to an absolute difference.

```text
d_e = |x_u - x_v|
```

An assignment gives a reading for every sensor. It extends to a global section
when the two restricted readings agree exactly on every edge. On this
connected graph with identity maps, this means all four readings are equal.

```bash
python scripts/run_toy_example.py
```

This prints the readings, the individual edge discrepancies and their sum,
and saves a static visualization to `results/toy_network_discrepancy.png`.

The interactive studio lets you change the readings with sliders.

```bash
python scripts/sheaf_studio.py
```

Move D from 25.0 to 20.0. The two large discrepancies shrink, and every edge
passes the Studio's 0.25 tolerance. Set B and C to 20.0 as well to obtain
exact agreement.

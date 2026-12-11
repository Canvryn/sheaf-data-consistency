# Recovering retail forecasts after a store outage

If a store's forecast feed is unavailable, planners may still have total
forecasts that include its demand. This study tests what those overlapping
forecasts can recover and asks whether training-based weights improve soft
reconciliation at the same level of aggregation disagreement.

## Simulated outage

Each run hides one store for all 28 forecast days. The mask covers its
item/store forecasts and any aggregate that depends entirely on that store.
Cross-store forecasts, other stores, and historical sales remain available.
The experiment rotates through every store in the panel and evaluates against
the recorded holdout sales. A separate control adds noise to intermediate
forecasts with the inputs otherwise complete. The data come from the
[M5 Accuracy competition](https://doi.org/10.1016/j.ijforecast.2021.11.013).

A cross-store item total and all but one of its store forecasts determine the
missing value by subtraction when those values are exact. With several unknown
contributors, a total may determine only their sum. The synthetic checks
include both patterns. In the soft fits, equally good solutions use the same
scaled minimum-norm convention across variants.

## Methods and scoring

- **History fill** uses each hidden series' 28-day training mean and keeps
  surviving forecasts as supplied.
- **Item subtraction** subtracts the surviving bottom forecasts from each
  available item total with one missing store. It sums the resulting bottom
  forecasts to rebuild aggregates. A bottom forecast without an applicable
  total remains missing.
- **Exact WLS** fits coherent forecasts with diagonal forecast-error precision.
  **Bounded MinT** fits coherent, nonnegative forecasts with the shrinkage
  covariance. Both methods use the available observations.
- **Soft reconciliation** uses one common weighted data fit and three
  penalties. The uniform penalty uses the row-normalized sum constraints
  $R$. The raw control scales the raw constraints to the same Frobenius
  norm. The reliability variant weights each row of $R$ using its mean
  squared disagreement on pre-holdout calibration forecasts.

For the reliability variant, each calibration mean square is averaged
with the median positive mean square. The inverses are rescaled to average
one. This stabilizes near-zero estimates and keeps the penalty's scale
comparable. Each soft variant uses the same five penalty strengths.

The primary error metric is mean RMSSE over the hidden item/store series.
Whole-panel WRMSSE also reflects changes to the observed series and their
aggregates. All methods use the same unweighted RMS gap $\|Rx\|_F/\sqrt{mh}$,
where $m$ is the number of constraints and $h$ is the number of forecast days.
The target gaps are 10%, 25%, and 50% of the calibration RMS gap for each
window. Within each store and window, the comparison interpolates scores
between the first adjacent strengths that bracket a target. A store is
included at a target when all three soft variants bracket it. This gives
descriptive same-gap estimates without selecting strengths by holdout error.

## Results

The seed-42 panel had six items and 210 total series. The second panel
used seed 104, 36 items, 658 series, and two earlier holdout windows.
Both panels contained all ten stores. Each row below averages ten
one-store outages at the 25% calibration-gap target.

| Panel | Holdout days | Uniform RMSSE | Raw RMSSE | Reliability RMSSE | Reliability beats uniform |
| --- | --- | ---: | ---: | ---: | ---: |
| Six items | 1914–1941 | 0.7581 | 0.7707 | **0.7541** | 3/10 |
| Six items | 1942–1969 | 0.8677 | 0.8639 | **0.8626** | 5/10 |
| 36 items | 1830–1857 | 0.9677 | 1.0769 | **0.9044** | 10/10 |
| 36 items | 1858–1885 | 0.9499 | 1.0364 | **0.8858** | 10/10 |

Reliability weights lowered mean hidden-series RMSSE relative to the
uniform penalty in all four windows. The reduction was about 0.5–0.6%
on the smaller panel and 6.5–6.8% on the larger panel. On the larger
panel the raw control had the lowest whole-panel WRMSSE of the three
soft variants at this target, including in the noise-only runs.
The 10% target also bracketed all ten outages in each window. At 50%,
only one store had a common bracket in the first 36-item window.

![Recovery error versus aggregation gap in two holdout windows](figures/m5_store_outages.png)

The figure shows direct scores on the 36-item panel averaged across stores.
Each line follows the penalty sweep. The table above matches gaps separately
for each store before averaging.

| Panel | Reference method | Hidden RMSSE | Whole-panel WRMSSE | Mean normalized gap | Negative cells |
| --- | --- | ---: | ---: | ---: | ---: |
| Six items | History fill | **0.6804** | 0.8630 | 0.3576 | 0 |
| Six items | Item subtraction | 1.1723 | 0.9050 | 0 | 2,604 |
| Six items | Exact WLS | 0.8082 | 0.8600 | 0 | 3,324 |
| Six items | Bounded MinT | 0.7474 | **0.8457** | 0 | 0 |
| 36 items | History fill | **0.6983** | 1.0141 | 1.2027 | 0 |
| 36 items | Item subtraction | 1.5619 | 1.0749 | 0 | 9,060 |
| 36 items | Exact WLS | 0.8859 | 0.9321 | 0 | 30,196 |
| 36 items | Bounded MinT | 0.7967 | **0.9092** | 0 | 0 |

The reference scores average 20 outages per panel. Negative counts cover
all series and days across those outages. Item subtraction recovered a
number for every hidden bottom series. It also had the largest error on
those series, showing how errors in the surviving forecasts can compound.
History fill had the lowest hidden-series error and left aggregation
disagreements. Bounded MinT satisfied all sums and nonnegativity and led
whole-panel WRMSSE in three of the four windows across the tested methods.

## Full-panel scale pilot

The CA_1 outage on days 1582–1609 ran on all 42,840 M5 series. It
hid 3,060 forecasts per day, including 3,049 bottom series. All 19 methods
completed, with full forecast and constraint coverage.

| Reference method | Hidden RMSSE | Mean RMSSE | Normalized RMS gap | Negative cells | Solve seconds | Peak traced MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| History fill | **0.7127** | 0.7763 | 1.0423 | 0 | 0.01 | 9.22 |
| Item subtraction | 1.3096 | 0.8318 | 0 | 27,456 | 0.03 | 11.44 |
| Exact WLS | 0.9359 | 0.7851 | 0 | 130,128 | 2.40 | 78.91 |
| Bounded MinT | 0.8406 | **0.7722** | 0 | 0 | 69.41 | 53.84 |

Mean RMSSE uses the 42,530 series with positive scale denominators.
The hidden score uses 3,039 eligible bottom series. Strict WRMSSE is
undefined in this window because 31 positive-revenue series have
zero scale. The eligible series cover 99.9995% of revenue weight.

At the 25% target, the three soft variants were also fitted directly.
The refinement bisected each first bracket on the log penalty scale
using the forecast gap. It brought all three fits within 0.5% of the
target gap of 0.26110. The direct fits had the same ranking as the
interpolated scores.

| Soft penalty | Fitted strength | Normalized RMS gap | Hidden RMSSE |
| --- | ---: | ---: | ---: |
| Uniform | 0.12863969 | 0.26174 | 0.9618 |
| Scale-matched raw | 0.64938163 | 0.26230 | 1.0002 |
| Reliability-weighted | 4.29351021 | 0.26125 | **0.9362** |

The 10% target also had a shared bracket. The 50% target fell outside
the shared gap range for this pilot.

The 19 solves took 84.23 seconds on one BLAS thread, excluding loading,
training, and scoring. A separate memory pass reproduced the scores
and traced peak reconciliation allocations. It measured 88.47–92.50 MiB
for the three soft methods at $\lambda=1$.

The reduced soft fit finished the raw penalty
with $\lambda=1$ in 0.81 seconds, compared with 74.19 seconds for the
stacked fit. At $\lambda=10$ the stacked raw fit reached its iteration
limit and the reduced fit completed in 0.96 seconds. Among the completed
fits common to both runs, the largest change in hidden RMSSE was
$2.3\times10^{-8}$. Reopening the completed checkpoint recovered all 19
scores without solving again. See
[the reduced objective](forecasting_theory.md#soft-reconciliation).

## Scope and next validation

The comparisons cover simulated one-store outages on two item samples
and one full-panel pilot. Outages in the same window share forecasts
and sales, so the paired counts describe these runs. The next validation
extends the full-panel pilot to the remaining stores and the second
window, then adds a multi-store outage that removes some of the
information supplied by overlapping totals.

## Reproduce

The benchmark CLI runs on synthetic sales without a download. The M5
commands reproduce the seeded sample and the larger panel on different
dates. See [setup and commands](forecasting_experiments.md#store-forecast-outages).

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

## Full-panel validation

The full M5 benchmark covers all 42,840 series and two 28-day holdouts,
days 1582–1609 and 1772–1799. Each window includes an outage for each of
the ten stores. Every outage hides 3,060 series per day, including 3,049
item/store forecasts. All 380 fits completed with full forecast and
constraint coverage.

The soft scores below are interpolated at the same normalized gap for
each store and then averaged across paired stores. The primary target
is 25% of the training calibration gap.

| Holdout days | Target | Normalized gap | Paired stores | Uniform RMSSE | Raw RMSSE | Reliability RMSSE | Reliability beats uniform |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1582–1609 | 10% | 0.10444 | 10/10 | 0.9373 | 0.9563 | **0.9253** | 10/10 |
| 1582–1609 | 25% | 0.26110 | 10/10 | 0.9625 | 1.0270 | **0.9270** | 10/10 |
| 1582–1609 | 50% | 0.52220 | 6/10 | 0.9595 | 1.0974 | **0.8819** | 6/6 |
| 1772–1799 | 10% | 0.10908 | 10/10 | 0.9254 | 0.9441 | **0.9143** | 10/10 |
| 1772–1799 | 25% | 0.27270 | 10/10 | 0.9502 | 1.0135 | **0.9149** | 10/10 |
| 1772–1799 | 50% | 0.54541 | 5/10 | 0.9496 | 1.0838 | **0.8729** | 5/5 |

At the primary gap, reliability weighting lowered mean hidden RMSSE by
3.7% relative to uniform weights in each window. It also had lower
hidden RMSSE than both soft controls in each of the 20 paired outages.
The 50% rows cover the stores where all three sweeps bracketed the target.
In the second window, the 25% WRMSSE estimates were 1.2189 for uniform,
1.2222 for raw, and 1.2098 for reliability weighting.

Each reference-method row averages ten outages. Negative cells are summed
across all series and forecast days in those outages.

| Holdout days | Reference method | Hidden RMSSE | Mean RMSSE | WRMSSE | Normalized RMS gap | Negative cells |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1582–1609 | History fill | **0.7066** | 0.7760 | — | 1.0173 | 0 |
| 1582–1609 | Item subtraction | 1.4935 | 0.8507 | — | 0 | 345,688 |
| 1582–1609 | Exact WLS | 0.9250 | 0.7843 | — | 0 | 1,280,612 |
| 1582–1609 | Bounded MinT | 0.8289 | **0.7715** | — | 0 | 0 |
| 1772–1799 | History fill | **0.6892** | 0.7796 | 1.2189 | 1.0122 | 0 |
| 1772–1799 | Item subtraction | 1.4702 | 0.8522 | 1.2765 | 0 | 338,844 |
| 1772–1799 | Exact WLS | 0.9147 | 0.7882 | 1.2214 | 0 | 1,344,972 |
| 1772–1799 | Bounded MinT | 0.8242 | **0.7759** | **1.2175** | 0 | 0 |

History fill had the lowest hidden-series error in both windows. Bounded
MinT had the lowest whole-panel mean RMSSE and satisfied every sum and
nonnegativity constraint. Mean RMSSE covers 42,530 eligible series in the
first window and 42,813 in the second. In the first window, 31 series with
positive revenue weight have zero scaling denominators, so strict WRMSSE
is undefined. The eligible series cover 99.9995% of the revenue weight.

Median summed solve time per outage was 115.37 seconds in the first window
and 145.42 seconds in the second. The standalone CA_1 pilot is included.
The other 19 cases ran in four concurrent batches with one BLAS thread
per process. The reported solve times exclude loading, training, and scoring.

### Full-panel scale pilot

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

## Two-store outages

We hide `CA_1` with `TX_1` and `CA_1` with `CA_2` in the same two
full-panel windows. Each outage hides 6,120 series per day, including
6,098 item/store forecasts for 3,049 items. Every retained aggregate
includes at least one unaffected store.

| Stores | Retained state/item totals with missing stores | Individually identified forecasts | Item subtotals with an ambiguous split |
| --- | ---: | ---: | ---: |
| CA_1 + TX_1 | 6,098 | 6,098 | 0 |
| CA_1 + CA_2 | 3,049 | 0 | 3,049 |

For the cross-state pair, each affected state/item total contains one
missing store. Subtracting the other stores determines its forecast
under the sum equations. For the same-state pair, the two columns for
each item are identical across all surviving sum rows. Transferring a
unit between the affected stores leaves those sums fixed. The surviving
totals determine the combined amount for each item and leave its
allocation across the two stores open. A positive subtotal allows
multiple nonnegative splits.

The allocation baseline subtracts the surviving forecasts from each
retained state/item total. For the same-state pair, it divides each
residual using shares from the last 28 days of training sales, with
equal shares when the two stores have zero combined sales. The negative
residuals are counted in the table. Both methods use the same surviving
forecasts. Subtotal RMSSE scores each item's combined forecast across
the two missing stores, using a scale calculated from its training sum.

| Holdout days | Stores | Method | Hidden RMSSE | Subtotal RMSSE | Negative residual cells | Negative forecast cells |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 1582–1609 | CA_1 + TX_1 | Subtotal allocation | 0.9202 | 0.9439 | 24,192 | 24,268 |
| 1582–1609 | CA_1 + TX_1 | Bounded MinT | **0.8305** | **0.8580** | — | 0 |
| 1582–1609 | CA_1 + CA_2 | Subtotal allocation | 0.8087 | 0.8647 | 5,964 | 10,828 |
| 1582–1609 | CA_1 + CA_2 | Bounded MinT | **0.8084** | **0.8283** | — | 0 |
| 1772–1799 | CA_1 + TX_1 | Subtotal allocation | 0.8894 | 0.9294 | 26,040 | 26,284 |
| 1772–1799 | CA_1 + TX_1 | Bounded MinT | **0.7991** | **0.8428** | — | 0 |
| 1772–1799 | CA_1 + CA_2 | Subtotal allocation | **0.7740** | 0.8788 | 5,508 | 10,080 |
| 1772–1799 | CA_1 + CA_2 | Bounded MinT | 0.7861 | **0.8487** | — | 0 |

Both methods returned complete forecasts and satisfied the aggregation
sums to numerical tolerance. Bounded MinT produced nonnegative forecasts
and lower subtotal RMSSE in all four cases. In the second same-state
outage, the history-based split gave lower error on the individual
stores. This is a case where the subtotal and its split favor different
methods.

## Scope

The comparisons cover simulated one-store outages on two item samples
and the full M5 panel, and two full-panel store pairs. Outages in the
same window share forecasts and sales, so the paired counts describe
these runs.

## Reproduce

The benchmark CLI runs on synthetic sales without a download. The M5
commands reproduce both samples and the single-store and paired outages
in the two full-panel windows. See
[single-store setup](forecasting_experiments.md#store-forecast-outages) and
[two-store commands](forecasting_experiments.md#two-store-outages).

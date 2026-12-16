# Forecast reconciliation results and limitations

The forecasting model provides a cellular construction of sum constraints,
an explicit residual for each aggregation, and a controlled way to change
the consistency penalty. Its exact coherent subspace is the same subspace
used by standard reconciliation. Independent numerical checks compare the
sparse implementation with dense OLS, weighted, and MinT solutions. See
[the construction and equivalence](forecasting_theory.md).

## Full M5 panel

The full panel has 30,490 bottom series and 42,840 series across 12 levels.
The table gives clean WRMSSE for `d_1914`–`d_1941` and
`d_1942`–`d_1969`, with additional diagnostics for the final window.
Each method uses the same base forecasts within each window. The
bottom-series revenue weights matched both published M5 reference files to within
$4.2\times10^{-14}$ after adjusting the files' within-level weights to
sum to $1/12$ per level.

| Method | First WRMSSE | Final WRMSSE | Final MAE | Final RMSE | Final maximum gap | Final reconciliation time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 0.760 | 0.739 | 2.468 | 28.283 | 5,680.43 | — |
| Bottom-up | 0.906 | 0.761 | 2.531 | 30.812 | 0 | 0.012 s |
| Top-down | 0.760 | 0.726 | 2.415 | 28.283 | 0 | 0.015 s |
| OLS | 0.755 | 0.736 | 2.479 | 28.199 | 0 | 3.12 s |
| WLS | 0.815 | 0.702 | 2.421 | 26.961 | 0 | 4.33 s |
| MinT | **0.742** | **0.690** | 2.406 | 25.958 | 0 | 56.69 s |
| Soft, $\lambda=1$ | 0.807 | 0.698 | 2.412 | 26.777 | 63.00 | 20.74 s |

MinT had the lowest WRMSSE in both full-panel windows and satisfied every
sum. The soft fit reduced the largest violation from 5,680 to 63 units in
the final window. In the first window it also reduced the violations, and
WRMSSE rose from 0.760 to 0.807. The largest final base discrepancy was on
the grand total at `d_1948`. The gap locates the conflicting aggregation.
Identifying the responsible forecast requires additional evidence.

## M5 sample and corruption control

The seed-42 sample includes six items across the ten stores, for 60 bottom
and 210 total series. The table averages the two 28-day M5 windows. In
the damaged case only intermediate forecasts receive missing entries
and noise. The bottom-up and top-down inputs are the same in both cases.

| Method | Clean WRMSSE | Damaged WRMSSE | Clean RMS normalized gap | Damaged RMS normalized gap |
| --- | ---: | ---: | ---: | ---: |
| Base | 0.864 | — | 0.367 | 0.752 |
| Bottom-up | 0.861 | 0.861 | <0.001 | <0.001 |
| Top-down | **0.816** | **0.816** | <0.001 | <0.001 |
| OLS | 0.840 | 0.886 | <0.001 | <0.001 |
| WLS | 0.856 | 0.882 | <0.001 | <0.001 |
| MinT | 0.842 | 0.869 | <0.001 | <0.001 |
| Soft, $\lambda=0.1$ | 0.860 | 0.939 | 0.268 | 0.549 |
| Soft, $\lambda=1$ | 0.853 | 0.897 | 0.131 | 0.288 |
| Soft, $\lambda=10$ | 0.855 | 0.882 | 0.037 | 0.080 |

The damaged base gap uses only evaluable constraints, and its forecast
accuracy is undefined because some forecasts are absent. The larger
penalties lowered the normalized gap. Clean WRMSSE reached its best value
among the soft fits at $\lambda=1$.

The isolated corruption runs help explain the result. MinT WRMSSE was
0.8423 on clean inputs, 0.8437 with masking only, 0.8673 with noise only,
and 0.8694 with both. The mask removed about 10.4% of all forecast cells
because it applied only to intermediate series. Noise accounted for most
of the observed change in this sample and at these settings.

![M5 sample WRMSSE versus normalized consistency gap in clean and damaged forecasts](figures/m5_sample_tradeoff.png)

To isolate the effect of normalizing each row by its own fan-out, the
ablation gives the raw constraint matrix the same overall Frobenius norm
and uses the same data fidelity weights. Lower WRMSSE is better.

| Penalty | Clean row-normalized | Clean scale-matched raw | Damaged row-normalized | Damaged scale-matched raw |
| ---: | ---: | ---: | ---: | ---: |
| 0.1 | 0.8597 | 0.8568 | 0.9387 | 0.9292 |
| 1 | 0.8533 | 0.8557 | 0.8975 | 0.8972 |
| 10 | 0.8550 | 0.8564 | 0.8816 | 0.8835 |

The normalization changes which sums absorb the remaining disagreement.
At $\lambda=1$ on the clean sample, the scale-matched raw penalty reduced
the average maximum gap across folds from 5.34 to 1.45 units. The
row-normalized penalty had the slightly lower WRMSSE in that comparison.
The directions of the accuracy differences vary by penalty and scenario.

## Nonnegative WLS on M5

The comparison ran the seed-42 sample of 210 series first, then all
42,840 series after the sample checks passed. All three methods used the
same clean base forecasts, diagonal precision, and WRMSSE weights in each
window. Clipping sets negative unconstrained bottom forecasts to zero and
recomputes the aggregates from those bottom values. Its runtime includes
the unconstrained solve.

| Panel | Window | Method | WRMSSE | Negative cells | Maximum gap | Seconds | Peak working set (MiB) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Sample | `d_1914`–`d_1941` | Unconstrained WLS | 0.882320 | 88 | 0 | 0.103 | 96.4 |
| Sample | `d_1914`–`d_1941` | Bounded WLS | 0.882373 | 0 | 0 | 0.182 | 96.5 |
| Sample | `d_1914`–`d_1941` | Clipped WLS | 0.882839 | 0 | 0 | 0.097 | 96.5 |
| Sample | `d_1942`–`d_1969` | Unconstrained WLS | 0.830581 | 160 | 0 | 0.089 | 97.0 |
| Sample | `d_1942`–`d_1969` | Bounded WLS | 0.830022 | 0 | 0 | 0.179 | 97.0 |
| Sample | `d_1942`–`d_1969` | Clipped WLS | 0.828662 | 0 | 0 | 0.097 | 97.0 |
| Full | `d_1914`–`d_1941` | Unconstrained WLS | 0.815115 | 91,396 | 0 | 10.61 | 806.2 |
| Full | `d_1914`–`d_1941` | Bounded WLS | 0.813298 | 0 | 0 | 20.46 | 1,790.0 |
| Full | `d_1914`–`d_1941` | Clipped WLS | **0.809877** | 0 | 0 | 11.30 | 906.4 |
| Full | `d_1942`–`d_1969` | Unconstrained WLS | 0.701646 | 75,576 | 0 | 3.68 | 1,159.9 |
| Full | `d_1942`–`d_1969` | Bounded WLS | **0.701402** | 0 | 0 | 9.31 | 1,719.7 |
| Full | `d_1942`–`d_1969` | Clipped WLS | 0.701808 | 0 | 0 | 3.60 | 1,249.6 |

Negative counts cover all series and forecast days. Maximum gap is
$\max |Cx|$ in sales units. The timings exclude shared preparation and
scoring. The peak working set is a whole-process Windows measurement
sampled every 25 ms during each method, including the loaded sales panel.
These timings and memory readings are single runs with allocation tracing
disabled.

Separate passes measured peak Python/NumPy allocations traced during each
method. They reproduced the same scores, gaps, counts, and fitting objectives.

| Panel | Window | Unconstrained WLS (MiB) | Bounded WLS (MiB) | Clipped WLS (MiB) |
| --- | --- | ---: | ---: | ---: |
| Sample | `d_1914`–`d_1941` | 0.833 | 0.774 | 0.806 |
| Sample | `d_1942`–`d_1969` | 0.605 | 1.342 | 0.787 |
| Full | `d_1914`–`d_1941` | 300.1 | 634.6 | 300.1 |
| Full | `d_1942`–`d_1969` | 184.5 | 569.0 | 221.9 |

On the full panel, clipping led on WRMSSE in the first window and bounded
WLS led in the final window. Bounded WLS reduced the weighted squared
change from the base forecasts by 1.66% and 1.49% relative to clipping.
The fitting objective measures agreement with the base forecasts, and
WRMSSE measures accuracy against observed sales. Both nonnegative methods
removed every negative forecast and preserved every aggregation sum.

The original trust-region solve was slow at full scale. The measured
bounded runs use a sparse active-set solve that checks the gradient and
feasibility before accepting a candidate. The new solve matched the
original fit objective on both sample windows within numerical tolerance.
See [reproduction commands](forecasting_experiments.md#nonnegative-wls-comparison).

## Nonnegative MinT on M5

The seed-42 sample passed the coherence, nonnegativity, and fitting-objective
checks before the run advanced from 210 sampled series to 42,840 full-panel
series. The three methods used identical base forecasts, shrinkage
covariance estimates, and WRMSSE weights within each window.
The restricted solver matched the original bounded solver's objective
within a relative tolerance of $10^{-7}$ in both sample windows.

| Panel | Window | Method | WRMSSE | Negative cells | Maximum gap | Seconds | Peak traced MiB |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Sample | `d_1914`–`d_1941` | Unconstrained MinT | 0.876185 | 176 | 0 | 0.089 | 0.339 |
| Sample | `d_1914`–`d_1941` | Bounded MinT | **0.876047** | 0 | 0 | 0.239 | 0.329 |
| Sample | `d_1914`–`d_1941` | Clipped MinT | 0.876232 | 0 | 0 | 0.089 | 0.324 |
| Sample | `d_1942`–`d_1969` | Unconstrained MinT | 0.808490 | 216 | 0 | 0.080 | 0.323 |
| Sample | `d_1942`–`d_1969` | Bounded MinT | 0.810163 | 0 | 0 | 0.314 | 0.327 |
| Sample | `d_1942`–`d_1969` | Clipped MinT | **0.806189** | 0 | 0 | 0.081 | 0.323 |
| Full | `d_1914`–`d_1941` | Unconstrained MinT | 0.741556 | 111,764 | 0 | 21.49 | 53.8 |
| Full | `d_1914`–`d_1941` | Bounded MinT | **0.722105** | 0 | 0 | 51.81 | 53.7 |
| Full | `d_1914`–`d_1941` | Clipped MinT | 0.728211 | 0 | 0 | 23.41 | 53.7 |
| Full | `d_1942`–`d_1969` | Unconstrained MinT | 0.690204 | 94,932 | 0 | 9.92 | 53.7 |
| Full | `d_1942`–`d_1969` | Bounded MinT | **0.688449** | 0 | 0 | 28.88 | 53.7 |
| Full | `d_1942`–`d_1969` | Clipped MinT | 0.691802 | 0 | 0 | 9.22 | 53.7 |

Negative counts cover all series and forecast days. Each method solved
the seven distinct base forecast columns and expanded the result to all
28 days. Timings measure reconciliation on one BLAS thread, including
the unconstrained fit used by the clipping method. The earlier full-panel
benchmark solved each lead separately. Peak memory measures traced
Python/NumPy allocations during reconciliation in a separate pass that
reproduced the forecast metrics.

Bounded MinT had the lowest full-panel WRMSSE in both windows. It reduced
the covariance-weighted adjustment by 46.4% and 14.9% relative to clipping
and took 2.4 and 2.9 times as long as unconstrained MinT. On the final
sample window, clipping had the lowest WRMSSE, and bounded MinT made the
smaller adjustment of the two nonnegative methods. See
[reproduction commands](forecasting_experiments.md#nonnegative-mint-comparison).

## Reproducibility, memory, and scale

The checked runs used Windows, Python 3.11.5, NumPy 1.26.1, SciPy 1.11.4,
pandas 2.3.3, and one BLAS thread on an Intel i7-8700K. The full M5
coboundary has 347,740 rows, 378,230 columns, and 1,018,520 nonzeros.
The four CSR operators occupy 25.39 MiB and the retained MinT covariance
factors occupy 18.63 MiB in the final fold. A separate 210-series profile
traced approximately 0.83 MiB for OLS, 0.54 MiB for WLS, 0.54 MiB for
MinT, and 1.18 MiB for the soft fit at $\lambda=1$ during reconciliation.
That profile covers allocations within the method call.

In the default 152-series synthetic benchmark, clean mean RMSSE averaged
0.834 for the base forecasts and 0.821 for MinT. Exact methods had zero
raw gaps in the recorded runs. The scale check uses a separate seven-day
holdout, with a fixed number of four stores and increasing synthetic item
counts. Timings are single runs and exclude loading and scoring.

| Synthetic bottom series | All series | CSR storage | OLS | MinT | Soft, $\lambda=1$ |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 36 | 152 | 0.035 MiB | 0.032 s | 0.102 s | 0.044 s |
| 144 | 368 | 0.128 MiB | 0.032 s | 0.161 s | 0.070 s |
| 576 | 1,232 | 0.501 MiB | 0.040 s | 0.189 s | 0.173 s |

The tests cover hand-computed fits, overlapping groups, missing forecasts,
forecast-weight differences spanning ten orders of magnitude, analytic
MinT equivalence, holdout leakage, and revenue weights. See
[reproduction commands and scoring details](forecasting_experiments.md).

## Limits and next experiment

The rankings describe this choice of base models, covariance estimator,
penalty grid, and evaluation windows. The sample recomputes the hierarchy
and revenue weights using its six items, so its scores apply to that
selected panel. The clean full-panel comparison uses the published
competition outcomes as holdouts and fits simple sales-only base models.

The store-outage study evaluates entire groups on two M5 samples and
on the full panel. It compares reliability weights at matched coherence
with exact and simple recovery methods across 20 full-panel outages.
See [the store-outage case study](store_outage_case_study.md#full-panel-validation).

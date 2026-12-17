# Forecast reconciliation experiments

## Run without a dataset

```powershell
python scripts/run_forecast_reconciliation.py --out results/forecasting/synthetic.json --plot results/forecasting/synthetic.png
```

The seeded synthetic panel has overlapping product and geography groups,
weekly patterns, trends, and intermittent demand. It uses the M5 grouping
definitions on synthetic identifiers. The tests also use a three-series
example with hand-computable reconciliation to verify the numerical methods.

## Walmart M5 data

The runner accepts the public M5 ZIP file or its extracted table directory.
The organizers provide full data and reference scores. The Nixtla mirror
packages the organizers' tables, including the published final evaluation
outcomes. [M5 organizers' repository](https://github.com/Mcompetitions/M5-methods) · [Nixtla mirror](https://github.com/Nixtla/m5-forecasts)

The following PowerShell commands download the pinned archive and display its
SHA-256 digest.

```powershell
New-Item -ItemType Directory -Force data/m5 | Out-Null
curl.exe --fail --location --output data/m5/m5.zip https://raw.githubusercontent.com/Nixtla/m5-forecasts/72b8e7fd3b565b3c538adcb1d1a05117d8562d7e/datasets/m5.zip
Get-FileHash data/m5/m5.zip -Algorithm SHA256
```

The expected digest is
`cc704ba15d6802f8262e6ec7d4c6041e4ad6366a94365e8c84f721e450eed774`.
`data/m5/` is Git-ignored. Sales come from `sales_train_evaluation.csv`
through `d_1941`. With `--competition-holdout`, the runner appends
`sales_test_evaluation.csv` through `d_1969` and uses the final outcomes only
for scoring the final backtest. `calendar.csv` and `sell_prices.csv` provide
the training-window revenue weights. A sales-only directory can be evaluated
with `--skip-wrmsse`.

```powershell
python scripts/run_forecast_reconciliation.py --m5 data/m5/m5.zip --competition-holdout --out results/forecasting/m5-sample.json --plot results/forecasting/m5-sample.png
```

The default M5 run selects two items per category by a fixed seed, using
metadata only, and keeps all stores for each item. It evaluates all 12
aggregation definitions within those selected bottom series. With two folds
and the official 28-day horizon, the selected panel is evaluated over
`d_1914`–`d_1941` and `d_1942`–`d_1969`. Aggregates and dollar weights
are recomputed within the selected panel. Use `--items-per-category 0` to
include all M5 series.

This command reproduces the clean full-panel scores for both windows.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
python scripts/run_forecast_reconciliation.py --m5 data/m5/m5.zip --competition-holdout --items-per-category 0 --missing-rate 0 --noise-scale 0 --lambda 1 --out results/forecasting/m5-full-clean.json
```

## Matched comparison

Each origin uses sales available before its holdout starts. For each series,
one of four base methods is selected by mean absolute error on the first two
of four preceding horizon-length blocks. The candidates are weekly naïve,
7-day mean, 28-day mean, and a four-week mean for the corresponding weekday.
The later two training blocks supply out-of-sample calibration errors. These
are pooled over forecast leads to fit the precision estimates. Each method
uses the same resulting matrix of base forecasts.

- Bottom-up sums the bottom forecasts. Top-down distributes the total
  forecast by bottom-series volume shares from the last 28 training days.
- OLS uses unit precision. WLS uses inverse calibration error variances.
  MinT uses those calibration errors with diagonal covariance shrinkage
  `--shrinkage 0.5` by default.
- Soft reconciliation uses the same relative precision as WLS. The median
  precision is scaled to one so the default penalties `0.1`, `1`, and
  `10` can be compared across splits. Repeat `--lambda` to change the sweep.
- `--compare-raw-penalty` adds a control using the raw matrix $C$ divided
  by the root-mean-square row norm. This gives both penalties the same
  Frobenius norm while changing how much weight each relation receives.
- The damaged scenario adds zero-mean Gaussian noise with standard deviation
  `0.5` times the series' calibration error scale, then independently masks
  each intermediate forecast cell with probability `0.15`. Both masks
  and noise are seeded. The bottom and total forecasts remain available.
  Set either corruption parameter to zero to isolate the other.

Add `--noise-scale 0 --lambda 1` to the sample command to reproduce the
missing-only run. Use `--missing-rate 0 --lambda 1` for the noise-only run.
The baseline forecasts, seed, and holdouts are shared between these runs.

MAE and RMSE use forecast errors in sales units. The RMSSE denominator is the
mean squared first difference after the first positive training sale.
WRMSSE uses the final 28 training days' dollar sales and gives each level the
same total weight. The report gives undefined scores for incomplete
forecasts. The unweighted mean RMSSE uses positive denominators, and
WRMSSE is undefined if a positive-weight series has a zero denominator.
[M5 Competitors' Guide, pp. 5–8](https://storage.googleapis.com/kaggle-forum-message-attachments/772349/15032/M5-Competitors-Guide-Final-10-March-2020.pdf)

The normalized RMS gap uses $Rx$. The maximum gap uses $Cx$ in sales
units. In the damaged base forecast these summaries use available constraints
and report constraint coverage alongside them in JSON. The report also
identifies the largest raw disagreements by aggregate and forecast day.

Runtime measures the method call including reconciliation setup. It excludes
data loading, base models, shared covariance estimation, and scores.
The optional `--profile-memory` records the peak Python/NumPy allocations
traced during the method call. Run it separately from timed comparisons.
The JSON also reports CSR operator storage and the size of the retained
covariance factors. Those sizes can be compared across panel sizes.

For the synthetic scaling check, run the same seven-day protocol with 9,
36, and 144 items. Four stores are the default.

```powershell
foreach ($itemCount in 9, 36, 144) {
    python scripts/run_forecast_reconciliation.py --synthetic-items $itemCount --horizon 7 --folds 1 --missing-rate 0 --noise-scale 0 --lambda 1
}
```

## Nonnegative WLS comparison

`--compare-wls-bounds` runs unconstrained WLS, bounded WLS, and a heuristic
that clips the unconstrained bottom forecasts to zero and reaggregates.
The three methods share the same base forecasts, diagonal precision, and
WRMSSE weights within each split. Clipping runtime includes the unconstrained
fit. The JSON includes `wls_objective`, the weighted squared change from the
observed base forecasts. Use this to check optimization quality separately
from holdout forecast accuracy.

For bounded WLS, the sparse solver starts with the unconstrained fit and
repeatedly solves for the bottom forecasts that are free to move. A
candidate is accepted after checking nonnegativity and the objective
gradient at free and bound coordinates. The trust-region bounded solver
remains the fallback.

Run the seeded sample first. The sample checks compare the unconstrained
WRMSSE with the prior benchmark, verify that both nonnegative methods
satisfy the bounds and sums, and check that the bounded fit's objective is
at most the clipping heuristic's objective. The full command uses the same
two 28-day windows and turns off the synthetic corruption.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
python scripts/run_forecast_reconciliation.py --m5 data/m5/m5.zip --competition-holdout --compare-wls-bounds --missing-rate 0 --noise-scale 0 --out results/forecasting/m5-wls-sample.json
python scripts/run_forecast_reconciliation.py --m5 data/m5/m5.zip --competition-holdout --compare-wls-bounds --missing-rate 0 --noise-scale 0 --items-per-category 0 --out results/forecasting/m5-wls-full.json
```

Add `--profile-memory` on a separate run for traced Python/NumPy allocations.
The Windows working-set measurements in the results were sampled every 25 ms
during each method. The peak includes the loaded panel and Python process.
On Windows, use `python scripts/measure_wls_working_set.py` for the
seeded sample or add `--full` for the full panel. The driver writes
per-window JSON to `results/forecasting/`.

## Nonnegative MinT comparison

`--compare-mint-bounds` compares unconstrained MinT, MinT with zero lower
bounds on the bottom forecasts, and clipping followed by reaggregation.
Within each window the methods share base forecasts, the shrinkage
covariance estimated from training errors, and WRMSSE evaluation weights.
The clipping method includes the full unconstrained solve in its timing.

For bounded MinT, the solver starts with the unconstrained fit and refits
the variables that are free to move. The auxiliary variables representing
correlated forecast errors stay free. A candidate is accepted after
checking feasibility and the objective gradient. The trust-region solver
remains the fallback.

The JSON field `mint_objective` sums the covariance-weighted squared
adjustment from the base forecasts over the forecast days. For a day with
missing forecasts, it uses the covariance submatrix for the observed rows.
WRMSSE measures accuracy on held-out sales. Identical forecast columns are
solved once per method and expanded before scoring all 28 days. The clean
base models repeat weekly, so each method solves at most seven times per
window.

Run the seed-42 sample first. Check full forecast and constraint coverage,
a maximum aggregation gap of at most $10^{-8}$ sales units, and zero negative
cells for both nonnegative methods. The fitting objective should increase
from unconstrained MinT to bounded MinT to clipping, allowing ties and
numerical tolerance. Then run the full panel for both windows.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
python scripts/run_forecast_reconciliation.py --m5 data/m5/m5.zip --competition-holdout --compare-mint-bounds --missing-rate 0 --noise-scale 0 --out results/forecasting/m5-mint-sample.json
python scripts/run_forecast_reconciliation.py --m5 data/m5/m5.zip --competition-holdout --compare-mint-bounds --missing-rate 0 --noise-scale 0 --items-per-category 0 --out results/forecasting/m5-mint-full.json
```

Repeat each command with `--profile-memory` and a distinct output filename
to measure peak traced allocations separately from runtime.

## Store forecast outages

`--compare-store-outages` hides each store in turn for the full holdout.
It masks every forecast whose summing row uses only that store. Other
stores, cross-store forecasts, and training sales stay available.
This mode replaces independent cell masking and includes a separate
noise-only control when `--noise-scale` is positive.

The soft methods share the same diagonal observation precision. They
use uniform row-normalized constraints, a scale-matched raw matrix,
or row-normalized constraints weighted by past disagreement. Exact WLS
uses the same observation precision as the soft fits. Bounded MinT
provides a nonnegative, exact-coherence reference with the shrinkage
covariance. The simple controls fill from the last 28 training days or
subtract other stores from the surviving item totals and reaggregate.
See [study design and results](store_outage_case_study.md).

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
python scripts/run_forecast_reconciliation.py --compare-store-outages --horizon 7 --folds 1 --plot results/forecasting/synthetic-store-outages.png
python scripts/run_forecast_reconciliation.py --m5 data/m5/m5.zip --competition-holdout --compare-store-outages --out results/forecasting/m5-store-outages-sample.json --plot results/forecasting/m5-store-outages-sample.png
python scripts/run_forecast_reconciliation.py --m5 data/m5/m5.zip --compare-store-outages --items-per-category 12 --seed 104 --end-day 1885 --out results/forecasting/m5-store-outages-replication.json --plot results/forecasting/m5-store-outages-replication.png
```

The default store-outage sweep uses $\lambda=0.01, 0.1, 1, 10, 100$.
The JSON includes direct method scores and the estimates at shared gap
targets. `--end-day` ends the last fold on the given data day.

### Full-panel pilot and resumable validation

Use `--outage-store CA_1` to run the selected outage by itself. Repeat
the option to select multiple stores. Omitting it runs every store and
the clean and noise-only controls. A selected store uses the same base
forecasts, mask, and weights as the corresponding all-store case.

`--outage-checkpoint` saves each scored method as it finishes. A rerun
reuses matching results and retries unfinished or failed fits. The
runner keys each run to its panel, evaluation weights, windows, solver
settings, and implementation. The same directory can hold separate
runs. An incomplete run reports the completed and expected method counts
and returns a failure status after writing any requested report.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$outageArgs = @('--m5', 'data/m5/m5.zip', '--items-per-category', '0', '--compare-store-outages', '--folds', '1', '--outage-checkpoint', 'results/forecasting/full-store-outages')
python scripts/run_forecast_reconciliation.py @outageArgs --end-day 1609 --outage-store CA_1 --out results/forecasting/full-store-outage-pilot.json
python scripts/run_forecast_reconciliation.py @outageArgs --end-day 1609 --outage-store CA_1 --lambda 1 --profile-memory --out results/forecasting/full-store-outage-pilot-traced.json
```

The full validation uses all ten stores in each of the windows
1582–1609 and 1772–1799. Select the ten stores explicitly to reproduce the
20 single-store cases. Use the same checkpoint directory to resume
individual fits, including the day-1609 pilot. Timings from cached rows
describe their original runs.

```powershell
$stores = 'CA_1','CA_2','CA_3','CA_4','TX_1','TX_2','TX_3','WI_1','WI_2','WI_3'
$storeArgs = foreach ($storeId in $stores) {
    '--outage-store'
    $storeId
}
foreach ($endDay in 1609,1799) {
    python scripts/run_forecast_reconciliation.py @outageArgs @storeArgs --end-day $endDay --out "results/forecasting/full-store-outages-d$endDay.json"
}
```

The optional memory pass profiles the exact and simple methods and the
soft variants at $\lambda=1$. It uses a separate set of checkpoints and
measures peak traced allocations during reconciliation.

To reproduce the direct 25% gap check from the pilot, use the same
arguments with the three refined strengths. Read the uniform score
at 0.12863969, the raw score at 0.64938163, and the reliability score
at 4.29351021.

```powershell
python scripts/run_forecast_reconciliation.py @outageArgs --end-day 1609 --outage-store CA_1 --lambda 0.12863969 --lambda 0.64938163 --lambda 4.29351021 --out results/forecasting/full-store-outage-pilot-direct.json
```

## Two-store outages

`--outage-pair` hides two stores at the same time. Repeat it to evaluate
several pairs in one run. An aggregate stays visible when it includes
at least one unaffected store. The report checks which visible
state/item totals cover one missing forecast and which missing columns
are identical in every visible sum.

Subtotal allocation subtracts the surviving store forecasts from
each retained state/item total. It splits the residual by the missing
stores' sales over the last 28 training days, using equal shares when
their combined volume is zero. The report counts negative residuals.
Bounded MinT uses the same surviving forecasts and enforces
nonnegative bottom forecasts and exact sums.

Each method is scored on the hidden item/store forecasts and on the
sum across the two missing stores for each item. The subtotal RMSSE
uses a scale computed from the corresponding training subtotal.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
python scripts/run_forecast_reconciliation.py --synthetic-items 3 --synthetic-stores 7 --horizon 7 --folds 1 --outage-pair store_0 store_1 --outage-pair store_0 store_3 --out results/forecasting/two-store-outages-synthetic.json
foreach ($endDay in 1609,1799) {
    python scripts/run_forecast_reconciliation.py --m5 data/m5/m5.zip --items-per-category 0 --folds 1 --end-day $endDay --outage-pair CA_1 TX_1 --out "results/forecasting/two-store-outages-d${endDay}-cross-state.json"
    python scripts/run_forecast_reconciliation.py --m5 data/m5/m5.zip --items-per-category 0 --folds 1 --end-day $endDay --outage-pair CA_1 CA_2 --out "results/forecasting/two-store-outages-d${endDay}-same-state.json"
}
```

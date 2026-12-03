"""Run the synthetic or Walmart M5 reconciliation benchmark."""

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np

from sheaf_consistency.forecasting.data import load_m5, m5_revenue_weights, synthetic_sales
from sheaf_consistency.forecasting.experiment import backtest_origins, run_backtest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m5", type=Path, help="M5 zip archive or directory of extracted tables")
    parser.add_argument("--items-per-category", type=int, default=2, help="M5 items per category, or 0 for all")
    parser.add_argument("--competition-holdout", action="store_true", help="Append the 28 published final M5 outcomes")
    parser.add_argument("--skip-wrmsse", action="store_true", help="Evaluate without calendar and price files")
    parser.add_argument("--synthetic-items", type=int, default=9)
    parser.add_argument("--synthetic-stores", type=int, default=4)
    parser.add_argument("--horizon", type=int, default=28)
    parser.add_argument("--folds", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shrinkage", type=float, default=0.5)
    parser.add_argument("--lambda", dest="strengths", type=float, action="append", help="Repeat to choose multiple penalties")
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument("--compare-raw-penalty", action="store_true", help="Test a scale-matched raw-constraint penalty")
    comparison.add_argument("--compare-wls-bounds", action="store_true", help="Compare unconstrained, bounded, and clipped WLS")
    comparison.add_argument("--compare-mint-bounds", action="store_true", help="Compare unconstrained, bounded, and clipped MinT")
    parser.add_argument("--missing-rate", type=float, default=0.15)
    parser.add_argument("--noise-scale", type=float, default=0.5)
    parser.add_argument("--profile-memory", action="store_true", help="Measure traced allocations during each solve")
    parser.add_argument("--out", type=Path, help="Write the full metrics and diagnostics as JSON")
    parser.add_argument("--plot", type=Path, help="Save a plot of accuracy and consistency")
    args = parser.parse_args()
    if args.competition_holdout and (args.m5 is None or args.horizon != 28):
        parser.error("--competition-holdout requires M5 and a 28-day horizon.")
    if args.items_per_category < 0:
        parser.error("--items-per-category must be nonnegative.")

    if args.m5:
        name = "M5"
        panel = load_m5(args.m5, args.items_per_category or None, args.seed, args.competition_holdout)
    else:
        name = "Synthetic"
        panel = synthetic_sales(args.synthetic_items, args.synthetic_stores, seed=args.seed)
    origins = backtest_origins(panel.sales.shape[1], args.horizon, args.folds)
    weights = m5_revenue_weights(args.m5, panel, origins) if args.m5 and not args.skip_wrmsse else None
    report = run_backtest(
        panel, origins, args.horizon, tuple(args.strengths or (0.1, 1, 10)),
        args.shrinkage, args.missing_rate, args.noise_scale, args.seed, weights,
        args.profile_memory, compare_raw_penalty=args.compare_raw_penalty,
        compare_wls_bounds=args.compare_wls_bounds,
        compare_mint_bounds=args.compare_mint_bounds,
    )
    report["source"] = name
    if args.m5:
        report["items"] = sorted(panel.metadata.item_id.unique().tolist())
        report["competition_holdout"] = args.competition_holdout
    _print_report(report)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if args.plot:
        _plot(report, args.plot)


def _print_report(report: dict) -> None:
    print(f"{report['source']} | {report['bottom_series']} bottom series | {report['series']} series")
    print(f"Coboundary {report['coboundary_shape']}, {report['coboundary_nnz']:,} nonzeros")
    print(f"Sparse operator storage {report['operator_mib']:.3f} MiB")
    for diagnostic in report["diagnostics"]:
        top_gap = diagnostic["largest_base_gaps"][0]
        print(
            f"Origin d_{diagnostic['origin']}, largest base gap {top_gap['children_minus_parent']:+.2f} "
            f"on {top_gap['aggregate']} at d_{top_gap['day']}"
        )
    print(
        f"{'Origin':>6}  {'Case':<8} {'Method':<12} {'MAE':>8} {'RMSE':>8} "
        f"{'RMSSE':>8} {'WRMSSE':>8} {'RMS gap':>10} {'Max gap':>10} {'ms':>8}"
    )
    for row in report["results"]:
        accuracy = [
            f"{row[key]:8.3f}" if row[key] is not None else f"{'--':>8}"
            for key in ("mae", "rmse", "mean_rmsse", "wrmsse")
        ]
        gaps = [
            f"{row[key]:10.3g}" if row[key] is not None else f"{'--':>10}"
            for key in ("normalized_rms_gap", "max_abs_gap")
        ]
        print(
            f"{row['origin']:6}  {row['scenario']:<8} {row['method']:<12} "
            f"{' '.join(accuracy + gaps)} {1000 * row['seconds']:8.1f}"
        )


def _plot(report: dict, destination: Path) -> None:
    from matplotlib import pyplot as plt

    cases = list(dict.fromkeys(row["scenario"] for row in report["results"]))
    methods = list(dict.fromkeys(row["method"] for row in report["results"]))
    score = "wrmsse" if any(row["wrmsse"] is not None for row in report["results"]) else "mean_rmsse"
    penalty_styles = {
        "Soft": ("#5a378c", "D", "Row-normalized penalty"),
        "Raw": ("#7c511a", "o", "Scale-matched raw penalty"),
    }
    conventional = [method for method in methods if method.partition(" ")[0] not in penalty_styles]
    colors = dict(zip(conventional, plt.get_cmap("tab10").colors))
    markers = dict(zip(conventional, ("o", "s", "^", "P", "X", "v")))
    fig, axes = plt.subplots(
        1, len(cases), squeeze=False, sharex=True, sharey=True, figsize=(5.7 * len(cases), 4.6)
    )
    for case, ax in zip(cases, axes[0]):
        penalties = {kind: [] for kind in penalty_styles}
        for method in methods:
            rows = [r for r in report["results"] if r["scenario"] == case and r["method"] == method]
            if any(r[score] is None for r in rows):
                continue
            gap = np.mean([r["normalized_rms_gap"] for r in rows])
            point = (gap if gap > 1e-9 else 0.0, np.mean([r[score] for r in rows]))
            kind, _, strength = method.partition(" ")
            if kind in penalties:
                penalties[kind].append((strength, point))
            else:
                ax.scatter(*point, label=method, color=colors[method], marker=markers[method], s=45)
        for kind, points in penalties.items():
            if not points:
                continue
            color, marker, label = penalty_styles[kind]
            ax.plot(*zip(*(point for _, point in points)), color=color, marker=marker,
                    markersize=5, label=label)
            for strength, point in points:
                dy = -13 if kind == "Soft" else 7
                ax.annotate(rf"$\lambda={strength}$", point, xytext=(0, dy),
                            textcoords="offset points", ha="center", fontsize=8)
        ax.set_title(case.capitalize() + " forecasts")
        ax.set_xscale("symlog", linthresh=0.01)
        ax.set_xlabel("RMS normalized constraint violation")
        ax.grid(alpha=0.25)
    axes[0, 0].set_ylabel("WRMSSE" if score == "wrmsse" else "Mean RMSSE")
    axes[0, 0].legend(loc="best", fontsize=9)
    fig.tight_layout()
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()

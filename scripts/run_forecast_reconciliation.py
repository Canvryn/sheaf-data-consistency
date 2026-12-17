"""Run the synthetic or Walmart M5 reconciliation benchmark."""

import argparse
import json
import logging
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np

from sheaf_consistency.forecasting.data import load_m5, m5_revenue_weights, synthetic_sales
from sheaf_consistency.forecasting.experiment import backtest_origins, run_backtest
from sheaf_consistency.forecasting.outages import GAP_FRACTIONS, OUTAGE_REGULARIZATIONS, SOFT_VARIANTS
from sheaf_consistency.forecasting.two_store_outages import run_two_store_outages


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
    parser.add_argument("--end-day", type=int, help="Final day of the last holdout (default: last day available)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shrinkage", type=float, default=0.5)
    parser.add_argument("--lambda", dest="strengths", type=float, action="append", help="Repeat to choose multiple penalties")
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument("--compare-raw-penalty", action="store_true", help="Test a scale-matched raw-constraint penalty")
    comparison.add_argument("--compare-wls-bounds", action="store_true", help="Compare unconstrained, bounded, and clipped WLS")
    comparison.add_argument("--compare-mint-bounds", action="store_true", help="Compare unconstrained, bounded, and clipped MinT")
    comparison.add_argument("--compare-store-outages", action="store_true", help="Compare recovery after hiding each store in turn")
    comparison.add_argument(
        "--outage-pair", nargs=2, action="append", metavar=("STORE", "STORE"),
        help="Compare recovery after hiding two stores together. Repeat for more pairs.",
    )
    parser.add_argument("--outage-store", action="append", help="Run only this store's outage. Repeat to select several stores.")
    parser.add_argument("--outage-checkpoint", type=Path, help="Save and reuse completed outage methods in this directory")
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
    if (args.outage_store or args.outage_checkpoint) and not args.compare_store_outages:
        parser.error("Store selection and outage checkpoints require --compare-store-outages.")
    if args.outage_checkpoint or args.outage_pair:
        logging.basicConfig(level=logging.INFO, format="%(message)s")

    if args.m5:
        name = "M5"
        panel = load_m5(args.m5, args.items_per_category or None, args.seed, args.competition_holdout)
    else:
        name = "Synthetic"
        panel = synthetic_sales(args.synthetic_items, args.synthetic_stores, seed=args.seed)
    end_day = panel.sales.shape[1] if args.end_day is None else args.end_day
    if end_day > panel.sales.shape[1]:
        parser.error("--end-day exceeds the number of days available.")
    try:
        origins = backtest_origins(end_day, args.horizon, args.folds)
    except ValueError as error:
        parser.error(str(error))
    weights = m5_revenue_weights(args.m5, panel, origins) if args.m5 and not args.skip_wrmsse else None
    if args.outage_pair:
        report = run_two_store_outages(
            panel, origins, args.horizon, args.outage_pair, shrinkage=args.shrinkage,
            revenue_weights=weights, profile_memory=args.profile_memory,
        )
    else:
        default_strengths = OUTAGE_REGULARIZATIONS if args.compare_store_outages else (0.1, 1, 10)
        report = run_backtest(
            panel, origins, args.horizon, tuple(args.strengths or default_strengths),
            args.shrinkage, args.missing_rate, args.noise_scale, args.seed, weights,
            args.profile_memory, compare_raw_penalty=args.compare_raw_penalty,
            compare_wls_bounds=args.compare_wls_bounds,
            compare_mint_bounds=args.compare_mint_bounds,
            compare_store_outages=args.compare_store_outages,
            outage_stores=tuple(args.outage_store) if args.outage_store else None,
            outage_checkpoint=args.outage_checkpoint,
        )
    report["source"] = name
    if args.m5:
        report["items"] = sorted(panel.metadata.item_id.unique().tolist())
        report["competition_holdout"] = args.competition_holdout
    if args.outage_pair:
        _print_two_store_outage_report(report)
    elif args.compare_store_outages:
        _print_store_outage_report(report)
    else:
        _print_report(report)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if args.plot:
        _plot(report, args.plot)
    if report.get("outage_failures"):
        raise SystemExit(1)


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


def _print_store_outage_report(report: dict) -> None:
    print(f"{report['source']} | {report['series']:,} series | {len(report['store_outages'])} stores")
    if "outage_cases" in report:
        cases = report["outage_cases"]
        complete = sum(case["methods_completed"] == case["methods_expected"] for case in cases)
        print(f"{complete}/{len(cases)} cases complete | {len(report['outage_failures'])} failed fits")
    print("Mean RMSSE on hidden bottom forecasts at matched gaps (lower is better)")
    print(f"{'Origin':>7}  {'Training gap %':>14}  {'Cases':>5}  {'Uniform':>8}  {'Raw':>8}  {'Reliability':>11}")
    for diagnostic in report["diagnostics"]:
        origin = diagnostic["origin"]
        for fraction in GAP_FRACTIONS:
            matches = [
                row for row in report["matched_gaps"]
                if row["scenario"] == "store outage" and row["origin"] == origin
                and row["target_fraction"] == fraction
                and all(row["methods"][kind]["masked_bottom_rmsse"] is not None for kind in SOFT_VARIANTS)
            ]
            scores = [
                f"{np.mean([row['methods'][kind]['masked_bottom_rmsse'] for row in matches]):8.4f}"
                if matches else f"{'--':>8}"
                for kind in SOFT_VARIANTS
            ]
            print(f"{origin:7}  {100 * fraction:14.0f}  {len(matches):5}  {'   '.join(scores)}")


def _print_two_store_outage_report(report: dict) -> None:
    print(f"{report['source']} | {report['series']:,} series")
    for pair in report["outage_pairs"]:
        print(
            f"{' + '.join(pair['stores'])} | {pair['masked_bottom_series']:,} hidden series | "
            f"{pair['identified_bottom_series']:,} individually identified | "
            f"{pair['indistinguishable_item_splits']:,} subtotal-only pairs | "
            f"{pair['unclassified_bottom_series']:,} unclassified"
        )
    print(f"{'Origin':>7}  {'Pair':<19} {'Method':<20} {'Hidden RMSSE':>12} {'Subtotal RMSSE':>14} {'Seconds':>8}")
    for row in report["results"]:
        hidden, subtotal = [
            f"{row[key]:.4f}" if row[key] is not None else "--"
            for key in ("masked_bottom_rmsse", "subtotal_rmsse")
        ]
        print(
            f"{row['origin']:7}  {row['scenario']:<19} {row['method']:<20} "
            f"{hidden:>12} {subtotal:>14} {row['seconds']:8.2f}"
        )


def _plot(report: dict, destination: Path) -> None:
    if "store_outages" in report:
        _plot_store_outages(report, destination)
        return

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


def _plot_store_outages(report: dict, destination: Path) -> None:
    from matplotlib import pyplot as plt

    styles = {
        "Soft": ("Uniform penalty", "#185881", "o"),
        "Raw": ("Scale-matched raw penalty", "#996422", "s"),
        "Reliability": ("Reliability weights", "#7b385f", "D"),
        "Exact WLS": ("Exact WLS", "#467246", "^"),
        "Bounded MinT": ("Bounded MinT", "#22232c", "P"),
        "History fill": ("History fill", "#7c7d86", "x"),
        "Item subtraction": ("Item subtraction", "#a64d3a", "v"),
    }
    origins = [row["origin"] for row in report["diagnostics"]]
    fig, axes = plt.subplots(
        1, len(origins), squeeze=False, sharex=True, sharey=True,
        figsize=(5.5 * len(origins), 5.0), layout="constrained",
    )
    fig.suptitle(f"{report['source']} forecast recovery after one store goes offline", fontsize=15, weight="bold")
    handles = {}
    for origin, ax in zip(origins, axes[0]):
        rows = [
            row for row in report["results"]
            if row["origin"] == origin and row["scenario"] == "store outage"
            and row["masked_bottom_rmsse"] is not None
        ]
        for method, (label, color, marker) in styles.items():
            names = dict.fromkeys(
                row["method"] for row in rows if row["method"] == method or row["method"].startswith(f"{method} ")
            )
            points = []
            for name in names:
                cases = [row for row in rows if row["method"] == name]
                if len(cases) != len(report["store_outages"]):
                    continue
                gap = float(np.mean([row["normalized_rms_gap"] for row in cases]))
                error = float(np.mean([row["masked_bottom_rmsse"] for row in cases]))
                points.append((gap if gap > 1e-9 else 0.0, error))
            if points:
                line, = ax.plot(*zip(*points), marker=marker, color=color, linewidth=1.5, label=label)
                handles[label] = line
        ax.set_title(f"Days {origin + 1}–{origin + report['horizon']}")
        ax.set_xscale("symlog", linthresh=0.01)
        ax.set_xlabel("RMS normalized aggregation gap")
        ax.grid(alpha=0.24)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel("Mean RMSSE on hidden item/store forecasts")
    if handles:
        fig.legend(handles.values(), handles.keys(), loc="outside lower center", ncol=min(4, len(handles)), frameon=False)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()

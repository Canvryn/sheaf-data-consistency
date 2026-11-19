"""Measure M5 WLS runtime and process working set on Windows."""

import argparse
import ctypes as c
from ctypes import wintypes
import json
from pathlib import Path
import sys
import threading
from time import perf_counter
from unittest.mock import patch

if sys.platform != "win32":
    raise SystemExit("Working-set sampling requires Windows.")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sheaf_consistency.forecasting import experiment, reconciliation
from sheaf_consistency.forecasting.data import load_m5, m5_revenue_weights


class MemoryCounters(c.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", c.c_size_t),
        ("WorkingSetSize", c.c_size_t),
        ("QuotaPeakPagedPoolUsage", c.c_size_t),
        ("QuotaPagedPoolUsage", c.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", c.c_size_t),
        ("QuotaNonPagedPoolUsage", c.c_size_t),
        ("PagefileUsage", c.c_size_t),
        ("PeakPagefileUsage", c.c_size_t),
    ]


current_process = c.WinDLL("kernel32").GetCurrentProcess
current_process.argtypes = ()
current_process.restype = wintypes.HANDLE
process = current_process()
query = c.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
query.argtypes = (wintypes.HANDLE, c.POINTER(MemoryCounters), wintypes.DWORD)
query.restype = wintypes.BOOL


def working_set():
    counters = MemoryCounters()
    counters.cb = c.sizeof(counters)
    if not query(process, c.byref(counters), counters.cb):
        raise c.WinError(c.get_last_error())
    return counters.WorkingSetSize


def measure_window(panel, origin, revenue):
    methods = iter(("WLS", "Bounded WLS", "Clipped WLS"))
    memory = {}
    measure = experiment._measure
    least_squares = reconciliation._least_squares
    bounded = reconciliation.lsq_linear
    horizons_done = 0

    def with_progress(*args, **kwargs):
        nonlocal horizons_done
        if not kwargs.get("nonnegative"):
            return least_squares(*args, **kwargs)
        started = perf_counter()
        result = least_squares(*args, **kwargs)
        horizons_done += 1
        if horizons_done == 1 or horizons_done % 7 == 0:
            print(f"  d_{origin} bounded horizon {horizons_done}/28 ({perf_counter() - started:.2f} s)", flush=True)
        return result

    def report_fallback(*args, **kwargs):
        print(f"  d_{origin} bounded horizon {horizons_done + 1} uses the trust-region fallback", flush=True)
        return bounded(*args, **kwargs)

    def with_memory(solve, profile_memory):
        method = next(methods)
        print(f"d_{origin} {method} started", flush=True)
        stop = threading.Event()
        initial = peak = working_set()

        def sample():
            nonlocal peak
            while not stop.wait(0.025):
                peak = max(peak, working_set())

        sampler = threading.Thread(target=sample, daemon=True)
        sampler.start()
        try:
            forecast, elapsed, _ = measure(solve, profile_memory)
        finally:
            stop.set()
            sampler.join()
        peak = max(peak, working_set())
        memory[method] = {
            "starting_working_set_mib": initial / 2**20,
            "peak_working_set_mib": peak / 2**20,
            "working_set_increase_mib": (peak - initial) / 2**20,
        }
        print(f"d_{origin} {method} finished in {elapsed:.2f} s, peak {peak / 2**20:.1f} MiB", flush=True)
        return forecast, elapsed, None

    with (
        patch.object(experiment, "_measure", with_memory),
        patch.object(reconciliation, "_least_squares", with_progress),
        patch.object(reconciliation, "lsq_linear", report_fallback),
    ):
        report = experiment.run_backtest(
            panel, [origin], 28, missing_rate=0, noise_scale=0,
            revenue_weights=revenue, compare_wls_bounds=True,
        )
    assert {row["method"] for row in report["results"]} == memory.keys()
    for row in report["results"]:
        row.update(memory[row["method"]])
    report["working_set_sample_interval_seconds"] = 0.025
    report["source"] = "M5"
    report["items"] = sorted(panel.metadata.item_id.unique().tolist())
    report["competition_holdout"] = True
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--window", type=int, choices=(1913, 1941))
    args = parser.parse_args()
    archive = ROOT / "data" / "m5" / "m5.zip"
    origins = [args.window] if args.window else [1913, 1941]
    scope = "full" if args.full else "sample"
    print(f"Loading {scope} M5 panel for origins {origins}", flush=True)
    panel = load_m5(archive, items_per_category=None if args.full else 2, seed=42, competition_holdout=True)
    print(f"Loaded {panel.sheaf.n_series:,} series. Computing evaluation weights.", flush=True)
    revenue = m5_revenue_weights(archive, panel, origins)
    output_dir = ROOT / "results" / "forecasting"
    output_dir.mkdir(parents=True, exist_ok=True)
    for origin in origins:
        report = measure_window(panel, origin, revenue)
        path = output_dir / f"m5-wls-{scope}-d_{origin}.json"
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        for row in report["results"]:
            print(f"  {row['method']} WRMSSE {row['wrmsse']:.7f}, negatives {row['negative_forecasts']:,}, max gap {row['max_abs_gap']:.3g}", flush=True)
        print(f"Wrote {path.name}", flush=True)


if __name__ == "__main__":
    main()

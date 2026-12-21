"""Empirical runtime benchmarks, CSV exports, and 300-DPI matplotlib charts.

Course: BAXU2113 Algorithm Analysis (UTeM, Faculty of ICT)
Track:  Track A -- Applied Project Mode
SDG:    UN SDG 1 (No Poverty) -- Targets 1.4 & 1.5

Outputs:
    outputs/csv/job_sequencing_benchmark.csv
    outputs/csv/binomial_benchmark.csv
    outputs/csv/backup_worker_impact.csv
    outputs/charts/job_sequencing_runtime.png
    outputs/charts/binomial_runtime_comparison.png
    outputs/charts/binomial_dp_scaling.png
    outputs/charts/backup_worker_impact.png
"""

from __future__ import annotations

import statistics
import sys
import time
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")  # Non-interactive backend for headless chart export
import matplotlib.pyplot as plt
import pandas as pd

from binomial_dp import (
    backup_worker_analysis,
    binomial_dp_1d,
    binomial_dp_2d,
    binomial_naive,
)
from data_generator import ensure_demo_dataset, generate_orders, load_orders_csv
from job_sequencing import schedule_orders

BASE_DIR = (
    Path(sys.executable).resolve().parent
    if getattr(sys, "frozen", False)
    else Path(__file__).resolve().parent
)
DATA_DIR = BASE_DIR / "data"
CSV_DIR = BASE_DIR / "outputs" / "csv"
CHART_DIR = BASE_DIR / "outputs" / "charts"

SEED = 42
DPI = 300

# Accessible, publication-ready color palette (Colorblind-safe Okabe-Ito inspired)
COLOR_PRIMARY = "#0B5394"    # Deep blue
COLOR_SECONDARY = "#E69138"  # Amber orange
COLOR_ACCENT = "#38761D"     # Forest green
COLOR_DANGER = "#CC0000"     # Crimson red
COLOR_SLATE = "#4A5568"      # Reference slate


def _apply_chart_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "legend.fontsize": 9.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "grid.linestyle": "--",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def _time_function(
    fn: Callable[[], object],
    trials: int,
    warmup: int = 1,
) -> tuple[float, float, float, float]:
    """Measure function execution time in milliseconds using time.perf_counter().

    Returns:
        Tuple of (mean_ms, std_ms, min_ms, max_ms).
    """
    for _ in range(warmup):
        fn()

    samples_ms: list[float] = []
    for _ in range(trials):
        start = time.perf_counter()
        fn()
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        samples_ms.append(elapsed_ms)

    mean_ms = statistics.mean(samples_ms)
    std_ms = statistics.stdev(samples_ms) if len(samples_ms) > 1 else 0.0
    return mean_ms, std_ms, min(samples_ms), max(samples_ms)


def benchmark_job_sequencing() -> pd.DataFrame:
    """Benchmark Greedy Job Sequencing across N in [50..5000]."""
    sizes = [50, 100, 250, 500, 1000, 2500, 5000]
    trials = 5
    rows: list[dict[str, object]] = []

    print("Running Benchmark 1: Job Sequencing with Deadlines...")
    for n in sizes:
        orders = generate_orders(n_orders=n, max_deadline=None, seed=SEED)
        max_deadline = max(o.deadline_day for o in orders)
        sample_result = schedule_orders(orders)

        mean_ms, std_ms, min_ms, max_ms = _time_function(
            lambda data=orders: schedule_orders(data),
            trials=trials,
            warmup=1,
        )
        rows.append(
            {
                "n_orders": n,
                "max_deadline": max_deadline,
                "slots_used": sample_result["slots_used"],
                "total_profit_rm": sample_result["total_profit_rm"],
                "trials": trials,
                "mean_ms": round(mean_ms, 5),
                "std_ms": round(std_ms, 5),
                "min_ms": round(min_ms, 5),
                "max_ms": round(max_ms, 5),
            }
        )
        print(f"  N={n:>4} (D_max={max_deadline:>4}): mean = {mean_ms:.4f} ms")

    df = pd.DataFrame(rows)
    csv_path = CSV_DIR / "job_sequencing_benchmark.csv"
    df.to_csv(csv_path, index=False)
    print(f"  Saved CSV: {csv_path}")

    # Plot observed runtime vs N alongside scaled O(N log N) and O(N^2) references
    fig, ax = plt.subplots(figsize=(8.4, 5.0))
    n_vals = df["n_orders"].to_numpy()
    mean_vals = df["mean_ms"].to_numpy()
    std_vals = df["std_ms"].to_numpy()

    ax.errorbar(
        n_vals,
        mean_vals,
        yerr=std_vals,
        fmt="-o",
        color=COLOR_PRIMARY,
        linewidth=2.2,
        markersize=6.5,
        capsize=4,
        label="Observed Mean Runtime (5 trials, +/- 1 SD)",
        zorder=4,
    )

    # Scaled reference curves anchored at largest N for shape comparison
    import math

    n_max = float(n_vals[-1])
    t_max = float(mean_vals[-1])
    nlogn_ref = [t_max * ((x * math.log2(x)) / (n_max * math.log2(n_max))) for x in n_vals]
    n2_ref = [t_max * ((x / n_max) ** 2) for x in n_vals]

    ax.plot(
        n_vals,
        nlogn_ref,
        linestyle="--",
        color=COLOR_ACCENT,
        linewidth=1.6,
        label="Reference O(N log N) shape",
    )
    ax.plot(
        n_vals,
        n2_ref,
        linestyle=":",
        color=COLOR_SECONDARY,
        linewidth=1.9,
        label="Reference O(N^2) shape",
    )

    ax.set_title("Job Sequencing with Deadlines: Empirical Runtime vs. Input Size (N)")
    ax.set_xlabel("Number of Wholesale Orders, N (with D_max = N // 2)")
    ax.set_ylabel("Mean Execution Time (ms)")
    ax.legend(loc="upper left", frameon=True)
    ax.set_xlim(left=0, right=n_max * 1.05)
    ax.set_ylim(bottom=0)

    fig.tight_layout()
    chart_path = CHART_DIR / "job_sequencing_runtime.png"
    fig.savefig(chart_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved Chart: {chart_path}")
    return df


def benchmark_binomial() -> pd.DataFrame:
    """Benchmark Naive Recursion vs 2D DP vs 1D DP for C(n, n // 2)."""
    naive_sizes = [4, 8, 12, 16, 18, 20, 22, 24]
    dp_overlap_sizes = [4, 8, 12, 16, 18, 20, 22, 24]
    dp_large_sizes = [10, 50, 100, 200, 400, 600, 800, 1000]
    all_dp_sizes = sorted(set(dp_overlap_sizes) | set(dp_large_sizes))

    rows: list[dict[str, object]] = []
    print("\nRunning Benchmark 2: Binomial Coefficient C(n, n // 2)...")

    # Naive recursion (small n only to avoid stalling)
    for n in naive_sizes:
        k = n // 2
        mean_ms, std_ms, min_ms, max_ms = _time_function(
            lambda nn=n, kk=k: binomial_naive(nn, kk),
            trials=3,
            warmup=1,
        )
        rows.append(
            {
                "algorithm": "Naive Recursion",
                "n": n,
                "k": k,
                "trials": 3,
                "mean_ms": round(mean_ms, 6),
                "std_ms": round(std_ms, 6),
                "min_ms": round(min_ms, 6),
                "max_ms": round(max_ms, 6),
            }
        )
        print(f"  Naive  n={n:>4}, k={k:>4}: mean = {mean_ms:.4f} ms")

    # 2D DP & 1D DP across overlap + large scaling range
    for alg_label, fn in [("2D DP", binomial_dp_2d), ("1D DP", binomial_dp_1d)]:
        for n in all_dp_sizes:
            k = n // 2
            # Repeat fast small calls inside a batch of 50 only if tiny? Keep direct per-call timing
            # with 5 trials as specified in the handoff document.
            mean_ms, std_ms, min_ms, max_ms = _time_function(
                lambda f=fn, nn=n, kk=k: f(nn, kk),
                trials=5,
                warmup=1,
            )
            rows.append(
                {
                    "algorithm": alg_label,
                    "n": n,
                    "k": k,
                    "trials": 5,
                    "mean_ms": round(mean_ms, 6),
                    "std_ms": round(std_ms, 6),
                    "min_ms": round(min_ms, 6),
                    "max_ms": round(max_ms, 6),
                }
            )
            if n in (10, 24, 100, 400, 1000):
                print(f"  {alg_label:<6} n={n:>4}, k={k:>4}: mean = {mean_ms:.4f} ms")

    df = pd.DataFrame(rows)
    csv_path = CSV_DIR / "binomial_benchmark.csv"
    df.to_csv(csv_path, index=False)
    print(f"  Saved CSV: {csv_path}")

    # Chart 2A: Log-scale 3-way comparison on overlapping range [4..24]
    overlap_df = df[df["n"].isin(naive_sizes)].copy()
    fig, ax = plt.subplots(figsize=(8.4, 5.0))
    styles = [
        ("Naive Recursion", COLOR_DANGER, "-s", 2.2),
        ("2D DP", COLOR_SECONDARY, "-^", 2.1),
        ("1D DP", COLOR_PRIMARY, "-o", 2.1),
    ]
    for alg_label, color, fmt, lw in styles:
        sub = overlap_df[overlap_df["algorithm"] == alg_label].sort_values("n")
        # Clamp extremely small timer values away from zero for log-scale visibility
        y_vals = sub["mean_ms"].clip(lower=1e-4)
        ax.plot(
            sub["n"],
            y_vals,
            fmt,
            color=color,
            linewidth=lw,
            markersize=6.5,
            label=alg_label,
        )

    ax.set_yscale("log")
    ax.set_title("Binomial Coefficient C(n, n/2): Naive vs. DP Runtime (Log Scale)")
    ax.set_xlabel("Input Size, n (with worst-case k = n // 2)")
    ax.set_ylabel("Mean Execution Time (ms, log scale)")
    ax.set_xticks(naive_sizes)
    ax.legend(loc="upper left", frameon=True)

    fig.tight_layout()
    comp_path = CHART_DIR / "binomial_runtime_comparison.png"
    fig.savefig(comp_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved Chart: {comp_path}")

    # Chart 2B: Linear scaling of 2D DP vs 1D DP up to n = 1000
    dp_df = df[df["n"].isin(dp_large_sizes) & df["algorithm"].isin(["2D DP", "1D DP"])].copy()
    fig, ax = plt.subplots(figsize=(8.4, 5.0))
    for alg_label, color, fmt in [
        ("2D DP  [Time O(n*k), Space O(n*k)]", COLOR_SECONDARY, "-^"),
        ("1D DP  [Time O(n*k), Space O(k)]", COLOR_PRIMARY, "-o"),
    ]:
        short_name = alg_label.split("  ")[0]
        sub = dp_df[dp_df["algorithm"] == short_name].sort_values("n")
        ax.plot(
            sub["n"],
            sub["mean_ms"],
            fmt,
            color=color,
            linewidth=2.2,
            markersize=6.5,
            label=alg_label,
        )

    ax.set_title("Binomial Coefficient C(n, n/2): 2D DP vs. 1D DP Scaling (n = 10..1000)")
    ax.set_xlabel("Input Size, n (with worst-case k = n // 2)")
    ax.set_ylabel("Mean Execution Time (ms)")
    ax.set_xlim(left=0, right=1050)
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper left", frameon=True)

    fig.tight_layout()
    dp_chart_path = CHART_DIR / "binomial_dp_scaling.png"
    fig.savefig(dp_chart_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved Chart: {dp_chart_path}")
    return df


def benchmark_backup_worker_impact() -> pd.DataFrame:
    """Export SDG 1 business impact analysis and chart using demo_orders.csv."""
    demo_csv = DATA_DIR / "demo_orders.csv"
    if not demo_csv.exists():
        ensure_demo_dataset(demo_csv, seed=SEED)
    orders = load_orders_csv(demo_csv)
    planned_profit = schedule_orders(orders)["total_profit_rm"]

    k_required = 6
    p = 0.85
    rows = backup_worker_analysis(
        n_start=6,
        n_end=12,
        k_required=k_required,
        p=p,
        planned_profit_rm=planned_profit,
    )
    df = pd.DataFrame(rows)
    df["delivery_prob_pct"] = df["delivery_prob_pct"].round(4)
    df["expected_profit_rm"] = df["expected_profit_rm"].round(2)
    df["profit_at_risk_rm"] = df["profit_at_risk_rm"].round(2)

    print("\nRunning Analysis 3: SDG 1 Backup Worker Impact...")
    csv_path = CSV_DIR / "backup_worker_impact.csv"
    df.to_csv(csv_path, index=False)
    print(f"  Planned Profit (demo_orders.csv): RM {planned_profit:,.2f}")
    print(f"  Saved CSV: {csv_path}")

    # Side-by-side subplots: Delivery Reliability % and Risk-Adjusted Expected Profit (RM)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.8))
    backups = df["backup_workers"]
    prob_pct = df["delivery_prob_pct"]
    exp_profit = df["expected_profit_rm"]

    # Subplot 1: Delivery Reliability (%)
    bars = ax1.bar(backups, prob_pct, color=COLOR_PRIMARY, width=0.62, edgecolor="#073763")
    ax1.axhline(95.0, color=COLOR_ACCENT, linestyle="--", linewidth=1.4, label="95% Reliability Target")
    for bar, val in zip(bars, prob_pct):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + 1.5,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
        )
    ax1.set_title("On-Time Delivery Reliability vs. Backups")
    ax1.set_xlabel(f"Cross-Trained Backup Workers (n - {k_required})")
    ax1.set_ylabel("Delivery Reliability, P(X >= 6) (%)")
    ax1.set_xticks(backups)
    ax1.set_xticklabels([f"+{b}\n(n={k_required + b})" for b in backups])
    ax1.set_ylim(0, 112)
    ax1.legend(loc="lower right", frameon=True)

    # Subplot 2: Risk-Adjusted Expected Profit (RM)
    ax2.plot(
        backups,
        exp_profit,
        "-o",
        color=COLOR_ACCENT,
        linewidth=2.4,
        markersize=7.5,
        label="Risk-Adjusted Expected Profit",
        zorder=4,
    )
    ax2.fill_between(
        backups,
        exp_profit,
        planned_profit,
        color=COLOR_DANGER,
        alpha=0.14,
        label="Profit at Risk (Understaffing)",
    )
    ax2.axhline(
        planned_profit,
        color=COLOR_SLATE,
        linestyle="--",
        linewidth=1.6,
        label=f"Planned Profit Ceiling (RM {planned_profit:,.0f})",
    )
    for b, val in zip(backups, exp_profit):
        # Place labels cleanly below/right of the curve so none touch the shaded area or line.
        if b in (0, 1, 2):
            xytext = (10 if b == 0 else 8, -14)
            ha = "left"
        else:
            xytext = (0, -14)
            ha = "center"
        ax2.annotate(
            f"RM {val:,.0f}",
            xy=(b, val),
            xytext=xytext,
            textcoords="offset points",
            ha=ha,
            va="top",
            fontsize=8.2,
            fontweight="bold",
            color="#1E3A1E",
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "none", "alpha": 0.85},
        )

    ax2.set_title("Risk-Adjusted Expected Profit vs. Backups")
    ax2.set_xlabel(f"Cross-Trained Backup Workers (n - {k_required})")
    ax2.set_ylabel("Expected Profit (RM)")
    ax2.set_xticks(backups)
    ax2.set_xticklabels([f"+{b}\n(n={k_required + b})" for b in backups])
    ax2.set_ylim(0, planned_profit * 1.15)
    ax2.legend(loc="lower right", frameon=True)

    fig.suptitle(
        f"SDG 1 Resilience Impact: Effect of Backup Workers (k = {k_required}, p = {p:.2f})",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    chart_path = CHART_DIR / "backup_worker_impact.png"
    fig.savefig(chart_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved Chart: {chart_path}")
    return df


def main() -> None:
    CSV_DIR.mkdir(parents=True, exist_ok=True)
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    _apply_chart_style()

    benchmark_job_sequencing()
    benchmark_binomial()
    benchmark_backup_worker_impact()
    print("\nAll benchmarks, CSV exports, and 300-DPI charts completed successfully.")


if __name__ == "__main__":
    main()

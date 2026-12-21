"""End-to-end CLI for the Small Business Order Planner.

Course: BAXU2113 Algorithm Analysis (UTeM, Faculty of ICT)
Track:  Track A -- Applied Project Mode
SDG:    UN SDG 1 (No Poverty) -- Targets 1.4 & 1.5

Usage:
    python main.py                  # Default non-interactive demo
    python main.py --demo           # Explicit non-interactive demo (saves outputs/demo_run.txt)
    python main.py --interactive    # Prompt user for dataset and cooperative staffing parameters
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from binomial_dp import backup_worker_analysis, binomial_dp_1d, delivery_probability
from data_generator import (
    ensure_demo_dataset,
    generate_orders,
    load_orders_csv,
    save_orders_csv,
)
from job_sequencing import Order, schedule_orders

BASE_DIR = (
    Path(sys.executable).resolve().parent
    if getattr(sys, "frozen", False)
    else Path(__file__).resolve().parent
)
DEMO_CSV = BASE_DIR / "data" / "demo_orders.csv"
DEMO_SNAPSHOT = BASE_DIR / "outputs" / "demo_run.txt"

DEFAULT_TEAM_N = 8
DEFAULT_REQUIRED_K = 6
DEFAULT_RELIABILITY_P = 0.85


def _format_table(headers: list[str], rows: list[list[str]], alignments: list[str]) -> str:
    """Format an ASCII table with explicit per-column alignment ('l' or 'r')."""
    widths = [len(h) for h in headers]
    for row in rows:
        for idx, cell in enumerate(row):
            widths[idx] = max(widths[idx], len(cell))

    def sep_line() -> str:
        return "+" + "+".join("-" * (w + 2) for w in widths) + "+"

    def fmt_row(cells: list[str]) -> str:
        parts: list[str] = []
        for idx, cell in enumerate(cells):
            if alignments[idx] == "r":
                parts.append(f" {cell:>{widths[idx]}} ")
            else:
                parts.append(f" {cell:<{widths[idx]}} ")
        return "|" + "|".join(parts) + "|"

    lines = [sep_line(), fmt_row(headers), sep_line()]
    for row in rows:
        lines.append(fmt_row(row))
    lines.append(sep_line())
    return "\n".join(lines)


def build_report(
    orders: list[Order],
    schedule_result: dict[str, Any],
    team_n: int,
    required_k: int,
    reliability_p: float,
    dataset_label: str,
) -> str:
    """Render the complete formatted terminal report for a planning run."""
    planned_profit = schedule_result["total_profit_rm"]
    combos = binomial_dp_1d(team_n, required_k)
    prob = delivery_probability(team_n, required_k, reliability_p, method="dp_1d")
    expected_profit = planned_profit * prob
    profit_at_risk = planned_profit - expected_profit

    analysis_start = required_k
    analysis_end = max(required_k + 6, team_n + 2)
    backup_rows = backup_worker_analysis(
        n_start=analysis_start,
        n_end=analysis_end,
        k_required=required_k,
        p=reliability_p,
        planned_profit_rm=planned_profit,
    )

    banner = "=" * 86
    sections: list[str] = [
        banner,
        "SMALL BUSINESS ORDER PLANNER  |  BAXU2113 Track A (UN SDG 1: No Poverty)",
        "Greedy Job Sequencing with Deadlines  +  Dynamic Programming Binomial Coefficient",
        banner,
        f"Dataset      : {dataset_label} ({len(orders)} wholesale orders)",
        f"Cooperative  : n = {team_n} cross-trained members | k = {required_k} required/shift | p = {reliability_p:.2f} reliability",
        "",
        "1. ACCEPTED ORDER SCHEDULE (Greedy Job Sequencing with Deadlines)",
    ]

    sched_rows: list[list[str]] = []
    for day, order in schedule_result["scheduled"]:
        sched_rows.append(
            [
                f"Day {day}",
                order.order_id,
                order.buyer,
                order.product,
                str(order.deadline_day),
                f"{order.profit_rm:,.2f}",
            ]
        )

    sections.append(
        _format_table(
            headers=["Slot", "Order ID", "Buyer", "Product", "Due Day", "Profit (RM)"],
            rows=sched_rows,
            alignments=["l", "l", "l", "l", "r", "r"],
        )
    )
    sections.append(
        f"Slots Used   : {schedule_result['slots_used']} / {schedule_result['max_deadline']} "
        f"({schedule_result['utilization_pct']:.1f}% utilization)"
    )
    sections.append(f"Planned Profit: RM {planned_profit:,.2f}")
    sections.append("")

    rejected = schedule_result["rejected"]
    sections.append(f"Rejected Orders Summary ({len(rejected)} orders could not fit before deadline):")
    if rejected:
        rej_rows = [
            [o.order_id, o.buyer, o.product, str(o.deadline_day), f"{o.profit_rm:,.2f}"]
            for o in rejected
        ]
        sections.append(
            _format_table(
                headers=["Order ID", "Buyer", "Product", "Due Day", "Missed Profit (RM)"],
                rows=rej_rows,
                alignments=["l", "l", "l", "r", "r"],
            )
        )
    else:
        sections.append("  (None -- all orders were scheduled!)")
    sections.append("")

    sections.append("2. STAFFING RELIABILITY MODEL (DP Binomial Coefficient C(n, k))")
    sections.append(
        f"Valid Shift Teams C({team_n}, {required_k})  = {combos:,} combinations"
    )
    sections.append(
        f"Delivery Reliability P(X >= {required_k}) = {prob * 100:.2f}% "
        f"(probability at least {required_k} of {team_n} workers attend)"
    )
    sections.append("")

    sections.append("3. RISK-ADJUSTED EXPECTED PROFIT SUMMARY")
    box_lines = [
        f"Planned Profit (Greedy Schedule) : RM {planned_profit:>10,.2f}",
        f"On-Time Delivery Probability     : {prob * 100:>9.2f}%",
        f"Risk-Adjusted Expected Profit    : RM {expected_profit:>10,.2f}",
        f"Income at Risk (Understaffing)   : RM {profit_at_risk:>10,.2f}",
    ]
    box_width = max(len(line) for line in box_lines) + 4
    sections.append("+" + "-" * box_width + "+")
    for line in box_lines:
        sections.append(f"|  {line:<{box_width - 4}}  |")
    sections.append("+" + "-" * box_width + "+")
    sections.append("")

    sections.append(
        f"4. BACKUP WORKER COMPARISON TABLE (k = {required_k} required, p = {reliability_p:.2f}, "
        f"Planned = RM {planned_profit:,.2f})"
    )
    backup_table_rows = [
        [
            f"{row['team_size_n']}" + (" *" if row["team_size_n"] == team_n else ""),
            str(row["backup_workers"]),
            f"{row['team_combinations']:,}",
            f"{row['delivery_prob_pct']:.2f}%",
            f"{row['expected_profit_rm']:,.2f}",
            f"{row['profit_at_risk_rm']:,.2f}",
        ]
        for row in backup_rows
    ]
    sections.append(
        _format_table(
            headers=[
                "Team (n)",
                "Backups",
                "C(n, k)",
                "Reliability",
                "Expected Profit (RM)",
                "Profit at Risk (RM)",
            ],
            rows=backup_table_rows,
            alignments=["r", "r", "r", "r", "r", "r"],
        )
    )
    sections.append("(* = current cooperative configuration)")
    sections.append("")
    return "\n".join(sections)


def _prompt_int(prompt: str, default: int, min_val: int, max_val: int | None = None) -> int:
    """Prompt for an integer with bounds validation and a default value."""
    while True:
        raw = input(f"{prompt} [{default}]: ").strip()
        if not raw:
            return default
        try:
            value = int(raw)
        except ValueError:
            print("  Please enter a valid integer.")
            continue
        if value < min_val:
            print(f"  Value must be >= {min_val}.")
            continue
        if max_val is not None and value > max_val:
            print(f"  Value must be <= {max_val}.")
            continue
        return value


def _prompt_float(prompt: str, default: float, min_val: float, max_val: float) -> float:
    """Prompt for a float within [min_val, max_val] with a default value."""
    while True:
        raw = input(f"{prompt} [{default}]: ").strip()
        if not raw:
            return default
        try:
            value = float(raw)
        except ValueError:
            print("  Please enter a valid number.")
            continue
        if not (min_val <= value <= max_val):
            print(f"  Value must be between {min_val} and {max_val}.")
            continue
        return value


def run_interactive() -> None:
    """Run the planner interactively via terminal prompts."""
    print("=== Small Business Order Planner (Interactive Mode) ===")
    choice = input(
        "Dataset option: [1] Use demo_orders.csv, [2] Custom CSV path, [3] Auto-generate [1]: "
    ).strip()

    if choice == "2":
        raw_path = input("Enter CSV file path: ").strip().strip('"')
        csv_path = Path(raw_path)
        orders = load_orders_csv(csv_path)
        dataset_label = str(csv_path)
    elif choice == "3":
        n_orders = _prompt_int("Number of orders to generate", default=20, min_val=1)
        max_deadline = _prompt_int("Max deadline day", default=10, min_val=1)
        seed = _prompt_int("Random seed", default=42, min_val=0)
        orders = generate_orders(n_orders=n_orders, max_deadline=max_deadline, seed=seed)
        out_path = BASE_DIR / "data" / "custom_orders.csv"
        save_orders_csv(orders, out_path)
        dataset_label = f"{out_path.name} (generated, seed={seed})"
    else:
        if not DEMO_CSV.exists():
            ensure_demo_dataset(DEMO_CSV)
        orders = load_orders_csv(DEMO_CSV)
        dataset_label = "data/demo_orders.csv"

    team_n = _prompt_int("Total cross-trained team members (n)", default=DEFAULT_TEAM_N, min_val=1)
    required_k = _prompt_int(
        "Required workers per shift (k)",
        default=min(DEFAULT_REQUIRED_K, team_n),
        min_val=0,
        max_val=team_n,
    )
    reliability_p = _prompt_float(
        "Individual worker reliability (p, 0.0-1.0)",
        default=DEFAULT_RELIABILITY_P,
        min_val=0.0,
        max_val=1.0,
    )

    schedule_result = schedule_orders(orders)
    report = build_report(
        orders=orders,
        schedule_result=schedule_result,
        team_n=team_n,
        required_k=required_k,
        reliability_p=reliability_p,
        dataset_label=dataset_label,
    )
    print()
    print(report)


def run_demo() -> None:
    """Run the deterministic default demo and save outputs/demo_run.txt."""
    if not DEMO_CSV.exists():
        ensure_demo_dataset(DEMO_CSV)
    orders = load_orders_csv(DEMO_CSV)
    schedule_result = schedule_orders(orders)
    report = build_report(
        orders=orders,
        schedule_result=schedule_result,
        team_n=DEFAULT_TEAM_N,
        required_k=DEFAULT_REQUIRED_K,
        reliability_p=DEFAULT_RELIABILITY_P,
        dataset_label="data/demo_orders.csv",
    )

    DEMO_SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
    DEMO_SNAPSHOT.write_text(report, encoding="utf-8")

    print(report)
    print(f"Saved demo snapshot to: {DEMO_SNAPSHOT}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Small Business Order Planner (BAXU2113 Track A, UN SDG 1)."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--demo",
        action="store_true",
        help="Run deterministic demo on data/demo_orders.csv (default).",
    )
    mode.add_argument(
        "--interactive",
        action="store_true",
        help="Prompt for dataset and cooperative staffing parameters.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.interactive:
        run_interactive()
    else:
        run_demo()


if __name__ == "__main__":
    main()

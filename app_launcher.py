"""Windows executable launcher for Small Business Order Planner.

Provides a friendly numbered menu when double-clicked (no CLI flags), while
still supporting direct CLI flags:
    --demo          Run the deterministic default demo
    --interactive   Run interactive planning mode
    --benchmark     Run all timing benchmarks and regenerate CSVs/charts
    --test          Run unit tests
"""

from __future__ import annotations

import argparse
import sys
import unittest
from pathlib import Path

import benchmark
import main as planner_main
import tests as planner_tests


def _base_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def _run_tests() -> int:
    loader = unittest.defaultTestLoader
    suite = loader.loadTestsFromModule(planner_tests)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return 0 if result.wasSuccessful() else 1


def _run_menu() -> None:
    base_dir = _base_dir()
    while True:
        print()
        print("=" * 68)
        print("  SMALL BUSINESS ORDER PLANNER  |  BAXU2113 Track A (UN SDG 1)")
        print("=" * 68)
        print(f"  Working folder: {base_dir}")
        print()
        print("  [1] Run Default Demo (demo_orders.csv, n=8, k=6, p=0.85)")
        print("  [2] Run Interactive Planner (custom dataset / n / k / p)")
        print("  [3] Run Benchmarks & Generate Charts (CSV + 300-DPI PNG)")
        print("  [4] Run Unit Tests")
        print("  [0] Exit")
        print()
        choice = input("  Select an option [1]: ").strip() or "1"
        print()

        if choice == "0":
            print("Goodbye!")
            return
        try:
            if choice == "1":
                planner_main.run_demo()
            elif choice == "2":
                planner_main.run_interactive()
            elif choice == "3":
                benchmark.main()
            elif choice == "4":
                _run_tests()
            else:
                print(f"  Unknown option: {choice!r}. Please choose 0-4.")
        except Exception as exc:  # Keep console readable on user errors
            print(f"\n[ERROR] {exc}")

        input("\nPress Enter to return to the menu...")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Small Business Order Planner Launcher (BAXU2113 Track A)."
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--demo", action="store_true", help="Run default demo.")
    group.add_argument("--interactive", action="store_true", help="Run interactive planner.")
    group.add_argument("--benchmark", action="store_true", help="Run benchmarks and charts.")
    group.add_argument("--test", action="store_true", help="Run unit tests.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.demo:
        planner_main.run_demo()
    elif args.interactive:
        planner_main.run_interactive()
    elif args.benchmark:
        benchmark.main()
    elif args.test:
        sys.exit(_run_tests())
    else:
        _run_menu()


if __name__ == "__main__":
    main()

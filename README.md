# Small Business Order Planner (`BAXU2113` Track A)

Applied Python project aligned with **UN SDG 1 — No Poverty (Targets 1.4 & 1.5)** for a local cooperative managing wholesale orders under tight deadlines and staffing reliability risk.

## Algorithms Implemented (Exactly 2)
1. **Greedy (`job_sequencing.py`)** — Job Sequencing / Scheduling with Deadlines (`O(N log N + N * S)` time, `O(N + D_max)` space).
2. **Dynamic Programming (`binomial_dp.py`)** — Binomial Coefficient `C(n, k)` across Naive Recursion (`O(2^n)`), 2D DP (`O(n * k)` time/space), and 1D DP (`O(n * k)` time, `O(k)` space), plus exact reliability `P(X >= k)` and log-space overflow safeguard for `n > 1000`.

## Connecting Metric
```text
Risk-Adjusted Expected Profit = Planned Profit (RM) * P(at least k of n workers available)
```

## Quick Start
Install dependencies:
```bash
pip install -r requirements.txt
```

Run tests, demo, and benchmarks:
```bash
python tests.py
python main.py --demo
python main.py --interactive
python benchmark.py
python app_launcher.py
```

## Building a Standalone Windows `.exe`
Install PyInstaller and build `dist/SmallBusinessOrderPlanner.exe`:
```bash
pip install pyinstaller
python -m PyInstaller --onefile --console --clean --noconfirm --name SmallBusinessOrderPlanner --exclude-module tkinter --exclude-module PyQt5 --exclude-module PyQt6 --exclude-module PySide2 --exclude-module PySide6 --exclude-module IPython --exclude-module pytest app_launcher.py
```
Double-click `SmallBusinessOrderPlanner.exe` for the interactive menu, or pass `--demo`, `--interactive`, `--benchmark`, or `--test`. When frozen, `data/` and `outputs/` are written beside the executable.

## Directory Structure
- `app_launcher.py` — Console menu launcher & PyInstaller entry point (`--demo`, `--interactive`, `--benchmark`, `--test`).
- `data_generator.py` — Deterministic synthetic CSV dataset generator (`seed=42`).
- `job_sequencing.py` — `Order` dataclass and greedy `schedule_orders()`.
- `binomial_dp.py` — `binomial_naive`, `binomial_dp_2d`, `binomial_dp_1d`, `delivery_probability`, `backup_worker_analysis`.
- `main.py` — Non-interactive `--demo` and `--interactive` CLI. Saves `outputs/demo_run.txt`.
- `benchmark.py` — `time.perf_counter()` benchmarks, CSV exports (`outputs/csv/`), and 300-DPI charts (`outputs/charts/`).
- `tests.py` — Unit tests for correctness and edge cases.

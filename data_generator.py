"""Reproducible synthetic wholesale order dataset generator.

Course: BAXU2113 Algorithm Analysis (UTeM, Faculty of ICT)
Track:  Track A -- Applied Project Mode
SDG:    UN SDG 1 (No Poverty) -- Targets 1.4 & 1.5

Generates realistic Malaysian local cooperative wholesale orders (in MYR/RM)
for cafes, grocers, caterers, and community markets, saved as CSV files in
``data/``.
"""

from __future__ import annotations

import csv
import random
import sys
from pathlib import Path

from job_sequencing import Order

CSV_HEADER = ["order_id", "buyer", "product", "deadline_day", "profit_rm"]

BUYERS = [
    "Kopi Kampung Cafe",
    "Pasar Segar Melaka",
    "Kedai Runcit Harmoni",
    "Restoran Dapur Nyonya",
    "Bistro Ayer Keroh",
    "Selera Bandar Catering",
    "Kantin Kolej Jaya",
    "Taman Fresh Grocer",
    "Warung Roti Pagi",
    "Hotel Seri Pahlawan",
    "Maju Mart Bukit Baru",
    "Kafe Botanika",
    "Suri Event Catering",
    "EcoGrocer Hang Tuah",
    "Dapur Warisan Bakery",
]

PRODUCTS = [
    "Sambal Gift Pack (50x)",
    "Pandan Kaya Jars (60x)",
    "Artisan Roti Bun Tray (100x)",
    "Kuih Lapis Box (40x)",
    "Dried Banana Chips (80x)",
    "Serunding Beef Pack (45x)",
    "Gula Melaka Syrup (50x)",
    "Frozen Karipap Box (120x)",
    "Spiced Coffee Sachet (100x)",
    "Coconut Tart Tin (35x)",
    "Peanut Butter Jar (50x)",
    "Keropok Lekor Pack (90x)",
    "Honey Ginger Tea (70x)",
    "Wholemeal Loaf Batch (60x)",
    "Pineapple Jam Gift Set (40x)",
]


def _default_data_dir() -> Path:
    """Return the package's ``data/`` directory path (exe-safe when frozen)."""
    base = (
        Path(sys.executable).resolve().parent
        if getattr(sys, "frozen", False)
        else Path(__file__).resolve().parent
    )
    return base / "data"


def generate_orders(
    n_orders: int,
    max_deadline: int | None = None,
    seed: int = 42,
    min_profit_rm: int = 150,
    max_profit_rm: int = 950,
) -> list[Order]:
    """Generate a deterministic list of synthetic wholesale ``Order`` records.

    When ``max_deadline`` is omitted (``None``), it defaults to
    ``max(5, n_orders // 2)`` so that deadline congestion scales proportionally
    with ``n_orders`` and the O(N * S) worst-case backward slot scan is clearly
    observable during empirical benchmarking.

    Time Complexity: O(n_orders).
    Space Complexity: O(n_orders).

    Args:
        n_orders: Number of wholesale orders to generate (must be >= 0).
        max_deadline: Upper bound (inclusive) on integer ``deadline_day``.
        seed: Random seed for reproducible generation (default 42).
        min_profit_rm: Minimum order profit in RM (inclusive).
        max_profit_rm: Maximum order profit in RM (inclusive).

    Returns:
        List of ``Order`` instances.
    """
    if n_orders < 0:
        raise ValueError(f"n_orders must be >= 0, got {n_orders}")
    if min_profit_rm < 0 or max_profit_rm < min_profit_rm:
        raise ValueError(
            f"Invalid profit range: [{min_profit_rm}, {max_profit_rm}]"
        )

    if max_deadline is None:
        max_deadline = max(5, n_orders // 2)
    if max_deadline < 1:
        raise ValueError(f"max_deadline must be >= 1, got {max_deadline}")

    rng = random.Random(seed)
    orders: list[Order] = []
    width = max(3, len(str(n_orders)))
    # Round profits to nearest RM 10 for realistic wholesale pricing.
    low_step = min_profit_rm // 10
    high_step = max_profit_rm // 10

    for idx in range(1, n_orders + 1):
        order_id = f"ORD-{idx:0{width}d}"
        buyer = BUYERS[(idx - 1) % len(BUYERS)] if n_orders <= len(BUYERS) else rng.choice(BUYERS)
        product = PRODUCTS[(idx - 1) % len(PRODUCTS)] if n_orders <= len(PRODUCTS) else rng.choice(PRODUCTS)
        deadline_day = rng.randint(1, max_deadline)
        profit_rm = rng.randint(low_step, high_step) * 10
        # Clamp strictly within [min_profit_rm, max_profit_rm]
        profit_rm = max(min_profit_rm, min(max_profit_rm, profit_rm))
        orders.append(
            Order(
                order_id=order_id,
                buyer=buyer,
                product=product,
                deadline_day=deadline_day,
                profit_rm=profit_rm,
            )
        )

    return orders


def save_orders_csv(orders: list[Order], filepath: str | Path) -> Path:
    """Write a list of ``Order`` objects to a CSV file.

    Schema: ``order_id,buyer,product,deadline_day,profit_rm``
    """
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(CSV_HEADER)
        for order in orders:
            writer.writerow(
                [
                    order.order_id,
                    order.buyer,
                    order.product,
                    order.deadline_day,
                    order.profit_rm,
                ]
            )
    return path


def load_orders_csv(filepath: str | Path) -> list[Order]:
    """Load ``Order`` objects from a CSV file matching the project schema."""
    path = Path(filepath)
    orders: list[Order] = []
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            orders.append(
                Order(
                    order_id=row["order_id"].strip(),
                    buyer=row["buyer"].strip(),
                    product=row["product"].strip(),
                    deadline_day=int(row["deadline_day"]),
                    profit_rm=int(row["profit_rm"]),
                )
            )
    return orders


def ensure_demo_dataset(filepath: str | Path | None = None, seed: int = 42) -> Path:
    """Create ``data/demo_orders.csv`` (15 orders, deadlines 1..7, RM 150..950)."""
    target = Path(filepath) if filepath is not None else _default_data_dir() / "demo_orders.csv"
    orders = generate_orders(
        n_orders=15,
        max_deadline=7,
        seed=seed,
        min_profit_rm=150,
        max_profit_rm=950,
    )
    return save_orders_csv(orders, target)


if __name__ == "__main__":
    out_path = ensure_demo_dataset()
    print(f"Generated demo dataset: {out_path}")

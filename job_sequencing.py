"""Greedy Job Sequencing with Deadlines for wholesale cooperative orders.

Course: BAXU2113 Algorithm Analysis (UTeM, Faculty of ICT)
Track:  Track A -- Applied Project Mode (Option 1: Greedy Algorithm)
SDG:    UN SDG 1 (No Poverty) -- Targets 1.4 & 1.5

Business Context:
    A small local cooperative (e.g., village bakery, agro-processing collective,
    or artisan food group) receives wholesale orders from cafes, grocers, and
    caterers. Each order requires one full production-day slot, must be delivered
    on or before its deadline day, and yields a net profit in MYR (RM).
    This greedy scheduler selects the subset of orders that maximizes total
    profit without missing any committed deadline.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Order:
    """Represents a single wholesale customer order for the cooperative.

    Attributes:
        order_id: Unique order identifier (e.g., "ORD-001").
        buyer: Name of the wholesale buyer (cafe, grocer, caterer, etc.).
        product: Product batch description and pack size.
        deadline_day: Latest integer day (1-indexed) on which the order can be completed.
        profit_rm: Expected net profit in Malaysian Ringgit (RM) if accepted.
    """

    order_id: str
    buyer: str
    product: str
    deadline_day: int
    profit_rm: int

    def __post_init__(self) -> None:
        if self.deadline_day < 1:
            raise ValueError(
                f"Order {self.order_id}: deadline_day must be >= 1, got {self.deadline_day}"
            )
        if self.profit_rm < 0:
            raise ValueError(
                f"Order {self.order_id}: profit_rm must be >= 0, got {self.profit_rm}"
            )


def schedule_orders(orders: list[Order]) -> dict[str, Any]:
    """Select and schedule orders to maximize profit using the Greedy algorithm.

    Algorithm (Job Sequencing with Deadlines):
        1. Sort all orders by ``profit_rm`` descending (tie-break by
           ``deadline_day`` ascending, then ``order_id`` ascending for determinism).
        2. Allocate a 0-indexed slot array of length ``D_max = max(deadline_day)``,
           where day ``d`` maps to index ``d - 1``.
        3. For each order in sorted profit order, scan backward from
           ``min(order.deadline_day, D_max) - 1`` down to ``0`` and assign the order
           to the latest available slot. Reject the order if all earlier slots are full.

    Greedy Choice & Optimality:
        Assigning each highest-profit feasible order to the *latest* free slot
        before its deadline preserves earlier slots for orders with tighter
        deadlines. By the classic matroid / exchange argument, no feasible
        schedule can exceed this total profit when every job takes 1 unit slot.

    Time Complexity (where N = len(orders), D_max = max deadline, S = min(N, D_max)):
        - Sorting step (Timsort):
            * Best-case:    O(N) when orders are already sorted by profit descending.
            * Average-case: O(N log N).
            * Worst-case:   O(N log N).
        - Backward slot scan (nested loop over N orders and up to S slots):
            * Best-case:    O(N) when every order fits its first checked slot.
            * Average-case: O(N * S) depending on deadline distribution and congestion.
            * Worst-case:   O(N * S), which is O(N^2) when D_max scales proportionally with N.
        - Combined total time:
            * Best-case:    O(N)
            * Average-case: O(N log N + N * S)  [dominated by O(N * S) as congestion grows]
            * Worst-case:   O(N^2)              [when D_max = Theta(N)]

    Space Complexity:
        - Sorted order list: O(N)
        - Slot array:        O(D_max)  [or O(min(N, D_max)) if capped; here full D_max]
        - Output lists:      O(N)
        - Total auxiliary space: O(N + D_max)

    Args:
        orders: List of ``Order`` objects to consider for scheduling.

    Returns:
        Dictionary containing:
            - ``scheduled``: list of ``(day_number, Order)`` sorted by ``day_number`` ascending.
            - ``rejected``: list of unscheduled ``Order`` objects (in consideration order).
            - ``total_profit_rm``: total net profit (RM) of accepted orders.
            - ``slots_used``: number of occupied production days.
            - ``max_deadline``: total available day slots (``D_max``).
            - ``utilization_pct``: percentage of available slots filled (0.0 to 100.0).
    """
    if not orders:
        return {
            "scheduled": [],
            "rejected": [],
            "total_profit_rm": 0,
            "slots_used": 0,
            "max_deadline": 0,
            "utilization_pct": 0.0,
        }

    # Step 1: Sort by profit descending; tie-break by tighter deadline, then order_id.
    sorted_orders = sorted(
        orders,
        key=lambda order: (-order.profit_rm, order.deadline_day, order.order_id),
    )

    # Step 2: Allocate production day slots (0-indexed: day d -> index d - 1).
    max_deadline = max(order.deadline_day for order in sorted_orders)
    slots: list[Order | None] = [None] * max_deadline
    rejected: list[Order] = []

    # Step 3: Greedy backward scan to place each order as late as possible.
    for order in sorted_orders:
        placed = False
        latest_index = min(order.deadline_day, max_deadline) - 1
        for slot_idx in range(latest_index, -1, -1):
            if slots[slot_idx] is None:
                slots[slot_idx] = order
                placed = True
                break
        if not placed:
            rejected.append(order)

    # Step 4: Compile chronological schedule and summary metrics.
    scheduled: list[tuple[int, Order]] = [
        (day_idx + 1, order)
        for day_idx, order in enumerate(slots)
        if order is not None
    ]
    slots_used = len(scheduled)
    total_profit_rm = sum(order.profit_rm for _, order in scheduled)
    utilization_pct = (slots_used / max_deadline) * 100.0 if max_deadline > 0 else 0.0

    return {
        "scheduled": scheduled,
        "rejected": rejected,
        "total_profit_rm": total_profit_rm,
        "slots_used": slots_used,
        "max_deadline": max_deadline,
        "utilization_pct": utilization_pct,
    }

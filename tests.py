"""Unit tests verifying correctness of Job Sequencing and Binomial DP modules.

Run with:
    python tests.py
"""

from __future__ import annotations

import math
import unittest

from binomial_dp import (
    backup_worker_analysis,
    binomial_dp_1d,
    binomial_dp_2d,
    binomial_naive,
    delivery_probability,
)
from data_generator import generate_orders
from job_sequencing import Order, schedule_orders


class TestJobSequencing(unittest.TestCase):
    """Correctness and edge-case tests for Greedy Job Sequencing."""

    def test_classic_hand_calculated_example(self) -> None:
        # Classic 5-job textbook example:
        # (a, d=2, p=100), (b, d=1, p=19), (c, d=2, p=27), (d, d=1, p=25), (e, d=3, p=15)
        # Expected optimal selection: a (slot 2), c (slot 1), e (slot 3) -> total 142.
        orders = [
            Order("a", "Buyer A", "Item A", 2, 100),
            Order("b", "Buyer B", "Item B", 1, 19),
            Order("c", "Buyer C", "Item C", 2, 27),
            Order("d", "Buyer D", "Item D", 1, 25),
            Order("e", "Buyer E", "Item E", 3, 15),
        ]
        res = schedule_orders(orders)
        scheduled_ids = [order.order_id for _, order in res["scheduled"]]
        scheduled_days = [day for day, _ in res["scheduled"]]

        self.assertEqual(res["total_profit_rm"], 142)
        self.assertEqual(scheduled_days, [1, 2, 3])
        self.assertEqual(scheduled_ids, ["c", "a", "e"])
        self.assertEqual(res["slots_used"], 3)
        self.assertEqual(res["max_deadline"], 3)
        self.assertAlmostEqual(res["utilization_pct"], 100.0)
        self.assertEqual(sorted(o.order_id for o in res["rejected"]), ["b", "d"])

    def test_single_order(self) -> None:
        order = Order("ORD-1", "Kopi Cafe", "Sambal", 4, 320)
        res = schedule_orders([order])
        self.assertEqual(res["scheduled"], [(4, order)])
        self.assertEqual(res["rejected"], [])
        self.assertEqual(res["total_profit_rm"], 320)
        self.assertEqual(res["slots_used"], 1)
        self.assertEqual(res["max_deadline"], 4)
        self.assertAlmostEqual(res["utilization_pct"], 25.0)

    def test_all_deadline_one(self) -> None:
        orders = [
            Order("O1", "B1", "P1", 1, 200),
            Order("O2", "B2", "P2", 1, 550),
            Order("O3", "B3", "P3", 1, 410),
        ]
        res = schedule_orders(orders)
        self.assertEqual(len(res["scheduled"]), 1)
        self.assertEqual(res["scheduled"][0][0], 1)
        self.assertEqual(res["scheduled"][0][1].order_id, "O2")
        self.assertEqual(res["total_profit_rm"], 550)
        self.assertEqual(len(res["rejected"]), 2)

    def test_no_duplicate_slots_and_deadline_respect(self) -> None:
        orders = generate_orders(n_orders=120, max_deadline=25, seed=7)
        res = schedule_orders(orders)
        days = [day for day, _ in res["scheduled"]]
        self.assertEqual(len(days), len(set(days)))
        for day, order in res["scheduled"]:
            self.assertGreaterEqual(day, 1)
            self.assertLessEqual(day, order.deadline_day)
        self.assertEqual(len(res["scheduled"]) + len(res["rejected"]), len(orders))

    def test_empty_input(self) -> None:
        res = schedule_orders([])
        self.assertEqual(res["scheduled"], [])
        self.assertEqual(res["rejected"], [])
        self.assertEqual(res["total_profit_rm"], 0)
        self.assertEqual(res["utilization_pct"], 0.0)


class TestBinomialDP(unittest.TestCase):
    """Correctness and edge-case tests for Binomial Coefficient & reliability."""

    def test_all_methods_match_math_comb(self) -> None:
        for n in range(0, 15):
            for k in range(0, n + 1):
                expected = math.comb(n, k)
                self.assertEqual(binomial_naive(n, k), expected)
                self.assertEqual(binomial_dp_2d(n, k), expected)
                self.assertEqual(binomial_dp_1d(n, k), expected)

    def test_dp_methods_large_n(self) -> None:
        for n, k in [(50, 0), (50, 50), (50, 25), (100, 73), (200, 100)]:
            expected = math.comb(n, k)
            self.assertEqual(binomial_dp_2d(n, k), expected)
            self.assertEqual(binomial_dp_1d(n, k), expected)

    def test_validation_errors(self) -> None:
        for fn in (binomial_naive, binomial_dp_2d, binomial_dp_1d):
            with self.assertRaises(ValueError):
                fn(5, -1)
            with self.assertRaises(ValueError):
                fn(5, 6)
            with self.assertRaises(ValueError):
                fn(-1, 0)

    def test_delivery_probability_boundaries(self) -> None:
        self.assertEqual(delivery_probability(8, 0, 0.0), 1.0)
        self.assertEqual(delivery_probability(8, 0, 0.85), 1.0)
        self.assertEqual(delivery_probability(8, 6, 1.0), 1.0)
        self.assertEqual(delivery_probability(8, 1, 0.0), 0.0)

    def test_delivery_probability_hand_calculated(self) -> None:
        # P(X >= 2) for n=3, p=0.5 is (C(3,2) + C(3,3)) / 8 = 4/8 = 0.5
        self.assertAlmostEqual(delivery_probability(3, 2, 0.5), 0.5, places=12)
        # P(X >= 6) for n=8, p=0.85: check dp_1d == dp_2d == naive
        p_1d = delivery_probability(8, 6, 0.85, method="dp_1d")
        p_2d = delivery_probability(8, 6, 0.85, method="dp_2d")
        p_naive = delivery_probability(8, 6, 0.85, method="naive")
        self.assertAlmostEqual(p_1d, p_2d, places=12)
        self.assertAlmostEqual(p_1d, p_naive, places=12)

    def test_delivery_probability_overflow_safeguard(self) -> None:
        # For n=1200 > 1000, log-space fallback should succeed without OverflowError.
        prob_high = delivery_probability(1200, 900, 0.85)
        prob_low = delivery_probability(1200, 1100, 0.85)
        self.assertGreater(prob_high, 0.99)
        self.assertLess(prob_low, 0.01)

    def test_backup_worker_analysis_monotonic(self) -> None:
        rows = backup_worker_analysis(6, 10, 6, 0.85, planned_profit_rm=4000.0)
        self.assertEqual(len(rows), 5)
        probs = [r["delivery_prob_pct"] for r in rows]
        self.assertEqual(probs, sorted(probs))
        for r in rows:
            self.assertAlmostEqual(
                r["expected_profit_rm"] + r["profit_at_risk_rm"], 4000.0, places=6
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)

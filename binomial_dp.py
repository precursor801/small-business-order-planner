"""Binomial Coefficient C(n, k) and cooperative staffing reliability analysis.

Course: BAXU2113 Algorithm Analysis (UTeM, Faculty of ICT)
Track:  Track A -- Applied Project Mode (Option 2: Dynamic Programming)
SDG:    UN SDG 1 (No Poverty) -- Targets 1.4 & 1.5

Business Context:
    Accepting profitable wholesale orders only translates into real household
    income if the cooperative has enough cross-trained workers available to
    fulfill the shift. Using Pascal's recurrence for C(n, k), we count exact
    valid shift combinations and compute the exact binomial probability that
    at least k of n workers attend (each with reliability p), yielding:

        Risk-Adjusted Expected Profit = Planned Profit (RM) * P(X >= k)
"""

from __future__ import annotations

import math
from typing import Any, Callable


def _validate_nk(n: int, k: int) -> None:
    """Validate integer arguments for the binomial coefficient C(n, k).

    Raises:
        TypeError: If ``n`` or ``k`` is not an int (booleans rejected).
        ValueError: If ``n < 0``, ``k < 0``, or ``k > n``.
    """
    if isinstance(n, bool) or isinstance(k, bool) or not isinstance(n, int) or not isinstance(k, int):
        raise TypeError(f"n and k must be integers, got n={n!r}, k={k!r}")
    if n < 0 or k < 0 or k > n:
        raise ValueError(f"Require 0 <= k <= n, got n={n}, k={k}")


def binomial_naive(n: int, k: int) -> int:
    """Compute C(n, k) using pure naive recursion on Pascal's recurrence.

    Recurrence:
        C(n, k) = 1                                if k == 0 or k == n
        C(n, k) = C(n - 1, k - 1) + C(n - 1, k)    otherwise

    This implementation intentionally avoids memoization so empirical
    benchmarks can contrast exponential recomputation against DP tables.

    Time Complexity (exact recursion tree without memoization):
        - Best-case:    O(1) when k == 0 or k == n.
        - Average-case: O(2^n) (exponential growth due to overlapping subproblems).
        - Worst-case:   O(2^n) (tightly Theta(2^n / sqrt(n)) at k = floor(n/2),
                        making 2 * C(n, k) - 1 total recursive calls).

    Space Complexity:
        - Best-case:    O(1) when k == 0 or k == n.
        - Average-case: O(n) maximum recursion call-stack depth.
        - Worst-case:   O(n) maximum recursion call-stack depth.

    Warning:
        Only benchmark for small n (e.g., n <= 24) to avoid severe stalling.
    """
    _validate_nk(n, k)
    if k == 0 or k == n:
        return 1
    return binomial_naive(n - 1, k - 1) + binomial_naive(n - 1, k)


def binomial_dp_2d(n: int, k: int) -> int:
    """Compute C(n, k) using bottom-up 2D Dynamic Programming (Pascal's Triangle).

    Uses the symmetry identity C(n, k) = C(n, n - k) to keep column count at
    ``k_eff = min(k, n - k)``.

    Time Complexity (with k_eff = min(k, n - k)):
        - Best-case:    O(1) when k == 0 or k == n.
        - Average-case: O(n * k_eff).
        - Worst-case:   O(n * k_eff), which is O(n^2) when k = floor(n/2).

    Space Complexity (with k_eff = min(k, n - k)):
        - Best-case:    O(1) when k == 0 or k == n.
        - Average-case: O(n * k_eff) for the full 2D DP table ``dp[0..n][0..k_eff]``.
        - Worst-case:   O(n * k_eff), which is O(n^2) when k = floor(n/2).
    """
    _validate_nk(n, k)
    k = min(k, n - k)
    if k == 0:
        return 1

    dp: list[list[int]] = [[0] * (k + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        upper = min(i, k)
        for j in range(upper + 1):
            if j == 0 or j == i:
                dp[i][j] = 1
            else:
                dp[i][j] = dp[i - 1][j - 1] + dp[i - 1][j]

    return dp[n][k]


def binomial_dp_1d(n: int, k: int) -> int:
    """Compute C(n, k) using space-optimized 1D Dynamic Programming.

    Maintains a single rolling row ``dp[0..k_eff]`` where ``k_eff = min(k, n - k)``.
    The inner loop iterates **backward** from ``min(i, k_eff)`` down to ``1`` so
    that ``dp[j - 1]`` still holds the previous row's value ``C(i - 1, j - 1)``
    when updating ``dp[j] = dp[j] + dp[j - 1]``.

    Time Complexity (with k_eff = min(k, n - k)):
        - Best-case:    O(1) when k == 0 or k == n.
        - Average-case: O(n * k_eff).
        - Worst-case:   O(n * k_eff), which is O(n^2) when k = floor(n/2).

    Space Complexity (with k_eff = min(k, n - k)):
        - Best-case:    O(1) when k == 0 or k == n.
        - Average-case: O(k_eff) for the single 1D rolling array.
        - Worst-case:   O(k_eff), which is O(n) when k = floor(n/2).
    """
    _validate_nk(n, k)
    k = min(k, n - k)
    if k == 0:
        return 1

    dp: list[int] = [0] * (k + 1)
    dp[0] = 1
    for i in range(1, n + 1):
        upper = min(i, k)
        for j in range(upper, 0, -1):
            dp[j] += dp[j - 1]

    return dp[k]


_BINOMIAL_METHODS: dict[str, Callable[[int, int], int]] = {
    "naive": binomial_naive,
    "dp_2d": binomial_dp_2d,
    "dp_1d": binomial_dp_1d,
}


def _log_binomial_pmf(n: int, i: int, p: float) -> float:
    """Compute log(C(n, i) * p^i * (1 - p)^(n - i)) using math.lgamma.

    Used as an overflow-safe fallback when n > 1000 so huge exact integers
    never trigger OverflowError upon conversion to IEEE-754 float.
    """
    log_c = math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
    return log_c + i * math.log(p) + (n - i) * math.log(1.0 - p)


def delivery_probability(
    n: int,
    k: int,
    p: float,
    method: str = "dp_1d",
) -> float:
    """Compute exact probability P(X >= k) that at least k of n workers attend.

    Formula:
        P(X >= k) = sum_{i=k}^{n} C(n, i) * p^i * (1 - p)^(n - i)

    For realistic cooperative sizes (n <= 1000), binomial coefficients are
    computed directly from scratch using the chosen algorithm (``dp_1d``,
    ``dp_2d``, or ``naive``). When ``n > 1000``, falls back automatically to
    log-space summation with ``math.lgamma`` to prevent ``OverflowError`` when
    converting very large Python integers to IEEE-754 floats.

    Time Complexity (with n <= 1000 using dp_1d/dp_2d):
        - Each term C(n, i) takes O(n * min(i, n - i)) time, giving O((n - k + 1) * n^2)
          worst-case when called independently for every i in [k, n].
        - For the log-space fallback (n > 1000): O(n - k + 1) time.
    Space Complexity:
        - O(n) with ``dp_1d`` (default), O(n^2) with ``dp_2d``, O(1) in log-space.

    Args:
        n: Total number of cross-trained cooperative members.
        k: Minimum number of workers required to fulfill the shift.
        p: Individual member attendance reliability in [0.0, 1.0].
        method: One of ``"dp_1d"``, ``"dp_2d"``, or ``"naive"``.

    Returns:
        Probability in [0.0, 1.0] that at least ``k`` members are available.
    """
    _validate_nk(n, k)
    if not (0.0 <= p <= 1.0):
        raise ValueError(f"Attendance reliability p must be in [0, 1], got {p}")
    if method not in _BINOMIAL_METHODS:
        raise ValueError(
            f"Unknown method {method!r}. Expected one of {sorted(_BINOMIAL_METHODS)}"
        )

    # Exact boundary cases avoid 0.0**0 ambiguity and unnecessary work.
    if k == 0:
        return 1.0
    if p == 0.0:
        return 0.0
    if p == 1.0:
        return 1.0

    # Overflow safeguard for very large n (> 1000).
    if n > 1000:
        total = 0.0
        for i in range(k, n + 1):
            log_pmf = _log_binomial_pmf(n, i, p)
            if log_pmf > -745.0:  # exp(-745) is near smallest positive subnormal float
                total += math.exp(log_pmf)
        return min(1.0, max(0.0, total))

    comb_fn = _BINOMIAL_METHODS[method]
    q = 1.0 - p
    total_prob = 0.0
    for i in range(k, n + 1):
        ways = comb_fn(n, i)
        total_prob += ways * (p ** i) * (q ** (n - i))

    return min(1.0, max(0.0, total_prob))


def backup_worker_analysis(
    n_start: int,
    n_end: int,
    k_required: int,
    p: float,
    planned_profit_rm: float,
    method: str = "dp_1d",
) -> list[dict[str, Any]]:
    """Evaluate how cross-training backup workers affects delivery risk and profit.

    Sweeps team sizes ``n`` from ``n_start`` through ``n_end`` inclusive for a
    fixed shift requirement ``k_required``, computing shift combinations C(n, k),
    on-time delivery reliability P(X >= k), risk-adjusted expected profit (RM),
    and profit at risk (RM).

    Time Complexity:
        - O((n_end - n_start + 1) * T_delivery_prob), where T_delivery_prob
          is the cost of computing P(X >= k) for each team size n.
    Space Complexity:
        - O(n_end - n_start + 1) for the returned summary table.

    Args:
        n_start: Starting total team size (must be >= k_required).
        n_end: Ending total team size (inclusive, must be >= n_start).
        k_required: Required workers per shift.
        p: Individual worker attendance reliability in [0.0, 1.0].
        planned_profit_rm: Total profit (RM) of accepted orders from scheduler.
        method: Binomial coefficient implementation to use (default ``"dp_1d"``).

    Returns:
        List of row dictionaries with keys: ``team_size_n``, ``backup_workers``,
        ``k_required``, ``team_combinations``, ``delivery_prob_pct``,
        ``expected_profit_rm``, and ``profit_at_risk_rm``.
    """
    if n_start < k_required:
        raise ValueError(
            f"n_start ({n_start}) must be >= k_required ({k_required})"
        )
    if n_end < n_start:
        raise ValueError(f"n_end ({n_end}) must be >= n_start ({n_start})")

    comb_fn = _BINOMIAL_METHODS[method]
    rows: list[dict[str, Any]] = []
    for team_n in range(n_start, n_end + 1):
        combos = comb_fn(team_n, k_required)
        prob = delivery_probability(team_n, k_required, p, method=method)
        expected_profit = planned_profit_rm * prob
        profit_at_risk = planned_profit_rm - expected_profit
        rows.append(
            {
                "team_size_n": team_n,
                "backup_workers": team_n - k_required,
                "k_required": k_required,
                "team_combinations": combos,
                "delivery_prob_pct": prob * 100.0,
                "expected_profit_rm": expected_profit,
                "profit_at_risk_rm": profit_at_risk,
            }
        )
    return rows

"""Classical benchmark allocation strategies."""

from portfolio_rl.benchmarks.strategies import (
    buy_and_hold_equal_weight,
    daily_equal_weight,
    daily_static_allocation,
    run_benchmark,
)

__all__ = [
    "buy_and_hold_equal_weight",
    "daily_equal_weight",
    "daily_static_allocation",
    "run_benchmark",
]

"""Synthetic tests for the shared portfolio-accounting kernel."""

from __future__ import annotations

import numpy as np
import pytest

from portfolio_rl.portfolio import (
    market_drift_weights,
    net_portfolio_return,
    normalize_weights,
    portfolio_gross_return,
    portfolio_turnover,
    transaction_cost,
    update_wealth,
    validate_weights,
    wealth_path,
)


class TestWeights:
    def test_valid_weights_sum_to_one(self) -> None:
        weights = validate_weights([0.2, 0.3, 0.5])
        assert weights.sum() == pytest.approx(1.0)
        assert (weights >= 0.0).all()

    @pytest.mark.parametrize(
        "weights",
        [
            [0.2, 0.3],
            [0.5, -0.1, 0.6],
            [0.5, np.nan, 0.5],
            [],
        ],
    )
    def test_invalid_weights_raise(self, weights: list[float]) -> None:
        with pytest.raises(ValueError):
            validate_weights(weights)

    def test_normalize_weights(self) -> None:
        assert normalize_weights([2.0, 3.0]).tolist() == pytest.approx([0.4, 0.6])

    def test_normalize_zero_vector_raises(self) -> None:
        with pytest.raises(ValueError, match="positive sum"):
            normalize_weights([0.0, 0.0])


class TestPortfolioAccounting:
    def test_known_gross_return(self) -> None:
        # 60% * 10% + 40% * -5% = 4%.
        result = portfolio_gross_return([0.10, -0.05], [0.60, 0.40])
        assert result == pytest.approx(0.04)

    def test_known_market_drift(self) -> None:
        # Values become 0.5*1.1=0.55 and 0.5*0.9=0.45; total remains 1.
        drifted = market_drift_weights([0.5, 0.5], [0.10, -0.10])
        assert drifted.tolist() == pytest.approx([0.55, 0.45])

    def test_known_one_way_turnover(self) -> None:
        # 0.5 * (|0.5-0.6| + |0.5-0.4|) = 0.1.
        result = portfolio_turnover([0.5, 0.5], [0.6, 0.4])
        assert result == pytest.approx(0.10)

    def test_known_cost_at_five_basis_points(self) -> None:
        # 0.0005 * 0.25 = 0.000125.
        assert transaction_cost(0.25, 0.0005) == pytest.approx(0.000125)

    def test_initial_allocation_has_zero_cost_when_turnover_is_zero(self) -> None:
        assert transaction_cost(0.0, 0.0005) == pytest.approx(0.0)

    def test_exact_net_return_and_wealth_update(self) -> None:
        # W' = 100 * (1-0.000125) * (1+0.04) = 103.987.
        cost = transaction_cost(0.25, 0.0005)
        net = net_portfolio_return(0.04, cost)
        wealth = update_wealth(100.0, 0.04, cost)
        assert net == pytest.approx(0.03987)
        assert wealth == pytest.approx(103.987)

    def test_wealth_path_compounds_each_step(self) -> None:
        result = wealth_path([0.10, -0.10], [0.0, 0.001], initial_wealth=100.0)
        expected_final = 100.0 * 1.10 * (1.0 - 0.001) * 0.90
        assert result.tolist() == pytest.approx([100.0, 110.0, expected_final])

    def test_mismatched_asset_dimensions_raise(self) -> None:
        with pytest.raises(ValueError, match="equal size"):
            portfolio_gross_return([0.01], [0.5, 0.5])

    def test_return_below_minus_one_raises(self) -> None:
        with pytest.raises(ValueError, match="below -1"):
            portfolio_gross_return([-1.01, 0.0], [0.5, 0.5])

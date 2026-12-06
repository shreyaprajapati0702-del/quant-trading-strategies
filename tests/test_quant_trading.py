import numpy as np
import pandas as pd
import pytest

from quant_trading.indicators import (
    simple_moving_average,
    daily_returns,
    log_returns,
)

from quant_trading.strategies import moving_average_signal
from quant_trading.backtest import run_backtest
from quant_trading.metrics import calculate_metrics


# -------------------------
# Indicator tests
# -------------------------

def test_simple_moving_average():
    prices = pd.Series([10, 12, 14, 16], name="Close")

    result = simple_moving_average(prices, 2)

    expected = pd.Series(
        [np.nan, 11, 13, 15],
        name="Close"
    )

    pd.testing.assert_series_equal(result, expected)


def test_invalid_moving_average_window():
    prices = pd.Series([10, 12, 14])

    with pytest.raises(ValueError):
        simple_moving_average(prices, 0)


def test_daily_returns():
    prices = pd.Series([100, 110, 99])

    result = daily_returns(prices)

    assert np.isnan(result.iloc[0])
    np.testing.assert_allclose(
        result.iloc[1:].to_numpy(),
        [0.10, -0.10]
    )


def test_log_returns():
    prices = pd.Series([100, 110, 99])

    result = log_returns(prices)

    expected = np.log(prices / prices.shift(1))

    pd.testing.assert_series_equal(result, expected)


def test_log_returns_reject_nonpositive_prices():
    prices = pd.Series([100, 0, 110])

    with pytest.raises(ValueError):
        log_returns(prices)


# -------------------------
# Strategy tests
# -------------------------

def test_moving_average_signal():
    prices = pd.Series(
        [10, 10, 10, 12, 14, 16, 14, 12, 10]
    )

    result = moving_average_signal(
        prices,
        fast_window=2,
        slow_window=3
    )

    expected = pd.Series(
        [np.nan, np.nan, 0, 1, 1, 1, 1, 0, 0],
        name="Signal"
    )

    pd.testing.assert_series_equal(result, expected)


def test_invalid_strategy_windows():
    prices = pd.Series([10, 12, 14, 16])

    with pytest.raises(ValueError):
        moving_average_signal(prices, 50, 20)


# -------------------------
# Backtest tests
# -------------------------

def test_backtest_shifts_signals_and_applies_costs():
    prices = pd.Series([100, 110, 121, 110])

    signal = pd.Series([0, 1, 1, 0])

    result = run_backtest(
        prices,
        signal,
        transaction_cost=0.001
    )

    assert result["Position"].iloc[1] == 0
    assert result["Position"].iloc[2] == 1

    assert result["Strategy_Return_Gross"].iloc[1] == 0
    assert result["Strategy_Return_Gross"].iloc[2] == pytest.approx(0.10)

    assert result["Transaction_Cost"].iloc[2] == pytest.approx(0.001)

    assert result["Strategy_Return_Net"].iloc[2] == pytest.approx(0.0989)


def test_backtest_rejects_invalid_transaction_cost():
    prices = pd.Series([100, 110, 120])
    signal = pd.Series([0, 1, 1])

    with pytest.raises(ValueError):
        run_backtest(prices, signal, transaction_cost=1)


# -------------------------
# Performance metric tests
# -------------------------

def test_calculate_metrics():
    returns = pd.Series([0.01, -0.005, 0.02])

    result = calculate_metrics(returns)

    assert result["Total Return (%)"] == pytest.approx(2.5049)
    assert result["Maximum Drawdown (%)"] == pytest.approx(
       -0.5,
        rel=1e-3
    )

    assert "Sharpe Ratio" in result
    assert "Annualized Volatility (%)" in result


def test_metrics_reject_empty_returns():
    with pytest.raises(ValueError):
        calculate_metrics(pd.Series(dtype=float))


def test_metrics_reject_returns_below_minus_100_percent():
    returns = pd.Series([0.01, -1.0, 0.02])

    with pytest.raises(ValueError):
        calculate_metrics(returns)

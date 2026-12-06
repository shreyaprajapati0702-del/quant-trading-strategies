import pandas as pd
import numpy as np


def simple_moving_average(
    prices: pd.Series,
    window: int
) -> pd.Series:
    """Calculate a simple moving average."""

    if window <= 0:
        raise ValueError("Window must be positive")

    return prices.rolling(
        window=window,
        min_periods=window
    ).mean()


def daily_returns(prices: pd.Series) -> pd.Series:
    """Calculate daily percentage returns."""

    return prices.pct_change(fill_method=None)


def log_returns(prices: pd.Series) -> pd.Series:
    """Calculate daily logarithmic returns."""

    if (prices <= 0).any():
        raise ValueError("Prices must be positive")

    return np.log(prices / prices.shift(1))

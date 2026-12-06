import pandas as pd

from .indicators import simple_moving_average


def moving_average_signal(
    prices: pd.Series,
    fast_window: int = 20,
    slow_window: int = 50,
) -> pd.Series:
    """Generate moving-average crossover signals."""

    if fast_window <= 0 or slow_window <= 0:
        raise ValueError("Windows must be positive")

    if fast_window >= slow_window:
        raise ValueError(
            "Fast window must be smaller than slow window"
        )

    fast_sma = simple_moving_average(
        prices, fast_window
    )

    slow_sma = simple_moving_average(
        prices, slow_window
    )

    signal = (fast_sma > slow_sma).astype(float)

    signal.loc[slow_sma.isna()] = float("nan")

    signal.name = "Signal"

    return signal

import pandas as pd


def run_backtest(
    prices: pd.Series,
    signal: pd.Series,
    transaction_cost: float = 0.001,
) -> pd.DataFrame:
    """Backtest a trading signal against historical prices."""

    if not 0 <= transaction_cost < 1:
        raise ValueError(
            "Transaction cost must be between 0 and 1"
        )

    signal = signal.reindex(prices.index)

    valid_signals = signal.dropna()

    if not valid_signals.isin([0, 1]).all():
        raise ValueError("Signals must contain only 0 or 1")

    # Shift signals to avoid look-ahead bias
    position = signal.shift(1)

    # Calculate asset returns
    asset_returns = prices.pct_change(fill_method=None)

    # Calculate portfolio turnover
    turnover = position.diff().abs()

    first_valid = position.first_valid_index()

    if first_valid is not None:
        turnover.loc[first_valid] = abs(
            position.loc[first_valid]
        )

    turnover = turnover.fillna(0)

    # Calculate gross strategy returns
    gross_returns = position * asset_returns

    # Calculate transaction costs
    costs = turnover * transaction_cost

    # Calculate net strategy returns
    net_returns = (
        (1 + gross_returns) * (1 - costs) - 1
    )

    results = pd.DataFrame({
        "Close": prices,
        "Signal": signal,
        "Position": position,
        "Asset_Return": asset_returns,
        "Turnover": turnover,
        "Transaction_Cost": costs,
        "Strategy_Return_Gross": gross_returns,
        "Strategy_Return_Net": net_returns,
        "Buy_Hold_Return": asset_returns,
    })

    return results

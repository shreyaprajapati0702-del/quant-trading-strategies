import numpy as np
import pandas as pd


def calculate_metrics(
    daily_returns: pd.Series,
    periods_per_year: int = 252,
    risk_free_rate: float = 0.0,
) -> dict:
    """Calculate standard trading strategy performance metrics."""

    if periods_per_year <= 0:
        raise ValueError("Periods per year must be positive")

    if risk_free_rate <= -1:
        raise ValueError("Risk-free rate must be greater than -100%")

    returns = pd.Series(daily_returns).dropna().astype(float)

    if returns.empty:
        raise ValueError("No valid returns provided")

    if not np.isfinite(returns).all():
        raise ValueError("Returns must be finite")

    if (returns <= -1).any():
        raise ValueError("Returns cannot be -100% or lower")

    # Portfolio growth
    equity = (1 + returns).cumprod()

    total_return = equity.iloc[-1] - 1

    # Annualized return
    years = len(returns) / periods_per_year

    annualized_return = (
        equity.iloc[-1] ** (1 / years) - 1
    )

    # Annualized volatility
    daily_volatility = returns.std()

    annualized_volatility = (
        daily_volatility * np.sqrt(periods_per_year)
    )

    # Sharpe ratio
    daily_risk_free_rate = (
        (1 + risk_free_rate) ** (1 / periods_per_year) - 1
    )

    excess_returns = returns - daily_risk_free_rate

    if daily_volatility == 0 or pd.isna(daily_volatility):
        sharpe_ratio = np.nan
    else:
        sharpe_ratio = (
            excess_returns.mean() / daily_volatility
        ) * np.sqrt(periods_per_year)

    # Maximum drawdown
    running_peak = equity.cummax().clip(lower=1.0)

    drawdown = equity / running_peak - 1

    max_drawdown = drawdown.min()

    return {
        "Total Return (%)": total_return * 100,
        "Annualized Return (%)": annualized_return * 100,
        "Annualized Volatility (%)": annualized_volatility * 100,
        "Sharpe Ratio": sharpe_ratio,
        "Maximum Drawdown (%)": max_drawdown * 100,
    }


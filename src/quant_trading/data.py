
import pandas as pd
import yfinance as yf


def download_prices(
    ticker: str,
    start: str = "2015-01-01",
    end: str = "2026-01-01",
) -> pd.DataFrame:
    """
    Download adjusted historical OHLCV data
    for a given ticker.
    """

    data = yf.download(
        ticker,
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
    )

    if data.empty:
        raise ValueError(f"No data downloaded for {ticker}")

    # Handle multi-level column names returned
    # by some versions of yfinance.
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    data = data[["Open", "High", "Low", "Close", "Volume"]]
    data = data.dropna()
    data.index.name = "Date"

    return data


def save_data(
    ticker: str,
    output_path: str,
) -> None:
    """Download and save historical data."""

    data = download_prices(ticker)
    data.to_csv(output_path)

    print(f"Saved {len(data)} rows for {ticker}")
    print(data.head())


if __name__ == "__main__":
    save_data("QQQ", "data/QQQ.csv")
    save_data("SPY", "data/SPY.csv")


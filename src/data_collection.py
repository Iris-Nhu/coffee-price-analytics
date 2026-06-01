import os
import pandas as pd
import yfinance as yf


def collect_coffee_price(
    ticker: str = "KC=F",
    start_date: str = "2015-01-01",
    end_date: str | None = None,
    output_path: str = "data/processed/coffee_price_daily.csv"
) -> pd.DataFrame:
    """
    Collect daily coffee futures price data from Yahoo Finance.

    Parameters
    ----------
    ticker : str
        Yahoo Finance ticker symbol. KC=F represents Coffee Futures.
    start_date : str
        Start date for historical data.
    end_date : str | None
        End date for historical data. If None, yfinance uses the latest available date.
    output_path : str
        Path to save processed CSV file.

    Returns
    -------
    pd.DataFrame
        Coffee price data with standardized column names.
    """

    df = yf.download(ticker, start=start_date, end=end_date)

    if df.empty:
        raise ValueError("No data was collected. Please check the ticker or date range.")

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.reset_index()

    df.columns = [col.lower().replace(" ", "_") for col in df.columns]

    if "date" not in df.columns:
        raise ValueError("Date column not found after downloading data.")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    df.to_csv(output_path, index=False)

    return df


if __name__ == "__main__":
    coffee_df = collect_coffee_price()
    print(coffee_df.head())
    print(f"Saved {len(coffee_df)} rows.")
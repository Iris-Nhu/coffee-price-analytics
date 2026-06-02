import os
import time
from typing import Optional

import pandas as pd
import requests

# pyrefly: ignore [missing-import]
import yfinance as yf


FRANKFURTER_BASE_URL = "https://api.frankfurter.app"
CURRENCY_API_NPM_BASE_URL = "https://cdn.jsdelivr.net/npm/@fawazahmed0/currency-api"
CURRENCY_API_GH_BASE_URL = "https://cdn.jsdelivr.net/gh/fawazahmed0/currency-api@1"


def ensure_parent_dir(output_path: str) -> None:
    """
    Create the parent directory for an output file if it does not exist.
    """
    parent_dir = os.path.dirname(output_path)

    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)


def _exchange_rate_column(base_currency: str, target_currency: str) -> str:
    """
    Build a readable exchange rate column name, for example usd_vnd.
    """
    return f"{base_currency.lower()}_{target_currency.lower()}"


def _assert_frankfurter_currency_pair_supported(
    base_currency: str,
    target_currency: str,
    timeout: int,
) -> None:
    """
    Check whether Frankfurter currently supports both requested currencies.
    """
    currencies_url = f"{FRANKFURTER_BASE_URL}/currencies"

    response = requests.get(currencies_url, timeout=timeout)
    response.raise_for_status()

    supported_currencies = response.json()
    unsupported = [
        currency
        for currency in [base_currency, target_currency]
        if currency not in supported_currencies
    ]

    if unsupported:
        supported_codes = ", ".join(sorted(supported_currencies.keys()))
        unsupported_codes = ", ".join(unsupported)

        raise ValueError(
            f"Frankfurter API does not currently support: {unsupported_codes}. "
            f"Requested pair: {base_currency}/{target_currency}. "
            "For USD/VND, use an alternative source such as the State Bank of "
            "Vietnam, a bank FX feed, exchangerate.host, Open Exchange Rates, "
            "or another API that explicitly supports VND. "
            f"Frankfurter supported currencies are: {supported_codes}"
        )


def _is_frankfurter_currency_pair_supported(
    base_currency: str,
    target_currency: str,
    timeout: int,
) -> bool:
    """
    Return whether Frankfurter supports both requested currencies.
    """
    try:
        _assert_frankfurter_currency_pair_supported(
            base_currency=base_currency,
            target_currency=target_currency,
            timeout=timeout,
        )
        return True
    except ValueError:
        return False


def _fetch_currency_api_daily_rate(
    date: str,
    base_currency: str,
    target_currency: str,
    timeout: int,
) -> float | None:
    """
    Fetch one historical daily FX rate from Currency API via jsDelivr.

    Currency API uses lowercase currency codes and serves historical data as
    static JSON files. Two URL formats are tried because the project migrated
    from the old GitHub CDN path to the npm package path.
    """
    base_lower = base_currency.lower()
    target_lower = target_currency.lower()

    urls = [
        (
            f"{CURRENCY_API_NPM_BASE_URL}@{date}/v1/"
            f"currencies/{base_lower}/{target_lower}.json"
        ),
        (
            f"{CURRENCY_API_GH_BASE_URL}/{date}/"
            f"currencies/{base_lower}/{target_lower}.json"
        ),
    ]

    last_error = None

    for url in urls:
        try:
            response = requests.get(url, timeout=timeout)

            if response.status_code == 404:
                continue

            response.raise_for_status()
            data = response.json()

            if target_lower in data:
                return data[target_lower]

            if base_lower in data and target_lower in data[base_lower]:
                return data[base_lower][target_lower]

            rates = data.get("rates", {})
            if target_lower in rates:
                return rates[target_lower]
            if target_currency in rates:
                return rates[target_currency]
        except requests.exceptions.RequestException as exc:
            last_error = exc
            continue

    if last_error is not None:
        raise last_error

    return None


def collect_coffee_price(
    ticker: str = "KC=F",
    start_date: str = "2015-01-01",
    end_date: Optional[str] = None,
    output_path: str = "data/processed/coffee_price_daily.csv",
) -> pd.DataFrame:
    """
    Collect daily coffee futures price data from Yahoo Finance.
    """
    df = yf.download(
        ticker,
        start=start_date,
        end=end_date,
        progress=False,
    )

    if df.empty:
        raise ValueError(
            "No coffee price data was collected. "
            "Please check the ticker or date range."
        )

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.reset_index()
    df.columns = [str(col).lower().strip().replace(" ", "_") for col in df.columns]

    if "date" not in df.columns:
        raise ValueError("Date column not found after downloading coffee price data.")

    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    ensure_parent_dir(output_path)
    df.to_csv(output_path, index=False)

    return df


def collect_exchange_rate(
    start_date: str = "2015-01-01",
    end_date: str = "2026-06-01",
    base_currency: str = "USD",
    target_currency: str = "VND",
    output_path: str = "data/processed/usd_vnd_exchange_rate.csv",
    timeout: int = 30,
    provider: str = "auto",
) -> pd.DataFrame:
    """
    Collect historical exchange rate data from Frankfurter API in one request.

    Use this for short date ranges. For long date ranges, use
    collect_exchange_rate_by_chunks().
    """
    base_currency = base_currency.upper()
    target_currency = target_currency.upper()
    rate_column = _exchange_rate_column(base_currency, target_currency)

    if provider not in {"auto", "frankfurter", "currency_api"}:
        raise ValueError("provider must be 'auto', 'frankfurter', or 'currency_api'.")

    if provider == "auto":
        provider = (
            "frankfurter"
            if _is_frankfurter_currency_pair_supported(
                base_currency=base_currency,
                target_currency=target_currency,
                timeout=timeout,
            )
            else "currency_api"
        )

    if provider == "currency_api":
        return collect_exchange_rate_by_chunks(
            start_date=start_date,
            end_date=end_date,
            base_currency=base_currency,
            target_currency=target_currency,
            output_path=output_path,
            chunk="month",
            timeout=timeout,
            sleep_seconds=0.05,
            provider="currency_api",
        )

    _assert_frankfurter_currency_pair_supported(
        base_currency=base_currency,
        target_currency=target_currency,
        timeout=timeout,
    )

    url = (
        f"{FRANKFURTER_BASE_URL}/"
        f"{start_date}..{end_date}"
        f"?from={base_currency}&to={target_currency}"
    )

    response = requests.get(url, timeout=timeout)
    response.raise_for_status()

    data = response.json()
    rates = data.get("rates", {})

    rows = []
    for date, value in rates.items():
        if target_currency in value:
            rows.append(
                {
                    "date": date,
                    rate_column: value[target_currency],
                }
            )

    df = pd.DataFrame(rows)

    if df.empty:
        raise ValueError(
            f"No exchange rate data was collected for "
            f"{base_currency}/{target_currency}. "
            "Please check whether Frankfurter supports this currency pair."
        )

    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    ensure_parent_dir(output_path)
    df.to_csv(output_path, index=False)

    return df


def collect_exchange_rate_by_chunks(
    start_date: str = "2015-01-01",
    end_date: str = "2026-06-01",
    base_currency: str = "USD",
    target_currency: str = "VND",
    output_path: str = "data/processed/usd_vnd_exchange_rate.csv",
    chunk: str = "year",
    timeout: int = 30,
    sleep_seconds: float = 0.5,
    provider: str = "auto",
) -> pd.DataFrame:
    """
    Collect historical exchange rate data by year or month chunks.

    If output_path already exists, the old data is loaded first. New chunks are
    appended, duplicate dates are removed, data is sorted by date, and the CSV is
    saved again after each successful chunk.
    """
    base_currency = base_currency.upper()
    target_currency = target_currency.upper()
    rate_column = _exchange_rate_column(base_currency, target_currency)

    if provider not in {"auto", "frankfurter", "currency_api"}:
        raise ValueError("provider must be 'auto', 'frankfurter', or 'currency_api'.")

    start = pd.to_datetime(start_date)
    end = pd.to_datetime(end_date)

    if start > end:
        raise ValueError("start_date must be earlier than or equal to end_date.")

    if chunk == "year":
        step = pd.DateOffset(years=1)
    elif chunk == "month":
        step = pd.DateOffset(months=1)
    else:
        raise ValueError("chunk must be either 'year' or 'month'.")

    if provider == "auto":
        provider = (
            "frankfurter"
            if _is_frankfurter_currency_pair_supported(
                base_currency=base_currency,
                target_currency=target_currency,
                timeout=timeout,
            )
            else "currency_api"
        )

    if provider == "currency_api":
        print(
            "Frankfurter does not support this pair, or Currency API was selected. "
            "Using Currency API historical daily endpoint via jsDelivr."
        )
    else:
        _assert_frankfurter_currency_pair_supported(
            base_currency=base_currency,
            target_currency=target_currency,
            timeout=timeout,
        )

    collected_frames = []

    if os.path.exists(output_path):
        existing_df = pd.read_csv(output_path)

        if not existing_df.empty:
            if "date" not in existing_df.columns:
                raise ValueError(
                    f"Existing file {output_path} does not contain a date column."
                )

            existing_df["date"] = pd.to_datetime(existing_df["date"])
            collected_frames.append(existing_df)
            print(f"Loaded existing file: {len(existing_df)} rows")

    current_start = start

    while current_start <= end:
        current_end = current_start + step - pd.Timedelta(days=1)

        if current_end > end:
            current_end = end

        chunk_start = current_start.strftime("%Y-%m-%d")
        chunk_end = current_end.strftime("%Y-%m-%d")

        print(f"Collecting {base_currency}/{target_currency}: {chunk_start} to {chunk_end}")

        rows = []

        if provider == "frankfurter":
            url = (
                f"{FRANKFURTER_BASE_URL}/"
                f"{chunk_start}..{chunk_end}"
                f"?from={base_currency}&to={target_currency}"
            )

            try:
                response = requests.get(url, timeout=timeout)
                response.raise_for_status()
                data = response.json()
            except requests.exceptions.RequestException as exc:
                print(f"Request failed for {chunk_start} to {chunk_end}: {exc}")
                current_start = current_end + pd.Timedelta(days=1)
                time.sleep(sleep_seconds)
                continue

            rates = data.get("rates", {})

            for date, value in rates.items():
                if target_currency in value:
                    rows.append(
                        {
                            "date": date,
                            rate_column: value[target_currency],
                        }
                    )
        else:
            for date in pd.date_range(current_start, current_end, freq="D"):
                date_str = date.strftime("%Y-%m-%d")

                try:
                    rate = _fetch_currency_api_daily_rate(
                        date=date_str,
                        base_currency=base_currency,
                        target_currency=target_currency,
                        timeout=timeout,
                    )
                except requests.exceptions.RequestException as exc:
                    print(f"Request failed for {date_str}: {exc}")
                    continue

                if rate is not None:
                    rows.append(
                        {
                            "date": date_str,
                            rate_column: rate,
                        }
                    )

                time.sleep(min(sleep_seconds, 0.05))

            if not rows:
                print(
                    f"No Currency API data returned for {chunk_start} to {chunk_end}. "
                    "If this happens for every chunk, use another FX source."
                )

        chunk_df = pd.DataFrame(rows)

        if chunk_df.empty:
            print(f"No data returned for {chunk_start} to {chunk_end}")
        else:
            chunk_df["date"] = pd.to_datetime(chunk_df["date"])
            collected_frames.append(chunk_df)

            result_df = (
                pd.concat(collected_frames, ignore_index=True)
                .drop_duplicates(subset=["date"], keep="last")
                .sort_values("date")
                .reset_index(drop=True)
            )

            ensure_parent_dir(output_path)
            result_df.to_csv(output_path, index=False)

            print(
                f"Saved {len(chunk_df)} rows from this chunk. "
                f"Current total: {len(result_df)} rows."
            )

        current_start = current_end + pd.Timedelta(days=1)
        time.sleep(min(sleep_seconds, 0.05) if provider == "currency_api" else sleep_seconds)

    if not collected_frames:
        raise ValueError(
            f"No exchange rate data was collected for "
            f"{base_currency}/{target_currency} from {start_date} to {end_date}."
        )

    final_df = (
        pd.concat(collected_frames, ignore_index=True)
        .drop_duplicates(subset=["date"], keep="last")
        .sort_values("date")
        .reset_index(drop=True)
    )

    if final_df.empty:
        raise ValueError(
            f"No exchange rate data was collected for "
            f"{base_currency}/{target_currency} from {start_date} to {end_date}."
        )

    ensure_parent_dir(output_path)
    final_df.to_csv(output_path, index=False)

    return final_df


if __name__ == "__main__":
    coffee_df = collect_coffee_price()
    print(coffee_df.head())
    print(f"Saved coffee price data: {len(coffee_df)} rows.")

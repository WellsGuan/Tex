import csv

import numpy as np


def load_fred_prices(path, value_column="DEXUSUK"):
    dates, prices = [], []
    missing = 0
    with open(path, newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not {"observation_date", value_column}.issubset(reader.fieldnames or []):
            raise ValueError("expected observation_date and the requested value column")
        for row in reader:
            date = row["observation_date"]
            value = row[value_column].strip()
            if value in {"", ".", "NA"}:
                missing += 1
                continue
            price = float(value)
            if not np.isfinite(price) or price <= 0:
                raise ValueError(f"invalid positive price at {date}")
            dates.append(date)
            prices.append(price)
    dates = np.asarray(dates, dtype="datetime64[D]")
    prices = np.asarray(prices, dtype=float)
    if prices.size < 2 or np.any(np.diff(dates).astype(int) <= 0):
        raise ValueError("need at least two prices at strictly increasing dates")
    return dates, prices, {"missing_rows_removed": missing}


def prices_to_returns(dates, prices):
    dates = np.asarray(dates, dtype="datetime64[D]")
    prices = np.asarray(prices, dtype=float)
    if dates.ndim != 1 or prices.ndim != 1 or dates.size != prices.size:
        raise ValueError("dates and prices must be one-dimensional arrays of equal length")
    if prices.size < 2 or np.any(prices <= 0) or not np.isfinite(prices).all():
        raise ValueError("need finite positive prices")
    gaps = np.diff(dates).astype(int)
    if np.any(gaps <= 0):
        raise ValueError("dates must be strictly increasing")
    return dates[1:], np.diff(np.log(prices)), gaps

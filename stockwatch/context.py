"""Market context for the model: the VIX (Cboe's volatility index) and the US Treasury par yield curve.

Both are approved in docs/data_sources.md. ``python -m stockwatch.context`` saves each file that is
not yet in data/raw/ for today's date (UTC), and prints each file's name, size and first and last day.
"""
import csv
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from stockwatch.download import fetch

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
HEADERS = {"User-Agent": "research-client"}
VIX_URL = "https://cdn-api.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv"
VIX_HEADER = "DATE,OPEN,HIGH,LOW,CLOSE"
VIX_MIN_LINES = 9000        # the file has more than this many lines (1990 to 2026 is about 9,340)
TREASURY_BASE = "https://home.treasury.gov/resource-center/data-chart-center/interest-rates"
TREASURY_YEARS = range(2015, 2027)
# the page's own script sends the years before 2023 to the archive files, and the rest to the yearly CSV
ARCHIVE_BEFORE = 2023


def vix_path(day: str) -> Path:
    return RAW_DIR / "cboe" / f"VIX_History_{day}.csv"


def treasury_path(year: int, day: str) -> Path:
    return RAW_DIR / "treasury" / f"par_yield_{year}_{day}.csv"


def treasury_url(year: int) -> str:
    if year < ARCHIVE_BEFORE:
        return f"{TREASURY_BASE}/daily-treasury-rate-archives/par-yield-curve-rates-{year}.csv"
    return (f"{TREASURY_BASE}/daily-treasury-rates.csv/{year}/all"
            f"?type=daily_treasury_yield_curve&page=&_format=csv&field_tdr_date_value={year}")


def _rates_header_ok(columns) -> bool:
    # the header differs from year to year, so only the columns the model uses are named
    return len(columns) > 0 and columns[0] == "Date" and "3 Mo" in columns and "10 Yr" in columns


def _check_vix(body: bytes) -> None:
    first = body.split(b"\n", 1)[0].rstrip(b"\r")
    if first != VIX_HEADER.encode("ascii"):
        raise ValueError(f"not the VIX file: its header is {first[:60]!r}")
    lines = body.count(b"\n")
    if lines <= VIX_MIN_LINES:
        raise ValueError(f"the VIX file has {lines} lines, not more than {VIX_MIN_LINES}")


def _check_rates(body: bytes) -> None:
    first = body.split(b"\n", 1)[0].decode("utf-8", "replace").rstrip("\r")
    if not _rates_header_ok(next(csv.reader([first]))):
        raise ValueError(f"not the Treasury rates file: its header is {first[:80]!r}")


def load_vix(path) -> pd.Series:
    """The VIX daily close: one value per day, named "vix", indexed by day, oldest first."""
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    if list(table.columns) != VIX_HEADER.split(","):
        raise ValueError(f"{path}: the header must be {VIX_HEADER}")
    days = pd.to_datetime(table["DATE"], format="%m/%d/%Y")
    closes = pd.to_numeric(table["CLOSE"], errors="raise")
    if days.duplicated().any():
        raise ValueError(f"{path}: duplicate day {days[days.duplicated()].iloc[0]:%Y-%m-%d}")
    if not days.is_monotonic_increasing:
        raise ValueError(f"{path}: the days must be sorted, oldest first")
    if not (closes > 0).all():
        raise ValueError(f"{path}: every close must be positive")
    return pd.Series(closes.to_numpy(), index=pd.DatetimeIndex(days), name="vix")


def _percent(column: pd.Series) -> pd.Series:
    # an empty cell is a day with no rate, not a zero
    return pd.to_numeric(column.replace("", None), errors="raise")


def load_rates(paths) -> pd.DataFrame:
    """The Treasury par yields in percent: columns rate_3m and rate_10y, indexed by day, sorted."""
    paths = list(paths)
    if not paths:
        raise ValueError("no rate files given")
    frames = []
    for path in paths:
        table = pd.read_csv(path, dtype=str, keep_default_na=False)
        if not _rates_header_ok(list(table.columns)):
            raise ValueError(f"{path}: the header must start with Date and name the columns 3 Mo and 10 Yr")
        day = pd.to_datetime(table["Date"], format="%m/%d/%Y")
        frames.append(pd.DataFrame({"rate_3m": _percent(table["3 Mo"]).to_numpy(),
                                    "rate_10y": _percent(table["10 Yr"]).to_numpy()},
                                   index=pd.DatetimeIndex(day)))
    rates = pd.concat(frames).sort_index()
    if rates.index.duplicated().any():
        raise ValueError(f"duplicate day across the rate files: {rates.index[rates.index.duplicated()][0]:%Y-%m-%d}")
    return rates


def _report(path: Path, first, last) -> None:
    print(f"{path.name}  {path.stat().st_size} bytes  {first:%Y-%m-%d} to {last:%Y-%m-%d}")


def main() -> None:
    day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    vix = vix_path(day)
    fetch(VIX_URL, vix, HEADERS, _check_vix)
    series = load_vix(vix)
    _report(vix, series.index[0], series.index[-1])
    for year in TREASURY_YEARS:
        path = treasury_path(year, day)
        fetch(treasury_url(year), path, HEADERS, _check_rates, pause=1.0)
        rates = load_rates([path])
        _report(path, rates.index[0], rates.index[-1])


if __name__ == "__main__":
    main()

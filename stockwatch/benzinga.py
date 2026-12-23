"""The Benzinga headlines of Assignment 3, as items.

Input : Assignment_3/datasets/news.csv, read in place and never written (see Assignment_3/code/0_build_news.py).
Output: data/model/items/benzinga_a3.parquet

Each headline is one item with kind "headline", for each symbol it lists. The symbols are TODAY's
tickers, not those of the item's day: the assignment mapped old tickers forward. Only companies in
the assignment's sp500.csv are present.

Known limits:
- Every timed row in the source carries "-04:00" all year. The daily pattern suggests that offset is
  literal, so reading the clock as New York time makes winter timed rows up to one hour LATE, never
  early (64 rows). Kept, because late is the safe side.
- 488 articles appear under more than one date text and so get more than one id (4,218 rows), and
  103 (symbol, headline, URL) triples recur on several dates. Counts of items count these more than once.

Usage:  python -m stockwatch.benzinga
"""
import hashlib
import json
from pathlib import Path

import pandas as pd

from stockwatch.items import KEY, validate, write_items

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "Assignment_3" / "datasets" / "news.csv"
OUT = ROOT / "data" / "model" / "items" / "benzinga_a3.parquet"
ZONE = "America/New_York"
HEADER = ["date", "symbol", "headline", "URL", "publisher", "article"]


def _read(path) -> pd.DataFrame:
    raw = pd.read_csv(path, dtype="str", keep_default_na=False, encoding="utf-8")
    if list(raw.columns) != HEADER:
        raise ValueError(f"{path} must have the columns {HEADER}, got {list(raw.columns)}")
    return raw


def _to_items(raw: pd.DataFrame) -> pd.DataFrame:
    local = pd.to_datetime(raw["date"], format="%Y-%m-%d %H:%M:%S", errors="coerce")
    unreadable = local.isna()
    if unreadable.any():
        raise ValueError(f"a row has no date, or one that cannot be read: {raw['date'][unreadable.idxmax()]!r}")
    time_known = local != local.dt.normalize()
    end_of_day = local.dt.normalize() + pd.Timedelta(hours=23, minutes=59, seconds=59)
    wall = local.where(time_known, end_of_day)
    # shortcut: winter timed rows may be an hour late (the source's -04:00 looks literal), upgrade if timed rows start to matter
    in_zone = wall.dt.tz_localize(ZONE, ambiguous="NaT", nonexistent="NaT")
    gaps = in_zone.isna()
    if gaps.any():
        first = raw["date"][gaps.idxmax()]
        raise ValueError(f"{int(gaps.sum())} rows have a clock time that does not exist or is ambiguous "
                         f"in New York, first {first!r}")
    ids = [hashlib.sha256(json.dumps([date, headline, url], ensure_ascii=False).encode("utf-8")).hexdigest()[:16]
           for date, headline, url in zip(raw["date"], raw["headline"], raw["URL"])]
    extra = [json.dumps({"publisher": publisher, "url": url}, sort_keys=True)
             for publisher, url in zip(raw["publisher"], raw["URL"])]
    items = pd.DataFrame({
        "source": "benzinga_a3",
        "item_id": pd.Series(ids, index=raw.index, dtype="str"),
        "symbol": raw["symbol"],
        "published_utc": in_zone.dt.tz_convert("UTC").astype("datetime64[us, UTC]"),
        "time_known": time_known,
        "first_seen_utc": pd.Series(pd.NaT, index=raw.index, dtype="datetime64[us, UTC]"),
        "kind": "headline",
        "text": raw["headline"],
        "extra": pd.Series(extra, index=raw.index, dtype="str"),
    })
    return items[~items.duplicated(KEY, keep="first")].reset_index(drop=True)


def load(path) -> pd.DataFrame:
    """The Benzinga headlines in ``path`` as an items table, one row per (headline, symbol)."""
    items = _to_items(_read(path))
    validate(items)
    return items


def main() -> None:
    raw = _read(SOURCE)
    items = _to_items(raw)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    write_items(items, OUT)
    new_york = items["published_utc"].dt.tz_convert(ZONE)
    print(f"rows read: {len(raw)}")
    print(f"rows written: {len(items)}")
    print(f"rows dropped as repeats: {len(raw) - len(items)}")
    print(f"rows with a time of day: {int(items['time_known'].sum())}")
    print(f"rows without a time of day: {int((~items['time_known']).sum())}")
    print(f"first date: {new_york.min().date()}")
    print(f"last date: {new_york.max().date()}")
    print(f"symbols: {items['symbol'].nunique()}")
    print("rows per year:")
    for year, count in new_york.dt.year.value_counts().sort_index().items():
        print(f"  {year}: {count}")


if __name__ == "__main__":
    main()

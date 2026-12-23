"""The items table: one row per (item, company) for everything published about a company.

What each column means is in docs/data_contracts.md ("The items table"). One file per source,
written whole by that source's command. Only ``first_seen_utc`` may be missing.
"""
import json

import pandas as pd

DTYPES = {"source": "str", "item_id": "str", "symbol": "str",
          "published_utc": "datetime64[us, UTC]", "time_known": "bool",
          "first_seen_utc": "datetime64[us, UTC]", "kind": "str", "text": "str", "extra": "str"}
COLUMNS = list(DTYPES)
KEY = ["source", "item_id", "symbol"]
KINDS = {"headline", "filing", "post", "rating"}
ZONE = "America/New_York"
_IDENTITY = ["source", "item_id", "symbol", "kind"]


def _parse_extra(text: str):
    """Parse ``extra`` as strict JSON: no NaN or Infinity, and no key twice in one object."""
    def refuse_constant(name):
        raise ValueError(f"extra holds {name}, which is not JSON: {text!r}")

    def refuse_repeated_keys(pairs):
        keys = [key for key, _ in pairs]
        if len(keys) != len(set(keys)):
            raise ValueError(f"extra repeats a key: {text!r}")
        return dict(pairs)

    try:
        return json.loads(text, parse_constant=refuse_constant, object_pairs_hook=refuse_repeated_keys)
    except json.JSONDecodeError as error:
        raise ValueError(f"extra is not JSON: {text!r}") from error
    except RecursionError as error:
        raise ValueError(f"extra is nested too deeply: {text[:40]!r}...") from error


def validate(items: pd.DataFrame) -> None:
    """Raise ValueError unless ``items`` is a well-formed items table."""
    if list(items.columns) != COLUMNS:
        raise ValueError(f"the columns must be exactly {COLUMNS}, got {list(items.columns)}")
    for column, dtype in DTYPES.items():
        if items[column].dtype != dtype:
            raise ValueError(f"{column} must have type {dtype}, got {items[column].dtype}")
    for column in COLUMNS:
        if column != "first_seen_utc" and items[column].isna().any():
            raise ValueError(f"{column} has missing values")
    for column in _IDENTITY:
        if (items[column] == "").any() or (items[column] != items[column].str.strip()).any():
            raise ValueError(f"{column} is empty, or has spaces at its ends, on some rows")
    if not items["kind"].isin(KINDS).all():
        raise ValueError(f"kind must be one of {sorted(KINDS)}")
    # the last second of the New York day, so a date-only item cannot be used before its day ends
    local = items["published_utc"].dt.tz_convert(ZONE)
    at_day_end = local.dt.hour.eq(23) & local.dt.minute.eq(59) & local.dt.second.eq(59) & local.dt.microsecond.eq(0)
    if (~items["time_known"] & ~at_day_end).any():
        raise ValueError("a row with no time of day must have published_utc at 23:59:59 New York time")
    for text in items["extra"]:
        parsed = _parse_extra(text)
        if not isinstance(parsed, dict):
            raise ValueError(f"extra must be a JSON object, got {text!r}")
        if list(parsed) != sorted(parsed):
            raise ValueError(f"extra keys must be sorted, got {text!r}")
    if items.duplicated(KEY).any():
        raise ValueError(f"two rows share one {tuple(KEY)}")
    if items["source"].nunique() > 1:
        raise ValueError(f"the frame must hold one source, got {sorted(items['source'].unique())}")


def write_items(items: pd.DataFrame, path) -> None:
    """Validate, sort by time then key, and write a parquet file."""
    validate(items)
    items.sort_values(["published_utc", *KEY]).to_parquet(path, index=False)


def read_items(path) -> pd.DataFrame:
    """Read what ``write_items`` wrote, and validate it."""
    items = pd.read_parquet(path)
    validate(items)
    return items

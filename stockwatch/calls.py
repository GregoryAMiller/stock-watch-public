"""The calls table: one row per (post or filing line, ticker). Every source module produces it.

What each column means is in docs/data_contracts.md. A text column that does not apply holds "", never
a missing value; only ``direction`` may be missing, when no stance was judged.
"""
import pandas as pd

DTYPES = {"source": "str", "source_id": "str", "ticker": "str", "person": "str",
          "time_utc": "datetime64[us, UTC]", "direction": "Int8", "topic": "str", "text": "str",
          "matched": "str", "is_deleted": "bool"}
COLUMNS = list(DTYPES)
KEY = ["source", "source_id", "ticker"]
TOPICS = {"business", "media_feud", "other", ""}    # "" on a source that is not a post

_TEXT_COLUMNS = [column for column, dtype in DTYPES.items() if dtype == "str"]
_TIME_FORMAT = "%Y-%m-%dT%H:%M:%S.%fZ"


def validate(calls: pd.DataFrame) -> None:
    """Raise ValueError unless ``calls`` is a well-formed calls table.

    The types are exact so that a table reads back from disk identical to what was written.
    A source builds its columns in these types; converting a finished frame with ``astype``
    would hide an id that had already passed through a number.
    """
    if list(calls.columns) != COLUMNS:
        raise ValueError(f"the columns must be exactly {COLUMNS}, got {list(calls.columns)}")
    for column, dtype in DTYPES.items():
        if calls[column].dtype != dtype:
            raise ValueError(f"{column} must have type {dtype}, got {calls[column].dtype}")
    for column in COLUMNS:
        if column != "direction" and calls[column].isna().any():
            raise ValueError(f"{column} has missing values")
    for column in KEY + ["person"]:
        # "BA" and " BA" would be two keys and two price lookups for one company
        if (calls[column] == "").any() or (calls[column] != calls[column].str.strip()).any():
            raise ValueError(f"{column} is empty, or has spaces at its ends, on some rows")
    if not calls["direction"].dropna().isin([1, -1]).all():
        raise ValueError("direction must be 1, -1 or missing")
    if not calls["topic"].isin(TOPICS).all():
        raise ValueError(f"topic must be one of {sorted(TOPICS)}")
    if calls.duplicated(KEY).any():
        raise ValueError(f"two rows share one {tuple(KEY)}")


def _validate_with_extra(calls: pd.DataFrame, extra) -> None:
    """``validate`` on the calls columns, then each column named in ``extra``: text, never missing.

    The extra columns must follow the calls columns exactly, so a file that has them is refused
    wherever they are not named: a candidate file cannot be read as calls by mistake.
    """
    expected = COLUMNS + list(extra)
    if list(calls.columns) != expected:
        raise ValueError(f"the columns must be exactly {expected}, got {list(calls.columns)}")
    validate(calls[COLUMNS])
    for column in extra:
        if calls[column].dtype != "str":
            raise ValueError(f"{column} must have type str, got {calls[column].dtype}")
        if calls[column].isna().any():
            raise ValueError(f"{column} has missing values")


def write_calls(calls: pd.DataFrame, path, extra=()) -> None:
    """Write a calls table, with the text columns named in ``extra`` after the calls columns."""
    _validate_with_extra(calls, extra)
    calls.to_csv(path, index=False, date_format=_TIME_FORMAT, lineterminator="\n")


def read_calls(path, extra=()) -> pd.DataFrame:
    """Read what ``write_calls`` wrote, with the same ``extra``."""
    dtypes = {column: dtype for column, dtype in DTYPES.items() if column != "time_utc"}
    calls = pd.read_csv(path, dtype=dtypes | {column: "str" for column in extra},
                        # the default would read a ticker spelled "NA", or a post that says "null", as missing
                        keep_default_na=False, na_values={"direction": [""]})
    if "time_utc" not in calls.columns:
        raise ValueError(f"{path} has no time_utc column")
    calls["time_utc"] = pd.to_datetime(calls["time_utc"], format=_TIME_FORMAT, utc=True).astype(DTYPES["time_utc"])
    _validate_with_extra(calls, extra)
    return calls

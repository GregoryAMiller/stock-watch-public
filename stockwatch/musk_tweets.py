"""Elon Musk's posts from the Zenodo archive, record 14836471 (CC BY 4.0), in data/raw/musk_tweets/.

``python -m stockwatch.musk_tweets download`` saves the record and its three files. Each file is
checked against Zenodo's MD5 before it is kept. ``load()`` reads the complete CSV, one row per post.

The file's ``tweet_id`` column is damaged in most rows: Excel wrote about 46,000 IDs in scientific
notation (``1.83E+18``), which drops the digits the time is read from. Where the 19-digit ID survives, the time comes from the ID.
On those 14,506 rows the file's ``created_at`` is 179 or 180 minutes behind the ID-time in every March to
November and November to March month, in 2024 and 2025 alike, so it is a fixed UTC+3 clock with no daylight
saving. Rows with a damaged ID take their time from ``created_at`` less three hours, to the minute, and
``time_source`` says which rule gave each time.

Only 2024 and January 2025 are proven by intact IDs. For a damaged ID the ``id_window`` column says whether
``created_at`` less three hours falls inside the range of IDs that the rounded value stands for (about 27 days
wide at E+18): "inside", "outside", or "none" where the value has no usable range (10 or 11 digits).
Use: ID rows for anything. "created_at" rows marked "inside" for daily work, not for the hour. "outside" rows
for nothing, since their date itself may be wrong. "none" rows for daily work only, with that caveat.
"""
import hashlib
import json
import math
import re
import sys
from fractions import Fraction
from pathlib import Path

import pandas as pd

from stockwatch.download import fetch

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "musk_tweets"
RECORD_URL = "https://zenodo.org/api/records/14836471"
HEADERS = {"User-Agent": "research"}
LOCAL_NAMES = {
    "The Complete Musk_comprehensive (Emotion and Personality Annotation).csv": "musk_complete_emotion_personality.csv",
    "Musk Tweets greater than 49 char (Political Annotation).csv": "musk_over49_political.csv",
}
TWITTER_EPOCH_MS = 1288834974657     # the epoch of tweet IDs (snowflake), in milliseconds since 1970
COMPLETE = RAW / "musk_complete_emotion_personality.csv"
TEXT_CLOCK_HOURS = 3                # created_at is UTC+3 on every row whose ID survives


def _check_record(body: bytes) -> None:
    if "files" not in json.loads(body):
        raise ValueError("the Zenodo record has no file list")


def _id_window(value: str):
    """The IDs a rounded value such as ``1.85E+18`` stands for, as (low, high), or None if it has no such form."""
    found = re.fullmatch(r"(\d\.\d+)E\+(\d+)", value)
    if found is None:
        return None
    mantissa, exponent = found.group(1), int(found.group(2))
    places = len(mantissa.split(".")[1])
    centre = Fraction(mantissa) * Fraction(10) ** exponent
    half = Fraction(10) ** (exponent - places) / 2
    return math.ceil(centre - half), math.floor(centre + half)


def _id_time(tweet_id: int) -> pd.Timestamp:
    return pd.Timestamp((tweet_id >> 22) + TWITTER_EPOCH_MS, unit="ms", tz="UTC")


def _md5_check(expected: str, name: str):
    def check(body: bytes) -> None:
        found = hashlib.md5(body, usedforsecurity=False).hexdigest()
        if found != expected:
            raise ValueError(f"{name}: MD5 {found} is not Zenodo's {expected}")
    return check


def _local_name(key: str) -> str:
    if key.endswith(".pdf"):
        return "musk_profiling_paper.pdf"
    if key not in LOCAL_NAMES:
        raise ValueError(f"Zenodo record has a file with no local name: {key}")
    return LOCAL_NAMES[key]


def download() -> None:
    record = json.loads(fetch(RECORD_URL, RAW / "record_14836471.json", HEADERS, _check_record, pause=0.3))
    for entry in record["files"]:
        expected = entry["checksum"].removeprefix("md5:")
        name = _local_name(entry["key"])
        fetch(entry["links"]["self"], RAW / name, HEADERS, _md5_check(expected, name), pause=0.3)


def load(path: Path = COMPLETE) -> pd.DataFrame:
    """One row per post of the complete file: id, created_utc, text, is_retweet, time_source, id_window, source_row.

    Where a post has two rows with the same ID, the first is kept. ``id`` is blank where the ID is damaged;
    ``source_row`` (0-based, in the file) is the key then, since damaged IDs collapse to 715 values.
    """
    raw = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    digits = raw["tweet_id"].str.extract(r"^'?(\d{19})'?$")[0].fillna("")
    from_id = digits != ""
    ids = digits[from_id].astype("int64").to_numpy()
    created = pd.Series(pd.NaT, index=raw.index, dtype="datetime64[us, UTC]")
    created[from_id] = pd.to_datetime((ids >> 22) + TWITTER_EPOCH_MS, unit="ms", utc=True).astype("datetime64[us, UTC]")
    text_clock = pd.to_datetime(raw["created_at"], format="%d-%m-%y %H:%M")
    fallback = (text_clock - pd.Timedelta(hours=TEXT_CLOCK_HOURS)).dt.tz_localize("UTC").astype("datetime64[us, UTC]")
    created[~from_id] = fallback[~from_id]
    windows = []
    for position in raw.index:
        if from_id[position]:
            windows.append("")
            continue
        bounds = _id_window(raw.at[position, "tweet_id"])
        if bounds is None:
            windows.append("none")
        elif _id_time(bounds[0]) <= fallback[position] <= _id_time(bounds[1]):
            windows.append("inside")
        else:
            windows.append("outside")
    table = pd.DataFrame({
        "id": digits,
        "created_utc": created,
        "text": raw["text"],
        "is_retweet": raw["text"].str.startswith("RT @"),
        "time_source": pd.Series(["id" if x else "created_at" for x in from_id], index=raw.index),
        "id_window": pd.Series(windows, index=raw.index, dtype="string"),
        "source_row": pd.Series(range(len(raw)), index=raw.index, dtype="int64"),
    })
    duplicated = from_id & table["id"].duplicated()
    return table[~duplicated].reset_index(drop=True)


def main(argv: list) -> None:
    if argv != ["download"]:
        raise SystemExit("usage: python -m stockwatch.musk_tweets download")
    download()


if __name__ == "__main__":
    main(sys.argv[1:])

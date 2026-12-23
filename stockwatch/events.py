"""The events table (task V1): one row per (ticker, event date), collapsed from the calls.

``python -m stockwatch.events <calls file> [<others' calls file>] <prices file>`` writes
``data/stage2/events.csv`` and ``data/stage2/events_left_out.csv``. The calendar is SPY's days in
the prices file; nothing else is read from it, so no return is computed here. The rules, and the
clarifications they rest on, are in docs/runbooks/stage2_daily.md (V1); the columns in
docs/data_contracts.md.
"""
import hashlib
from pathlib import Path

import pandas as pd

from stockwatch.aliases import TESTED_FROM
from stockwatch.calls import KEY
from stockwatch.event_study import EST_GAP, EST_WINDOW
from stockwatch.placebo import _period
from stockwatch.timing import CLOSE_HOUR, MARKET_TZ, event_dates

ROOT = Path(__file__).resolve().parents[1]
STAGE2_DIR = ROOT / "data" / "stage2"
MARKET = "SPY"
# one name per day of placebo.PERIOD_STARTS
PERIODS = ("first_term", "out_of_office", "second_term")
# the horizons R1 tests or shows, and the 140 days of the market model's window and gap
PRIOR_DAYS = (1, 5, 21, 63, EST_WINDOW + EST_GAP)
TOPIC_ORDER = ("business", "media_feud", "other")   # which topic an event takes when its calls differ
OPEN = pd.Timedelta(hours=9, minutes=30)
CLOSE = pd.Timedelta(hours=CLOSE_HOUR)
K8_FORMS = ("8-K", "8-K/A")     # C2: every 8-K counts, whatever its items (clarification 10)

DTYPES = {"ticker": "str", "event_date": "datetime64[us]", "time_utc": "datetime64[us, UTC]",
          "first_source": "str", "first_source_id": "str", "deciding_time_utc": "datetime64[us, UTC]",
          "earlier_post": "bool", "n_calls": "int64", "sample": "str", "topic": "str", "topics": "str",
          "direction": "Int8", "is_mixed": "bool", "hour_direction": "Int8", "hour_is_mixed": "bool",
          "regular_hours": "bool", "period": "str",
          **{f"prior_{days}": "bool" for days in PRIOR_DAYS},
          "calls_sha256": "str", "prices_sha256": "str", "others_sha256": "str"}
COLUMNS = list(DTYPES)
SIGNS = ("direction", "hour_direction")     # the columns that may be empty: no sign
BUILT = COLUMNS[:COLUMNS.index("calls_sha256")]     # what build_events makes; main adds the fingerprints
LEFT_OUT_COLUMNS = ["source", "source_id", "ticker", "sample", "time_utc", "reason"]
_TIME_FORMAT = "%Y-%m-%dT%H:%M:%S.%fZ"
_TIMES = ["time_utc", "deciding_time_utc"]


def _event(group: pd.DataFrame) -> dict:
    """One event from the calls of one (ticker, event date), sorted by time, source, id."""
    own = group[group["sample"] == "own"]
    deciding = own if len(own) else group       # his own words decide over other people's
    present = set(deciding["topic"])
    topic = next(name for name in TOPIC_ORDER if name in present)
    deciding = deciding[deciding["topic"] == topic]
    directions = set(deciding["direction"].dropna().astype(int))
    # the hour runs from the first deciding call with a direction (analysis plan, Changes C2), and
    # takes its sign only from calls up to then, so no later post signs it
    signed = deciding[deciding["direction"].notna()]
    first, decider = group.iloc[0], (signed if len(signed) else deciding).iloc[0]
    hour = set(deciding.loc[deciding["time_utc"] <= decider["time_utc"], "direction"].dropna().astype(int))
    local = decider["time_utc"].tz_convert(MARKET_TZ).tz_localize(None)
    clock = local - local.normalize()
    return {
        "time_utc": first["time_utc"], "first_source": first["source"], "first_source_id": first["source_id"],
        "deciding_time_utc": decider["time_utc"], "earlier_post": first["time_utc"] < decider["time_utc"],
        "n_calls": len(group), "sample": "own" if len(own) else "others", "topic": topic,
        "topics": "|".join(sorted(present)),
        "direction": next(iter(directions)) if len(directions) == 1 else pd.NA, "is_mixed": len(directions) > 1,
        "hour_direction": next(iter(hour)) if len(hour) == 1 else pd.NA, "hour_is_mixed": len(hour) > 1,
        # on its event date, so a weekend or holiday post is not in regular hours
        "regular_hours": bool(OPEN <= clock < CLOSE and local.normalize() == group["event_date"].iloc[0]),
    }


def build_events(calls: pd.DataFrame, calendar: pd.DatetimeIndex) -> tuple:
    """(events, left out) from ``calls``: a calls table plus ``sample`` (``own`` or ``others``).

    ``calendar`` is SPY's sorted trading days. A call with no event date, or whose New York day is
    before the tested sample, is left out with its reason. The events have the columns ``BUILT``,
    sorted by event date then ticker.
    """
    if not calls["sample"].isin(["own", "others"]).all():
        raise ValueError("sample must be own or others")
    if not calls["topic"].isin(TOPIC_ORDER).all():
        raise ValueError(f"every call needs a topic in {TOPIC_ORDER}: label it first")
    if calls.duplicated(KEY).any():
        raise ValueError(f"a call appears twice (same {tuple(KEY)}), perhaps in both the own and others files")
    calls = calls.assign(event_date=event_dates(calls["time_utc"], calendar).astype("datetime64[us]"))
    day = calls["time_utc"].dt.tz_convert(MARKET_TZ).dt.tz_localize(None).dt.normalize()
    reason = pd.Series("", index=calls.index, dtype="str")
    reason[calls["event_date"].isna() & (day < calendar[0])] = "before the price calendar starts"
    reason[calls["event_date"].isna() & (day >= calendar[0])] = "after the price calendar ends"
    reason[(reason == "") & (day < pd.Timestamp(TESTED_FROM))] = "before the tested sample"
    left = calls.loc[reason != "", LEFT_OUT_COLUMNS[:-1]].assign(reason=reason[reason != ""]).reset_index(drop=True)

    kept = calls[reason == ""].sort_values(["time_utc", "source", "source_id"], kind="stable")
    rows = [{"ticker": ticker, "event_date": event_date, **_event(group)}
            for (ticker, event_date), group in kept.groupby(["ticker", "event_date"], sort=False)]
    table = pd.DataFrame(rows, columns=BUILT[:BUILT.index("period")])
    table = table.sort_values(["event_date", "ticker"], ignore_index=True)
    period = _period(table["event_date"])
    if (period < 0).any():
        raise ValueError("an event date before the first period")
    table["period"] = [PERIODS[p] for p in period]
    # an earlier event of the same ticker 1 to h trading days before, of any sample, topic or direction
    position = pd.Series(calendar.get_indexer(table["event_date"]), index=table.index)
    gap = position - position.groupby(table["ticker"]).shift()
    for days in PRIOR_DAYS:
        table[f"prior_{days}"] = (gap <= days).fillna(False).astype("bool")
    return table.astype({column: DTYPES[column] for column in BUILT}), left


def validate(table: pd.DataFrame) -> None:
    """Raise ValueError unless ``table`` is a well-formed events table."""
    if list(table.columns) != COLUMNS:
        raise ValueError(f"the columns must be exactly {COLUMNS}, got {list(table.columns)}")
    for column, dtype in DTYPES.items():
        if table[column].dtype != dtype:
            raise ValueError(f"{column} must have type {dtype}, got {table[column].dtype}")
        if column not in SIGNS and table[column].isna().any():
            raise ValueError(f"{column} has missing values")
    for column in SIGNS:
        if not table[column].dropna().isin([1, -1]).all():
            raise ValueError(f"{column} must be 1, -1 or missing")
    if table.duplicated(["ticker", "event_date"]).any():
        raise ValueError("two events share one ticker and event date")


def write_events(table: pd.DataFrame, path) -> None:
    validate(table)
    out = table.assign(event_date=table["event_date"].dt.strftime("%Y-%m-%d"),
                       **{column: table[column].dt.strftime(_TIME_FORMAT) for column in _TIMES})
    out.to_csv(path, index=False, lineterminator="\n")


def read_events(path) -> pd.DataFrame:
    text = {column: dtype for column, dtype in DTYPES.items() if dtype in ("str", "bool", "int64", "Int8")}
    # the default would read a ticker spelled "NA" as missing
    table = pd.read_csv(path, dtype=text | {c: "str" for c in ["event_date", *_TIMES]}, keep_default_na=False,
                        na_values={column: [""] for column in SIGNS})
    table["event_date"] = pd.to_datetime(table["event_date"], format="%Y-%m-%d").astype(DTYPES["event_date"])
    for column in _TIMES:
        table[column] = pd.to_datetime(table[column], format=_TIME_FORMAT, utc=True).astype(DTYPES[column])
    validate(table)
    return table


def filing_flags(table: pd.DataFrame, filings: pd.DataFrame, ciks: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """C2's 8-K flag: true when the company has an 8-K or 8-K/A whose trading day (dated like a
    post, so one accepted at or after 16:00 New York counts on the next) is the event date or one
    trading day either side. Empty, with ``k8_reason``, when it cannot be said. The CIK is the
    ticker's row whose span holds the event date (``sec.cik_on``)."""
    from stockwatch.sec import cik_on

    filings = filings.assign(day=event_dates(filings["accepted_utc"], calendar))
    pos = pd.Series(calendar.get_indexer(filings["day"]), index=filings.index).where(filings["day"].notna(), -1)
    filings = filings.assign(pos=pos)
    oldest = filings.groupby("cik")["accepted_utc"].min()
    oldest_day = event_dates(oldest, calendar)
    # a filing before the calendar's first day has no trading day (NaT), but it covers that first day
    before = oldest.dt.tz_convert(MARKET_TZ).dt.tz_localize(None) < calendar[0]
    oldest_pos = pd.Series(calendar.searchsorted(oldest_day.values), index=oldest.index).where(~before, -1)
    inside = filings[filings["pos"] >= 0]
    k8 = inside[inside["form"].isin(K8_FORMS)]
    # judged on the calendar's years only: 8-Ks from before it do not make a 6-K filer an 8-K one
    only_6k = set(inside.loc[inside["form"] == "6-K", "cik"]) - set(k8["cik"])
    at = calendar.get_indexer(table["event_date"])
    if (at < 0).any():
        raise ValueError("every event date must be a day of the calendar")
    rows = []
    for ticker, p, day in zip(table["ticker"], at, table["event_date"].dt.strftime("%Y-%m-%d")):
        cik = cik_on(ciks, ticker, day)
        row = {"cik": cik or "", "k8": pd.NA, "k8_reason": "", "k8_filings": ""}
        if cik is None:
            row["k8_reason"] = "no CIK"
        elif not cik:
            row["k8_reason"] = "no CIK row's span holds the date"
        elif cik in only_6k:
            row["k8_reason"] = "files 6-K, not 8-K"
        # the first trading day of the window must come after the oldest downloaded filing's day
        elif cik not in oldest_pos or p == 0 or oldest_pos[cik] >= p - 1:
            row["k8_reason"] = "filings do not cover the date"
        # a filing on the day after D is not in the files yet
        elif p + 1 >= len(calendar):
            row["k8_reason"] = "window runs past the calendar"
        else:
            near = k8[(k8["cik"] == cik) & k8["pos"].between(p - 1, p + 1)]
            row["k8"] = len(near) > 0
            row["k8_filings"] = " | ".join(near["form"] + " " + near["accession"])
        rows.append(row)
    out = pd.DataFrame(rows, columns=["cik", "k8", "k8_reason", "k8_filings"])
    out.insert(0, "event_date", table["event_date"].to_numpy())
    out.insert(0, "ticker", table["ticker"].to_numpy())
    return out.astype({"ticker": "str", "cik": "str", "k8": "boolean", "k8_reason": "str", "k8_filings": "str"})


def market_move(table: pd.DataFrame, returns: pd.DataFrame, market: str) -> pd.DataFrame:
    """C2's market flag: the market's return on the event date beyond two standard deviations
    (ddof=1) of its returns over the EST_WINDOW trading days ending the day before. Nothing after
    the event date is used, and the day's own return is not part of its yardstick."""
    rm = returns[market]
    sd = rm.rolling(EST_WINDOW).std().shift(1)
    z = (rm / sd).reindex(table["event_date"]).to_numpy()
    out = pd.DataFrame({"ticker": table["ticker"].to_numpy(), "event_date": table["event_date"].to_numpy(),
                        "market_z": z})
    known = out["market_z"].notna()
    out["market_move"] = (out["market_z"].abs() > 2).astype("boolean").where(known, pd.NA)
    out["market_reason"] = "" if known.all() else pd.Series(
        "", index=out.index).where(known, f"no {market} return on the date or fewer than {EST_WINDOW} days before it")
    return out.astype({"ticker": "str", "market_reason": "str"})[["ticker", "event_date", "market_move", "market_reason", "market_z"]]


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(argv: list) -> None:
    from stockwatch.calls import read_calls

    if len(argv) not in (2, 3):
        raise SystemExit("usage: python -m stockwatch.events <calls file> [<others' calls file>] <prices file>")
    calls_path, prices_path = Path(argv[0]), Path(argv[-1])
    others_path = Path(argv[1]) if len(argv) == 3 else None
    parts = [read_calls(calls_path).assign(sample="own")]
    if others_path:
        parts.append(read_calls(others_path).assign(sample="others"))
    calls = pd.concat(parts, ignore_index=True).astype({"sample": "str"})
    prices = pd.read_csv(prices_path, usecols=["date", "symbol"], dtype=str, keep_default_na=False)
    calendar = pd.DatetimeIndex(sorted(pd.to_datetime(prices.loc[prices["symbol"] == MARKET, "date"], format="%Y-%m-%d")))
    table, left = build_events(calls, calendar)
    table = table.assign(calls_sha256=_sha256(calls_path), prices_sha256=_sha256(prices_path),
                         others_sha256=_sha256(others_path) if others_path else "")
    STAGE2_DIR.mkdir(parents=True, exist_ok=True)
    write_events(table, STAGE2_DIR / "events.csv")
    out = left.assign(time_utc=left["time_utc"].dt.strftime(_TIME_FORMAT))
    out.to_csv(STAGE2_DIR / "events_left_out.csv", index=False, lineterminator="\n")
    print(f"{len(calls)} calls ({(calls['sample'] == 'own').sum()} own, {(calls['sample'] == 'others').sum()} others) "
          f"-> {len(table)} events; left out: {left['reason'].value_counts().to_dict()}")
    signed = table["direction"].map({1: "up", -1: "down"}).fillna("none").where(~table["is_mixed"], "mixed")
    print("by sample, topic, direction:", table.groupby(["sample", "topic", signed]).size().to_dict())
    print("by period:", table["period"].value_counts().to_dict())
    print(f"several topics {table['topics'].str.contains('|', regex=False).sum()}, earlier_post "
          f"{table['earlier_post'].sum()}, regular hours {table['regular_hours'].mean():.1%}")
    print("prior:", {f"prior_{d}": int(table[f"prior_{d}"].sum()) for d in PRIOR_DAYS})


if __name__ == "__main__":
    import sys

    main(sys.argv[1:])

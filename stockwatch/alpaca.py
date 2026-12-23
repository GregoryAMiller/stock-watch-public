"""Daily prices from Alpaca (task P2): one download of every call ticker plus SPY.

``python -m stockwatch.alpaca <D> <candidate file> [<candidate file> ...]`` downloads daily bars
from 2016-01-04 to D (the last complete trading day before the download, chosen by whoever runs
it, so a second run on any day makes no request), writes ``data/stage2/prices_daily_<D>.csv`` in
the long ``date, symbol, adj_close`` form ``prices.load_returns`` reads, and writes the missing
and overlap checks. It prints counts and shares, never a return. How to call Alpaca is in
docs/apis.md, section 1; the steps and checks in docs/runbooks/stage2_daily.md, P2.
"""
import json
import re
import time
from pathlib import Path
from typing import NamedTuple
from urllib.parse import urlencode

import pandas as pd

from stockwatch.download import fetch
from stockwatch.event_study import EST_GAP, EST_WINDOW
from stockwatch.score import HORIZONS
from stockwatch.timing import MARKET_TZ, event_dates

BARS_URL = "https://data.alpaca.markets/v2/stocks/bars"
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "alpaca" / "bars_1Day"
STAGE2_DIR = ROOT / "data" / "stage2"
ASSIGNMENT_PRICES = ROOT / "Assignment_3" / "datasets" / "historical_prices.csv"
START = "2016-01-04"            # Alpaca's first daily bar
MARKET = "SPY"
MARKET_SYMBOLS = {"SPY", "^sp500"}
PAUSE = 0.3                     # seconds before each request: Alpaca's free plan allows 200 a minute
# The bars a call's measures need: the estimation window ends EST_GAP + 1 days before the event
# date and a return needs the bar before it; the longest horizon runs past it.
MIN_HISTORY = EST_WINDOW + EST_GAP + 1      # 141
LONGEST = max(HORIZONS)                     # 63
OVERLAP_FROM, OVERLAP_TO = "2016-01-05", "2020-06-30"
REASONS = ("symbol_not_served", "before_first_bar", "after_last_bar", "no_bar_on_event_date", "short_history",
           "gap_in_window", "ok")
_NAME = re.compile(r"(?P<symbol>[A-Z.]+)_asof-(?P<asof>\d{4}-\d{2}-\d{2})_")


class CompanyChange(NamedTuple):
    """One symbol that two companies traded under in the study (docs/data_contracts.md, S1)."""
    ticker: str
    first_day: str      # the later company's first day under the symbol; left out of the long file
    asof_before: str    # a day inside the earlier company's span
    asof_after: str     # a day inside the later company's span
    source: str         # where the date comes from


# Each change is confirmed from facts that are not returns (SEC filings, the missing report).
# The study's price file applies them; the S&P 500 model does not, since sp500_companies.csv
# cuts its own series (FOXA_2019 to 2019-03-18, FOXA from 2019-03-19).
COMPANY_CHANGES: tuple = (
    CompanyChange("FOXA", "2019-03-19", "2016-12-04", "2019-03-19",
                  "Fox Corp 8-K 0001193125-19-079678: 21CF distributed Fox Corp at 7:25 a.m. on 2019-03-19, "
                  "regular-way trading of Fox Corp from that day"),
)


def _stamp(day: str) -> str:
    """A UTC midnight as it goes into a file name: no colon, which Windows refuses."""
    return pd.Timestamp(day).strftime("%Y%m%dT0000Z")


def _check_bars(body: bytes) -> None:
    """Raise unless ``body`` is a bars answer: an error page is never saved as data."""
    answer = json.loads(body)
    if not (isinstance(answer, dict) and "bars" in answer and "next_page_token" in answer
            and isinstance(answer["bars"], (dict, type(None)))):
        raise ValueError(f"not a bars answer: {body[:200]!r}")


def requests_for(candidates: list, last_day: str) -> list:
    """(symbol, asof) for each request: SPY first, then every ticker as of its first call's New
    York day, so a renamed company comes back whole under the symbol asked for (docs/apis.md 1.5).
    A ticker in ``COMPANY_CHANGES`` gets one request per company."""
    calls = pd.concat([table[["ticker", "time_utc"]] for table in candidates])
    first = calls["time_utc"].dt.tz_convert(MARKET_TZ).dt.strftime("%Y-%m-%d").groupby(calls["ticker"]).min()
    changes = {change.ticker: change for change in COMPANY_CHANGES}
    requests = [(MARKET, last_day)]
    for ticker, asof in first.sort_index().items():
        if ticker in changes:
            requests += [(ticker, changes[ticker].asof_before), (ticker, changes[ticker].asof_after)]
        else:
            requests.append((ticker, asof))
    return requests


def download_daily(requests: list, last_day: str, folder: Path, headers: dict, *, sleep=time.sleep) -> list:
    """Daily bars for each (symbol, asof) from ``START`` through ``last_day``, one file per page,
    saved as received. An existing file is read instead, so a second run makes no request."""
    start = f"{START}T00:00:00Z"
    # end is inclusive: the next day's midnight UTC is after last_day's stamp and before the next day's
    end_day = (pd.Timestamp(last_day) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    paths = []
    for symbol, asof in requests:
        params = {"symbols": symbol, "timeframe": "1Day", "start": start, "end": f"{end_day}T00:00:00Z",
                  "limit": 10000, "adjustment": "all", "feed": "sip", "asof": asof}
        number = 1
        while True:
            path = folder / f"{symbol}_asof-{asof}_{_stamp(START)}_{_stamp(end_day)}_p{number:02d}.json"
            body = fetch(f"{BARS_URL}?{urlencode(params)}", path, headers, _check_bars, pause=PAUSE, sleep=sleep)
            paths.append(path)
            token = json.loads(body)["next_page_token"]
            if not token:
                break
            params["page_token"] = token
            number += 1
    return paths


def download_checked(requests: list, last_day: str, folder: Path, headers: dict, *, sleep=time.sleep) -> list:
    """``download_daily``, but SPY (the first request) is downloaded and checked first: a wrong D
    would otherwise leave every symbol's files under a wrong name in data/raw/, for good."""
    first = download_daily(requests[:1], last_day, folder, headers, sleep=sleep)
    check_market(daily_prices(first), last_day)
    return first + download_daily(requests[1:], last_day, folder, headers, sleep=sleep)


def symbol_requests(asofs: dict, last_day: str) -> list:
    """(symbol, asof) for a plain list of symbols, each as of the day given: SPY first, as of D."""
    return [(MARKET, last_day)] + sorted((symbol, asof) for symbol, asof in asofs.items() if symbol != MARKET)


def bar_dates(t: pd.Series) -> pd.Series:
    """The New York day of each daily bar's ``t``, as ``YYYY-MM-DD``.

    Raises unless every bar is stamped at midnight New York: taking the UTC day instead would
    move every return by a day if the provider's convention changed (docs/apis.md 1.3).
    """
    new_york = pd.to_datetime(t, utc=True).dt.tz_convert(MARKET_TZ)
    if not (new_york == new_york.dt.normalize()).all():
        raise ValueError("a daily bar is not stamped at midnight New York; Alpaca's format has changed")
    return new_york.dt.strftime("%Y-%m-%d")


def daily_prices(paths: list, full: bool = False, changes: tuple = ()) -> pd.DataFrame:
    """The long table ``date, symbol, adj_close`` from one run's files, sorted by symbol then date;
    with ``full``, ``adj_open`` and ``volume`` too (the S&P 500 model's file, task Q2).

    ``adj_close`` is the bar's close, already adjusted (``adjustment=all``). For a ticker in
    ``changes`` (the study passes ``COMPANY_CHANGES``) each company's bars cover its own span and the
    change day is left out, so no return runs across the change. Two bars for one symbol and day
    raise: one symbol's series must come from one download.
    """
    changes = {change.ticker: change for change in changes}
    columns = {"date": "str", "symbol": "str", **({"adj_open": "float64"} if full else {}), "adj_close": "float64",
               **({"volume": "int64"} if full else {})}
    parts = [pd.DataFrame({column: pd.Series(dtype=dtype) for column, dtype in columns.items()})]
    for path in paths:
        name = _NAME.match(Path(path).name)
        if name is None:
            raise ValueError(f"{path} is not named as download_daily names a file")
        symbol, asof = name["symbol"], name["asof"]
        bars = json.loads(Path(path).read_bytes())["bars"] or {}
        if set(bars) - {symbol}:
            raise ValueError(f"{path} holds bars for {sorted(set(bars) - {symbol})}, not only {symbol}")
        rows = pd.DataFrame(bars.get(symbol) or [], columns=["t", "o", "c", "v"])
        table = pd.DataFrame({"date": bar_dates(rows["t"]).astype("str"), "symbol": symbol,
                              "adj_open": rows["o"].astype("float64"), "adj_close": rows["c"].astype("float64"),
                              "volume": rows["v"].astype("int64")})[list(columns)]
        if symbol in changes:
            change = changes[symbol]
            # dates as YYYY-MM-DD compare correctly as text
            table = table[table["date"] < change.first_day] if asof < change.first_day else table[table["date"] > change.first_day]
        parts.append(table)
    prices = pd.concat(parts, ignore_index=True)
    if prices.duplicated(["date", "symbol"]).any():
        raise ValueError("two bars for one symbol and day: one symbol's series must come from one download")
    return prices.sort_values(["symbol", "date"], ignore_index=True)


def write_prices(prices: pd.DataFrame, path: Path) -> None:
    prices.to_csv(path, index=False, lineterminator="\n")


def check_market(prices: pd.DataFrame, last_day: str) -> None:
    """Raise unless SPY runs from ``START`` to ``last_day``: a wrong ``end`` or a holiday as D shows here."""
    spy = prices.loc[prices["symbol"] == MARKET, "date"]
    if spy.empty or spy.min() != START or spy.max() != last_day:
        got = "no bars" if spy.empty else f"{spy.min()} to {spy.max()}"
        raise ValueError(f"{MARKET} must run from {START} to {last_day}, got {got}")


def _reason(day, bars: pd.DatetimeIndex, calendar: pd.DatetimeIndex, time_utc) -> str:
    if len(bars) == 0:
        return "symbol_not_served"
    if pd.isna(day):
        return "before_first_bar" if time_utc.tz_convert(MARKET_TZ).tz_localize(None) < calendar[0] else "after_last_bar"
    if day < bars[0]:
        return "before_first_bar"
    if day > bars[-1]:
        return "after_last_bar"
    at = calendar.get_loc(day)
    # the event day's return needs its bar and the one before
    if day not in bars or at == 0 or calendar[at - 1] not in bars:
        return "no_bar_on_event_date"
    if (bars < day).sum() < MIN_HISTORY:
        return "short_history"
    # bars from MIN_HISTORY days before the event date to LONGEST - 1 after; a window that runs
    # past the calendar's last day (D) cannot be measured whole either
    if at + LONGEST > len(calendar) or not calendar[at - MIN_HISTORY:at + LONGEST].isin(bars).all():
        return "gap_in_window"
    return "ok"


def missing(calls: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    """For each call, its event date on SPY's days and whether its ticker's bars cover what its
    measures need, as one of ``REASONS``. Facts about which days a symbol traded, never a return."""
    dates = pd.to_datetime(prices["date"], format="%Y-%m-%d")
    calendar = pd.DatetimeIndex(dates[prices["symbol"] == MARKET].sort_values().unique())
    bars = {symbol: pd.DatetimeIndex(days.sort_values().unique()) for symbol, days in dates.groupby(prices["symbol"])}
    event = event_dates(calls["time_utc"], calendar)
    empty = pd.DatetimeIndex([])
    out = calls[["source", "source_id", "ticker", "time_utc"]].reset_index(drop=True)
    out["event_date"] = pd.to_datetime(event.to_numpy())
    out["reason"] = [_reason(day, bars.get(ticker, empty), calendar, time)
                     for day, ticker, time in zip(out["event_date"], out["ticker"], out["time_utc"])]
    out["first_bar"] = pd.to_datetime([bars[t][0] if t in bars else pd.NaT for t in out["ticker"]])
    out["last_bar"] = pd.to_datetime([bars[t][-1] if t in bars else pd.NaT for t in out["ticker"]])
    return out


def overlap(new: pd.DataFrame, old: pd.DataFrame) -> pd.DataFrame:
    """Per stock in both returns tables (market symbols left out): the days from 2016-01-05 to
    2020-06-30 where both have a return, how many agree within 0.001, and the share."""
    days = new.index.intersection(old.index)
    days = days[(days >= OVERLAP_FROM) & (days <= OVERLAP_TO)]
    rows = []
    for symbol in sorted(set(new.columns) & set(old.columns) - MARKET_SYMBOLS):
        both = pd.DataFrame({"new": new.loc[days, symbol], "old": old.loc[days, symbol]}).dropna()
        agree = int(((both["new"] - both["old"]).abs() <= 0.001).sum())
        rows.append({"symbol": symbol, "n_days": len(both), "n_agree": agree,
                     "share": agree / len(both) if len(both) else float("nan")})
    return pd.DataFrame(rows, columns=["symbol", "n_days", "n_agree", "share"])


def _write_missing(table: pd.DataFrame, path: Path) -> None:
    out = table.copy()
    out["time_utc"] = out["time_utc"].dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    for column in ("event_date", "first_bar", "last_bar"):
        out[column] = out[column].dt.strftime("%Y-%m-%d").fillna("")
    out.to_csv(path, index=False, lineterminator="\n")


def main(argv: list) -> None:
    from stockwatch import aliases, calls
    from stockwatch.env import read_key
    from stockwatch.prices import load_returns

    if len(argv) < 2:
        raise SystemExit("usage: python -m stockwatch.alpaca <D: last complete trading day, YYYY-MM-DD> "
                         "<candidate or calls file> [...]")
    last_day = pd.Timestamp(argv[0]).strftime("%Y-%m-%d")
    today = pd.Timestamp.now(tz=MARKET_TZ).strftime("%Y-%m-%d")
    if last_day >= today:
        raise SystemExit(f"D must be before today in New York ({today}), so its bar is final")
    inputs = [Path(arg) for arg in argv[1:]]
    # a candidate file carries A2's extra columns; a calls file does not
    tables = [calls.read_calls(path, extra=aliases.EXTRA if len(pd.read_csv(path, nrows=0).columns) > len(calls.COLUMNS) else ())
              for path in inputs]
    headers = {"APCA-API-KEY-ID": read_key("ALPACA_KEY_ID"), "APCA-API-SECRET-KEY": read_key("ALPACA_SECRET_KEY"),
               "User-Agent": "python-urllib"}
    requests = requests_for(tables, last_day)
    paths = download_checked(requests, last_day, RAW_DIR, headers)
    print(f"{len(requests)} requests, {len(paths)} files in {RAW_DIR}")
    prices = daily_prices(paths, changes=COMPANY_CHANGES)
    check_market(prices, last_day)
    STAGE2_DIR.mkdir(parents=True, exist_ok=True)
    prices_path = STAGE2_DIR / f"prices_daily_{last_day}.csv"
    write_prices(prices, prices_path)
    spy_days = set(prices.loc[prices["symbol"] == MARKET, "date"])
    print(f"{len(prices)} rows, {prices['symbol'].nunique()} symbols -> {prices_path}; {MARKET} {len(spy_days)} days; "
          f"{(~prices['date'].isin(spy_days)).sum()} rows on days {MARKET} did not trade")
    for path, table in zip(inputs, tables):
        report = missing(table, prices)
        _write_missing(report, STAGE2_DIR / f"p2_missing_{last_day}_{path.stem}.csv")
        for reason, group in report.groupby("reason"):
            print(f"{path.stem} {reason}: {len(group)} calls, tickers {sorted(group['ticker'].unique())}")
    if ASSIGNMENT_PRICES.exists():
        shares = overlap(load_returns(prices_path, MARKET), load_returns(ASSIGNMENT_PRICES, "^sp500"))
        shares.to_csv(STAGE2_DIR / f"p2_overlap_{last_day}.csv", index=False, lineterminator="\n")
        pooled = shares["n_agree"].sum() / shares["n_days"].sum()
        low = shares[shares["share"] < 0.99]
        print(f"overlap: {len(shares)} stocks, {shares['n_days'].sum()} stock-days, pooled share {pooled:.4f}; "
              f"under 0.99: {dict(zip(low['symbol'], low['share'].round(4)))}")


if __name__ == "__main__":
    import sys

    main(sys.argv[1:])

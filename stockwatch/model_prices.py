"""Daily prices for the S&P 500 model (task Q2): every member since 2016-01-04, plus SPY.

``python -m stockwatch.model_prices <D>`` checks that stockwatch/sp500_companies.csv puts every
member-day (stockwatch/sp500.py's lists, corrected) on one company, downloads each company's series
request from Alpaca into data/raw/alpaca/bars_1Day/ beside P2's files (a saved file is read, not
fetched again), and writes into data/model/:

- ``prices_daily_<D>.csv``: date, company, ticker, adj_open, adj_close, volume; SPY as company SPY;
- ``q2_ended_early_<D>.csv``: companies whose bars end before D while members, with the last close;
- ``q2_jumps_<D>.csv``: (company, ticker, date) where the close more than doubles or halves, before
  the locked period only;
- ``q2_ratio_steps_<D>.csv``: where an older ticker's request and its company's series step apart.

It prints counts and shares, never a return.
"""
from pathlib import Path

import pandas as pd

from stockwatch import alpaca, sp500

START = alpaca.START
MODEL_DIR = sp500.MODEL_DIR


def spans(history: pd.DataFrame, start: str, last_day: str) -> pd.DataFrame:
    """One row per membership span from ``start`` to ``last_day``: ticker, from, to (the day before
    the list that drops it). A ticker that leaves and rejoins has two rows, since the symbol may
    belong to another company the second time (DD, DOW, SNDK)."""
    begin, end = pd.Timestamp(start), pd.Timestamp(last_day)
    at = history["date"].searchsorted(begin, side="right") - 1
    if at < 0:
        raise ValueError(f"{start} is before the history's first date")
    rows, open_ = [], {}
    for i in range(at, len(history)):
        day = max(history["date"].iloc[i], begin)
        if day > end:
            break
        now = history["tickers"].iloc[i]
        for ticker in set(open_) - now:
            rows.append((ticker, open_.pop(ticker), day - pd.Timedelta(days=1)))
        for ticker in now - set(open_):
            open_[ticker] = day
    rows += [(ticker, since, end) for ticker, since in open_.items()]
    return pd.DataFrame(rows, columns=["ticker", "from", "to"]).sort_values(["ticker", "from"], ignore_index=True)


COMPANIES_PATH = Path(__file__).resolve().parent / "sp500_companies.csv"
COMPANY_COLUMNS = ["company", "ticker", "from", "to", "series", "asof", "series_from", "series_to", "note"]
OUT_COLUMNS = ["date", "company", "ticker", "adj_open", "adj_close", "volume"]


def load_companies(path=None) -> pd.DataFrame:
    """The tracked table that maps each ticker span to a company key that stays the same across a
    rename. One row per company has ``series`` true: its Alpaca request (ticker, asof) gives the
    company's bars, cut to series_from..series_to where Alpaca joins two companies under one symbol.
    A company with no series row has no usable bars (stockwatch/sp500_unsettled.csv says why)."""
    table = pd.read_csv(path or COMPANIES_PATH, dtype=str, keep_default_na=False)
    if list(table.columns) != COMPANY_COLUMNS:
        raise ValueError(f"the company table must have the columns {COMPANY_COLUMNS}")
    if not table["series"].isin(["true", "false"]).all():
        raise ValueError("series is true or false")
    table["series"] = table["series"] == "true"
    for column in ("from", "to"):
        table[column] = pd.to_datetime(table[column], format="%Y-%m-%d")
    for column in ("series_from", "series_to"):
        table[column] = pd.to_datetime(table[column].replace("", None), format="%Y-%m-%d")
    return table


def check_companies(table: pd.DataFrame, spans: pd.DataFrame) -> None:
    """Raise unless every member-day of every span is on exactly one row of the table, each row
    inside a span, and each company has at most one series row, which names its asof."""
    if table.groupby("company")["series"].sum().max() > 1:
        raise ValueError("a company has two series rows")
    if ((table["asof"] != "") != table["series"]).any():
        raise ValueError("a series row names its asof, and only a series row does")
    for ticker, rows in table.sort_values("from").groupby("ticker"):
        if (rows["from"].iloc[1:].values <= rows["to"].iloc[:-1].values).any():
            raise ValueError(f"{ticker}: a day is on the table twice")
        mine = spans[spans["ticker"] == ticker]
        for row in rows.itertuples():
            if not ((mine["from"] <= row[3]) & (mine["to"] >= row[4])).any():
                raise ValueError(f"{ticker}: a row {row[3]:%Y-%m-%d}..{row[4]:%Y-%m-%d} is not inside a membership span")
    for span in spans.itertuples():
        rows = table[(table["ticker"] == span.ticker) & (table["to"] >= span[2]) & (table["from"] <= span.to)]
        rows = rows.sort_values("from")
        ends = [span[2] - pd.Timedelta(days=1)] + list(rows["to"])
        starts = list(rows["from"]) + [span.to + pd.Timedelta(days=1)]
        if any(s != e + pd.Timedelta(days=1) for s, e in zip(starts, ends)):
            raise ValueError(f"{span.ticker}: its membership {span[2]:%Y-%m-%d}..{span.to:%Y-%m-%d} is not covered day by day")


def series_requests(table: pd.DataFrame) -> list:
    """(ticker, asof) of every series row, sorted."""
    return sorted(table.loc[table["series"], ["ticker", "asof"]].itertuples(index=False, name=None))


def build(table: pd.DataFrame, paths: list) -> pd.DataFrame:
    """The model's long file: each company's bars from its series request, cut to its dates, with the
    ticker of the row whose span holds the day (else the series row's). A zero-volume bar is a filler
    Alpaca puts on a day nothing traded, not a price, and is left out."""
    files = {}
    for path in paths:
        name = alpaca._NAME.match(Path(path).name)
        files.setdefault((name["symbol"], name["asof"]), []).append(path)
    return assemble(table, lambda row: alpaca.daily_prices(files[(row.ticker, row.asof)], full=True))


def assemble(table: pd.DataFrame, bars_of) -> pd.DataFrame:
    """``build``'s long file from ``bars_of(row)``, each series row's bars as ``alpaca.daily_prices``
    gives them with ``full``."""
    parts = []
    for row in table[table["series"]].itertuples(index=False):
        bars = bars_of(row)
        days = pd.to_datetime(bars["date"])
        keep = (bars["volume"] > 0) & days.ge(row.series_from if pd.notna(row.series_from) else days.min()) \
            & days.le(row.series_to if pd.notna(row.series_to) else days.max())
        bars, days = bars[keep], days[keep]
        ticker = pd.Series(row.ticker, index=bars.index)
        for span in table[table["company"] == row.company].itertuples(index=False):
            ticker[(days >= span[2]) & (days <= span.to)] = span.ticker
        parts.append(bars.assign(company=row.company, ticker=ticker))
    out = pd.concat(parts, ignore_index=True)[OUT_COLUMNS]
    if out.duplicated(["date", "company"]).any():
        raise ValueError("two bars for one company and day")
    return out.sort_values(["date", "company"], ignore_index=True)


def company_days(table: pd.DataFrame, history: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """One row per member-day over ``calendar``: date, ticker, company."""
    at = history["date"].searchsorted(calendar, side="right") - 1
    if (at < 0).any():
        raise ValueError("the calendar starts before the history")
    days = pd.DataFrame([(day, ticker) for day, i in zip(calendar, at) for ticker in history["tickers"].iloc[i]],
                        columns=["date", "ticker"])
    days["company"] = ""
    for row in table.itertuples(index=False):
        days.loc[(days["ticker"] == row.ticker) & (days["date"] >= row[2]) & (days["date"] <= row.to), "company"] = row.company
    if (days["company"] == "").any():
        raise ValueError("a member-day is on no row of the company table")
    return days


def coverage(prices: pd.DataFrame, days: pd.DataFrame) -> dict:
    """How many member-days have a bar of their company, per company and in all."""
    have = prices[["date", "company"]].assign(date=pd.to_datetime(prices["date"]), bar=True)
    days = days.merge(have, on=["date", "company"], how="left")
    days["bar"] = days["bar"].fillna(False).astype(bool)
    by_company = days.groupby("company")["bar"].mean()
    return {"member_days": len(days), "with_price": int(days["bar"].sum()), "by_company": by_company,
            "not_served": sorted(by_company[by_company == 0].index)}


LOCKED_FROM = "2025-01-21"     # the model's locked period: nothing about its prices is inspected
NEAR_END = pd.Timedelta(days=10)


def jumps(prices: pd.DataFrame, before: str) -> pd.DataFrame:
    """(company, ticker, date) where adj_close more than doubles or falls by more than half from the
    company's previous bar, on dates before ``before``. Dates only: where a merger ratio may have
    been applied as a split, for checking against known events."""
    early = prices[prices["date"] < before].sort_values(["company", "date"])
    step = early["adj_close"] / early.groupby("company")["adj_close"].shift(1)
    return early.loc[(step > 2) | (step < 0.5), ["company", "ticker", "date"]].reset_index(drop=True)


def ended_early(prices: pd.DataFrame, days: pd.DataFrame, last_day: str, locked_from: str) -> pd.DataFrame:
    """Each company whose last bar is before ``last_day`` while it was a member at that bar or within
    NEAR_END of it: company, ticker, last bar's date and close, last member day. A close on or after
    ``locked_from`` is left blank: the locked period's prices are not read."""
    last = prices.sort_values("date").groupby("company").tail(1).set_index("company").sort_index()
    member_end = days.groupby("company")["date"].max()
    rows = []
    for company, row in last[last["date"] < last_day].iterrows():
        end = member_end.get(company)
        if end is not None and end >= pd.Timestamp(row["date"]) - NEAR_END:
            close = row["adj_close"] if row["date"] < locked_from else None
            rows.append([company, row["ticker"], row["date"], close, end.strftime("%Y-%m-%d")])
    return pd.DataFrame(rows, columns=["company", "ticker", "last_date", "last_close", "last_member_day"])


def ratio_steps(table: pd.DataFrame, paths: list, before: str) -> pd.DataFrame:
    """For each older ticker's request merged into a company, the days before ``before`` on which the
    ratio of its closes to the series request's moves by more than 0.1%: adjustment dates if the two are one
    company. Counts and dates, no values."""
    files = {}
    for path in paths:
        name = alpaca._NAME.match(Path(path).name)
        files.setdefault((name["symbol"], name["asof"]), []).append(path)
    series = table[table["series"]].set_index("company")
    rows = []
    for row in table[~table["series"]].itertuples(index=False):
        own = (row.ticker, row.to.strftime("%Y-%m-%d"))
        if row.company not in series.index or own not in files:
            continue
        main_row = series.loc[row.company]
        a = alpaca.daily_prices(files[own]).set_index("date")["adj_close"]
        b = alpaca.daily_prices(files[(main_row["ticker"], main_row["asof"])]).set_index("date")["adj_close"]
        common = a.index.intersection(b.index)
        common = common[common < before]
        ratio = a[common] / b[common]
        moved = ratio.index[(ratio / ratio.shift(1) - 1).abs() > 1e-3]
        rows.append([row.company, row.ticker, len(common), len(moved), " ".join(moved[:20])])
    return pd.DataFrame(rows, columns=["company", "ticker", "common_days", "steps", "step_dates"])


def main(argv: list) -> None:
    from stockwatch.env import read_key

    if len(argv) != 1:
        raise SystemExit("usage: python -m stockwatch.model_prices <D: last complete trading day, YYYY-MM-DD>")
    last_day = pd.Timestamp(argv[0]).strftime("%Y-%m-%d")
    today = pd.Timestamp.now(tz=alpaca.MARKET_TZ).strftime("%Y-%m-%d")
    if last_day >= today:
        raise SystemExit(f"D must be before today in New York ({today}), so its bar is final")
    history = sp500.membership(today)
    table = load_companies()
    # shortcut: the company table's open rows end on 2026-12-18, so only that D passes the check;
    # a later D needs those rows' ``to`` and series ``asof`` moved to it (Q7 does this)
    check_companies(table, spans(history, START, last_day))
    requests = [(alpaca.MARKET, last_day)] + [r for r in series_requests(table) if r[0] != alpaca.MARKET]
    headers = {"APCA-API-KEY-ID": read_key("ALPACA_KEY_ID"), "APCA-API-SECRET-KEY": read_key("ALPACA_SECRET_KEY"),
               "User-Agent": "python-urllib"}
    paths = alpaca.download_checked(requests, last_day, alpaca.RAW_DIR, headers)
    print(f"{len(requests)} requests, {len(paths)} files, {sum(Path(p).stat().st_size for p in paths)} bytes")
    market = alpaca.daily_prices(paths[:1], full=True)
    alpaca.check_market(market, last_day)
    prices = pd.concat([build(table, paths[1:]),
                        market.assign(company=alpaca.MARKET, ticker=alpaca.MARKET)[OUT_COLUMNS]], ignore_index=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    out = MODEL_DIR / f"prices_daily_{last_day}.csv"
    prices.sort_values(["date", "company"]).to_csv(out, index=False, lineterminator="\n")
    calendar = pd.DatetimeIndex(sorted(pd.to_datetime(market["date"])))
    days = company_days(table, history, calendar)
    report = coverage(prices, days)
    print(f"{len(prices)} rows, {prices['company'].nunique()} companies -> {out}")
    print(f"member-days with a bar of their company: {report['with_price']} of {report['member_days']} "
          f"({report['with_price'] / report['member_days']:.2%})")
    print(f"no bars ({len(report['not_served'])}): {report['not_served']}")
    low = report["by_company"][(report["by_company"] > 0) & (report["by_company"] < 0.99)]
    print(f"bars on under 99% of member-days ({len(low)}): {low.round(3).to_dict()}")
    ended = ended_early(prices, days, last_day, LOCKED_FROM)
    ended.to_csv(MODEL_DIR / f"q2_ended_early_{last_day}.csv", index=False, lineterminator="\n")
    found = jumps(prices, LOCKED_FROM)
    found.to_csv(MODEL_DIR / f"q2_jumps_{last_day}.csv", index=False, lineterminator="\n")
    saved = sorted(alpaca.RAW_DIR.glob(f"*_{alpaca._stamp(START)}_{alpaca._stamp((pd.Timestamp(last_day) + pd.Timedelta(days=1)).strftime('%Y-%m-%d'))}_p*.json"))
    steps = ratio_steps(table, saved, LOCKED_FROM)
    steps.to_csv(MODEL_DIR / f"q2_ratio_steps_{last_day}.csv", index=False, lineterminator="\n")
    print(f"ended early: {len(ended)} companies; jumps before {LOCKED_FROM}: {len(found)} in {found['company'].nunique()} "
          f"companies; older requests compared: {len(steps)}, with steps: {int((steps['steps'] > 0).sum())}")


if __name__ == "__main__":
    import sys

    main(sys.argv[1:])

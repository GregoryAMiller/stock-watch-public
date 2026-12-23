"""Inputs made from items (stockwatch/items.py): how many were published about a company lately.

The timing rule is in docs/runbooks/stage6_model_table.md, "The decision day of an item": an
item belongs to the first trading day whose decision, made after the close, may use it.
"""
import numpy as np
import pandas as pd

from stockwatch import timing

WINDOWS = (1, 5, 21)


def decision_days(items: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.Series:
    """The first trading day whose decision may use each item; missing when the calendar cannot say.

    An item collected live also waits until it was first seen: the later of the two days, and
    no day at all when either is outside the calendar.
    """
    day = timing.event_dates(items["published_utc"], calendar)
    seen = items["first_seen_utc"].notna()
    if seen.any():
        held = timing.event_dates(items.loc[seen, "first_seen_utc"], calendar)
        day = day.copy()
        # a comparison with a missing day is false, so a missing first-seen day carries over by itself
        day[seen] = day[seen].where(day[seen] >= held, held).where(day[seen].notna())
    return day


def item_companies(items: pd.DataFrame, companies: pd.DataFrame) -> pd.Series:
    """The company key (stockwatch/sp500_companies.csv) of each item whose ``symbol`` is a ticker.

    A ticker that only ever named one company gives that company on any date, because archives
    carry a later ticker back in time. A ticker used by two companies gives the one trading
    under it on the item's New York day, and nothing outside both spans.
    """
    owners = companies.groupby("ticker")["company"].unique()
    result = items["symbol"].map(owners[owners.str.len() == 1].str[0])
    day = items["published_utc"].dt.tz_convert(timing.MARKET_TZ).dt.tz_localize(None).dt.normalize()
    shared = companies[companies["ticker"].isin(owners[owners.str.len() > 1].index)]
    for ticker, start, end, company in zip(shared["ticker"], shared["from"], shared["to"], shared["company"]):
        result[(items["symbol"] == ticker) & (day >= start) & (day <= end)] = company
    return result


def covered_days(like: pd.DataFrame, spans: pd.DataFrame) -> pd.DataFrame:
    """True where a source holds everything a decision of that day may use about the company.

    ``spans`` has ``company``, ``from`` and ``to``: calendar days in New York, ends included,
    over which the source is complete for the company; several rows for one company add up.
    A decision reads the items since the close of the trading day before, so a day counts when
    that day before is on or after ``from`` and the day itself is on or before ``to``.
    """
    before = pd.Series(like.index, index=like.index).shift(1).to_numpy()
    out = pd.DataFrame(False, index=like.index, columns=like.columns)
    for company, start, end in zip(spans["company"], spans["from"], spans["to"]):
        if company in out.columns:
            out.loc[(before >= np.datetime64(start)) & (like.index <= end), company] = True
    return out


def item_counts(items: pd.DataFrame, company: pd.Series, like: pd.DataFrame, name: str,
                covered: pd.DataFrame, windows=WINDOWS) -> dict:
    """``n_<name>_<w>``: the items about each company whose decision day is in the last w trading days.

    ``company`` gives each row's column of ``like``; a row with none, or outside ``like``, is
    left out. An item counts once per company and day. ``covered`` (``covered_days``) says
    where the source is complete: a count is 0 on a day with no item, and missing when its
    window leaves the covered days, so a model cannot learn from where a source happens to
    start or stop.
    """
    if not (covered.index.equals(like.index) and covered.columns.equals(like.columns)):
        raise ValueError("covered must have the days and companies of like, in the same order")
    table = pd.DataFrame({"day": decision_days(items, like.index), "company": company, "item": items["item_id"]})
    table = table.dropna().drop_duplicates()
    table = table[table["company"].isin(like.columns)]
    daily = (table.groupby(["day", "company"]).size().unstack(fill_value=0)
             .reindex(index=like.index, columns=like.columns, fill_value=0).astype(float)).where(covered)
    return {f"n_{name}_{w}": daily.rolling(w, min_periods=w).sum() for w in windows}


def reactions(count_1: pd.DataFrame, ret_1: pd.DataFrame, members: pd.DataFrame, name: str, windows=(5, 21, 63)) -> dict:
    """``react_<name>_<w>``: how the stock moved on its item days of the last w trading days.

    On an item's decision day the last daily return (close to close) holds the market's first
    answer to it, whether the item came before the open or after the previous close. Each such
    day's return, less the average over that day's members, is added up over the window: 0
    with no item day in it, missing where ``count_1`` (``n_<name>_1``) is missing in it. An
    item day with no return counts as 0.
    """
    excess = ret_1.sub(ret_1.where(members).mean(axis=1), axis=0).fillna(0.0)
    moved = excess.where(count_1 > 0, 0.0).where(count_1.notna())
    return {f"react_{name}_{w}": moved.rolling(w, min_periods=w).sum() for w in windows}

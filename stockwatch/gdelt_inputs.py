"""Model inputs from the GDELT day files (stockwatch/gdelt_gkg.py): how much news about a company, and its tone.

An article counts for decision day t when GDELT saw it (``seen_utc``) after 16:00 New York on the
trading day before t and before 16:00 on t: iteminputs' rule, through its own functions. Only
``seen_utc`` is used, never ``pub_utc``, which is often a site's local time labelled UTC.

Three weights of row, each giving the same four inputs:

- ``all``: every row;
- ``news``: rows whose matching names are not only platforms (``platform`` false);
- ``about``: news rows that name the company at least twice or in the URL.

Inputs per weight w, for each company and decision day:

- ``count_<w>_1``: articles that day;
- ``surprise_<w>``: log1p of the mean daily count over the last 5 days, less log1p of the mean
  daily count over the 63 days before those;
- ``tone_<w>_5``: mean tone of the last 5 days' articles, missing when there are none;
- ``tone_change_<w>``: ``tone_<w>_5`` less the mean tone of the 63 days before them.

A day counts as covered only when every UTC day its articles can come from has a complete day file
(a ``<day>.tables`` note beside it, which gdelt_gkg writes only once all the day's files are read;
read_days counts the day only if it was joined from at least MIN_FILES files) and the company was a
member then (``covered``). Elsewhere every input
is missing, never zero; a covered day with no article is a true zero.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from stockwatch import gdelt_gkg, iteminputs

WEIGHTS = ("all", "news", "about")
RECENT, BEFORE = 5, 63
# shortcut: a UTC day joined from fewer files than this (GDELT's own gaps; a whole day is 96) is not
# covered, so an outage reads as missing, not as few articles; tune it if many days fall just short
MIN_FILES = 90


def read_days(out_dir: Path = gdelt_gkg.OUT_DIR) -> tuple:
    """(rows, complete UTC days): the rows of every day file with its note, typed, and the days joined
    from at least MIN_FILES files. Day files from more than one match version (tables hash) are
    refused: a run with new tables is still under way, or old days were never read again."""
    notes = {p.stem: p.read_text(encoding="utf-8").splitlines() for p in out_dir.glob("*.tables")
             if (out_dir / f"{p.stem}.csv.gz").exists()}
    versions = {lines[0] for lines in notes.values() if lines}
    if len(versions) > 1:
        raise ValueError(f"day files from {len(versions)} match versions: finish or redo the run first")
    days = sorted(notes)
    columns = ["record_id", "seen_utc", "company", "tone", "mentions", "platform", "url_names"]
    parts = [pd.read_csv(out_dir / f"{day}.csv.gz", usecols=columns, dtype=str, keep_default_na=False) for day in days]
    rows = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=columns)
    rows = rows.assign(seen_utc=pd.to_datetime(rows["seen_utc"], utc=True, format="%Y-%m-%dT%H:%M:%SZ"),
                       tone=pd.to_numeric(rows["tone"], errors="coerce"),
                       mentions=rows["mentions"].astype(int),
                       platform=rows["platform"].map({"True": True, "False": False}),
                       url_names=rows["url_names"].map({"True": True, "False": False}))
    if rows[["platform", "url_names"]].isna().any().any():
        raise ValueError("platform and url_names must be True or False in every day file")
    whole = [d for d in days if len(notes[d]) > 1 and len(notes[d][1].split(",")) >= MIN_FILES]
    return rows, whole


def coverage_spans(days: list, companies) -> pd.DataFrame:
    """``covered_days``' spans: each run of consecutive complete UTC days, for every company.

    A decision day reads from 16:00 New York on the trading day before (20:00 or 21:00 UTC) to 16:00
    on the day, all inside the UTC days from the day before to the day itself, so a run holding both
    holds every article the decision may use.
    """
    dates = pd.DatetimeIndex(sorted(pd.to_datetime(days)))
    runs = []
    if len(dates):
        breaks = np.flatnonzero(np.diff(dates.values) != np.timedelta64(1, "D"))
        starts = np.concatenate([[0], breaks + 1])
        ends = np.concatenate([breaks, [len(dates) - 1]])
        runs = [(dates[s], dates[e]) for s, e in zip(starts, ends)]
    return pd.DataFrame([(c, s, e) for c in companies for s, e in runs], columns=["company", "from", "to"])


def covered(like: pd.DataFrame, days: list, members: pd.DataFrame) -> pd.DataFrame:
    """Where GDELT holds everything a decision may use about a company: the UTC days from the trading
    day before to the day itself are complete, and the company is a member on both trading days.

    gdelt_gkg matches a company only on the New York days it is a member, so before it joined, an
    article about it was never kept: those days are missing, not quiet. ``members`` is shaped like
    ``like`` (modeltable.membership); membership changes on trading days, so the two ends suffice.
    """
    if not (members.index.equals(like.index) and members.columns.equals(like.columns)):
        raise ValueError("members must have the days and companies of like, in the same order")
    if not (members.dtypes == bool).all():
        raise ValueError("members must be True or False: a missing value is not a member")
    held = members
    return iteminputs.covered_days(like, coverage_spans(days, like.columns)) & held & held.shift(1, fill_value=False)


def weights(rows: pd.DataFrame) -> dict:
    """{weight: the rows it keeps}."""
    # as bool, so an empty table's masks are masks and not column lists
    news = ~rows["platform"].astype(bool)
    about = news & ((rows["mentions"] >= 2) | rows["url_names"].astype(bool))
    return {"all": rows, "news": rows[news], "about": rows[about]}


def _items(rows: pd.DataFrame) -> pd.DataFrame:
    """The rows as iteminputs reads items: seen_utc is the only time; nothing was collected live."""
    rows = rows.reset_index(drop=True)
    return pd.DataFrame({"item_id": rows["record_id"], "published_utc": rows["seen_utc"],
                         "first_seen_utc": pd.Series(pd.NaT, index=rows.index, dtype="datetime64[us, UTC]")})


def inputs(rows: pd.DataFrame, like: pd.DataFrame, covered: pd.DataFrame) -> dict:
    """The twelve inputs, each shaped like ``like`` (trading days by company key)."""
    out = {}         # item_counts refuses a covered that is not shaped like like
    for name, kept in weights(rows).items():
        kept = kept.drop_duplicates(["record_id", "company"]).reset_index(drop=True)
        items = _items(kept)
        daily = iteminputs.item_counts(items, kept["company"], like, name, covered, windows=(1,))[f"n_{name}_1"]
        # tone summed the same way, by decision day and company, over the articles that have one
        days = iteminputs.decision_days(items, like.index)
        tones = pd.DataFrame({"day": days, "company": kept["company"], "tone": kept["tone"]}).dropna()
        tones = tones[tones["company"].isin(like.columns)].groupby(["day", "company"])["tone"]
        tone_sum, tone_n = ((g().unstack(fill_value=0.0).reindex(index=like.index, columns=like.columns, fill_value=0.0)
                             .astype(float).where(covered)) for g in (tones.sum, tones.count))
        recent_n = daily.rolling(RECENT, min_periods=RECENT).sum()
        before_n = daily.shift(RECENT).rolling(BEFORE, min_periods=BEFORE).sum()
        recent_tn = tone_n.rolling(RECENT, min_periods=RECENT).sum()
        before_tn = tone_n.shift(RECENT).rolling(BEFORE, min_periods=BEFORE).sum()
        tone_5 = tone_sum.rolling(RECENT, min_periods=RECENT).sum() / recent_tn.where(recent_tn > 0)
        tone_before = tone_sum.shift(RECENT).rolling(BEFORE, min_periods=BEFORE).sum() / before_tn.where(before_tn > 0)
        out[f"count_{name}_1"] = daily
        out[f"surprise_{name}"] = np.log1p(recent_n / RECENT) - np.log1p(before_n / BEFORE)
        out[f"tone_{name}_5"] = tone_5
        out[f"tone_change_{name}"] = tone_5 - tone_before
    return out

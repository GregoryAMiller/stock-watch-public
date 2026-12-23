"""Earnings releases read by the word reader, as inputs of the model table (Round 2).

A release is scored only by a reader fitted on earlier releases whose 5-day outcome was already
known, so its score holds nothing from its own future. The readers are refitted at each of a
list of cut days and each scores the releases up to the next cut.
"""
from collections import Counter

import numpy as np
import pandas as pd

from stockwatch import account, iteminputs, linear, modeltable, words

WINDOWS = (5, 21, 63)


def decided(table: dict, releases: pd.DataFrame) -> pd.DataFrame:
    """``releases`` (``company``, ``accession``, ``accepted_utc``, ``text``) with the decision
    day of each and its words counted; those with no day in the table, or a company outside
    it, are left out."""
    items = pd.DataFrame({"published_utc": releases["accepted_utc"],
                          "first_seen_utc": pd.Series(pd.NaT, index=releases.index, dtype="datetime64[us, UTC]")})
    out = releases.assign(day=iteminputs.decision_days(items, table["opens"].index))
    out = out[out["day"].notna() & out["company"].isin(table["opens"].columns)]
    out = out.assign(words=[Counter(words.tokens(text)) for text in out["text"]])
    return out.drop(columns="text").sort_values(["day", "company", "accession"], ignore_index=True)


def outcomes(table: dict, releases: pd.DataFrame, end, hold: int = account.HOLD) -> pd.Series:
    """For each release (``day``, ``company``): the place of the stock's growth over the holding
    period among that day's buyable members, from -0.5 to 0.5, as known on ``end``.

    Missing when the purchase is sold after ``end``, or the company was not a buyable member
    that day. Worked out on the frames cut at ``end``, like ``linear.fit``.
    """
    opens = table["opens"].loc[:end]
    members = table["members"].loc[:end]
    terminal = modeltable.terminal_values(table["closes"].loc[:end], table["terminal_table"])
    sold = pd.Series(np.arange(len(opens)) + 1 + hold <= len(opens) - 1, index=opens.index)
    places = linear.ranked(account.period_growth(opens, hold, terminal), account.tradable(members, opens))
    known = releases["day"].isin(opens.index[sold.to_numpy()])
    found = [places.at[day, company] if use else np.nan
             for day, company, use in zip(releases["day"], releases["company"], known)]
    return pd.Series(found, index=releases.index, dtype=float)


def read(table: dict, releases: pd.DataFrame, cuts: list, penalty: float, enough: int = 200, **choice) -> tuple:
    """(scores, started): each release's score from the reader fitted at the last cut before its
    decision day, and the first cut at which a reader could be fitted (None when none could).

    ``cuts`` are days in order. The reader of ``cuts[i]`` is fitted on the releases whose
    outcome is known on that day and scores the releases decided after it, up to ``cuts[i+1]``;
    the last one scores everything after it. A release has no score when it was decided on or
    before ``started``, when fewer than ``enough`` earlier releases had an outcome at its cut,
    or when it has no words at all. ``choice`` goes to ``words.vocabulary`` (least, most, top).
    """
    cuts = [pd.Timestamp(cut) for cut in cuts]
    if cuts != sorted(set(cuts)):
        raise ValueError("the cut days must be in order, each once")
    if cuts and cuts[0] < table["opens"].index[0]:
        raise ValueError("a cut is before the table's first day: nothing could be known then")
    scores = pd.Series(np.nan, index=releases.index)
    worded = releases["words"].map(len) > 0
    started = None
    for position, cut in enumerate(cuts):
        after = worded & (releases["day"] > cut)
        if position + 1 < len(cuts):
            after &= releases["day"] <= cuts[position + 1]
        target = outcomes(table, releases, cut)
        known = target.notna() & worded
        if known.sum() < enough:
            continue
        started = cut if started is None else started
        if after.any():
            reader = words.fit(list(releases.loc[known, "words"]), target[known].to_numpy(), penalty, **choice)
            scores[after] = words.score(list(releases.loc[after, "words"]), reader)
    return scores, started


def inputs(table: dict, releases: pd.DataFrame, scores: pd.Series, covered: pd.DataFrame, first, windows=WINDOWS) -> dict:
    """``text_earn_<w>``: the score of the company's latest scored release decided in the last w
    trading days, 0 when there is none. Missing where the filings are not covered, and up to
    ``first`` (``read``'s ``started``), the last day on which no release could have a score yet.
    """
    like = table["opens"]
    have = scores.notna()
    daily = (pd.DataFrame({"day": releases.loc[have, "day"], "company": releases.loc[have, "company"],
                           "score": scores[have]}).groupby(["day", "company"])["score"].mean().unstack()
             .reindex(index=like.index, columns=like.columns))
    usable = covered & np.repeat((like.index > pd.Timestamp(first))[:, None], like.shape[1], axis=1)
    made = {}
    for w in windows:
        carried = daily.ffill(limit=w - 1).fillna(0.0)
        # the window must sit inside the usable days, as a count's does
        inside = usable.astype(float).rolling(w, min_periods=w).sum() == w
        made[f"text_earn_{w}"] = carried.where(inside)
    return made

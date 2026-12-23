"""The placebo test: the same companies on random dates (docs/analysis_plan.md, "Tests").

One observation per event date: the average, across the companies named that day, of
direction times the measure. For each draw, every event date gets one random trading day
from its own period, and all of that day's companies are measured on it, because real events
share days and so must the comparison. Random dates do not average zero (stocks beat the
index over long windows), so the effect is the event mean minus the placebo mean.
"""
import numpy as np
import pandas as pd

from stockwatch.score import COLUMNS, _measures

# the first day of each period in docs/analysis_plan.md; a period runs to the day before the next
PERIOD_STARTS = pd.DatetimeIndex(["2016-11-09", "2021-01-21", "2025-01-20"])
DRAWS = 5000
SEED = 2016
RESULT_COLUMNS = ["n_events", "n_days", "event_mean", "placebo_mean", "effect", "band_low",
                  "band_high", "p_value"]


def _period(days) -> np.ndarray:
    """The position in PERIOD_STARTS of each day's period; -1 before the first."""
    return PERIOD_STARTS.searchsorted(days, side="right") - 1


def placebo(events: pd.DataFrame, returns: pd.DataFrame, market: str, columns,
            draws: int = DRAWS, seed: int = SEED) -> pd.DataFrame:
    """One row per measure column in ``columns`` (names from ``score.COLUMNS``).

    ``events`` has ``ticker``, ``event_date`` and ``direction`` (1 or -1), one row per company
    and event date. ``returns`` and ``market`` are as for ``score.score``.

      n_events, n_days   events with a value for this measure, and the event dates they fall on
      event_mean         mean over event dates of the day's average signed measure
      placebo_mean       the same on random dates, averaged over the draws
      effect             event_mean - placebo_mean
      band_low, band_high  the middle 95% of the draws around placebo_mean: where ``effect``
                         falls when nothing happened
      p_value            share of draws at least as far from placebo_mean as the events are,
                         either side, counting the events as one draw

    An event whose measure is missing (no prices, or a window that runs off either end) is
    left out of that column and shows only as a lower ``n_events``; the caller reports it.
    A random day is drawn only from days where every company scored on the event date has a
    value. The same seed gives the same table, and each column sees the same draws.

    The plan's rule that leaves out an event when the same company had one in the previous h
    trading days depends on the horizon and is the caller's: call once per horizon with that
    horizon's events.
    """
    # shortcut: each event date's random day is drawn on its own, so the draws never reproduce
    # windows that overlap across neighbouring event dates. With bunched dates and stocks that
    # move together, p-values beyond one day come out too small (a reviewer's simulation of 30
    # consecutive dates: 32% of no-effect samples under 0.05 at 5 days). Upgrade to one shift
    # per cluster of dates, recorded in the plan's "Changes", if real event dates are bunched.
    # shortcut: event dates themselves can be drawn, which pulls the effect toward zero by
    # about the share of a period's days that are event days for the company; upgrade if one
    # company has events on more than a few percent of days.
    unknown = [column for column in columns if column not in COLUMNS]
    if unknown:
        raise ValueError(f"columns must be a list of names from score.COLUMNS; not one of them: {unknown}")
    if draws < 1:
        raise ValueError("draws must be at least 1")
    if market not in returns.columns:
        raise ValueError(f"market symbol {market!r} is not in the returns table")
    if not returns.index.is_monotonic_increasing:
        raise ValueError("the returns table must be sorted, oldest day first")
    if not returns.index.is_unique:
        raise ValueError("the returns table has a repeated day")
    if not events["direction"].isin([1, -1]).all():
        raise ValueError("every event needs a direction of 1 or -1; "
                         "leave events with no direction or a mixed one out")
    if events.duplicated(["ticker", "event_date"]).any():
        raise ValueError("two events share a ticker and event date")
    if events["event_date"].isna().any() or not events["event_date"].isin(returns.index).all():
        raise ValueError("an event date is missing or not a trading day in the returns table")
    if (_period(events["event_date"]) < 0).any():
        raise ValueError(f"an event date is before {PERIOD_STARTS[0].date()}, the start of the tested sample")

    # every trading day of each ticker scored once; a draw is then a lookup
    measures = {ticker: _measures(returns[ticker], returns[market])
                for ticker in events["ticker"].unique() if ticker in returns.columns}
    calendar_period = _period(returns.index)
    position = pd.Series(np.arange(len(returns.index)), index=returns.index)
    days = [(position[day], group["ticker"].tolist(), group["direction"].to_numpy(dtype=float))
            for day, group in events.groupby("event_date", sort=True)]
    # each event date's uniforms depend only on the seed and the date, so every column sees the
    # same draws and an event that cannot be scored changes nothing for the others
    uniform = [np.random.default_rng([seed, day.toordinal()]).random(draws)
               for day in sorted(events["event_date"].unique())]

    rows = {}
    for column in columns:
        event_values, placebo_values, n_events = [], [], 0
        for (at, tickers, directions), u in zip(days, uniform):
            signed = [direction * measures[ticker][column].to_numpy()
                      for ticker, direction in zip(tickers, directions)
                      if ticker in measures and not np.isnan(measures[ticker][column].iloc[at])]
            if not signed:
                continue
            day_average = np.mean(signed, axis=0)     # missing where any company is missing
            candidates = day_average[(calendar_period == calendar_period[at]) & ~np.isnan(day_average)]
            n_events += len(signed)
            event_values.append(day_average[at])
            placebo_values.append(candidates[(u * len(candidates)).astype(int)])
        if not event_values:
            rows[column] = [0, 0] + [np.nan] * 6
            continue
        event_mean = np.mean(event_values)
        draw_means = np.mean(placebo_values, axis=0)
        placebo_mean = draw_means.mean()
        effect = event_mean - placebo_mean
        centred = draw_means - placebo_mean
        low, high = np.quantile(centred, [0.025, 0.975])
        p_value = (1 + (np.abs(centred) >= abs(effect)).sum()) / (1 + draws)
        rows[column] = [n_events, len(event_values), event_mean, placebo_mean, effect, low, high, p_value]
    return pd.DataFrame.from_dict(rows, orient="index", columns=RESULT_COLUMNS)

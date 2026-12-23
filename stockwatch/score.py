"""Score (ticker, event date) rows against daily returns, at every horizon and with every measure.

Columns added, for N in HORIZONS (trading days starting on the event date):
  car_N       market-model cumulative abnormal return; car_1 is the abnormal return
  beta_adj_N  beta-adjusted return (the same with alpha set to zero)
  bhar_N      buy-and-hold abnormal return
and car_pre5, beta_adj_pre5, bhar_pre5: the same three over the PRE_DAYS trading days that end
the day before the event date, to show whether the price had already moved. Those use the
alpha and beta of the window's own first day, so they are exactly what a 5-day score starting
that day would have been.

Which measure the results use at each horizon is fixed in docs/analysis_plan.md.
"""
import numpy as np
import pandas as pd

from stockwatch.event_study import bhar, car, market_model

HORIZONS = (1, 3, 5, 21, 63)
PRE_DAYS = 5
COLUMNS = ([f"{measure}_{days}" for days in HORIZONS for measure in ("car", "beta_adj", "bhar")]
           + [f"{measure}_pre{PRE_DAYS}" for measure in ("car", "beta_adj", "bhar")])


def _measures(r: pd.Series, rm: pd.Series) -> pd.DataFrame:
    """Every measure for one stock, as if each trading day were an event date."""
    alpha, beta = market_model(r, rm)
    out = {}
    for days in HORIZONS:
        out[f"car_{days}"] = car(r, rm, alpha, beta, days)
        out[f"beta_adj_{days}"] = car(r, rm, 0, beta, days)
        out[f"bhar_{days}"] = bhar(r, rm, days)
    # a window of PRE_DAYS that starts PRE_DAYS days earlier ends the day before
    out[f"car_pre{PRE_DAYS}"] = car(r, rm, alpha, beta, PRE_DAYS).shift(PRE_DAYS)
    out[f"beta_adj_pre{PRE_DAYS}"] = car(r, rm, 0, beta, PRE_DAYS).shift(PRE_DAYS)
    out[f"bhar_pre{PRE_DAYS}"] = bhar(r, rm, PRE_DAYS).shift(PRE_DAYS)
    return pd.DataFrame(out)[COLUMNS]


def score(events: pd.DataFrame, returns: pd.DataFrame, market: str) -> pd.DataFrame:
    """``events`` with the measure columns added, same rows in the same order.

    ``events`` has ``ticker`` and ``event_date``. ``returns`` is the table from
    ``prices.load_returns`` and ``market`` its market column. An event date comes from
    ``timing.event_dates`` on ``returns.index``; one that is not a trading day there raises.

    A measure is missing when it cannot be computed whole: the ticker has no column in
    ``returns``, the event date is missing, the window runs past the last price, or a return
    is missing inside the window or the estimation window. The caller reports those rows.
    """
    if market not in returns.columns:
        raise ValueError(f"market symbol {market!r} is not in the returns table")
    if not returns.index.is_monotonic_increasing:
        raise ValueError("the returns table must be sorted, oldest day first: every window counts rows")
    if events.columns.isin(COLUMNS).any():
        raise ValueError("events already has a column named like a measure; scoring would replace it")
    dates = events["event_date"]
    if not dates.dropna().isin(returns.index).all():
        raise ValueError("an event date is not a trading day in the returns table; "
                         "take event dates from timing.event_dates with this table's index")
    values = np.full((len(events), len(COLUMNS)), np.nan)
    for ticker in events["ticker"].dropna().unique():
        if ticker not in returns.columns:
            continue
        rows = (events["ticker"] == ticker).to_numpy()
        values[rows] = _measures(returns[ticker], returns[market]).reindex(dates[rows]).to_numpy()
    return events.assign(**dict(zip(COLUMNS, values.T)))

"""Market-model event study on daily returns.

Ported from Assignment_3/code/1_calculate_impacts_values.py; tests/test_event_study.py pins
the output to that program's results.

For each trading day t (all returns are decimals, 0.01 = 1%):
  alpha_t, beta_t = OLS of the stock's return on the market's over the EST_WINDOW trading
                    days that end EST_GAP + 1 days before t, so nothing from day t or the
                    days just before it leaks into the estimate
  CAR_t(k)        = sum over t .. t+k-1 of  R - (alpha_t + beta_t * Rm);  k = 1 is the AR
  BHAR_t(k)       = product over t .. t+k-1 of (1 + R)  -  the same product of (1 + Rm)

The fitted alpha is multiplied by k, so a stock that ran up or fell during its estimation
window gets a large CAR at long horizons with no event at all. Pass ``alpha=0`` to ``car``
for the beta-adjusted return, and use ``bhar`` beyond about a week.

Windows must be complete: a missing return anywhere inside a window gives NaN.
Rolling covariance / variance is used instead of a regression per day; it is the same OLS.
"""
import numpy as np
import pandas as pd

EST_WINDOW = 120    # trading days in the market-model estimation window
EST_GAP = 20        # trading days between the estimation window and day t


def daily_returns(adj_close: pd.Series) -> pd.Series:
    return adj_close / adj_close.shift(1) - 1


def _roll(s: pd.Series, n: int):
    return s.rolling(n, min_periods=n)


def _require_one_index(r: pd.Series, *others) -> None:
    # pandas would align two different indexes silently and return numbers for the wrong days
    for other in others:
        if isinstance(other, pd.Series) and not r.index.equals(other.index):
            raise ValueError("every series must share one trading-day index; "
                             "reindex the stock to the market's calendar first")


def market_model(r: pd.Series, rm: pd.Series) -> tuple[pd.Series, pd.Series]:
    """(alpha, beta) usable on each day. ``r`` and ``rm`` share one trading-day index."""
    _require_one_index(r, rm)
    both = r.notna() & rm.notna()
    rr, mm = r.where(both), rm.where(both)
    beta = _roll(rr, EST_WINDOW).cov(mm) / _roll(mm, EST_WINDOW).var()
    alpha = _roll(rr, EST_WINDOW).mean() - beta * _roll(mm, EST_WINDOW).mean()
    return alpha.shift(EST_GAP + 1), beta.shift(EST_GAP + 1)


def car(r: pd.Series, rm: pd.Series, alpha: pd.Series | float, beta: pd.Series,
        days: int) -> pd.Series:
    """Cumulative abnormal return over ``days`` trading days starting on each day.

    ``alpha=0`` gives the beta-adjusted return.
    """
    _require_one_index(r, rm, alpha, beta)

    def forward_sum(s):
        return _roll(s, days).sum().shift(-(days - 1))
    return forward_sum(r) - (days * alpha + beta * forward_sum(rm))


def bhar(r: pd.Series, rm: pd.Series, days: int) -> pd.Series:
    """Buy-and-hold abnormal return over ``days`` trading days starting on each day."""
    _require_one_index(r, rm)

    def forward_growth(s):
        return _roll(1 + s, days).apply(np.prod, raw=True).shift(-(days - 1))
    return forward_growth(r) - forward_growth(rm)

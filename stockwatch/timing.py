"""Map a publication time to the trading day on which the market can first react."""
import pandas as pd

MARKET_TZ = "America/New_York"
CLOSE_HOUR = 16


def event_dates(time_utc: pd.Series, calendar: pd.DatetimeIndex) -> pd.Series:
    """First trading day on or after each timestamp.

    A time at or after 16:00 New York time counts toward the next day; weekends and holidays
    roll forward. ``calendar`` is the sorted, timezone-naive index of trading days; a time
    before its first day or past its end gives NaT, because the calendar cannot say which
    trading day that would have been.

    ``time_utc`` must be timezone-aware. Sources mix UTC, Eastern, Pacific and local times,
    so a naive timestamp is ambiguous and is rejected instead of guessed.
    """
    if time_utc.dt.tz is None:
        raise ValueError("time_utc must be timezone-aware; convert the source's times to UTC first")
    if not calendar.is_monotonic_increasing:
        raise ValueError("calendar must be sorted, oldest day first")
    local = time_utc.dt.tz_convert(MARKET_TZ).dt.tz_localize(None)
    # shortcut: early-close days (13:00) are treated like 16:00 closes, upgrade if half-day posts matter
    after_close = (local.dt.hour >= CLOSE_HOUR).astype(int)
    day = local.dt.normalize() + pd.to_timedelta(after_close, unit="D")
    pos = calendar.searchsorted(day.values, side="left")
    ok = (pos < len(calendar)) & (day.values >= calendar.min())
    out = pd.Series(pd.NaT, index=time_utc.index)
    out[ok] = calendar[pos[ok]]
    return out

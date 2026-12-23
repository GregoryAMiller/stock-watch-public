"""Daily prices to daily returns on one trading calendar."""
import pandas as pd

from stockwatch.event_study import daily_returns


def load_returns(path, market: str) -> pd.DataFrame:
    """Daily returns, one column per symbol, indexed by the market symbol's trading days.

    ``path`` is a CSV with at least ``date``, ``symbol`` and ``adj_close``, one row per symbol
    and day. The index is the trading calendar. A stock with no price on a trading day has a
    missing return that day and the next; its prices on days the market did not trade are
    dropped. A repeated (date, symbol) row, an unreadable date, a date with a time of day or a
    time zone, and a price that is not a positive number all raise.
    """
    prices = pd.read_csv(path, usecols=["date", "symbol", "adj_close"], parse_dates=["date"],
                         dtype={"symbol": str},
                         # the default would read a ticker spelled "NA" or "NAN" as missing
                         keep_default_na=False, na_values={"adj_close": [""]})
    # read_csv leaves the column as text when any date fails to parse, and reads an empty one as NaT
    if prices["date"].dtype.kind != "M" or prices["date"].isna().any():
        raise ValueError(f"{path} has dates that are missing or not all in one readable format")
    # event_dates compares these days with timezone-naive midnights, so a stamp like 05:00Z would match nothing
    if prices["date"].dt.tz is not None or (prices["date"] != prices["date"].dt.normalize()).any():
        raise ValueError(f"{path} has dates with a time of day or a time zone; use plain trading dates")
    if not pd.api.types.is_numeric_dtype(prices["adj_close"]) or (prices["adj_close"] <= 0).any():
        raise ValueError(f"{path} has adj_close values that are not positive numbers")
    wide = prices.pivot(index="date", columns="symbol", values="adj_close")
    if market not in wide.columns:
        raise ValueError(f"market symbol {market!r} is not in {path}")
    calendar = wide.index[wide[market].notna()]
    return daily_returns(wide.loc[calendar])

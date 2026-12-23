"""The model table (Q8): prices, membership and inputs, one row per trading day, one column per company.

How it is built and why is in docs/runbooks/stage6_model_table.md. The rules that keep the
future out:

- Prices pass through ``holdout.release`` before anything is worked out from them.
- No frame is filled forward: a value exists only where a real bar does.
- No input is a price level, only ratios of prices on days up to the decision, because
  adjusted prices are rescaled by later splits and dividends.
- Nothing here stores a return that followed a decision; ``account`` works those out from the
  released opens when a model is scored.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from stockwatch import holdout

MARKET = "SPY"
PRICE_COLUMNS = ["date", "company", "ticker", "adj_open", "adj_close", "volume"]
OVERNIGHT_ZERO = ("spin_off", "split_or_spin")      # kinds whose move into the day is not a holder's gain or loss
NEW_SERIES = "new_series"                           # the company key holds unrelated shares before this day
TERMINAL_PATH = Path(__file__).with_name("sp500_terminal.csv")
TERMINAL_COLUMNS = ["company", "last_bar", "value", "reason", "source"]
NEW_SERIES_CLEAR = 30     # trading days before a new share series in which the company must not be a member
TURN_DAYS, TURN_AGAINST = 60, -0.2      # a sign-turned series with this many days may not correlate with the market below this


def load_prices(path) -> pd.DataFrame:
    """Q2's price file: one row per company and day with a real bar.

    A negative price is let through here: ``build`` turns the sign of a series that is negative
    on every bar, or on every bar before a listed spin-off or split, and refuses any other.
    """
    prices = pd.read_csv(path, dtype={"company": str, "ticker": str}, keep_default_na=False,
                         na_values={"adj_open": [""], "adj_close": [""], "volume": [""]})
    if list(prices.columns) != PRICE_COLUMNS:
        raise ValueError(f"the price file must have the columns {PRICE_COLUMNS}")
    prices["date"] = pd.to_datetime(prices["date"], format="%Y-%m-%d")
    if prices[["adj_open", "adj_close", "volume"]].isna().any().any():
        raise ValueError("a bar has no open, close or volume")
    if (prices["volume"] < 0).any() or (prices["adj_open"] == 0).any() or (prices["adj_close"] == 0).any():
        raise ValueError("a bar has a negative volume or a price of zero")
    if prices.duplicated(["date", "company"]).any():
        raise ValueError("a company has two bars on one day")
    return prices


def load_terminal(path=TERMINAL_PATH) -> pd.DataFrame:
    """What a share of a company that stopped trading was worth at the end, where its last close
    misstates it: one row per company with ``last_bar`` (the day of its last bar) and ``value``."""
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    if list(table.columns) != TERMINAL_COLUMNS:
        raise ValueError(f"the terminal table must have the columns {TERMINAL_COLUMNS}")
    if table["company"].duplicated().any() or (table == "").any().any():
        raise ValueError("the terminal table needs one row per company, with nothing left empty")
    table["last_bar"] = pd.to_datetime(table["last_bar"], format="%Y-%m-%d")
    table["value"] = pd.to_numeric(table["value"], errors="raise")
    if (table["value"] < 0).any():
        raise ValueError("a terminal value cannot be negative")
    return table.set_index("company")[["last_bar", "value"]]


def wide(prices: pd.DataFrame, market: str = MARKET) -> dict:
    """``opens``, ``closes`` and ``volume``: the market's trading days by company, missing where there is no bar."""
    calendar = pd.DatetimeIndex(sorted(prices.loc[prices["company"] == market, "date"]))
    if not len(calendar):
        raise ValueError(f"the prices hold no bar of {market}: it gives the trading days")
    frames = {}
    for name, column in (("opens", "adj_open"), ("closes", "adj_close"), ("volume", "volume")):
        frame = prices.pivot(index="date", columns="company", values=column).reindex(calendar)
        frame.index.name, frame.columns.name = None, None
        frames[name] = frame.sort_index(axis=1)
    return frames


def membership(days: pd.DataFrame, like: pd.DataFrame) -> pd.DataFrame:
    """True where the company is in the index after the close of that day.

    ``days`` is ``model_prices.company_days``: one row per member-day with ``date`` and
    ``company``. Shaped like ``like``; a member with no column there (no bars at all) is left out.
    """
    if not pd.api.types.is_datetime64_any_dtype(days["date"]):
        raise ValueError("the member-days need real dates, not text")
    known = days[days["company"].isin(like.columns) & days["date"].isin(like.index)]
    inside = np.zeros(like.shape, dtype=bool)
    inside[like.index.get_indexer(known["date"]), like.columns.get_indexer(known["company"])] = True
    return pd.DataFrame(inside, index=like.index, columns=like.columns)


def zero_overnight(opens: pd.DataFrame, closes: pd.DataFrame, actions: pd.DataFrame) -> tuple:
    """Prices with the move from the last close into each listed day taken out.

    ``actions`` is ``corporate_actions.load_actions``: ``company``, ``date`` (a day) and ``kind``.

    On the day a parent first trades without a company it handed to its holders, its price
    falls by what they were handed, and the bars may show that as a loss. For every listed
    (company, day), whatever its size, all the company's earlier prices are scaled so that
    day's open equals the close before it. Returns (opens, closes, rows applied).
    """
    opens, closes = opens.copy(), closes.copy()
    applied = 0
    listed = actions[actions["kind"].isin(OVERNIGHT_ZERO)].drop_duplicates(["company", "date"])
    for row in listed.itertuples(index=False):
        if row.company not in opens.columns or row.date not in opens.index:
            continue
        before = closes.loc[closes.index < row.date, row.company].dropna()
        first = opens.at[row.date, row.company]
        if before.empty or np.isnan(first):
            continue
        factor = first / before.iloc[-1]
        earlier = opens.index < row.date
        opens.loc[earlier, row.company] *= factor
        closes.loc[earlier, row.company] *= factor
        applied += 1
    return opens, closes, applied


def series_number(like: pd.DataFrame, actions: pd.DataFrame, kinds=(NEW_SERIES,)) -> pd.DataFrame:
    """A number per company and day that goes up by one on each listed day of ``kinds``: nothing
    may be compared between two days with different numbers."""
    number = pd.DataFrame(0, index=like.index, columns=like.columns)
    listed = actions[actions["kind"].isin(kinds)].drop_duplicates(["company", "date"])
    for row in listed.itertuples(index=False):
        if row.company in number.columns:
            number.loc[number.index >= row.date, row.company] += 1
    return number


def price_inputs(closes: pd.DataFrame, volume: pd.DataFrame, series: pd.DataFrame, shares: pd.DataFrame) -> dict:
    """The inputs that need only prices, each known after the close of its day.

    A lag is a number of trading days (rows). An input is missing when either end of its
    window has no bar or the window crosses into another share series. ``shares`` goes up on
    every listed action of any kind: the bars rescale volume at some of them, so the volume
    input is missing while its window crosses one.
    """
    def ratio(near: int, far: int) -> pd.DataFrame:
        same = (series.shift(near) == series.shift(far)) if near else (series == series.shift(far))
        return (closes.shift(near) / closes.shift(far) - 1).where(same)

    daily = ratio(0, 1)
    return {
        "ret_1": daily,
        "ret_5": ratio(0, 5),
        "ret_21": ratio(0, 21),
        "mom_12_1": ratio(21, 252).where(series == series.shift(252)),
        "vol_21": daily.rolling(21, min_periods=21).std(),
        "volume_21": (volume / volume.shift(1).rolling(21, min_periods=21).mean()).where(shares == shares.shift(21)),
    }


def more_price_inputs(opens: pd.DataFrame, closes: pd.DataFrame, series: pd.DataFrame) -> dict:
    """Further inputs from prices, each known after the close of its day (Round 1e).

    ``night_1`` is the move from the last close to the day's open and ``day_1`` the move from
    the open to the close, as logs, so the two add up to the day's whole move; ``night_21``
    and ``day_21`` are their sums over 21 trading days. ``high_252`` is the close over the
    highest close of the last 252 trading days, 1 at a new high. An input is missing when a
    bar in its window is, or when the window crosses into another share series.
    """
    night = np.log(opens / closes.shift(1)).where(series == series.shift(1))
    day = np.log(closes / opens)
    return {"night_1": night, "day_1": day,
            "night_21": night.rolling(21, min_periods=21).sum().where(series == series.shift(21)),
            "day_21": day.rolling(21, min_periods=21).sum().where(series == series.shift(20)),
            "high_252": (closes / closes.rolling(252, min_periods=252).max()).where(series == series.shift(251))}


STRESS_STALE = 5        # calendar days: a VIX close older than this is no reading of the day before


def stress(index: pd.DatetimeIndex, vix: pd.Series, window: int = 252) -> pd.Series:
    """How high the market's fear gauge stood going into each day of ``index``: the share of the
    VIX's last ``window`` closes at or below the latest, as of its last close before the day,
    because the VIX closes after the decision's 16:00. From 1/window (a low) to 1.

    The VIX's own days are used, so its history before the first day of ``index`` counts.
    Missing while the VIX has fewer than ``window`` closes before a day. A day whose last
    earlier close is more than ``STRESS_STALE`` days old stops the call: a file that ends
    early must not read as a calm market.
    """
    standing = vix.rolling(window, min_periods=window).apply(lambda closes: (closes <= closes[-1]).mean(), raw=True)
    before = index - pd.Timedelta(days=1)
    made = pd.Series(standing.reindex(before, method="ffill").to_numpy(), index=index, name="stress")
    latest = pd.Series(vix.index, index=vix.index).reindex(before, method="ffill").to_numpy()
    stale = (index.to_numpy() - latest) > pd.Timedelta(days=STRESS_STALE)
    if (stale & made.notna().to_numpy()).any():
        raise ValueError(f"the VIX has no close in the {STRESS_STALE} days before {index[stale & made.notna().to_numpy()][0]:%Y-%m-%d}")
    return made


def terminal_values(closes: pd.DataFrame, table: pd.DataFrame | None = None) -> pd.Series:
    """For each company whose bars end before the frame does: what a share was worth at the end.

    The last close, unless ``table`` (``load_terminal``) gives a value for a company whose last
    bar in the frame is the table's ``last_bar``. So a company that only has a gap at the end
    of the frame, and trades again later, never takes a failure's value. Judge it on the very
    frame the account is run on: a slice of a longer table has its own ends.
    """
    last = closes.apply(pd.Series.last_valid_index)
    ended = last[last.notna() & (last < closes.index[-1])]
    values = pd.Series({company: closes.at[day, company] for company, day in ended.items()}, dtype=float)
    if table is not None:
        for company, row in table.iterrows():
            if company in ended.index and ended[company] == row["last_bar"]:
                values[company] = row["value"]
    return values.rename("terminal")


def build(prices: pd.DataFrame, days: pd.DataFrame, actions: pd.DataFrame, terminal: pd.DataFrame | None = None,
          look: str | None = None, run: str | None = None, looks_path=holdout.LOOKS_PATH) -> dict:
    """Everything a model is fitted and scored on, cut off before the holdout unless a look is logged.

    ``opens`` and ``closes`` (overnight moves of listed spin-offs taken out), ``volume``,
    ``members``, ``terminal_table`` (as given, for ``terminal_values`` on a slice), ``inputs``
    (a dict of frames), ``look`` (the look the prices were released for, or None) and
    ``market`` (the index fund's opens as a one-column frame). Stock
    frames leave the market's column out. A series that is negative on every bar, or on every bar
    before a listed spin-off or split and on none after, has those bars' sign turned (an
    adjustment gone wrong; its ratios are right) and is named in ``sign_turned``.
    """
    frames = {name: holdout.release(frame, look, run, looks_path) for name, frame in wide(prices).items()}
    market = frames["opens"][[MARKET]]
    stocks = [company for company in frames["opens"].columns if company != MARKET]
    opens, closes, volume = (frames[name][stocks] for name in ("opens", "closes", "volume"))
    opens, closes = opens.copy(), closes.copy()
    turned = []
    for company in stocks:
        below = (opens[company] < 0) | (closes[company] < 0)
        if below.any():
            # Negative on every bar, or on every bar before a listed spin-off or split and on none from it on: an
            # adjustment gone wrong at that action. Cut before the action the series is negative throughout, so the
            # answer is the same whatever comes later.
            bars = opens[company].notna() | closes[company].notna()
            rest = bars & ~below
            listed = set(actions.loc[(actions["company"] == company) & actions["kind"].isin(OVERNIGHT_ZERO), "date"])
            clean = (below & bars & ((opens[company] > 0) | (closes[company] > 0))).sum() == 0
            if not clean or (rest.any() and not (rest.idxmax() in listed and below[rest.idxmax():].sum() == 0)):
                raise ValueError(f"{company} is negative on some bars and not on others, and not up to a listed "
                                 "spin-off or split alone: fix it in the price file")
            opens.loc[below, company], closes.loc[below, company] = -opens.loc[below, company], -closes.loc[below, company]
            # Turning the sign is right when the fault is a negative factor. Were it a constant taken off, the turned
            # series would fall when the stock rose, and so move against the market. Judged before the holdout only.
            early = closes.index < holdout.HOLDOUT_START
            moves = pd.concat([closes.loc[early, company].pct_change(), frames["closes"].loc[early, MARKET].pct_change()], axis=1).dropna()
            if len(moves) >= TURN_DAYS and moves.corr().iloc[0, 1] < TURN_AGAINST:
                raise ValueError(f"{company}'s turned prices move against the market: its negative bars are not a "
                                 "series with the wrong sign; fix it in the price file")
            turned.append(company)
    members = membership(days, opens)
    for row in actions[actions["kind"] == NEW_SERIES].itertuples(index=False):
        if row.company in members.columns:
            before = members.loc[members.index < row.date, row.company].iloc[-NEW_SERIES_CLEAR:]
            if before.any():
                raise ValueError(f"{row.company} is a member within {NEW_SERIES_CLEAR} days before its new share "
                                 f"series of {row.date:%Y-%m-%d}: a holding would cross into unrelated shares")
    opens, closes, applied = zero_overnight(opens, closes, actions)
    series = series_number(opens, actions)
    return {"opens": opens, "closes": closes, "volume": volume, "market": market, "members": members,
            "terminal_table": terminal,
            "inputs": price_inputs(closes, volume, series, series_number(opens, actions, OVERNIGHT_ZERO + (NEW_SERIES,))),
            "more_inputs": more_price_inputs(opens, closes, series),
            "overnight_zeroed": applied, "sign_turned": turned, "look": look}


def reversal(table: dict) -> pd.DataFrame:
    """The no-text rule "buy what fell": minus the last 5 days' return, for members only."""
    return (-table["inputs"]["ret_5"]).where(table["members"])


def momentum(table: dict) -> pd.DataFrame:
    """The no-text rule "buy what rose": the last 12 months' return without the latest month, for members only."""
    return table["inputs"]["mom_12_1"].where(table["members"])

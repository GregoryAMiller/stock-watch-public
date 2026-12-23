"""The pretend account, its benchmarks and the ranking measure (docs/model_plan.md).

Every frame here has one row per trading day, in order, and one column per symbol.
``opens`` holds adjusted open prices from real bars only, missing where a symbol has no bar.
``scores`` holds what the model said after the close of each day: missing where the stock may
not be picked (not a member that day, or no score). A decision made after the close of row i
is traded at the open of row i + 1 and undone at the open of row i + 1 + ``hold``.

The account is ``hold`` sleeves of equal size. Each trading day one sleeve, in turn, sells
what it holds and buys that day's picks with its own money, so a sleeve never borrows from
another. A purchase of value V costs V * (1 + cost); a sale of value V brings V * (1 - cost).

A stock with no open on a day is valued at its last open. ``terminal`` replaces that, for the
days after a symbol's last open, with what a holder really ended up with per share (a
takeover price, or near nothing for a failure); without it a failed company would keep its
last price for ever.
"""
import numpy as np
import pandas as pd

START = 500.0
TOP = 10
HOLD = 5
COST = 0.0005
PICKERS = 1000
SEED = 2016
BLOCK = 10          # trading days in one resampling block of the ranking measure's interval
DRAWS = 5000
MIN_NAMES = 10      # a day with fewer buyable scored stocks has no ranking to speak of


def _check(opens: pd.DataFrame, other: pd.DataFrame | None = None, name: str = "", yes_no: bool = False) -> None:
    if not (opens.index.is_unique and opens.index.is_monotonic_increasing):
        raise ValueError("opens must have one row per trading day, in order")
    if not opens.columns.is_unique:
        raise ValueError("opens has a symbol twice")
    if (opens <= 0).any().any():
        raise ValueError("opens holds a price that is not positive")
    if other is None:
        return
    if not (other.index.equals(opens.index) and other.columns.equals(opens.columns)):
        raise ValueError(f"{name} must have the same days and symbols as opens, in the same order")
    if yes_no and not all(dtype == bool for dtype in other.dtypes):
        raise ValueError(f"{name} must hold only True and False, with nothing missing")


def _marks(opens: pd.DataFrame, terminal: pd.Series | None) -> pd.DataFrame:
    """What a share is worth at each open: the last open so far, or ``terminal`` once trading has ended."""
    filled = opens.ffill()
    if terminal is None:
        return filled
    if (terminal.dropna() < 0).any() or not terminal.index.isin(opens.columns).all():
        raise ValueError("terminal holds a value per share, not negative, for symbols of opens")
    ended = ~opens.notna()[::-1].cummax()[::-1]        # true on the days after a symbol's last open
    final = terminal.reindex(opens.columns)
    return filled.where(~(ended & final.notna()), final, axis=1)


def tradable(members: pd.DataFrame, opens: pd.DataFrame) -> pd.DataFrame:
    """True where a stock is a member after the close and has an open the next trading day."""
    _check(opens, members, "members", yes_no=True)
    return members & opens.shift(-1).notna()


def buyable(scores: pd.DataFrame, opens: pd.DataFrame) -> pd.DataFrame:
    """True where a stock has a score after the close and an open price the next trading day.

    An order for a stock that does not open the next day would not be filled, so the pick
    passes to the next name; the random pickers are held to the same.
    """
    _check(opens, scores, "scores")
    return scores.notna() & opens.shift(-1).notna()


def period_growth(opens: pd.DataFrame, hold: int = HOLD, terminal: pd.Series | None = None) -> pd.DataFrame:
    """What 1 put into a stock at the open after each day is worth ``hold`` opens later.

    A purchase whose selling day is past the end of the data is valued on the last day.
    Missing where the stock has no open on the buying day, and on the last day.
    """
    _check(opens)
    marks = _marks(opens, terminal)
    selling = marks.shift(-1 - hold)
    past_end = np.arange(len(opens)) + 1 + hold > len(opens) - 1
    selling.loc[past_end] = np.broadcast_to(marks.iloc[-1].to_numpy(), (int(past_end.sum()), opens.shape[1]))
    return selling / opens.shift(-1)


def top_picks(scores: pd.DataFrame, opens: pd.DataFrame, top: int = TOP, seed: int = SEED) -> list:
    """For each day, the column positions of the ``top`` highest scores among buyable stocks.

    Equal scores are ordered by a draw that depends only on ``seed`` and the day, so a model
    with nothing to say holds a random basket, not the first symbols of the alphabet.
    """
    can = buyable(scores, opens).to_numpy()
    values = scores.to_numpy(dtype=float)
    picks = []
    for row, day in enumerate(scores.index):
        columns = np.flatnonzero(can[row])
        draw = np.random.default_rng([seed, day.toordinal()]).random(len(columns))
        order = np.lexsort((draw, -values[row, columns]))
        picks.append(columns[order[:top]])
    return picks


def run(picks: list, opens: pd.DataFrame, hold: int = HOLD, cost: float = COST,
        start: float = START, terminal: pd.Series | None = None) -> pd.Series:
    """The account's value at each day's open, given each day's picks (column positions).

    ``picks[i]`` is decided after the close of row i. An empty pick leaves the sleeve in cash;
    fewer picks than usual share the sleeve's money equally.
    """
    _check(opens)
    if len(picks) != len(opens):
        raise ValueError("picks needs one entry per day of opens")
    if not 0 <= cost < 1:
        raise ValueError("cost is a share of the traded value, from 0 up to 1")
    raw = opens.to_numpy(dtype=float)
    marks = _marks(opens, terminal).to_numpy(dtype=float)
    cash = [start / hold] * hold
    held = [None] * hold            # per sleeve: (column positions, shares)
    value = np.empty(len(opens))
    for day in range(len(opens)):
        if day >= 1:
            sleeve = (day - 1) % hold
            if held[sleeve] is not None:
                columns, shares = held[sleeve]
                cash[sleeve] += (shares * marks[day, columns]).sum() * (1 - cost)
                held[sleeve] = None
            columns = np.asarray(picks[day - 1], dtype=int)
            if len(columns):
                if np.isnan(raw[day, columns]).any():
                    raise ValueError(f"a pick has no open price on {opens.index[day].date()}")
                bought = cash[sleeve] / (1 + cost)
                held[sleeve] = (columns, bought / len(columns) / raw[day, columns])
                cash[sleeve] = 0.0
        stocks = sum((shares * marks[day, columns]).sum() for columns, shares in filter(None, held))
        value[day] = sum(cash) + stocks
    return pd.Series(value, index=opens.index, name="value")


def account(scores: pd.DataFrame, opens: pd.DataFrame, top: int = TOP, hold: int = HOLD,
            cost: float = COST, start: float = START, terminal: pd.Series | None = None) -> pd.Series:
    """The model's account: each day one sleeve buys the ``top`` highest scores."""
    return run(top_picks(scores, opens, top), opens, hold, cost, start, terminal)


def carried_sales(picks: list, opens: pd.DataFrame, hold: int = HOLD) -> tuple:
    """(positions bought, positions sold or last valued on a day the stock had no open). Report both with a run."""
    if len(picks) != len(opens):
        raise ValueError("picks needs one entry per day of opens")
    raw = opens.to_numpy(dtype=float)
    bought = carried = 0
    for row, columns in enumerate(picks):
        columns = np.asarray(columns, dtype=int)
        bought += len(columns)
        if len(columns):
            carried += int(np.isnan(raw[min(row + 1 + hold, len(opens) - 1), columns]).sum())
    return bought, carried


def pickers(can: pd.DataFrame, opens: pd.DataFrame, top: int = TOP, hold: int = HOLD,
            cost: float = COST, start: float = START, n: int = PICKERS, seed: int = SEED,
            terminal: pd.Series | None = None) -> np.ndarray:
    """The final value of ``n`` accounts that pick ``top`` stocks at random each day.

    ``can`` says which stocks may be drawn: ``tradable(members, opens)``, every member the
    model could have bought, whether or not the model scored it. Same sleeves and costs as
    ``run``; only the last day's value is kept, which is all the comparison needs.
    """
    _check(opens, can, "can", yes_no=True)
    allowed = can.to_numpy()
    if (allowed & opens.shift(-1).isna().to_numpy()).any():
        raise ValueError("can allows a stock with no open the next day: build it with tradable or buyable")
    growth = period_growth(opens, hold, terminal).to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    days = len(opens)
    sleeves = np.full((n, hold), start / hold)
    for row in range(days - 1):
        columns = np.flatnonzero(allowed[row])
        if not len(columns):
            continue
        if len(columns) <= top:
            mean = np.full(n, growth[row, columns].mean())
        else:
            chosen = np.argpartition(rng.random((n, len(columns))), top - 1, axis=1)[:, :top]
            mean = growth[row, columns][chosen].mean(axis=1)
        sold = row + 1 + hold <= days - 1
        sleeves[:, row % hold] *= mean / (1 + cost) * ((1 - cost) if sold else 1.0)
    return sleeves.sum(axis=1)


def hold_one(opens: pd.DataFrame, symbol: str, cost: float = 0.0, start: float = START) -> pd.Series:
    """All the money in one symbol, bought at the second day's open and kept.

    No cost unless asked: the plan charges the index fund nothing, the harder comparison.
    """
    price = opens[symbol]
    if len(price) < 2 or price.isna().any():
        raise ValueError(f"{symbol} needs an open price on every day, and at least two days")
    value = start / (1 + cost) * price / price.iloc[1]
    value.iloc[0] = start
    return value.rename("value")


def equal_weight(members: pd.DataFrame, opens: pd.DataFrame, cost: float = COST,
                 start: float = START, terminal: pd.Series | None = None) -> pd.Series:
    """Every member in equal amounts, set at the second day's open and at each month's first open.

    ``members`` is true where a symbol is in the index after the close of that day. A stock is
    held only if it has an open on the day of the trade. The cost is charged on the value
    traded at each reset.
    """
    _check(opens, members, "members", yes_no=True)
    raw = opens.to_numpy(dtype=float)
    marks = _marks(opens, terminal).to_numpy(dtype=float)
    inside = members.to_numpy()
    months = opens.index.to_period("M")
    shares = np.zeros(opens.shape[1])
    cash = start
    value = np.empty(len(opens))
    for day in range(len(opens)):
        prices = np.where(shares > 0, marks[day], 0.0)
        worth = cash + (shares * prices).sum()
        if day == 1 or (day > 1 and months[day] != months[day - 1]):
            target = inside[day - 1] & ~np.isnan(raw[day])
            if target.any():
                now = shares * prices
                wanted = np.where(target, worth / target.sum(), 0.0)
                # shortcut: the fee is worked out on the trade before the fee is taken off, so
                # it is off by the fee's own share of itself (cost squared); fine at 0.05%
                worth -= cost * np.abs(wanted - now).sum()
                shares = np.where(target, worth / target.sum() / np.where(target, raw[day], 1.0), 0.0)
                cash = 0.0
        value[day] = worth
    return pd.Series(value, index=opens.index, name="value")


def rank_correlation(scores: pd.DataFrame, opens: pd.DataFrame, hold: int = HOLD,
                     terminal: pd.Series | None = None) -> pd.Series:
    """Each day's rank correlation between the scores and the growth that followed.

    Over the buyable scored stocks of the day. A day with fewer than ``MIN_NAMES`` of them, or
    with every score equal, counts as 0: a model that says nothing has ranked nothing, and
    leaving such days out would judge it only on the days it chose to speak. Missing only on
    days whose selling day is past the end of the data.
    """
    can = buyable(scores, opens)
    growth = period_growth(opens, hold, terminal).where(can)
    complete = np.arange(len(opens)) + 1 + hold <= len(opens) - 1
    a = scores.where(can).rank(axis=1)
    b = growth.rank(axis=1)
    a = a.sub(a.mean(axis=1), axis=0)
    b = b.sub(b.mean(axis=1), axis=0)
    spread = np.sqrt((a ** 2).sum(axis=1) * (b ** 2).sum(axis=1))
    result = ((a * b).sum(axis=1) / spread.where(spread > 0)).fillna(0.0)
    result = result.where(can.sum(axis=1) >= MIN_NAMES, 0.0)
    return result.where(complete).rename("rank_correlation")


def block_interval(daily: pd.Series, block: int = BLOCK, draws: int = DRAWS, seed: int = SEED,
                   level: float = 0.95) -> tuple:
    """The mean of ``daily`` and the middle ``level`` of its mean when blocks of days are resampled.

    Blocks are ``block`` rows of the series in order, missing days included, so days that
    overlap in what they measure are drawn together. Returns (mean, low, high).
    """
    if not 0.5 <= level < 1:
        raise ValueError("level is the share inside the interval, from 0.5 up to 1 (0.95, not 0.05)")
    values = daily.to_numpy(dtype=float)
    if np.isnan(values).all():
        raise ValueError("no day has a value")
    starts = np.arange(0, len(values), block)
    sums = np.array([np.nansum(values[s:s + block]) for s in starts])
    counts = np.array([np.count_nonzero(~np.isnan(values[s:s + block])) for s in starts])
    rng = np.random.default_rng(seed)
    drawn = rng.integers(0, len(starts), size=(draws, len(starts)))
    total = counts[drawn].sum(axis=1)
    means = sums[drawn].sum(axis=1) / np.where(total > 0, total, np.nan)
    tail = (1 - level) / 2 * 100
    low, high = np.nanpercentile(means, [tail, 100 - tail])
    return float(np.nanmean(values)), float(low), float(high)

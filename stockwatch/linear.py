"""A linear model on inputs ranked within each day (docs/model_plan.md, readers 1 and 2).

Each input is turned into the stock's place among that day's members, from -0.5 (lowest) to
0.5 (highest), so one wild value cannot steer the fit and every day weighs the same. What is
fitted is the place of the stock's growth over the holding period among the same members.
An input named as plain keeps its size and is only centred on the day's members.
Nothing here is tuned: least squares, no penalty, no settings.
"""
import numpy as np
import pandas as pd

from stockwatch import account, modeltable


def ranked(frame: pd.DataFrame, members: pd.DataFrame, groups: pd.Series | None = None) -> pd.DataFrame:
    """Each day's values among that day's members as places from -0.5 to 0.5, mean 0.

    Missing for a non-member and where the value is missing. Uses only the day's own row.
    With ``groups`` (a group for every company) the place is among the day's members of the
    stock's own group, so a stock is set beside its like.
    """
    if groups is not None:
        if not frame.columns.isin(groups.index).all():
            raise ValueError("a company has no group")
        label = groups.reindex(frame.columns)
        parts = [ranked(frame.loc[:, (label == group).to_numpy()], members.loc[:, (label == group).to_numpy()])
                 for group in label.unique()]
        return pd.concat(parts, axis=1)[frame.columns]
    inside = frame.where(members)
    count = inside.notna().sum(axis=1)
    return (inside.rank(axis=1) - 0.5).div(count.where(count > 0), axis=0) - 0.5


def centred(frame: pd.DataFrame, members: pd.DataFrame) -> pd.DataFrame:
    """Each day's values among that day's members less their mean: the size is kept, where a
    place keeps only the order. For an input that is already on a common scale."""
    inside = frame.where(members)
    return inside.sub(inside.mean(axis=1), axis=0)


def design(inputs: dict, members: pd.DataFrame, plain=(), groups: pd.Series | None = None, level=()) -> tuple:
    """Every input ranked (within ``groups`` when given; or only centred, for the names in
    ``plain``; or left as it is, for the names in ``level``), and where a stock has any input
    of its own at all.

    A ``level`` input says something about the day, the same for every stock: ranking or
    centring it would wipe it out. It can change what another input means (for trees); it
    cannot by itself tell two stocks of a day apart, so it does not make a stock known.

    A missing input counts as the middle (0), so a stock short of history is judged on the
    inputs it has. Every input must have the days and companies of ``members`` in the same
    order: the fit lines them up by position.
    """
    if not set(plain) | set(level) <= set(inputs) or set(plain) & set(level):
        raise ValueError(f"plain and level each name inputs that are there, and none twice: {sorted(plain)}, {sorted(level)}")
    for name, frame in inputs.items():
        if not (frame.index.equals(members.index) and frame.columns.equals(members.columns)):
            raise ValueError(f"input {name} does not have the days and companies of members, in the same order")
    places = {name: frame.where(members) if name in level else centred(frame, members) if name in plain
              else ranked(frame, members, groups) for name, frame in inputs.items()}
    known = sum(frame.notna() for name, frame in places.items() if name not in level) > 0
    return {name: frame.fillna(0.0) for name, frame in places.items()}, known


def rows(table: dict, inputs: dict, start: str, end: str, hold: int = account.HOLD, plain=(),
         groups: pd.Series | None = None, level=()) -> tuple:
    """What a model is fitted on, from the decisions of ``start`` to ``end``: one row per stock
    and day with its inputs as ``design`` gives them, and the place of the growth that followed.

    Only a purchase whose selling day is on or before ``end`` is used, and growth is worked
    out on the frames cut at ``end``, so no price after ``end`` can reach a fit. Growth is
    ranked among the stocks ``predict`` would score and the account could buy: among all of
    them, whatever ``groups`` does to the inputs, because the account buys from all.
    """
    opens = table["opens"].loc[start:end]
    members = table["members"].loc[start:end]
    terminal = modeltable.terminal_values(table["closes"].loc[start:end], table["terminal_table"])
    sold = np.arange(len(opens)) + 1 + hold <= len(opens) - 1
    if not sold.any():
        raise ValueError("no purchase is bought and sold between start and end")
    places, known = design({name: frame.loc[start:end] for name, frame in inputs.items()}, members, plain, groups, level)
    can = account.tradable(members, opens) & known
    growth = ranked(account.period_growth(opens, hold, terminal), can)[sold]
    use = growth.notna().to_numpy()
    columns = [places[name][sold].to_numpy()[use] for name in inputs]
    if not all(column.any() for column in columns):
        raise ValueError("an input is missing, or the same for every stock, on every row it would be fitted on")
    return np.column_stack(columns), growth.to_numpy()[use]


def fit(table: dict, inputs: dict, start: str, end: str, hold: int = account.HOLD, plain=(),
        groups: pd.Series | None = None, level=()) -> pd.Series:
    """Least-squares weights, one per input, on ``rows``."""
    made, growth = rows(table, inputs, start, end, hold, plain, groups, level)
    return pd.Series(np.linalg.lstsq(made, growth, rcond=None)[0], index=list(inputs), name="weight")


def predict(inputs: dict, members: pd.DataFrame, weights: pd.Series, plain=(),
            groups: pd.Series | None = None, level=()) -> pd.DataFrame:
    """The model's score for each member and day: the weighted sum of its ranked inputs.

    Missing for a non-member and for a stock with every input missing that day.
    """
    if list(weights.index) != list(inputs):
        raise ValueError("the weights and the inputs do not name the same things in the same order")
    places, known = design(inputs, members, plain, groups, level)
    return sum(places[name] * weights[name] for name in inputs).where(known)

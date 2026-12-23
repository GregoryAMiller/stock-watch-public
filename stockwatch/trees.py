"""Boosted trees on the same rows as the linear model (docs/model_plan.md, a model with no text).

A linear fit gives each input one weight whatever the others say. Trees can find that an
input matters only beside another: a fall that is bought back when the stock has been calm,
and not when it has been wild. The rows, the ranking of inputs and of growth, and every rule
about time are ``linear``'s; only the fit differs. The settings are fixed here and not tuned:
shallow trees, many stocks to a leaf and a small step, because the thing predicted is mostly
noise. No early stopping: it would hold out rows at random across time. The seed matters above
200,000 rows, where the library draws rows to set its bins; a reviewer found that another seed
moves the ranking measure by about 0.0005 but changes three of a day's ten names, so an
account's figure is partly the seed's.
"""
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from stockwatch import account, linear

SETTINGS = {"max_depth": 3, "learning_rate": 0.05, "max_iter": 300, "min_samples_leaf": 500,
            "early_stopping": False, "random_state": account.SEED}


def fit(table: dict, inputs: dict, start: str, end: str, hold: int = account.HOLD, plain=(),
        groups: pd.Series | None = None, level=()) -> HistGradientBoostingRegressor:
    """The trees fitted on ``linear.rows`` of ``start`` to ``end``."""
    made, growth = linear.rows(table, inputs, start, end, hold, plain, groups, level)
    model = HistGradientBoostingRegressor(**SETTINGS).fit(made, growth)
    model.inputs_ = list(inputs)        # the columns it was fitted on, in order: predict checks them
    return model


def predict(inputs: dict, members: pd.DataFrame, model: HistGradientBoostingRegressor, plain=(),
            groups: pd.Series | None = None, level=()) -> pd.DataFrame:
    """The trees' score for each member and day; missing for a non-member and for a stock with
    every input missing that day."""
    if list(inputs) != model.inputs_:
        raise ValueError("the trees and the inputs do not name the same things in the same order")
    places, known = linear.design(inputs, members, plain, groups, level)
    stacked = pd.concat({name: places[name].stack(future_stack=True) for name in inputs}, axis=1)
    scores = pd.Series(model.predict(stacked.to_numpy()), index=stacked.index).unstack()
    return scores.reindex(index=members.index, columns=members.columns).where(known)

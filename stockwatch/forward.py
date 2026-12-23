"""The forward paper account (docs/model_plan.md, "The trading rule", "Changes" 11, 22 and 24).

A model is frozen once, before its first forward day: its recipe and the weights fitted on
every day up to the end of validation are written to a tracked file, and its look of kind
"forward" is logged. From then on ``step`` runs after each trading day's close, with that
day's price file, and adds one line to the ledger: the names the frozen model ranks highest
that day, and what $500 is worth at that day's open in the account and in the two holdings.
A line is never rewritten, and nothing is fitted again. ``file_day`` says which day's price
file a line was worked out from: a later day than its own marks a line caught up afterwards,
which the membership and corporate-action tables as they were by then may have shaped.

``python -m stockwatch.forward freeze <run> <recipe> <first day>`` and
``python -m stockwatch.forward step <run> <day>``; a missed day is caught up, in order, with
``step <run> <day> <a later day whose price file exists>``.
"""
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from stockwatch import account, holdout, linear, modelrun

FIT_END = modelrun.PERIODS["validation"][1]     # the frozen weights use no day after validation (plan, "Changes" 22)
LEDGER = Path(__file__).with_name("forward_ledger.csv")
LEDGER_COLUMNS = ["run", "day", "ranked", "account", "spy", "equal_weight", "file_day", "written_utc"]
RANKED = 2 * account.TOP        # names kept per day: an order for one that does not open passes to the next
DRIFT = 0.01                    # how far an old line may sit from what today's prices give before the step stops
# what a recipe feeds the linear model, from the table: its inputs, and linear's other words
RECIPES = {"prices": lambda table: (table["inputs"], {})}


def frozen_path(run: str) -> Path:
    return Path(__file__).with_name(f"forward_{run}.json")


def _first_day(first_day, today=None) -> pd.Timestamp:
    """The ledger's first day, which must lie after the holdout and, when frozen, not in the past."""
    first = pd.Timestamp(first_day).normalize()
    if first <= pd.Timestamp(modelrun.PERIODS["holdout"][1]):
        raise ValueError("the first forward day is after the holdout")
    if today is not None and first < pd.Timestamp(today).normalize():
        raise ValueError("a model is frozen before its first forward day, not after it")
    return first


def freeze(run: str, recipe: str, first_day: str, table: dict, who: str = "lead", path: Path | None = None,
           looks_path: Path = holdout.LOOKS_PATH, today=None) -> dict:
    """Fit ``recipe`` on ``table`` up to ``FIT_END``, write the frozen model and log its forward look.

    ``table`` is the model table cut before the holdout: nothing after validation is in the
    weights. ``first_day`` is the first day the ledger may have a line for: today (New York) or
    later. Either both the file and the look are left behind, or neither.
    """
    path = path or frozen_path(run)
    today = today or pd.Timestamp.now(tz="America/New_York").tz_localize(None)
    if path.exists():
        raise FileExistsError(f"{path.name} exists: a frozen model is never written twice")
    if recipe not in RECIPES:
        raise ValueError(f"recipe is one of {sorted(RECIPES)}")
    if table["opens"].index[-1] != pd.Timestamp(FIT_END):
        raise ValueError(f"freeze on the table cut before the holdout: its last day must be {FIT_END}")
    first = _first_day(first_day, today)
    inputs, words = RECIPES[recipe](table)
    weights = linear.fit(table, inputs, modelrun.PERIODS["development"][0], FIT_END, **words)
    frozen = {"run": run, "recipe": recipe, "fitted_to": FIT_END, "first_day": f"{first:%Y-%m-%d}",
              "weights": {name: float(weight) for name, weight in weights.items()},
              "frozen_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    with open(path, "x", encoding="utf-8", newline="\n") as file:       # "x": never over a file that appeared meanwhile
        file.write(json.dumps(frozen, indent=2) + "\n")
    try:
        holdout.log_look(f"forward-{run}", run, who, f"the forward ledger of the frozen {recipe} model, from {frozen['first_day']}",
                         kind="forward", path=looks_path)
    except BaseException:
        path.unlink()       # no look, so no frozen model: the name is free to try again
        raise
    return frozen


def read_ledger(path: Path = LEDGER) -> pd.DataFrame:
    """The ledger, every column as text but the day."""
    if not path.exists():
        return pd.DataFrame(columns=LEDGER_COLUMNS).astype({"day": "datetime64[us]"})
    rows = pd.read_csv(path, dtype=str, keep_default_na=False)
    if list(rows.columns) != LEDGER_COLUMNS:
        raise ValueError(f"{path.name} must have exactly the columns {LEDGER_COLUMNS}")
    rows["day"] = pd.to_datetime(rows["day"], format="%Y-%m-%d")
    in_order = all(days.is_monotonic_increasing for _, days in rows.groupby("run")["day"])
    if rows.duplicated(["run", "day"]).any() or not in_order:
        raise ValueError(f"{path.name} holds a day twice or out of order for one run")
    return rows


def ranked_names(scores: pd.Series, day: pd.Timestamp, count: int = RANKED, seed: int = account.SEED) -> list:
    """The ``count`` highest-scored names of the day, best first; equal scores in an order drawn
    from the seed and the day alone (not the very draw of ``account.top_picks``, which is made
    over the stocks known to open the next day)."""
    known = scores.dropna()
    draw = np.random.default_rng([seed, day.toordinal()]).random(len(known))
    order = np.lexsort((draw, -known.to_numpy()))
    return list(known.index[order[:count]])


def values(table: dict, days: pd.DatetimeIndex, ranked: list) -> pd.DataFrame:
    """What $500 is worth at each of ``days``' opens: in the account that buys, at each next open,
    the first ten of that day's ``ranked`` names that open; in the index fund; and in the
    equal-weight holding. ``ranked[i]`` belongs to ``days[i]``; the last day's is not traded yet.

    A held stock with no bar is worth its last open, on the day and ever after: whether it has
    stopped for good cannot be known on the day, and a line must not change when it is known.
    """
    opens, members = table["opens"].loc[days], table["members"].loc[days]
    picks = []
    for position, names in enumerate(ranked):
        if position + 1 == len(days):
            picks.append(np.array([], dtype=int))
            continue
        opened = [name for name in names if not np.isnan(opens[name].iloc[position + 1])]
        picks.append(opens.columns.get_indexer(opened[:account.TOP]))
    if len(days) == 1:          # the first day: nothing is bought yet and each holds its $500
        return pd.DataFrame(account.START, index=days, columns=["account", "spy", "equal_weight"])
    market = table["market"].loc[days]
    return pd.DataFrame({"account": account.run(picks, opens), "spy": account.hold_one(market, market.columns[0]),
                         "equal_weight": account.equal_weight(members, opens)})


def step(run: str, day: str, table: dict, frozen: dict, path: Path = LEDGER) -> dict | None:
    """Add the line of ``day`` to the ledger and return it; None when the line is already there.

    ``table`` is the whole model table of a price file that reaches ``day``, read through the
    run's forward look; everything after ``day`` in it is cut off first, so a day caught up
    late gets the line it would have got. The names come from the frozen weights and the
    inputs known at ``day``'s close.
    """
    day = pd.Timestamp(day)
    if frozen["run"] != run:
        raise ValueError(f"the frozen model is {frozen['run']!r}, not {run!r}")
    if day not in table["opens"].index:
        raise ValueError(f"{day:%Y-%m-%d} is not a trading day of the table (it ends on "
                         f"{table['opens'].index[-1]:%Y-%m-%d}): run the day's collector first")
    file_day = table["opens"].index[-1]
    table = {**table, **{name: table[name].loc[:day] for name in ("opens", "closes", "volume", "market", "members")},
             "inputs": {name: frame.loc[:day] for name, frame in table["inputs"].items()}}
    index = table["opens"].index
    first = _first_day(frozen["first_day"])             # checked again: the file is tracked, and could be edited
    if day < first:
        raise ValueError(f"{day:%Y-%m-%d} is before the ledger's first day, {first:%Y-%m-%d}")
    ledger = read_ledger(path)
    mine = ledger[ledger["run"] == run]
    if (mine["day"] == day).any():
        return None
    days = index[index >= first]
    if list(mine["day"]) != list(days[:-1]):
        raise ValueError(f"the ledger of {run!r} must hold every trading day from {first:%Y-%m-%d} to the day before "
                         f"{day:%Y-%m-%d}, and nothing else: run the missing days in order")
    inputs, words = RECIPES[frozen["recipe"]](table)
    weights = pd.Series(frozen["weights"])
    if list(weights.index) != list(inputs):
        raise ValueError("the frozen weights and the recipe's inputs do not name the same things in the same order")
    members = table["members"].loc[[day]]
    scores = linear.predict({name: frame.loc[[day]] for name, frame in inputs.items()}, members, weights, **words).iloc[0]
    scores = scores[table["opens"].loc[day].notna()]            # a stock with no bar today cannot be ordered tonight
    ranked = [names.split() for names in mine["ranked"]] + [ranked_names(scores, day)]
    worth = values(table, days, ranked)
    old = worth.iloc[:-1]
    for column in ("account", "spy", "equal_weight"):
        written = mine[column].astype(float).to_numpy()
        if not (np.abs(old[column].to_numpy() / written - 1) <= DRIFT).all():      # a value that is not a number fails too
            raise ValueError(f"an old {column} line is more than {DRIFT:.0%} from what today's prices give: "
                             "the price history changed; nothing is written")
    line = {"run": run, "day": f"{day:%Y-%m-%d}", "ranked": " ".join(ranked[-1]),
            "account": f"{worth['account'].iloc[-1]:.2f}", "spy": f"{worth['spy'].iloc[-1]:.2f}",
            "equal_weight": f"{worth['equal_weight'].iloc[-1]:.2f}", "file_day": f"{file_day:%Y-%m-%d}",
            "written_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    holdout._append(path, LEDGER_COLUMNS, line)
    return line


def main(words: list) -> str:
    if len(words) == 4 and words[0] == "freeze":
        frozen = freeze(words[1], words[2], words[3], modelrun.load_table())
        return f"frozen {frozen['run']}: {frozen['recipe']} fitted to {frozen['fitted_to']}, ledger from {frozen['first_day']}"
    if len(words) in (3, 4) and words[0] == "step":
        run, day = words[1], words[2]
        frozen = json.loads(frozen_path(run).read_text(encoding="utf-8"))
        line = step(run, day, modelrun.load_table(f"forward-{run}", run, words[-1]), frozen)
        if line is None:
            return f"{run} {day}: the line is already in the ledger"
        return f"{run} {day}: account {line['account']}, fund {line['spy']}, equal weight {line['equal_weight']}"
    raise SystemExit("usage: python -m stockwatch.forward freeze <run> <recipe> <first day> | "
                     "step <run> <day> [<the later day whose price file to read, to catch up>]")


if __name__ == "__main__":
    import sys

    print(main(sys.argv[1:]))

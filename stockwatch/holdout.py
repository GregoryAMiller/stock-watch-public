"""The lock on the holdout and forward periods, and the log of model runs (docs/model_plan.md).

Prices on or after ``HOLDOUT_START`` are evidence. Code that scores a model gets its prices
through ``release``, which cuts them off before that day unless the look was written into the
log first, for that run. Both logs are tracked files, so every look and every attempt is in
the history.

Pass ``release`` prices, never something worked out from them: a frame of returns that
followed holds later prices in its last rows, and cutting rows would not remove them.
"""
import csv
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

HOLDOUT_START = pd.Timestamp("2025-01-21")
MAX_LOOKS = 5
MAX_LEDGERS = 5     # forward ledgers: each opens every price to its own command, so they are few
KINDS = ("holdout", "forward")      # a forward look is the daily ledger's; it is not one of the five
PERIODS = ("development", "validation", "holdout", "forward")
LOOKS_PATH = Path(__file__).with_name("holdout_reads.csv")
LOOK_COLUMNS = ["look", "kind", "when_utc", "run", "who", "why"]
RUNS_PATH = Path(__file__).with_name("model_runs.csv")
RUN_COLUMNS = ["run", "when_utc", "period", "look", "inputs", "reader", "model", "settings", "days",
               "rank_correlation", "rank_low", "rank_high", "account", "spy", "equal_weight",
               "pickers_95", "note"]
_RUN_NEEDED = ["run", "when_utc", "period"]


def _rows(path: Path, columns: list, needed: list) -> list:
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != columns:
            raise ValueError(f"{path.name} must have exactly the columns {columns}")
        rows = list(reader)
    for number, row in enumerate(rows, 2):
        if None in row or None in row.values() or not all(row[column].strip() for column in needed):
            raise ValueError(f"{path.name} line {number} is not a whole row")
    return rows


def _append(path: Path, columns: list, row: dict) -> None:
    if set(row) != set(columns):
        raise ValueError(f"a row of {path.name} needs exactly {columns}")
    new = not path.exists()
    if not new and not path.read_bytes().endswith(b"\n"):
        raise ValueError(f"{path.name} does not end with a new line: a row added now would join the last one")
    with open(path, "a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, columns, lineterminator="\n")
        if new:
            writer.writeheader()
        writer.writerow(row)


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def looks(path: Path = LOOKS_PATH) -> list:
    """The rows of the look log."""
    rows = _rows(path, LOOK_COLUMNS, LOOK_COLUMNS)
    names = [row["look"] for row in rows]
    if any(row["kind"] not in KINDS for row in rows) or len(set(names)) != len(names):
        raise ValueError(f"{path.name} holds a look of an unknown kind, or one name twice")
    return rows


def log_look(look: str, run: str, who: str, why: str, kind: str = "holdout", path: Path = LOOKS_PATH) -> int:
    """Write a look into the log before it happens. Returns how many holdout looks there are now.

    A look is for one run: the measures of that one model, however often they are worked out.
    The 5% of the plan's tests is divided by the number returned.
    """
    logged = looks(path)
    for value in (look, run, who, why):
        if not value or value != value.strip():
            raise ValueError("a look needs a name, the run it tests, who asks and why, with no space at either end")
    if kind not in KINDS:
        raise ValueError(f"kind is one of {KINDS}")
    if look in {row["look"] for row in logged}:
        raise ValueError(f"the look {look!r} is already in the log")
    used = sum(row["kind"] == "holdout" for row in logged)
    ledgers = [row for row in logged if row["kind"] == "forward"]
    if kind == "forward" and any(row["run"] == run for row in ledgers):
        raise PermissionError(f"the forward ledger of {run!r} is logged once, and it is already there")
    if kind == "forward" and len(ledgers) >= MAX_LEDGERS:
        raise PermissionError(f"the plan allows {MAX_LEDGERS} forward ledgers and all are started")
    if kind == "holdout":
        if used >= MAX_LOOKS:
            raise PermissionError(f"the plan allows {MAX_LOOKS} looks at the holdout and all are used")
        used += 1
    _append(path, LOOK_COLUMNS, {"look": look, "kind": kind, "when_utc": _now(), "run": run, "who": who, "why": why})
    return used


def holdout_number(look: str | None, path: Path = LOOKS_PATH) -> int:
    """Which of the plan's looks at the holdout ``look`` is, 1 for the first. A forward ledger's
    look is none of them: it opens the prices to its command, never to a score of the holdout."""
    number = 0
    for row in looks(path):
        number += row["kind"] == "holdout"
        if row["look"] == look:
            if row["kind"] != "holdout":
                raise PermissionError(f"the look {look!r} is a forward ledger's: it may not score the holdout")
            return number
    raise PermissionError(f"the look {look!r} is not in {path.name}: log it before scoring the holdout")


def release(prices: pd.DataFrame, look: str | None = None, run: str | None = None,
            path: Path = LOOKS_PATH) -> pd.DataFrame:
    """``prices`` (one row per day) up to the day before the holdout, or all of it for a logged look of ``run``."""
    index = prices.index
    if not isinstance(index, pd.DatetimeIndex) or index.tz is not None or not (index == index.normalize()).all():
        raise ValueError("prices must be indexed by trading day, with no time of day and no time zone")
    if look is None:
        return prices.loc[index < HOLDOUT_START]
    for row in looks(path):
        if row["look"] == look:
            if row["run"] != run:
                raise PermissionError(f"the look {look!r} was logged for the run {row['run']!r}, not {run!r}")
            return prices.copy()
    raise PermissionError(f"the look {look!r} is not in {path.name}: log it before reading the holdout")


def log_run(row: dict, path: Path = RUNS_PATH, looks_path: Path = LOOKS_PATH) -> None:
    """Add one attempt to the run log. ``row`` has every column of ``RUN_COLUMNS`` but ``when_utc``.

    A run scored on the holdout or forward period must name a look that was logged for it.
    """
    runs = _rows(path, RUN_COLUMNS, _RUN_NEEDED)
    name = row.get("run", "")
    if not name or name != name.strip():
        raise ValueError("a run needs a name, with no space at either end")
    if name in {old["run"] for old in runs}:
        raise ValueError(f"the run {name!r} is already in the log")
    if row.get("period") not in PERIODS:
        raise ValueError(f"period is one of {PERIODS}")
    if row["period"] in KINDS:
        if not any(look["look"] == row.get("look") and look["run"] == name and look["kind"] == row["period"]
                   for look in looks(looks_path)):
            raise PermissionError(f"a run on the {row['period']} period needs a look logged for it first")
    elif row.get("look"):
        raise ValueError("only a run on the holdout or forward period names a look")
    _append(path, RUN_COLUMNS, {**row, "when_utc": _now()})


def attempts(path: Path = RUNS_PATH) -> int:
    """How many attempts the run log holds."""
    return len(_rows(path, RUN_COLUMNS, _RUN_NEEDED))

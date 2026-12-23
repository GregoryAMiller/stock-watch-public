"""The scheduled job (Q7, Q12): bring the data up to the last weekday, then write each forward
ledger's missing lines.

``python -m stockwatch.daily`` is what the owner's computer runs each weekday morning, before
the New York open. It runs the collector for the weekday before today (New York); if that was
a trading day, every frozen model's ledger gets the lines it lacks, oldest first, from that
day's price file. One line per run goes to ``data/daily.log``. It fits nothing and prints no
price: only counts, days and what the ledgers hold.
"""
import json
import time
from pathlib import Path

import pandas as pd

from stockwatch import forward, modelrun

LOG_PATH = Path(__file__).resolve().parents[1] / "data" / "daily.log"
ZONE = "America/New_York"


def previous_weekday(today: pd.Timestamp) -> str:
    """The last Monday-to-Friday day before ``today``. A holiday among them is found out by the
    collector, which then writes no price file."""
    day = pd.Timestamp(today).normalize() - pd.Timedelta(days=1)
    while day.dayofweek >= 5:
        day -= pd.Timedelta(days=1)
    return f"{day:%Y-%m-%d}"


def frozen_models(folder: Path | None = None) -> list:
    """Every frozen model, by name."""
    folder = folder or Path(forward.__file__).parent
    return [json.loads(path.read_text(encoding="utf-8")) for path in sorted(folder.glob("forward_*.json"))]


def catch_up(frozen: dict, table: dict, ledger_path: Path | None = None) -> list:
    """Write the lines ``frozen``'s ledger lacks, oldest first, from ``table``; the days written."""
    ledger_path = ledger_path or forward.LEDGER
    run = frozen["run"]
    index = table["opens"].index
    have = set(forward.read_ledger(ledger_path).query("run == @run")["day"])
    days = [day for day in index[index >= pd.Timestamp(frozen["first_day"])] if day not in have]
    for day in days:
        forward.step(run, f"{day:%Y-%m-%d}", table, frozen, path=ledger_path)
    return [f"{day:%Y-%m-%d}" for day in days]


def run(today: pd.Timestamp, fields: dict | None = None, collect_day=None, load_table=None, models=None,
        price_file=None, ledger_path=None) -> dict:
    """One morning's work, written into ``fields`` (its log line) as it goes, so a morning that
    fails still says how far it got. A ledger that fails is named and the others still get
    their lines; the failure is raised at the end. The last five arguments stand in for the
    collector, the table loader, the frozen models, the price file's path and the ledger in tests."""
    from stockwatch import sp500

    fields = {} if fields is None else fields
    day = previous_weekday(today)
    fields["D"] = day
    if collect_day is None:
        from stockwatch import collect

        collect_day = lambda last_day: collect.main([last_day])
    collect_day(day)
    path = price_file(day) if price_file else sp500.MODEL_DIR / f"prices_daily_{day}.csv.gz"
    if not path.exists():
        fields["ledgers"] = "no trading day"
        return fields
    load_table = load_table or modelrun.load_table
    written, failed = {}, []
    for frozen in (frozen_models() if models is None else models):
        name = frozen["run"]
        try:
            if pd.Timestamp(day) < pd.Timestamp(frozen["first_day"]):
                written[name] = "not started"
            else:
                table = load_table(f"forward-{name}", name, day)
                written[name] = " ".join(catch_up(frozen, table, ledger_path)) or "up to date"
        except Exception as error:      # this ledger's trouble is not another's: carry on, and fail at the end
            written[name] = f"FAILED {type(error).__name__}"
            failed.append(f"{name}: {type(error).__name__}: {error}")
        fields["ledgers"] = "; ".join(f"{run}: {days}" for run, days in written.items())
    fields.setdefault("ledgers", "none frozen")
    if failed:
        raise RuntimeError("; ".join(failed))
    return fields


def main(today=None, log_path: Path | None = None, **stand_ins) -> None:
    """Run the morning and add its line to the log; the error, if any, is raised after the line is written."""
    now = pd.Timestamp.now(tz="UTC").floor("s")
    fields = {"run_utc": f"{now:%Y-%m-%dT%H:%M:%SZ}"}
    began = time.monotonic()
    try:
        run(now.tz_convert(ZONE).tz_localize(None) if today is None else today, fields, **stand_ins)
        fields["status"] = "ok"
    except BaseException as error:      # SystemExit too, should a step end that way
        fields["status"] = "failed"
        fields["error"] = f"{type(error).__name__}: {error}".replace("\n", " ")[:300]
        raise
    finally:
        fields["seconds"] = round(time.monotonic() - began)
        line = " ".join(f"{name}={json.dumps(str(value))}" for name, value in fields.items())
        print(line)
        log_path = log_path or LOG_PATH
        log_path.parent.mkdir(exist_ok=True)
        with open(log_path, "a", encoding="utf-8", newline="\n") as log:
            log.write(line + "\n")


if __name__ == "__main__":
    main()

"""S&P 500 membership by date (task Q1): fja05680/sp500's history, checked against Wikipedia.

``python -m stockwatch.sp500`` downloads the pinned copy of each into data/raw/sp500/ (a saved
file is read, not fetched again), prints the member counts on month ends since 2016, and writes
the disagreements with Wikipedia's table of changes to data/model/sp500_disagreements.csv.
Wikipedia lists announced changes with future dates; rows dated after today are left out.
Both sources are approved in docs/data_sources.md.
"""
import re
from pathlib import Path

import pandas as pd

from stockwatch.download import fetch

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "sp500"
MODEL_DIR = ROOT / "data" / "model"
CORRECTIONS_PATH = ROOT / "stockwatch" / "sp500_corrections.csv"
# Pinned, so a rerun reads the same lists; move a pin forward to take in later changes
REPO_COMMIT = "a2430f2af0c79ddf0748e91de11bdeb1616ab5a7"      # 2026-09-07 update
HISTORY_URL = (f"https://raw.githubusercontent.com/fja05680/sp500/{REPO_COMMIT}/"
               "S%26P%20500%20Historical%20Components%20%26%20Changes%20%28Updated%29.csv")
WIKI_REVISION = 1391748949                                   # 2026-12-15T21:13:48Z
WIKI_URL = ("https://en.wikipedia.org/w/index.php?title=Historical_components_of_the_S%26P_500"
            f"&action=raw&oldid={WIKI_REVISION}")
HEADERS = {"User-Agent": "research-client"}
SINCE = "2016-01-01"
NEAR = 10       # calendar days within which two sources' dates for one change are the same change
TICKER = r"[A-Z][A-Z.]*"


def _check_history(body: bytes) -> None:
    if not body.startswith(b"date,tickers\n"):
        raise ValueError("not the membership history: its first line is not 'date,tickers'")


def _check_wiki(body: bytes) -> None:
    if b'id="changes"' not in body:
        raise ValueError("not the Wikipedia page with the table of changes")


def load_history(path) -> pd.DataFrame:
    """The membership history: one row per date on which the list changed, ``tickers`` a frozenset."""
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    if list(table.columns) != ["date", "tickers"]:
        raise ValueError(f"{path} must have the columns date, tickers")
    dates = pd.to_datetime(table["date"], format="%Y-%m-%d")
    if not dates.is_monotonic_increasing or dates.duplicated().any():
        raise ValueError(f"{path}: the dates must rise, each once")
    lists = table["tickers"].str.split(",")
    if (lists.map(len) != lists.map(lambda t: len(set(t)))).any():
        raise ValueError(f"{path}: a ticker appears twice on one date")
    return pd.DataFrame({"date": dates, "tickers": lists.map(frozenset)})


def _day(moment) -> pd.Timestamp:
    """A date, or a timezone-aware moment taken as its New York day (UTC's date can be a day late)."""
    moment = pd.Timestamp(moment)
    return moment.tz_convert("America/New_York").tz_localize(None).normalize() if moment.tz else moment


def members(history: pd.DataFrame, day) -> set:
    """The members on ``day``: the last list dated on or before it.

    shortcut: a day after the history's last change gets its last list; pass the history through
    extend() to take in Wikipedia's later changes, and move REPO_COMMIT forward now and then.
    """
    at = history["date"].searchsorted(_day(day), side="right") - 1
    if at < 0:
        raise ValueError(f"{day} is before the history's first date {history['date'].iloc[0]:%Y-%m-%d}")
    return set(history["tickers"].iloc[at])


def ever_members(history: pd.DataFrame, start, end) -> list:
    """Every ticker that was a member on some day from ``start`` to ``end``, sorted."""
    inside = history[(history["date"] > pd.Timestamp(start)) & (history["date"] <= pd.Timestamp(end))]
    return sorted(members(history, start).union(*inside["tickers"]))


def month_end_counts(history: pd.DataFrame, start, end) -> pd.Series:
    """The number of members on each month's last weekday."""
    days = pd.date_range(start, end, freq="BME")
    return pd.Series([len(members(history, day)) for day in days], index=days)


def wiki_changes(text: str, today) -> pd.DataFrame:
    """Wikipedia's table of changes: date, added, removed, reason; rows dated after ``today`` left out."""
    start = text.index('id="changes"')
    # the table's own close: a line that is "|}", not a template's "|}}"
    table = text[start:start + re.search(r"\n\|\}(?!\})", text[start:]).start()]
    rows = []
    for chunk in table.split("\n|-")[1:]:
        lines = [line for line in chunk.strip("\n").split("\n") if line.startswith("|")]
        if not lines:
            continue        # a header row: its lines start with "!"
        # most rows put one cell on a line; a few put several, split by "||", or leave a stray "|"
        cells = [cell.strip(" |") for line in lines for cell in line.lstrip("|").split("||")]
        # the refs cell is the seventh; a few rows have none
        if len(cells) not in (6, 7):
            raise ValueError(f"a row of the changes table has {len(cells)} cells, not 6 or 7: {cells[:3]}")
        for ticker in (cells[1], cells[3]):
            if ticker and not re.fullmatch(TICKER, ticker):
                raise ValueError(f"a ticker cell that is not a plain ticker: {ticker!r}")
        rows.append({"date": pd.to_datetime(cells[0], format="%B %d, %Y"), "added": cells[1],
                     "removed": cells[3], "reason": cells[5]})
    out = pd.DataFrame(rows, columns=["date", "added", "removed", "reason"])
    out = out[out["date"] <= pd.Timestamp(today)]
    return out.sort_values("date", kind="stable", ignore_index=True)


CORRECTION_COLUMNS = ["ticker", "from", "to", "action", "into", "evidence", "source"]


def load_corrections(path=None) -> pd.DataFrame:
    """The tracked corrections to the history file: drop a ticker's membership on the days from..to,
    or rename it there to the ticker that traded then. Each row names a second source."""
    table = pd.read_csv(path or CORRECTIONS_PATH, dtype=str, keep_default_na=False)
    if list(table.columns) != CORRECTION_COLUMNS:
        raise ValueError(f"the corrections must have the columns {CORRECTION_COLUMNS}")
    if not table["action"].isin(["drop", "rename"]).all():
        raise ValueError("a correction's action is drop or rename")
    if ((table["evidence"] == "") | (table["source"] == "")).any():
        raise ValueError("every correction needs its evidence and its source")
    if ((table["action"] == "rename") != (table["into"] != "")).any():
        raise ValueError("a rename names the ticker it renames into, and only a rename does")
    for column in ("from", "to"):
        table[column] = pd.to_datetime(table[column], format="%Y-%m-%d")
    if (table["from"] > table["to"]).any():
        raise ValueError("a correction's from is after its to")
    return table


def correct(history: pd.DataFrame, corrections: pd.DataFrame) -> pd.DataFrame:
    """The history with each correction applied on the days from..to. A correction the file does
    not bear out (the ticker not a member there, a rename into a member) raises."""
    lists = dict(zip(history["date"], history["tickers"]))
    last = history["date"].iloc[-1]
    for row in corrections.rename(columns={"from": "start"}).itertuples(index=False):
        end = row.to + pd.Timedelta(days=1)
        if end > last:
            raise ValueError(f"{row.ticker}: a correction must end before the history's last date")
        # a list starts on each boundary, so the change stays inside from..to
        for day in (row.start, end):
            if day not in lists:
                lists[day] = frozenset(members(history, day))
        for day in [d for d in lists if row.start <= d <= row.to]:
            tickers = set(lists[day])
            if row.ticker not in tickers:
                raise ValueError(f"{row.ticker} is not a member on {day:%Y-%m-%d}: the correction does not fit the file")
            tickers.discard(row.ticker)
            if row.action == "rename":
                if row.into in tickers:
                    raise ValueError(f"{row.into} is already a member on {day:%Y-%m-%d}")
                tickers.add(row.into)
            lists[day] = frozenset(tickers)
        history = pd.DataFrame({"date": sorted(lists), "tickers": [lists[d] for d in sorted(lists)]})
    return history


def extend(history: pd.DataFrame, wiki: pd.DataFrame) -> pd.DataFrame:
    """The history with Wikipedia's changes dated after its last date applied, one new row per date,
    as the history's own maintainer updates it. A removal of a ticker that is not a member raises."""
    current, rows = set(history["tickers"].iloc[-1]), []
    for date, group in wiki[wiki["date"] > history["date"].iloc[-1]].groupby("date"):
        gone = set(group["removed"]) - {""}
        if not gone <= current:
            raise ValueError(f"Wikipedia removes non-members on {date:%Y-%m-%d}: {sorted(gone - current)}")
        current = (current - gone) | (set(group["added"]) - {""})
        rows.append({"date": date, "tickers": frozenset(current)})
    return pd.concat([history, pd.DataFrame(rows, columns=["date", "tickers"])], ignore_index=True)


def history_changes(history: pd.DataFrame) -> pd.DataFrame:
    """One row per ticker added or removed on a date of the history."""
    rows = []
    for before, (date, after) in zip(history["tickers"], history[["date", "tickers"]].iloc[1:].itertuples(index=False)):
        rows += [{"date": date, "ticker": t, "change": "added"} for t in sorted(after - before)]
        rows += [{"date": date, "ticker": t, "change": "removed"} for t in sorted(before - after)]
    return pd.DataFrame(rows, columns=["date", "ticker", "change"])


def compare(history: pd.DataFrame, wiki: pd.DataFrame, since) -> pd.DataFrame:
    """Every change since ``since`` on which the two disagree: Wikipedia's changes the history has on
    another date or not at all (within NEAR days), and the history's changes Wikipedia lacks."""
    ours = history_changes(history)
    theirs = pd.concat([wiki[["date", "added"]].rename(columns={"added": "ticker"}).assign(change="added"),
                        wiki[["date", "removed"]].rename(columns={"removed": "ticker"}).assign(change="removed")])
    # Wikipedia's changes after the history's last date are not disagreements: extend() applies them
    theirs = theirs[(theirs["ticker"] != "") & (theirs["date"] <= history["date"].iloc[-1])]
    near = pd.Timedelta(days=NEAR)
    rows = []
    for side, table, other, missing in (("wikipedia", theirs, ours, "not in the history within 10 days"),
                                        ("history", ours, theirs, "not on Wikipedia within 10 days")):
        for date, ticker, change in table[table["date"] >= pd.Timestamp(since)].itertuples(index=False):
            same = other[(other["ticker"] == ticker) & (other["change"] == change)]
            off = (same["date"] - date)[(same["date"] - date).abs() <= near]
            if off.empty:
                rows.append({"side": side, "date": date, "ticker": ticker, "change": change, "what": missing,
                             "days_off": pd.NA})
            elif side == "wikipedia" and not (off == pd.Timedelta(0)).any():
                days = int(off.iloc[off.abs().argmin()].days)
                rows.append({"side": side, "date": date, "ticker": ticker, "change": change, "days_off": days,
                             "what": f"history has it {abs(days)} days {'later' if days > 0 else 'earlier'}"})
    out = pd.DataFrame(rows, columns=["side", "date", "ticker", "change", "what", "days_off"])
    return out.astype({"days_off": "Int64"}).sort_values(["date", "side", "ticker"], ignore_index=True)


def sources(today) -> tuple:
    """(history, Wikipedia's changes up to ``today``) from the pinned copies, fetched once."""
    history_path = RAW_DIR / f"sp500_history_{REPO_COMMIT[:10]}.csv"
    wiki_path = RAW_DIR / f"wikipedia_sp500_changes_{WIKI_REVISION}.wiki"
    fetch(HISTORY_URL, history_path, HEADERS, _check_history)
    text = fetch(WIKI_URL, wiki_path, HEADERS, _check_wiki, pause=1.0).decode("utf-8")
    return load_history(history_path), wiki_changes(text, today)


def membership(today) -> pd.DataFrame:
    """The membership lists the model uses: the history with the tracked corrections, then
    Wikipedia's later changes, applied."""
    history, wiki = sources(today)
    return extend(correct(history, load_corrections()), wiki)


def main() -> None:
    today = pd.Timestamp.now(tz="America/New_York").strftime("%Y-%m-%d")
    history, wiki = sources(today)
    print(f"history: {len(history)} dates, {history['date'].iloc[0]:%Y-%m-%d} to {history['date'].iloc[-1]:%Y-%m-%d}; "
          f"Wikipedia: {len(wiki)} changes up to {today}")
    # the history as its source has it is what is compared; members come from it plus Wikipedia's later changes
    current = extend(history, wiki)
    print(f"applied {len(current) - len(history)} later dates of Wikipedia changes, up to {current['date'].iloc[-1]:%Y-%m-%d}")
    counts = month_end_counts(current, SINCE, today)
    print(f"members on month ends since {SINCE}: {counts.min()} to {counts.max()}; outside 500 to 506: "
          f"{ {f'{d:%Y-%m-%d}': int(n) for d, n in counts[(counts < 500) | (counts > 506)].items()} }")
    print(f"every member since {SINCE}: {len(ever_members(current, SINCE, today))} tickers")
    report = compare(history, wiki, SINCE)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    out = MODEL_DIR / "sp500_disagreements.csv"
    report.assign(date=report["date"].dt.strftime("%Y-%m-%d")).to_csv(out, index=False, lineterminator="\n")
    print(f"disagreements since {SINCE}: {len(report)} -> {out}")
    print(report.groupby(["side", "what"]).size().to_string() if len(report) else "none")


if __name__ == "__main__":
    main()

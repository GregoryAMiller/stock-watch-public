"""SEC EDGAR for task C2: the ticker-to-CIK table, each company's submissions files and its filings.

``python -m stockwatch.sec ciks <calls or candidate file> ...`` saves the SEC's current ticker
list under data/raw/sec/ and writes ``stockwatch/ciks.csv`` from it (only when that file does
not exist yet); the tickers the list lacks are printed, to be looked up by name and added by hand.

``python -m stockwatch.sec <events file> <prices file>`` downloads the submissions of every CIK
in ``stockwatch/ciks.csv`` and writes ``data/stage2/flags.csv``: the 8-K flag and the market-move
flag of every event. It refuses to run until ``ACCEPTANCE_ZONE`` holds the answer of the check in
docs/apis.md 2.6. How it is done: docs/runbooks/stage2_daily.md (C2); the calls: docs/apis.md 2.
"""
import json
import re
import time
from pathlib import Path

import pandas as pd

from stockwatch.download import fetch

ROOT = Path(__file__).resolve().parents[1]
TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/"
RAW_DIR = ROOT / "data" / "raw" / "sec"
SUBMISSIONS_DIR = RAW_DIR / "submissions"
CIKS_PATH = ROOT / "stockwatch" / "ciks.csv"
CIK_COLUMNS = ["ticker", "cik", "company", "from", "to", "note"]
FILING_COLUMNS = ["cik", "form", "accepted_utc", "filing_date", "accession", "items"]
PAUSE = 0.2         # seconds before each request: about 5 a second, half the SEC's limit (docs/apis.md 2.1)
LEAD = pd.Timedelta(days=7)     # the filings must start this long before the first event (docs/apis.md 2.7)
ZONES = ("America/New_York", "UTC")
# The clock of acceptanceDateTime in the submissions files, one of ZONES: UTC, from the check in
# docs/apis.md 2.6 on 2026-12-19 (six 8-Ks, each 4 or 5 hours after its index page's Eastern time).
ACCEPTANCE_ZONE = "UTC"


def load_ciks(path: Path = CIKS_PATH) -> pd.DataFrame:
    """The tracked ticker-to-CIK table, checked: the CIK as 10 digits of text, and for each ticker
    one row, or several whose New York day spans (``from`` to ``to``, both inclusive, blank for no
    bound) do not overlap: a company that changed CIK has a row for each."""
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    if list(table.columns) != CIK_COLUMNS:
        raise ValueError(f"{path} must have the columns {CIK_COLUMNS}")
    bad = table[~table["ticker"].str.fullmatch(r"[A-Z.]+")]
    if len(bad):
        raise ValueError(f"{path}: a ticker is capital letters (and dots) only: {bad['ticker'].tolist()}")
    bad = table[~table["cik"].str.fullmatch(r"\d{10}")]
    if len(bad):
        raise ValueError(f"{path}: a CIK is 10 digits with its leading zeros: {bad['ticker'].tolist()}")
    if (table["company"] == "").any():
        raise ValueError(f"{path}: every row needs its company's name")
    for column in ("from", "to"):
        bad = table[(table[column] != "") & ~table[column].str.fullmatch(r"\d{4}-\d{2}-\d{2}")]
        if len(bad) or pd.to_datetime(table[column].replace("", None), format="%Y-%m-%d", errors="coerce").isna().sum() \
                != (table[column] == "").sum():
            raise ValueError(f"{path}: {column} is a day as YYYY-MM-DD or blank")
    # YYYY-MM-DD compares as text; a blank bound is open
    start = table["from"].where(table["from"] != "", "0000-00-00")
    end = table["to"].where(table["to"] != "", "9999-99-99")
    if (start > end).any():
        raise ValueError(f"{path}: from is after to: {table.loc[start > end, 'ticker'].tolist()}")
    for ticker, rows in pd.DataFrame({"ticker": table["ticker"], "start": start, "end": end}).groupby("ticker"):
        rows = rows.sort_values("start")
        if (rows["start"].iloc[1:].to_numpy() <= rows["end"].iloc[:-1].to_numpy()).any():
            raise ValueError(f"{path}: the spans of {ticker} overlap (a ticker appears twice for one day)")
    return table.astype("str")


def cik_on(ciks: pd.DataFrame, ticker: str, day: str):
    """The CIK of ``ticker`` on the New York ``day`` (YYYY-MM-DD): the row whose span holds it.
    None when the ticker has no row; "" when it has rows but none holds the day."""
    rows = ciks[ciks["ticker"] == ticker]
    if rows.empty:
        return None
    held = rows[((rows["from"] == "") | (rows["from"] <= day)) & ((rows["to"] == "") | (rows["to"] >= day))]
    return held["cik"].iloc[0] if len(held) else ""


def _check_tickers(body: bytes) -> None:
    rows = json.loads(body)
    if not isinstance(rows, dict) or not rows or not all({"cik_str", "ticker", "title"} <= set(row) for row in rows.values()):
        raise ValueError("not the SEC's ticker list")


def draft_ciks(body: bytes, tickers: list, source: str) -> tuple:
    """Rows of the CIK table for the ``tickers`` that the SEC's list ``body`` holds, and the
    tickers it lacks (renamed or delisted symbols: look those up by name, docs/apis.md 2.2)."""
    _check_tickers(body)
    listed = {row["ticker"]: row for row in json.loads(body).values()}
    found = [{"ticker": t, "cik": f"{int(listed[t]['cik_str']):010d}", "company": listed[t]["title"],
              "from": "", "to": "", "note": source} for t in sorted(set(tickers)) if t in listed]
    lacking = sorted(set(tickers) - set(listed))
    return pd.DataFrame(found, columns=CIK_COLUMNS).astype("str"), lacking


def _check_submissions(body: bytes) -> None:
    data = json.loads(body)
    arrays = data.get("filings", {}).get("recent") if isinstance(data, dict) else None
    if not isinstance(arrays, dict) or "acceptanceDateTime" not in arrays:
        raise ValueError("not a submissions file: no filings.recent.acceptanceDateTime")


def _check_older(body: bytes) -> None:
    data = json.loads(body)
    if not isinstance(data, dict) or "acceptanceDateTime" not in data:
        raise ValueError("not an older submissions file: no acceptanceDateTime")


def download_submissions(ciks: list, first_day: str, folder: Path, headers: dict, *, day: str = None,
                         sleep=time.sleep) -> list:
    """Each company's submissions file, and the older files listed in it only where the recent
    filings start later than a week before ``first_day`` (docs/apis.md 2.7). Files are named by
    the download ``day`` (today in New York by default); a saved file is read, not fetched again."""
    day = day or pd.Timestamp.now(tz="America/New_York").strftime("%Y-%m-%d")
    need = (pd.Timestamp(first_day) - LEAD).strftime("%Y-%m-%d")
    paths = []
    for cik in ciks:
        path = folder / f"CIK{cik}_{day}.json"
        data = json.loads(fetch(f"{SUBMISSIONS_URL}CIK{cik}.json", path, headers, _check_submissions,
                                pause=PAUSE, sleep=sleep))
        paths.append(path)
        dates = data["filings"]["recent"]["filingDate"]
        if dates and min(dates) <= need:
            continue
        for entry in data["filings"].get("files", []):
            if entry["filingTo"] < need:
                continue
            name = entry["name"]
            path = folder / f"{name.removesuffix('.json')}_{day}.json"
            fetch(f"{SUBMISSIONS_URL}{name}", path, headers, _check_older, pause=PAUSE, sleep=sleep)
            paths.append(path)
    return paths


def filings(paths: list, zone: str) -> pd.DataFrame:
    """One row per filing in the saved submissions files, read with acceptanceDateTime's clock
    in ``zone`` (the answer of docs/apis.md 2.6), sorted by acceptance time."""
    if zone not in ZONES:
        raise ValueError(f"the zone of acceptanceDateTime must be one of {ZONES}, settled by docs/apis.md 2.6")
    parts = []
    for path in paths:
        data = json.loads(Path(path).read_bytes())
        arrays = data["filings"]["recent"] if "filings" in data else data
        cik = re.match(r"CIK(\d{10})", Path(path).name).group(1)
        parts.append(pd.DataFrame({"cik": cik, "accession": arrays["accessionNumber"], "form": arrays["form"],
                                   "filing_date": arrays["filingDate"], "accepted": arrays["acceptanceDateTime"],
                                   "items": arrays["items"]}, dtype="str"))
    rows = pd.concat(parts, ignore_index=True).drop_duplicates()
    # the recent and older files can list one filing both; listed twice differently is bad data.
    # A joint filing is in each company's files, once for each CIK.
    twice = rows.duplicated(["cik", "accession"])
    if twice.any():
        raise ValueError(f"an accession number has two different rows: {rows.loc[twice, 'accession'].tolist()}")
    if (rows["accepted"] == "").any():
        raise ValueError(f"filings without an acceptance time: {rows.loc[rows['accepted'] == '', 'accession'].tolist()}")
    # the Z is not trusted: it is written whatever the clock (docs/apis.md 2.6)
    clock = pd.to_datetime(rows["accepted"].str.removesuffix("Z"), format="ISO8601")
    # tz_localize raises on the hour the clocks go back; EDGAR is shut then, so a raise means bad data
    rows["accepted_utc"] = clock.dt.tz_localize(zone).dt.tz_convert("UTC").astype("datetime64[us, UTC]")
    rows["filing_date"] = pd.to_datetime(rows["filing_date"], format="%Y-%m-%d")
    return rows.sort_values(["accepted_utc", "accession"], ignore_index=True)[FILING_COLUMNS]


def _headers() -> dict:
    from stockwatch.env import read_key

    # a generic label, then the contact the SEC asks for; never printed (docs/apis.md 2.1)
    return {"User-Agent": f"research {read_key('SEC_CONTACT_EMAIL')}"}


def _write_ciks(inputs: list) -> None:
    if CIKS_PATH.exists():
        raise SystemExit(f"{CIKS_PATH} exists: it is kept by hand now; add a row there")
    tickers = pd.concat([pd.read_csv(p, usecols=["ticker"], dtype=str, keep_default_na=False)["ticker"] for p in inputs])
    day = pd.Timestamp.now(tz="America/New_York").strftime("%Y-%m-%d")
    path = RAW_DIR / f"company_tickers_{day}.json"
    body = fetch(TICKERS_URL, path, _headers(), _check_tickers, pause=PAUSE)
    found, lacking = draft_ciks(body, tickers.tolist(), path.name)
    found.to_csv(CIKS_PATH, index=False, lineterminator="\n")
    print(f"{tickers.nunique()} tickers: {len(found)} from {path.name} -> {CIKS_PATH}; "
          f"{len(lacking)} to look up by name and add by hand: {lacking}")


def main(argv: list) -> None:
    from stockwatch import events
    from stockwatch.prices import load_returns

    if argv[:1] == ["ciks"] and len(argv) > 1:
        return _write_ciks([Path(arg) for arg in argv[1:]])
    if len(argv) != 2:
        raise SystemExit("usage: python -m stockwatch.sec ciks <calls file> [...]\n"
                         "       python -m stockwatch.sec <events file> <prices file>")
    if ACCEPTANCE_ZONE is None:
        raise SystemExit("run the check in docs/apis.md 2.6 by hand on one filing and set sec.ACCEPTANCE_ZONE first")
    events_path, prices_path = Path(argv[0]), Path(argv[1])
    table = events.read_events(events_path)
    ciks = load_ciks()
    returns = load_returns(prices_path, events.MARKET)
    calendar = pd.DatetimeIndex(returns.index)
    wanted = sorted(set(ciks.loc[ciks["ticker"].isin(table["ticker"]), "cik"]))
    paths = download_submissions(wanted, table["event_date"].min().strftime("%Y-%m-%d"), SUBMISSIONS_DIR, _headers())
    print(f"{len(wanted)} companies, {len(paths)} files, {sum(p.stat().st_size for p in paths)} bytes in {SUBMISSIONS_DIR}")
    flags = events.filing_flags(table, filings(paths, ACCEPTANCE_ZONE), ciks, calendar)
    moves = events.market_move(table, returns, events.MARKET)
    flags = flags.join(moves[["market_move", "market_reason", "market_z"]])
    # every event carries each flag or the reason it could not be computed
    assert (flags["k8"].notna() | (flags["k8_reason"] != "")).all()
    assert (flags["market_move"].notna() | (flags["market_reason"] != "")).all()
    flags = flags.assign(events_sha256=events._sha256(events_path), prices_sha256=events._sha256(prices_path))
    events.STAGE2_DIR.mkdir(parents=True, exist_ok=True)
    out = flags.assign(event_date=flags["event_date"].dt.strftime("%Y-%m-%d"))
    out.to_csv(events.STAGE2_DIR / "flags.csv", index=False, lineterminator="\n")
    print(f"{len(flags)} events: 8-K flag {int(flags['k8'].sum())}, market flag {int(flags['market_move'].sum())}, "
          f"both {int((flags['k8'] & flags['market_move']).sum())}")
    print("empty 8-K flag:", flags.loc[flags["k8"].isna(), "k8_reason"].value_counts().to_dict(),
          "empty market flag:", flags.loc[flags["market_move"].isna(), "market_reason"].value_counts().to_dict())


if __name__ == "__main__":
    import sys

    main(sys.argv[1:])

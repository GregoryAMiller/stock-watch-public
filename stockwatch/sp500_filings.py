"""SEC 8-K filings of every company of stockwatch/sp500_companies.csv (Q3 of the S&P 500 model).

``python -m stockwatch.sp500_filings <D>`` downloads the submissions files (and the older files back
to 2016) of every CIK in ``stockwatch/sp500_ciks.csv`` into data/raw/sec/submissions/ (a saved file is
read, not fetched again), and writes:

- ``data/model/sec_8k_<D>.csv``: one row per (company, 8-K or 8-K/A) accepted from 2016-01-01 to the
  end of D in New York, with its item codes and acceptance time (UTC);
- ``data/model/items/sec_8k.parquet``: the same filings as items (``stockwatch/items.py``);
- ``data/model/q3_action_checks_<D>.csv``: each unconfirmed row of ``stockwatch/sp500_actions.csv``
  with the 8-K item 2.01 (spin-offs) or 1.03 (new series) the company filed near its date, if any;
- ``data/model/q3_201_not_in_actions_<D>.csv``: the item 2.01 filings of member days with no row of
  the actions table near them, candidates for missed spin-offs.

Only the 8-Ks filed on a day the company is a member go into the items file: outside its rows a
company's ticker can be another company's (Gardner Denver filed as IR while IR was Ingersoll-Rand).

It prints counts only. The CIK table is tracked and kept by hand: one row per (company key, CIK),
several where a new parent company took over the filings (XOM, DIS, AVGO, ...), and one row with a
blank CIK and the reason where no SEC filer was found. ``cik_from``/``cik_to`` bound the New York
days a CIK's filings are the company's, where the CIK was another company's before (JCI's is Tyco's
until the 2016 merger). How it was made: docs/runbooks/stage6_model_data.md (Q3).
"""
import json
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

from stockwatch import corporate_actions, model_prices, sec
from stockwatch.download import fetch
from stockwatch.items import validate, write_items

CIKS_PATH = Path(__file__).resolve().parent / "sp500_ciks.csv"
CIK_COLUMNS = ["company", "cik", "cik_from", "cik_to", "sec_name", "how", "note"]
# ticker list: a ticker of the company in the SEC's ticker list of 2026-12-19; name: its name (from
# Wikipedia's changes table) in the SEC's name list; by hand: picked by name among the SEC's filers.
# Each company's CIKs were checked against their filings: 10-K, 10-Q and 8-K filings within 120 days of
# both ends of the company's span and no gap over 200 days inside it (docs/runbooks/stage6_model_data.md)
HOWS = ("ticker list", "name", "by hand")
# 8-K12B and 8-K12G3: a successor's 8-K on the day it takes over a registrant (PSKY 2025-08-07)
FORMS = ("8-K", "8-K/A", "8-K12B", "8-K12B/A", "8-K12G3", "8-K12G3/A")
START = "2016-01-01"
FIRST_DAY = "2016-01-04"        # the first day of the company table
ZONE = "America/New_York"
TABLE_COLUMNS = ["company", "ticker", "member", "cik", "accession", "form", "items", "accepted_utc", "filing_date"]
# an action's 8-K: accepted from BEFORE days before the action's date to AFTER days after it, in New York
BEFORE, AFTER = 5, 7
CHECKS = {"spin_off": "2.01", "split_or_spin": "2.01", "new_series": "1.03"}
assert set(CHECKS) == set(corporate_actions.KINDS)
ITEMS_PATH = model_prices.MODEL_DIR / "items" / "sec_8k.parquet"


def load_ciks(companies: pd.DataFrame, path: Path = CIKS_PATH) -> pd.DataFrame:
    """The tracked CIK table, checked: every company key of ``companies``, each with one or more
    10-digit CIKs carrying the SEC's name and how each was found, or with one row of a blank CIK and
    the reason in ``note``. ``cik_from`` and ``cik_to`` are YYYY-MM-DD or blank (open)."""
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    if list(table.columns) != CIK_COLUMNS:
        raise ValueError(f"{path} must have the columns {CIK_COLUMNS}")
    if table.duplicated(["company", "cik"]).any():
        raise ValueError(f"{path}: a company has a CIK twice: {table.loc[table.duplicated(['company', 'cik']), 'company'].tolist()}")
    keys = set(companies["company"])
    if set(table["company"]) != keys:
        raise ValueError(f"{path}: companies missing {sorted(keys - set(table['company']))}, "
                         f"unknown {sorted(set(table['company']) - keys)}")
    found = table["cik"] != ""
    bad = table[found & ~table["cik"].str.fullmatch(r"\d{10}")]
    if len(bad):
        raise ValueError(f"{path}: a CIK is 10 digits with its leading zeros: {bad['company'].tolist()}")
    bad = table[found & (~table["how"].isin(HOWS) | (table["sec_name"] == ""))]
    if len(bad):
        raise ValueError(f"{path}: a found CIK needs the SEC's name and a how of {HOWS}: {bad['company'].tolist()}")
    bad = table[~found & ((table["note"] == "") | (table["how"] != "") | (table["sec_name"] != ""))]
    if len(bad):
        raise ValueError(f"{path}: a blank CIK has only the reason, in note: {bad['company'].tolist()}")
    for column in ("cik_from", "cik_to"):
        bad = table[(table[column] != "") & ~table[column].str.fullmatch(r"\d{4}-\d{2}-\d{2}")]
        if len(bad) or (~found & (table[column] != "")).any():
            raise ValueError(f"{path}: {column} is YYYY-MM-DD on a found CIK, or blank: {bad['company'].tolist()}")
        pd.to_datetime(table.loc[table[column] != "", column], format="%Y-%m-%d")
    bounded = (table["cik_from"] != "") & (table["cik_to"] != "")
    if (table.loc[bounded, "cik_from"] > table.loc[bounded, "cik_to"]).any():
        raise ValueError(f"{path}: cik_from is after cik_to")
    blank = set(table.loc[~found, "company"])
    bad = table[table["company"].isin(blank) & found]
    if len(bad):
        raise ValueError(f"{path}: a company with a blank CIK has no other row: {bad['company'].tolist()}")
    return table


def eight_ks(filings: pd.DataFrame, ciks: pd.DataFrame, companies: pd.DataFrame, last_day: str) -> pd.DataFrame:
    """The 8-Ks and 8-K/As in ``filings`` (``sec.filings``) accepted from START to the end of
    ``last_day`` in New York, one row per company. Where one filing reaches several company keys (two
    share classes under one CIK, a company that changed its key, a joint filing of two CIKs such as
    Dow Inc and Dow Chemical), it goes to the keys with a row on its New York day, else to the key with
    the nearest row; ``ticker`` is that row's, ``member`` whether the filing's day is in it. A CIK's
    filings count for a company only from its ``cik_from`` to its ``cik_to``."""
    end = (pd.Timestamp(last_day) + pd.Timedelta(days=1)).tz_localize(ZONE)
    rows = filings[filings["form"].isin(FORMS) & (filings["accepted_utc"] >= pd.Timestamp(START, tz=ZONE))
                   & (filings["accepted_utc"] < end)]
    rows = rows.merge(ciks.loc[ciks["cik"] != "", ["cik", "company", "cik_from", "cik_to"]], on="cik")
    rows = rows.assign(day=rows["accepted_utc"].dt.tz_convert(ZONE).dt.tz_localize(None).dt.normalize())
    rows = rows[((rows["cik_from"] == "") | (rows["day"] >= pd.to_datetime(rows["cik_from"].replace("", None))))
                & ((rows["cik_to"] == "") | (rows["day"] <= pd.to_datetime(rows["cik_to"].replace("", None))))]
    # a filing made jointly by a company's old and new parent is that company's once
    rows = rows.drop_duplicates(["company", "accession"])
    spans = companies[["company", "ticker", "from", "to"]]
    near = rows.reset_index(names="row").merge(spans, on="company")
    # days from the filing's day to the row's from..to; 0 inside it
    near["distance"] = ((near["from"] - near["day"]).dt.days.clip(lower=0)
                        + (near["day"] - near["to"]).dt.days.clip(lower=0))
    # per filing: each key's nearest row, then the keys at the filing's smallest distance
    near = near.sort_values(["row", "distance", "from"]).drop_duplicates(["row", "company"])
    best = near.groupby("accession")["distance"].transform("min")
    out = near[near["distance"] == best].assign(member=lambda frame: frame["distance"] == 0)
    twice = out.duplicated(["accession", "ticker"])
    if twice.any():
        raise ValueError(f"a filing went to two companies under one ticker: {out.loc[twice, 'accession'].tolist()}")
    return out.sort_values(["accepted_utc", "accession", "company"], ignore_index=True)[TABLE_COLUMNS]


def as_items(table: pd.DataFrame) -> pd.DataFrame:
    """The 8-K table's member-day rows as items: one per (filing, ticker), the item codes as its text."""
    table = table[table["member"]]
    extra = [json.dumps({"cik": r.cik, "company": r.company, "filing_date": r.filing_date.strftime("%Y-%m-%d"),
                         "form": r.form, "items": r.items}, sort_keys=True) for r in table.itertuples()]
    items = pd.DataFrame({
        "source": pd.Series("sec_8k", index=table.index, dtype="str"),
        "item_id": table["accession"].astype("str"),
        "symbol": table["ticker"].astype("str"),
        "published_utc": table["accepted_utc"].astype("datetime64[us, UTC]"),
        "time_known": pd.Series(True, index=table.index, dtype="bool"),
        "first_seen_utc": pd.Series(pd.NaT, index=table.index, dtype="datetime64[us, UTC]"),
        "kind": pd.Series("filing", index=table.index, dtype="str"),
        "text": table["items"].astype("str"),
        "extra": pd.Series(extra, index=table.index, dtype="str"),
    })
    validate(items)
    return items


def _with_item(table: pd.DataFrame, code: str) -> pd.DataFrame:
    days = table["accepted_utc"].dt.tz_convert(ZONE).dt.tz_localize(None).dt.normalize()
    has = table["items"].str.split(",").map(lambda codes: code in [c.strip() for c in codes]).astype(bool)
    return table[has].assign(day=days[has])


def check_actions(actions: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """Each unconfirmed action with the company's 8-Ks carrying its kind's item (CHECKS) accepted
    from BEFORE days before to AFTER days after its date: ``accessions`` and ``filed`` ("" for none)."""
    todo = actions[actions["confirmed"] == "no"].copy()
    found = []
    for row in todo.itertuples():
        date = pd.Timestamp(row.date)
        hits = _with_item(table[table["company"] == row.company], CHECKS[row.kind])
        hits = hits[(hits["day"] >= date - pd.Timedelta(days=BEFORE)) & (hits["day"] <= date + pd.Timedelta(days=AFTER))]
        found.append((CHECKS[row.kind], ";".join(hits["accession"]), ";".join(hits["day"].dt.strftime("%Y-%m-%d"))))
    todo["item"], todo["accessions"], todo["filed"] = (list(c) for c in zip(*found)) if found else ([], [], [])
    return todo.reset_index(drop=True)


def unlisted_201(table: pd.DataFrame, actions: pd.DataFrame, companies: pd.DataFrame) -> pd.DataFrame:
    """The item 2.01 filings accepted on a member day of their company with no row of ``actions`` for
    that company from AFTER days before to BEFORE days after the filing's day."""
    hits = _with_item(table, "2.01")
    member = hits.reset_index(names="row").merge(companies[["company", "from", "to"]], on="company")
    member = member[(member["day"] >= member["from"]) & (member["day"] <= member["to"])].drop_duplicates("row")
    dates = actions.assign(date=pd.to_datetime(actions["date"], format="%Y-%m-%d"))[["company", "date"]]
    pairs = member[["row", "company", "day"]].merge(dates, on="company")
    near = pairs[(pairs["date"] >= pairs["day"] - pd.Timedelta(days=AFTER))
                 & (pairs["date"] <= pairs["day"] + pd.Timedelta(days=BEFORE))]["row"]
    out = member[~member["row"].isin(near)]
    return out.drop(columns=["row", "from", "to"]).reset_index(drop=True)


def cik_windows(ciks: pd.DataFrame, companies: pd.DataFrame, last_day: str, first_filed: pd.Series) -> pd.DataFrame:
    """The New York days each (company, CIK) row's filings are the company's and complete: from
    FIRST_DAY, ``cik_from`` or the CIK's first 8-K (``first_filed``, a New York day by CIK; before it
    the filer did not yet report, as a spin-off before its first day), to ``last_day``, or ``cik_to``. Where company keys hold one CIK one after the other
    (UA_2016 then UA, CHK then EXE, AA_2016 then ARNC_2020 then HWM), the earlier key's window ends on
    its last day and the later key's starts the next day. Keys that hold it at the same time (two share
    classes) both get the whole window."""
    found = ciks[ciks["cik"] != ""]
    spans = companies.groupby("company").agg(start=("from", "min"), end=("to", "max"))
    rows = found.join(spans, on="company")
    rows["from"] = pd.to_datetime(rows["cik_from"].replace("", FIRST_DAY), format="%Y-%m-%d")
    # a CIK with no 8-K at all has no window
    rows["from"] = rows["from"].where(rows["from"] >= rows["cik"].map(first_filed), rows["cik"].map(first_filed))
    rows["to"] = pd.to_datetime(rows["cik_to"].replace("", last_day), format="%Y-%m-%d").clip(upper=pd.Timestamp(last_day))
    for _, keys in rows.groupby("cik"):
        for i in keys.index:
            earlier = keys[keys["end"] < keys.at[i, "start"]]
            later = keys[keys["start"] > keys.at[i, "end"]]
            if len(earlier):
                rows.at[i, "from"] = max(rows.at[i, "from"], earlier["end"].max() + pd.Timedelta(days=1))
            if len(later):
                rows.at[i, "to"] = min(rows.at[i, "to"], keys.at[i, "end"])
    rows = rows[rows["from"].notna() & (rows["from"] <= rows["to"])]
    return rows[["company", "cik", "from", "to"]].reset_index(drop=True)


def first_filed(filings: pd.DataFrame, whole: set) -> pd.Series:
    """Each CIK's first 8-K (FORMS) in ``filings``, as a New York day, for the CIKs in ``whole``,
    whose whole filing history is in ``filings``; FIRST_DAY for the others, which filed before the
    saved files start (shortcut: such a CIK counts as reporting 8-Ks from FIRST_DAY even if it filed
    only 6-Ks then, as NXPI did until 2019; fetch its older files if that matters)."""
    rows = filings[filings["form"].isin(FORMS)]
    first = rows["accepted_utc"].dt.tz_convert(ZONE).dt.tz_localize(None).dt.normalize().groupby(rows["cik"]).min()
    return first.where(first.index.isin(list(whole)), pd.Timestamp(FIRST_DAY))


def whole_histories(paths: list) -> set:
    """The CIKs whose saved files (``saved_paths``) hold every filing they ever made: their main file
    lists no older file that is not among ``paths``."""
    names = {Path(path).name for path in paths}
    whole = set()
    for path in paths:
        path = Path(path)
        if "-submissions-" in path.name:
            continue
        day = path.stem.split("_")[-1]
        listed = json.loads(path.read_bytes())["filings"].get("files", [])
        if all(f"{entry['name'].removesuffix('.json')}_{day}.json" in names for entry in listed):
            whole.add(path.name[3:13])
    return whole


def coverage(windows: pd.DataFrame) -> pd.DataFrame:
    """Per company, the stretches of days its windows cover, overlapping or touching ones joined."""
    out = []
    named = windows.rename(columns={"from": "begin", "to": "end"}).sort_values(["company", "begin"])
    for company, rows in named.groupby("company", sort=True):
        start, end = None, None
        for row in rows.itertuples():
            if start is not None and row.begin <= end + pd.Timedelta(days=1):
                end = max(end, row.end)
                continue
            if start is not None:
                out.append((company, start, end))
            start, end = row.begin, row.end
        out.append((company, start, end))
    return pd.DataFrame(out, columns=["company", "from", "to"])


def company_filings(filings: pd.DataFrame, windows: pd.DataFrame) -> pd.DataFrame:
    """Every 8-K and 8-K/A in ``filings`` (``sec.filings``) that is a company's: accepted on a New
    York day inside one of the company's CIK windows. A filing that reaches two keys (two share
    classes, a joint filing of two CIKs) is a row of each; one row per (company, accession). An old and
    a new parent count once because the CIK table hands the company from one to the other on one day."""
    rows = filings[filings["form"].isin(FORMS)]
    rows = rows.assign(day=rows["accepted_utc"].dt.tz_convert(ZONE).dt.tz_localize(None).dt.normalize())
    rows = rows.merge(windows, on="cik")
    rows = rows[(rows["day"] >= rows["from"]) & (rows["day"] <= rows["to"])]
    rows = rows.drop_duplicates(["company", "accession"]).assign(items=rows["items"].str.replace(" ", ""))
    return rows.sort_values(["company", "accepted_utc", "accession"], ignore_index=True)[
        ["company", "accession", "form", "items", "accepted_utc"]]


FEED_DIR = sec.RAW_DIR / "latest_8k"
# EDGAR's latest filings, 8-Ks and their amendments, newest first; it reaches about two business days back
FEED_URL = ("https://www.sec.gov/cgi-bin/browse-edgar?action=getcurrent&type=8-K&company=&dateb=&owner=include"
            "&start={start}&count=100&output=atom")
FEED_PAGE = 100
FEED_MAX = 2000         # entries; the feed measured 2026-12-19 ends after about 500
_ATOM = "{http://www.w3.org/2005/Atom}"
_FEED_NAME = re.compile(r"getcurrent_8-K_(?P<stamp>\d{8}T\d{6}Z)_s(?P<start>\d{4})\.xml$")
FEED_COLUMNS = ["cik", "accession", "form", "accepted_utc"]


def _check_feed(body: bytes) -> None:
    if ET.fromstring(body).tag != f"{_ATOM}feed":
        raise ValueError(f"not EDGAR's latest-filings feed: {body[:120]!r}")


def feed_entries(body: bytes) -> pd.DataFrame:
    """One row per entry of a page of the latest-filings feed: cik (the filer's, 10 digits), accession,
    form, accepted_utc (the entry's ``updated``, the acceptance time with its offset). An entry without
    one of them raises: the feed's layout has changed."""
    rows = []
    for entry in ET.fromstring(body).iter(f"{_ATOM}entry"):
        cik = re.search(r"\((\d{10})\)", entry.findtext(f"{_ATOM}title", ""))
        accession = re.search(r"accession-number=(\d{10}-\d{2}-\d{6})", entry.findtext(f"{_ATOM}id", ""))
        category = entry.find(f"{_ATOM}category")
        updated = entry.findtext(f"{_ATOM}updated", "")
        if not (cik and accession and category is not None and category.get("term") and updated):
            raise ValueError("a feed entry lacks its CIK, accession, form or time")
        moment = pd.Timestamp(updated)
        if moment.tz is None:
            raise ValueError(f"a feed entry's time has no offset: {updated}")
        rows.append((cik.group(1), accession.group(1), category.get("term"), moment.tz_convert("UTC")))
    out = pd.DataFrame(rows, columns=FEED_COLUMNS)
    out["accepted_utc"] = pd.to_datetime(out["accepted_utc"], utc=True)
    return out


# EDGAR's business days are weekdays that are not federal holidays (Columbus and Veterans Day included).
# shortcut: a day the government closes by order (a national day of mourning) is not in this calendar,
# add it here if one comes up
_HOLIDAYS = set(USFederalHolidayCalendar().holidays("2015-01-01", "2040-12-31"))


def edgar_open(day: pd.Timestamp) -> bool:
    """Whether EDGAR files on ``day`` (a date without a time)."""
    return day.weekday() < 5 and day not in _HOLIDAYS


def visible_until(moment: pd.Timestamp) -> pd.Timestamp:
    """The latest time up to which every 8-K accepted is taken to be in the feed at ``moment``: the
    moment itself from 06:00 to 17:30 New York on an EDGAR business day, else the last business day's
    17:30. A filing accepted after 17:30 is dated the next business day, and the feed may list it only
    from 06:00 that day. New York clock times, so a change of the clocks moves nothing."""
    local = moment.tz_convert(ZONE).tz_localize(None)
    day = local.normalize()
    if edgar_open(day) and day + pd.Timedelta(hours=6) <= local < day + pd.Timedelta(hours=17, minutes=30):
        return moment
    if local < day + pd.Timedelta(hours=17, minutes=30):
        day -= pd.Timedelta(days=1)
    while not edgar_open(day):
        day -= pd.Timedelta(days=1)
    return (day + pd.Timedelta(hours=17, minutes=30)).tz_localize(ZONE).tz_convert("UTC")


def read_feed(folder: Path = None) -> tuple:
    """(entries, intervals) from every saved feed page: the entries of all runs, and per run the
    stretch of time it saw whole, from its oldest entry to ``visible_until`` the moment the run began
    (its file stamp).
    A run's pages overlap rather than skip, since a new filing pushes the older ones down a page."""
    folder = folder or FEED_DIR
    runs = {}
    for path in sorted(folder.glob("getcurrent_8-K_*.xml")):
        name = _FEED_NAME.match(path.name)
        if name is None:
            raise ValueError(f"{path.name} is not named as download_feed names a page")
        runs.setdefault(name["stamp"], []).append(feed_entries(path.read_bytes()))
    parts, intervals = [pd.DataFrame(columns=FEED_COLUMNS).astype({"accepted_utc": "datetime64[ns, UTC]"})], []
    for stamp, pages in runs.items():
        entries = pd.concat(pages, ignore_index=True)
        parts.append(entries)
        if len(entries):
            intervals.append((entries["accepted_utc"].min(), visible_until(pd.Timestamp(stamp, tz="UTC"))))
    return pd.concat(parts, ignore_index=True).drop_duplicates(ignore_index=True), sorted(intervals)


def seen_whole(intervals: list, start, end) -> bool:
    """Whether the runs' stretches, joined where they meet or overlap, cover ``start`` to ``end``."""
    reach = start
    for begin, finish in sorted(intervals):
        if begin > reach:
            break       # sorted by beginning, so every later stretch leaves the same gap
        reach = max(reach, finish)
    return reach >= end


def download_feed(folder: Path, headers: dict, until, *, now=None, sleep=time.sleep) -> list:
    """The feed's pages, newest first, until one reaches back to ``until`` or the feed ends; each saved
    under the run's UTC start time."""
    stamp = (now or pd.Timestamp.now(tz="UTC")).strftime("%Y%m%dT%H%M%SZ")
    paths = []
    for start in range(0, FEED_MAX, FEED_PAGE):
        path = folder / f"getcurrent_8-K_{stamp}_s{start:04d}.xml"
        entries = feed_entries(fetch(FEED_URL.format(start=start), path, headers, _check_feed, pause=sec.PAUSE, sleep=sleep))
        paths.append(path)
        # strictly before: filings accepted in until's own second may run onto the next page
        if entries.empty or entries["accepted_utc"].min() < until:
            break
    return paths


def _day_start(day: str) -> pd.Timestamp:
    return pd.Timestamp(day).tz_localize(ZONE).tz_convert("UTC")


def saved_from(saved_day: str) -> pd.Timestamp:
    """From when a submissions file saved on New York day ``saved_day`` may lack 8-Ks: the last business
    day's 17:30 before that day, since an 8-K accepted after it may be listed only from 06:00 on its
    filing date, possibly after the file was saved."""
    return visible_until(_day_start(saved_day))


def unseen(cik: str, saved_day: str, last_day: str, feed: tuple) -> bool:
    """Whether a submissions file saved on New York day ``saved_day`` may lack an 8-K the CIK made by
    the end of ``last_day``: the feed did not see that time whole (from ``saved_from``), or lists one in it."""
    entries, intervals = feed
    start, end = saved_from(saved_day), _day_start(last_day) + pd.Timedelta(days=1)
    if not seen_whole(intervals, start, end):
        return True
    return bool(((entries["cik"] == cik) & (entries["accepted_utc"] >= start) & (entries["accepted_utc"] < end)).any())


def saved_paths(ciks: list, last_day: str, folder: Path = None, feed: tuple = None) -> list:
    """Each CIK's newest saved submissions file and the older files saved with it. Raises unless it
    was saved after ``last_day`` (a file holds the filings up to the day it was saved), or the saved
    latest-filings ``feed`` (``read_feed``) shows the CIK made no 8-K from that day to the end of
    ``last_day``, and every older file it lists that reaches back to FIRST_DAY was saved with it."""
    folder = folder or sec.SUBMISSIONS_DIR
    paths = []
    for cik in ciks:
        mains = sorted(folder.glob(f"CIK{cik}_????-??-??.json"))
        if not mains:
            raise FileNotFoundError(f"no saved submissions file for CIK {cik} in {folder}: run python -m stockwatch.sp500_filings")
        day = mains[-1].stem.split("_")[-1]
        if day <= last_day and (feed is None or unseen(cik, day, last_day, feed)):
            raise ValueError(f"CIK {cik}'s newest submissions file is from {day}, not after {last_day}, and the "
                             "saved latest-filings feed does not show it made no 8-K since: run python -m stockwatch.collect")
        listed = json.loads(mains[-1].read_bytes())["filings"].get("files", [])
        for entry in listed:
            older = folder / f"{entry['name'].removesuffix('.json')}_{day}.json"
            if entry["filingTo"] >= FIRST_DAY and not older.exists():
                raise FileNotFoundError(f"{mains[-1].name} lists {entry['name']}, not saved with it: run python -m stockwatch.sp500_filings")
        paths += [mains[-1], *sorted(folder.glob(f"CIK{cik}-submissions-*_{day}.json"))]
    return paths


def model_filings(last_day: str) -> tuple:
    """The model's 8-K inputs to ``last_day``, from the saved submissions files (no request):
    ``filings``, one row per (company, accession), every 8-K and 8-K/A that is the company's by the
    CIK table, member day or not (``company_filings``), accepted up to the end of ``last_day`` in New
    York; and ``coverage``, one row per stretch of New York days over which a company's filings are
    complete (``cik_windows``, ``coverage``). A company with a blank CIK has no row in either."""
    last_day = pd.Timestamp(last_day).strftime("%Y-%m-%d")
    companies = model_prices.load_companies()
    ciks = load_ciks(companies)
    paths = saved_paths(sorted(set(ciks["cik"]) - {""}), last_day, feed=read_feed())
    filings = sec.filings(paths, sec.ACCEPTANCE_ZONE)
    windows = cik_windows(ciks, companies, last_day, first_filed(filings, whole_histories(paths)))
    return company_filings(filings, windows), coverage(windows)


def main(argv: list) -> None:
    if len(argv) != 1:
        raise SystemExit("usage: python -m stockwatch.sp500_filings <D: last complete trading day, YYYY-MM-DD>")
    last_day = pd.Timestamp(argv[0]).strftime("%Y-%m-%d")
    companies = model_prices.load_companies()
    ciks = load_ciks(companies)
    wanted = sorted(set(ciks["cik"]) - {""})
    sec.SUBMISSIONS_DIR.mkdir(parents=True, exist_ok=True)
    paths = sec.download_submissions(wanted, FIRST_DAY, sec.SUBMISSIONS_DIR, sec._headers())
    table = eight_ks(sec.filings(paths, sec.ACCEPTANCE_ZONE), ciks, companies, last_day)
    out = model_prices.MODEL_DIR / f"sec_8k_{last_day}.csv"
    table.assign(accepted_utc=table["accepted_utc"].dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                 filing_date=table["filing_date"].dt.strftime("%Y-%m-%d")).to_csv(out, index=False, lineterminator="\n")
    ITEMS_PATH.parent.mkdir(parents=True, exist_ok=True)
    write_items(as_items(table), ITEMS_PATH)
    actions = corporate_actions.load_actions(companies)
    checks = check_actions(actions, table)
    checks.to_csv(model_prices.MODEL_DIR / f"q3_action_checks_{last_day}.csv", index=False, lineterminator="\n")
    missed = unlisted_201(table, actions, companies)
    missed.assign(accepted_utc=missed["accepted_utc"].dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                  filing_date=missed["filing_date"].dt.strftime("%Y-%m-%d"),
                  day=missed["day"].dt.strftime("%Y-%m-%d")).to_csv(
        model_prices.MODEL_DIR / f"q3_201_not_in_actions_{last_day}.csv", index=False, lineterminator="\n")
    years = table[table["member"]].drop_duplicates("accession")["accepted_utc"].dt.tz_convert(ZONE).dt.year.value_counts().sort_index()
    print(f"{len(wanted)} CIKs, {len(paths)} files, {sum(p.stat().st_size for p in paths)} bytes; "
          f"{table['accession'].nunique()} filings, {len(table)} company rows, {int(table['member'].sum())} on "
          f"member days -> {out}, {ITEMS_PATH}")
    print("member-day filings by year:", years.to_dict())
    print(f"companies without a CIK: {(ciks['cik'] == '').sum()}; with a CIK and no 8-K: "
          f"{len(set(ciks.loc[ciks['cik'] != '', 'company']) - set(table['company']))}, with none on member days: "
          f"{len(set(ciks.loc[ciks['cik'] != '', 'company']) - set(table.loc[table['member'], 'company']))}")
    print(f"unconfirmed actions {len(checks)}, with an 8-K: {(checks['accessions'] != '').sum()}; "
          f"2.01 filings with no action near: {len(missed)}")


if __name__ == "__main__":
    import sys

    main(sys.argv[1:])

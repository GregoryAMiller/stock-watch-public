"""GDELT GKG 2.1 news rows for S&P 500 members: read each 15-minute file, keep the matched rows, keep no file.

``python -m stockwatch.gdelt_gkg aliases`` writes ``stockwatch/gdelt_aliases.csv`` from
``sp500_names_draft.csv`` and the hand decisions below, once; after that the file is kept by hand.

``python -m stockwatch.gdelt_gkg run <first day> <last day>`` (UTC days, both inclusive) reads GDELT's
master file list for the GKG files of those days, and for each file not yet done: downloads it into
memory (never to disk, so nothing reaches data/raw/: the owner's rule of 2026-12-20, docs/data_sources.md),
checks its size and MD5 against the list, parses it, keeps the rows whose organizations name a company
that is an S&P 500 member on the row's New York day, and writes them to
``data/stage2/gdelt/parts/<stamp>.csv.gz``. Each file then gets a line in ``data/stage2/gdelt/manifest.csv``
(URL, GDELT's size and MD5, bytes read, rows read and kept, status). A finished day is joined into
``data/stage2/gdelt/<day>.csv.gz``. A file that fails after its retries is written to the manifest as
failed and the run ends with an error naming it; the next run tries it again. No price is read.

``seen_utc`` is the GKG ``DATE``: when GDELT saw the page, not when it was published.
"""
import argparse
import csv
import gzip
import hashlib
import io
import re
import sys
import time
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen

import pandas as pd

from stockwatch import model_prices, sp500
from stockwatch.download import get

ROOT = Path(__file__).resolve().parents[1]
MASTER_URL = "http://data.gdeltproject.org/gdeltv2/masterfilelist.txt"
OUT_DIR = ROOT / "data" / "stage2" / "gdelt"
NAMES_PATH = ROOT / "stockwatch" / "sp500_names_draft.csv"
ALIASES_PATH = ROOT / "stockwatch" / "gdelt_aliases.csv"
HEADERS = {"User-Agent": "research-pilot"}
PAUSE = 1.0             # seconds before each file: one request at a time
TRIES = 3               # tries of one file before it is written down as failed
FIELDS = 27             # columns of a GKG 2.1 row
ALIAS_COLUMNS = ["alias", "company", "cik", "from", "to", "phrase", "decision", "reason"]
OUT_COLUMNS = ["record_id", "seen_utc", "pub_utc", "source", "url", "title", "tone", "pos", "neg", "polarity",
               "wordcount", "ticker", "company", "matched_org", "mentions", "first_offset", "platform", "url_names"]
# Organization names that are mostly a platform an article quotes or embeds ("said on Twitter"), not the
# company in the news. Flagged by the matched name, not the company key, so news of Alphabet or Meta
# matched by those names is not flagged.
PLATFORM_NAMES = {"twitter", "facebook", "google", "youtube", "instagram", "linkedin", "whatsapp"}
MANIFEST_COLUMNS = ["url", "stamp", "size_listed", "md5_listed", "bytes_read", "rows_read", "rows_bad", "rows_kept",
                    "status", "error", "read_utc", "seconds", "tables"]
COMPANIES_PATH = ROOT / "stockwatch" / "sp500_companies.csv"
LOCKED_FROM = "2025-01-21"      # the model's locked period: no file from it is read
# Raised whenever parse or match would give other rows from the same file: it is part of the tables
# hash, so parts made by older code are read again.
MATCH_VERSION = "2"
# "companies" and "limited" stay: without them Williams Companies, Cooper Companies or Limited Brands
# would become a surname or a common word
_DROP = {"inc", "incorporated", "corp", "corporation", "co", "company", "ltd", "plc", "holdings", "holding", "group",
         "llc", "lp", "the", "sa", "nv", "ag", "se"}
_TITLE = re.compile(r"<PAGE_TITLE>(.*?)</PAGE_TITLE>", re.DOTALL)
_PUB = re.compile(r"<PAGE_PRECISEPUBTIMESTAMP>(.*?)</PAGE_PRECISEPUBTIMESTAMP>", re.DOTALL)
_STAMP = re.compile(r"/(\d{14})\.gkg\.csv\.zip$")

# Hand decisions on names. A phrase from the names table that is also a common word, a surname, a place
# or a part of other names is dropped unless kept here; brand forms GDELT uses that the SEC name lacks
# are added. Each has its reason, written into the alias file.
DROP_NAMES = {
    "visa": "a common noun (travel visas); a false match in the 2026-12-18 samples",
    "discovery": "a common noun and many other bodies; a false match in the samples",
    "target": "a common noun (sales targets, targeted strikes)",
    "ford": "a surname and the Ford Foundation; Ford Motor matches as 'ford motor'",
    "gap": "a common noun",
    "ball": "a common noun and surname",
    "progressive": "a political word (progressive party, progressives)",
    "southern": "a place word (Southern California, Southern Baptist)",
    "fox": "Fox News, Fox Sports and surnames; neither Fox share class can be told from the other",
    "news": "a common word",
    "west": "a place word",
    "block": "a common word",
    "square": "a common word",
    "match": "a common word",
    "pool": "a common word",
    "flex": "a common word",
    "booking": "a common word",
    "dover": "a place",
    "waters": "a common word and surname",
    "mosaic": "a common word",
    "northern": "a place word",
    "coherent": "a common word",
    "anthem": "a common word (national anthem)",
    "society": "a common word",
    "grace": "a common word and name",
    "deer": "a common word",
    "coach": "a common word",
    "staples": "a common word",
    "fossil": "a common word (fossil fuels)",
    "holly": "a name",
    "rocky": "a name",
    "eclair": "a common word",
    "tango": "a common word",
    "travelers": "a common word, and the Travelers Companies' own phrase is 'travelers'",
    "eqt": "also EQT AB, a private equity firm often in the news (lead, 2026-12-20: drop for now)",
    "travel and leisure": "also Travel + Leisure the magazine (lead, 2026-12-20: drop for now)",
    "merck": "also Merck KGaA, which European news calls Merck (lead, 2026-12-20: drop for now)",
    "ace": "a common word",
    "signet": "a common word",
    "tapestry": "a common word",
    "new": "empty after normalising",
    "apa": "also Austria Presse Agentur, a news agency, and the American Psychological Association",
    "dow": "mostly the Dow Jones index; Dow Inc matches as 'dow chemical' or its other names",
    "nasdaq": "mostly the exchange or its index, not Nasdaq Inc",
    "harris": "a surname (Kamala Harris) and Harris County, Harris Poll; L3Harris matches by its other names",
    "tyler": "a name",
    "everest": "the mountain and Everest Group (a consultancy, seen in the samples)",
    "apache": "the Apache software foundation and the helicopter",
    "willis": "a surname; Willis Towers Watson matches by its full name",
    "denali": "a place; a code name of Dell's for a few years",
    "ozark": "a place and a TV series; a code name of Oracle's for a few months",
    "aristotle": "a person; a code name of Express Scripts' for a month",
}
DROP_PAIRS = {      # (alias, company key): a former name that meant another member in the years studied
    ("viacom", "PARA"): "CBS Corp's name until 2006; from 2006 to 2019 Viacom is VIAB, after it ViacomCBS",
    ("news", "FOX_2019"): "21st Century Fox's name until 2013; News Corp from 2013 is NWS and NWSA",
    ("news", "FOXA_2019"): "21st Century Fox's name until 2013; News Corp from 2013 is NWS and NWSA",
    ("w r grace", "SEE"): "Sealed Air's name in 1996-98; W. R. Grace was a separate listed company to 2021",
    ("wr grace", "SEE"): "Sealed Air's name in 1996-98; W. R. Grace was a separate listed company to 2021",
    ("dun and bradstreet", "MCO"): "Moody's name to 2000; Dun & Bradstreet is a separate company since",
    ("new dun and bradstreet", "MCO"): "Moody's name in 1998; Dun & Bradstreet is a separate company since",
    ("linde", "PX"): "Praxair's name after the merger; while PX was a member, Linde was Linde AG",
}
SPAN_PAIRS = {      # (alias, company key): (from, to, reason), a name that meant this member only for a span
    ("ingersoll rand", "TT"): ("", "2020-02-23", "Trane Technologies' name to 2020-02-23; from 2020-02-24 Ingersoll Rand is IR"),
}
KEEP_NAMES = {
    "apple": "in GDELT's organizations field Apple is the company",
    "carnival": "in the organizations field mostly the cruise line",
    "chevron": "in the organizations field the oil company",
    "best buy": "two words, the retailer",
    "corning": "the town is a place, not an organization",
    "public storage": "two words, the company",
}
ADD_NAMES = {      # brand forms GDELT writes, as (company key, reason)
    "google": ("GOOGL", "Alphabet's main brand, the form GDELT writes"),
    "disney": ("DIS", "the form GDELT writes"),
    "mcdonald": ("MCD", "GDELT writes McDonald's as McDonald"),
    "mcdonalds": ("MCD", "McDonald's without the apostrophe"),
    "ibm": ("IBM", "the form GDELT writes"),
    "exxon": ("XOM", "the short form"),
    "exxonmobil": ("XOM", "the joined form"),
    "jpmorgan": ("JPM", "the short form"),
    "jp morgan": ("JPM", "the short form"),
    "amazon": ("AMZN", "the SEC name is Amazon Com"),
    "verizon": ("VZ", "the short form"),
    "costco": ("COST", "the SEC name is Costco Wholesale"),
    "first republic bank": ("FRC", "a bank that filed with the FDIC, so no SEC name"),
    # full names of members whose short name is dropped as a common word
    "target corporation": ("TGT", "the full name; 'target' is dropped"),
    "booking holdings": ("BKNG", "the full name; 'booking' is dropped"),
    "match group": ("MTCH", "the full name; 'match' is dropped"),
    "southern company": ("SO", "the full name; 'southern' is dropped"),
    "progressive corporation": ("PGR", "the full name; 'progressive' is dropped"),
    "dover corporation": ("DOV", "the full name; 'dover' is dropped"),
    "waters corporation": ("WAT", "the full name; 'waters' is dropped"),
    "ball corporation": ("BALL", "the full name; 'ball' is dropped"),
    "gap inc": ("GPS", "the full name; 'gap' is dropped"),
    "mosaic company": ("MOS", "the full name; 'mosaic' is dropped"),
    "pool corporation": ("POOL", "the full name; 'pool' is dropped"),
    "fox corporation": ("FOXA", "the full name; 'fox' is dropped"),
    "block inc": ("XYZ", "the full name; 'block' is dropped"),
    "dow chemical": ("DOW", "Dow Inc's main operating company, the form the news uses"),
    "first republic": ("FRC", "a bank that filed with the FDIC, so no SEC name"),
}


def norm(name: str, light: bool = False) -> str:
    """A name as compared: lower case, & as 'and', no apostrophes or punctuation, and no company-form
    words (inc, corp, co, ltd, plc, holdings, group...), nor a leading or trailing 'and'. ``light``
    keeps the company-form words: the full name, for a short form that is dropped."""
    text = name.lower().replace("&", " and ").replace("'", "").replace("\u2019", "")
    words = [w for w in re.sub(r"[^a-z0-9]+", " ", text).split() if light or w not in _DROP]
    if light and words[:1] == ["the"]:
        words.pop(0)
    while words and words[0] == "and":
        words.pop(0)
    while words and words[-1] == "and":
        words.pop()
    return " ".join(words)


def build_aliases(names: pd.DataFrame) -> pd.DataFrame:
    """The alias table: each phrase of the names table, normalised, and the hand decisions.

    The names table's dates say when the SEC recorded a name, not when the company was called so,
    and leave years without any name (GE before 2024): a current name has no dates, and membership
    on the article's day decides. A former name ends on the day the SEC's record of it ends, since
    another firm often takes it up (Alcoa after 2016, Kraft Foods, SAIC, Gannett). A short form that is dropped also gets its full name
    (``norm(light=True)``) when that has more than one word: Booking Holdings, Target Corp."""
    rows = []
    for r in names[names["phrase"] != ""].itertuples(index=False):
        for alias, decision, reason in _decisions(r):
            start, end, why = SPAN_PAIRS.get((alias, r.company), ("", r.to, ""))
            rows.append({"alias": alias, "company": r.company, "cik": r.cik, "from": start, "to": end,
                         "phrase": r.phrase, "decision": decision, "reason": why or reason})
    ciks = names[names["cik"] != ""].drop_duplicates("company").set_index("company")["cik"]
    for alias, (company, reason) in ADD_NAMES.items():
        cik = ciks.get(company, "")
        # every company key of the same filer (share classes, a renamed key) gets the brand too
        for same in sorted(ciks[ciks == cik].index) if cik else [company]:
            rows.append({"alias": alias, "company": same, "cik": cik, "from": "", "to": "",
                         "phrase": "", "decision": "keep", "reason": "added by hand: " + reason})
    table = pd.DataFrame(rows, columns=ALIAS_COLUMNS).drop_duplicates(["alias", "company", "from", "to"])
    return table.sort_values(["alias", "company", "from"], ignore_index=True)


def _decisions(r) -> list:
    """[(alias, decision, reason)] for one row of the names table."""
    alias = norm(r.phrase)
    if alias in DROP_NAMES or not alias:
        decision, reason = "drop", DROP_NAMES.get(alias, "empty after normalising")
    elif alias in KEEP_NAMES:
        decision, reason = "keep", KEEP_NAMES[alias]
    elif r.flag == "common_word":
        decision, reason = "drop", "flagged common_word in sp500_names_draft.csv"
    elif r.flag == "acronym" and len(alias) < 3:
        decision, reason = "drop", "an acronym of fewer than three letters"
    else:
        decision, reason = "keep", "the SEC name" + (", an acronym" if r.flag == "acronym" else "")
    if (alias, r.company) in DROP_PAIRS:
        decision, reason = "drop", DROP_PAIRS[(alias, r.company)]
    out = [(alias, decision, reason)]
    if decision == "drop" and alias and r.to == "" and (alias, r.company) not in DROP_PAIRS:
        # a current name's dropped short form: the SEC's full name is not a common word (Visa Inc).
        # Former names and code names get none: other firms use them (Everest Group, Denali).
        for full in sorted({norm(r.sec_name), norm(r.sec_name, light=True)}):
            if full != alias and len(full.split()) > 1 and full not in DROP_NAMES:
                out.append((full, "keep", f"the SEC's full name; the short form '{alias}' is dropped"))
    return out


def load_aliases(path: Path = ALIASES_PATH) -> pd.DataFrame:
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    if list(table.columns) != ALIAS_COLUMNS:
        raise ValueError(f"{path} must have the columns {ALIAS_COLUMNS}")
    if not table["decision"].isin(["keep", "drop"]).all():
        raise ValueError(f"{path}: a decision is keep or drop")
    if (table["reason"] == "").any():
        raise ValueError(f"{path}: every row gives its reason")
    if ((table["decision"] == "keep") & (table["alias"] == "")).any():
        raise ValueError(f"{path}: an empty alias cannot be kept")
    return table


def aliases_on(aliases: pd.DataFrame, members: pd.DataFrame, day: str) -> dict:
    """{alias: [(ticker, company)]} for the kept aliases valid on the New York ``day`` whose company is a
    member that day. Share classes of one company (one CIK) give one ticker: the first in sort order."""
    kept = aliases[(aliases["decision"] == "keep") & ((aliases["from"] == "") | (aliases["from"] <= day))
                   & ((aliases["to"] == "") | (aliases["to"] >= day))]
    kept = kept.merge(members, on="company")
    kept = kept.assign(key=kept["cik"].where(kept["cik"] != "", kept["company"]))
    out = {}
    for alias, rows in kept.groupby("alias"):
        # one company under two CIKs (DIS) also gives one ticker
        firsts = rows.sort_values("ticker").drop_duplicates("key").drop_duplicates("ticker")
        out[alias] = sorted(zip(firsts["ticker"], firsts["company"]))
    return out


def master_entries(lines, first_day: str, last_day: str) -> pd.DataFrame:
    """The GKG files of the master list's ``lines`` ("size md5 url") from ``first_day`` 00:00 to
    ``last_day`` 23:59 UTC. Lines after the range end the reading: the list runs in time order."""
    start, end = first_day.replace("-", "") + "000000", last_day.replace("-", "") + "235959"
    rows, past = [], 0
    for line in lines:
        parts = line.split()
        if len(parts) != 3 or not parts[2].endswith(".gkg.csv.zip"):
            continue
        stamp = _STAMP.search(parts[2])
        if stamp is None:
            raise ValueError(f"a GKG file name without its time: {parts[2]}")
        if stamp.group(1) > end:
            past += 1
            if past > 2000:     # well past the range (about 7 days), allowing for lines out of order
                break
            continue
        if stamp.group(1) >= start:
            rows.append({"url": parts[2], "stamp": stamp.group(1), "size_listed": int(parts[0]), "md5_listed": parts[1]})
    return pd.DataFrame(rows, columns=["url", "stamp", "size_listed", "md5_listed"]).drop_duplicates("url")


def master_copy(out_dir: Path, last_day: str, today: str | None = None, fetch=None) -> Path:
    """A saved copy of the master list taken two days or more after ``last_day``, so it lists every file of the range:
    the newest one saved, or a new copy ``masterfilelist_<today>.txt`` (GDELT's index, not data)."""
    today = today or pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d")
    copies = sorted(out_dir.glob("masterfilelist_*.txt"))
    # a copy taken on the day after the range may lack its last files: two days after is safe
    safe = (pd.Timestamp(last_day) + pd.Timedelta(days=2)).strftime("%Y-%m-%d")
    if copies and copies[-1].stem.split("_")[1] >= safe:
        return copies[-1]
    path = out_dir / f"masterfilelist_{today}.txt"
    body = (fetch or (lambda url: get(url, HEADERS)))(MASTER_URL)
    if b".gkg.csv.zip" not in body:
        raise ValueError("the master list names no GKG file")
    part = path.with_name(path.name + ".part")
    part.write_bytes(body)
    part.replace(path)
    return path


def _lines(path: Path):
    with open(path, encoding="utf-8", errors="replace") as handle:
        yield from handle


def check_zip(body: bytes, size: int, md5: str) -> bytes:
    """The GKG text inside ``body``, once its size and MD5 match the master list's."""
    if len(body) != size:
        raise ValueError(f"size {len(body)}, the list says {size}")
    got = hashlib.md5(body).hexdigest()
    if got != md5:
        raise ValueError(f"MD5 {got}, the list says {md5}")
    with zipfile.ZipFile(io.BytesIO(body)) as archive:
        names = archive.namelist()
        if len(names) != 1:
            raise ValueError(f"a GKG zip holds one file, not {names}")
        return archive.read(names[0])


def parse(text: bytes) -> tuple:
    """(records, rows_bad): the fields kept from a GKG 2.1 file, one row per record, organizations as a
    list of names; and the count of rows left out for not having 27 fields or a 14-digit DATE."""
    rows, bad = [], 0
    for line in text.decode("utf-8", errors="replace").split("\n"):
        if not line.strip():
            continue
        f = line.rstrip("\r").split("\t")
        if len(f) != FIELDS or not re.fullmatch(r"\d{14}", f[1]):
            bad += 1
            continue
        tone = (f[15].split(",") + [""] * 7)[:7]
        title = _TITLE.search(f[26])
        rows.append({"record_id": f[0], "date": f[1], "source": f[3], "url": f[4], "orgs": orgs_of(f[14]),
                     "pub_utc": pub_time(f[26]),
                     "tone": tone[0], "pos": tone[1], "neg": tone[2], "polarity": tone[3], "wordcount": tone[6],
                     "title": title.group(1).strip() if title else ""})
    table = pd.DataFrame(rows, columns=["record_id", "date", "source", "url", "orgs", "pub_utc", "tone", "pos", "neg",
                                        "polarity", "wordcount", "title"])
    table["seen_utc"] = pd.to_datetime(table["date"], format="%Y%m%d%H%M%S").dt.tz_localize("UTC")
    return table.drop(columns="date"), bad


def orgs_of(field: str) -> list:
    """V2Organizations ("name,offset;name,offset") as [(name, [offsets])] in the order names first
    appear. An item whose offset is not a number still counts as a mention, with no offset."""
    orgs = {}
    for item in field.split(";"):
        head, _, tail = item.rpartition(",")
        name, offset = (head, tail) if head and tail.isdigit() else (item, "")
        if name:
            orgs.setdefault(name, []).append(int(offset) if offset.isdigit() else None)
    return list(orgs.items())


def pub_time(extras: str) -> str:
    """PAGE_PRECISEPUBTIMESTAMP as ``YYYY-MM-DDTHH:MM:SSZ``, or "" when absent or not 14 digits.

    GDELT labels it UTC, but in the 2019 pilot 1.8% of these times fall more than five minutes after
    DATE, mostly by whole hours, on sites east of UTC: often the site's local time. It is kept as
    given; the time an article was known is ``seen_utc``."""
    found = _PUB.search(extras)
    stamp = found.group(1).strip() if found else ""
    if not re.fullmatch(r"\d{14}", stamp):
        return ""
    return f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}T{stamp[8:10]}:{stamp[10:12]}:{stamp[12:]}Z"


def match(records: pd.DataFrame, lookup) -> pd.DataFrame:
    """One row per (record, ticker) where a record's organization is a kept alias of a member on the
    record's New York day. ``lookup(day)`` gives that day's {alias: [(ticker, company)]}.

    Relevance, for the model to choose by: ``mentions`` counts every appearance of every organization
    name that gave the ticker, ``first_offset`` is the first one's character offset, ``matched_org`` is
    the name that appears first, ``platform`` is true when every such name is in PLATFORM_NAMES, and
    ``url_names`` is true when the URL holds, as whole words, a kept alias of the company that day."""
    out, by_company = [], {}
    days = records["seen_utc"].dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
    for record, day in zip(records.itertuples(index=False), days):
        table = lookup(day)
        if day not in by_company:
            names = {}
            for alias, members in table.items():
                for _, company in members:
                    names.setdefault(company, set()).add(alias)
            by_company[day] = names
        found = {}
        for org, offsets in record.orgs:
            for ticker, company in table.get(norm(org), []) + table.get(norm(org, light=True), []):
                hit = found.setdefault(ticker, {"company": company, "orgs": [], "offsets": []})
                if org not in hit["orgs"]:
                    hit["orgs"].append(org)
                    hit["offsets"] += offsets
        # the URL's words as the aliases were made: McDonald's as mcdonalds, AT&T as at and t.
        # shortcut: host and date words count too (yahoo in news.yahoo.com, nov in /2019/nov/), so a
        # short alias can be true by chance; compare the path without dates if url_names is relied on
        url = f" {norm(record.url, light=True)} " if found else ""
        for ticker, hit in found.items():
            known = [o for o in hit["offsets"] if o is not None]
            first = min(known) if known else None
            org = next((o for o, offs in record.orgs if o in hit["orgs"] and first in offs), hit["orgs"][0])
            out.append({"record_id": record.record_id, "seen_utc": record.seen_utc, "pub_utc": record.pub_utc,
                        "source": record.source, "url": record.url, "title": record.title, "tone": record.tone,
                        "pos": record.pos, "neg": record.neg, "polarity": record.polarity,
                        "wordcount": record.wordcount, "ticker": ticker, "company": hit["company"],
                        "matched_org": org, "mentions": len(hit["offsets"]),
                        "first_offset": "" if first is None else first,
                        "platform": all(norm(o) in PLATFORM_NAMES for o in hit["orgs"]),
                        "url_names": any(f" {a} " in url for a in by_company[day].get(hit["company"], ()))})
    table = pd.DataFrame(out, columns=OUT_COLUMNS)
    table["seen_utc"] = pd.to_datetime(table["seen_utc"], utc=True)     # typed even when nothing matched
    return table


def read_manifest(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=MANIFEST_COLUMNS)
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    if not rows:
        return pd.DataFrame(columns=MANIFEST_COLUMNS)
    header = rows[0]
    if header != MANIFEST_COLUMNS[:len(header)]:
        raise ValueError(f"{path}: its columns {header} are not a start of {MANIFEST_COLUMNS}")
    # columns are only ever added at the end: a row is read by position, and a missing column is empty
    if any(len(row) > len(MANIFEST_COLUMNS) for row in rows[1:]):
        raise ValueError(f"{path}: a row has more than {len(MANIFEST_COLUMNS)} values")
    return pd.DataFrame([row + [""] * (len(MANIFEST_COLUMNS) - len(row)) for row in rows[1:]], columns=MANIFEST_COLUMNS)


def _append(path: Path, row: dict) -> None:
    """Add ``row`` to the manifest, rewriting it whole, under today's columns, through a temporary file:
    a crash leaves the old one."""
    table = pd.concat([read_manifest(path), pd.DataFrame([row], columns=MANIFEST_COLUMNS)], ignore_index=True)
    part = path.with_name(path.name + ".part")
    table.to_csv(part, index=False, lineterminator="\n")
    part.replace(path)


def tables_hash(*paths, extra: str = "") -> str:
    """The first 12 hex digits of the SHA-256 of the tables a part was matched with."""
    digest = hashlib.sha256(extra.encode())
    for path in paths:
        digest.update(Path(path).read_bytes())
    return digest.hexdigest()[:12]


def _write_part(table: pd.DataFrame, path: Path) -> None:
    part = path.with_name(path.name + ".part")
    out = table.assign(seen_utc=table["seen_utc"].dt.strftime("%Y-%m-%dT%H:%M:%SZ"))
    with gzip.open(part, "wt", encoding="utf-8", newline="") as handle:
        out.to_csv(handle, index=False, lineterminator="\n")
    part.replace(path)


def process(entry, out_dir: Path, lookup, *, fetch=None, sleep=None, clock=time.time, tables: str = "") -> dict:
    """Read one listed file, keep its matched rows in a part file, and return its manifest line.
    Tries ``TRIES`` times; the last error is returned in the line with status ``failed``."""
    sleep = sleep or time.sleep
    fetch = fetch or (lambda url: get(url, HEADERS, pause=PAUSE, sleep=sleep))
    row = {"url": entry.url, "stamp": entry.stamp, "size_listed": entry.size_listed, "md5_listed": entry.md5_listed,
           "bytes_read": 0, "rows_read": 0, "rows_bad": 0, "rows_kept": 0, "status": "failed", "error": "", "read_utc": "", "seconds": "",
           "tables": tables}
    began = clock()
    for attempt in range(1, TRIES + 1):
        try:
            body = fetch(entry.url)
            row["bytes_read"] += len(body)
            records, bad = parse(check_zip(body, int(entry.size_listed), entry.md5_listed))
            kept = match(records, lookup)
            _write_part(kept, out_dir / "parts" / f"{entry.stamp}.csv.gz")
            row.update(rows_read=len(records), rows_bad=bad, rows_kept=len(kept), status="ok", error="")
            break
        except Exception as error:      # any failure of one file is written down and tried again
            row["error"] = f"try {attempt}: {type(error).__name__}: {str(error)[:200]}"
            if attempt < TRIES:
                sleep(5 * attempt)
    row["read_utc"] = pd.Timestamp(clock(), unit="s", tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
    row["seconds"] = f"{clock() - began:.1f}"
    return row


def _note(tables: str, stamps) -> str:
    return tables + "\n" + ",".join(sorted(stamps)) + "\n"


def day_current(out_dir: Path, day: str, tables: str, stamps) -> bool:
    """Whether ``<day>.csv.gz`` exists and was joined with ``tables`` from exactly the files ``stamps``
    (its ``.tables`` note): a file listed later makes the day not current, so it is joined again."""
    note = out_dir / f"{day}.tables"
    return (out_dir / f"{day}.csv.gz").exists() and note.exists() and \
        note.read_text(encoding="utf-8") == _note(tables, stamps)


def join_day(day: str, out_dir: Path, stamps: list, tables: str) -> Path:
    """``<day>.csv.gz`` (a UTC day) from the parts of ``stamps``, checked by reading it back, with a note
    of the tables; then the parts are deleted (the manifest keeps the record of each file)."""
    paths = [out_dir / "parts" / f"{s}.csv.gz" for s in sorted(stamps)]
    parts = [pd.read_csv(p, dtype=str, keep_default_na=False) for p in paths]
    table = pd.concat(parts, ignore_index=True).drop_duplicates(["record_id", "ticker"])
    path, note = out_dir / f"{day}.csv.gz", out_dir / f"{day}.tables"
    note.unlink(missing_ok=True)        # a day file without its note is never taken as current
    part = path.with_name(path.name + ".part")
    with gzip.open(part, "wt", encoding="utf-8", newline="") as handle:
        table.to_csv(handle, index=False, lineterminator="\n")
    with gzip.open(part, "rt", encoding="utf-8") as handle:
        back = pd.read_csv(handle, dtype=str, keep_default_na=False)
    if len(back) != len(table) or list(back.columns) != list(table.columns):
        raise ValueError(f"{path.name}: read back {len(back)} rows, wrote {len(table)}")
    part.replace(path)
    note.write_text(_note(tables, stamps), encoding="utf-8")
    for p in paths:
        p.unlink()
    return path


def member_lookup(first_day: str, last_day: str):
    """lookup(day) for ``match``: the kept aliases of the members of each New York day."""
    aliases = load_aliases()
    table = model_prices.load_companies()
    history = sp500.membership(pd.Timestamp.now(tz="America/New_York").strftime("%Y-%m-%d"))
    days = pd.date_range(pd.Timestamp(first_day) - pd.Timedelta(days=1), last_day)
    members = model_prices.company_days(table, history, days)
    kept = set(aliases.loc[aliases["decision"] == "keep", "company"])
    bare = sorted(set(members["company"]) - kept)
    # these members can match nothing: written out so the gap is seen, not silent
    print(f"{len(bare)} members of these days have no kept alias: {bare}", flush=True)
    cache = {}
    for day in sorted(set(members["date"].dt.strftime("%Y-%m-%d"))):
        on = members[members["date"] == pd.Timestamp(day)][["company", "ticker"]]
        cache[day] = aliases_on(aliases, on, day)
    # one name giving two members is either right (a joint article) or a former name: listed to judge
    both = sorted({(a, tuple(t for t, _ in v)) for table in cache.values() for a, v in table.items() if len(v) > 1})
    print(f"names that give more than one member on some day: {both}", flush=True)

    def lookup(day: str) -> dict:
        if day not in cache:
            on = members[members["date"] == pd.Timestamp(day)][["company", "ticker"]]
            cache[day] = aliases_on(aliases, on, day)
        return cache[day]
    return lookup


def run(first_day: str, last_day: str, out_dir: Path = OUT_DIR, *, lines=None, lookup=None, tables=None) -> pd.DataFrame:
    """Read every listed GKG file of the UTC days not yet done; ``lines``, ``lookup`` and ``tables`` stand
    in for the master list, the member lookup and the tables' hash in tests."""
    if last_day >= LOCKED_FROM:
        raise SystemExit(f"no file from {LOCKED_FROM} on is read")
    (out_dir / "parts").mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.csv"
    entries = master_entries(lines if lines is not None else _lines(master_copy(out_dir, last_day)), first_day, last_day)
    if entries.empty:
        raise SystemExit("the master list holds no GKG file for those days")
    # a part counts as done only if it was matched with the alias and company tables as they are now
    tables = tables or tables_hash(ALIASES_PATH, COMPANIES_PATH, sp500.CORRECTIONS_PATH,
                                   extra=f"{sp500.REPO_COMMIT} {sp500.WIKI_REVISION} {MATCH_VERSION}")
    # each file's latest line decides: a part is overwritten by every read of its file
    old = read_manifest(manifest_path).drop_duplicates("url", keep="last")
    ok = old[(old["status"] == "ok") & (old["tables"] == tables)]
    # and its matches are still held: in its part, or in a day file joined with these tables
    listed_on = entries.groupby(entries["stamp"].str[:8])["stamp"].apply(list).to_dict()
    held = [(out_dir / "parts" / f"{s}.csv.gz").exists()
            or day_current(out_dir, f"{s[:4]}-{s[4:6]}-{s[6:8]}", tables, listed_on.get(s[:8], []))
            for s in ok["stamp"]]
    done = set(ok.loc[held, "url"]) if len(ok) else set()
    lookup = lookup or member_lookup(first_day, last_day)
    todo = entries[~entries["url"].isin(done)]
    print(f"{len(entries)} files listed, {len(entries) - len(todo)} done before, {len(todo)} to read", flush=True)
    failed = []
    for i, entry in enumerate(todo.itertuples(index=False), 1):
        row = process(entry, out_dir, lookup, tables=tables)
        _append(manifest_path, row)
        if row["status"] != "ok":
            failed.append(entry.url)
        if i % 24 == 0:
            print(f"{i}/{len(todo)} files, last {entry.stamp}", flush=True)
    manifest = read_manifest(manifest_path).drop_duplicates("url", keep="last")
    manifest = manifest[manifest["tables"] == tables]
    good = set(manifest.loc[manifest["status"] == "ok", "url"])
    for day in pd.date_range(first_day, last_day).strftime("%Y-%m-%d"):
        listed = entries[entries["stamp"].str.startswith(day.replace("-", ""))]
        parts = [(out_dir / "parts" / f"{s}.csv.gz") for s in listed["stamp"]]
        if listed.empty or not set(listed["url"]) <= good:
            for stale in (out_dir / f"{day}.csv.gz", out_dir / f"{day}.tables"):
                if stale.exists():
                    stale.unlink()      # joined under other tables or files: it would look current
                    print(f"{day}: removed {stale.name} of an earlier, different run")
            state = "not complete"
        elif all(p.exists() for p in parts):
            state = "joined -> " + join_day(day, out_dir, list(listed["stamp"]), tables).name
        elif day_current(out_dir, day, tables, list(listed["stamp"])):
            for p in parts:
                p.unlink(missing_ok=True)       # left by a run stopped while deleting them
            state = "joined before"
        else:
            raise RuntimeError(f"{day}: every file is ok but some parts are gone and the day file is not current")
        # 96 files make a whole day; fewer is a gap in GDELT's list, not one of ours
        print(f"{day}: {len(listed)} files listed; {state}")
    if failed:
        raise SystemExit(f"{len(failed)} files failed after {TRIES} tries; run again to retry: {failed}")
    return manifest


def probe(stamps: list, out_dir: Path = OUT_DIR, *, lines=None, fetch=None) -> pd.DataFrame:
    """For each 14-digit UTC stamp, read its GKG file as ``run`` does (size and MD5 checked, nothing kept)
    and measure it: MB, rows, and the shares of rows with PAGE_TITLE and with a PAGE_PRECISEPUBTIMESTAMP
    (and with one later than DATE by more than five minutes, which should not happen)."""
    if max(stamps)[:8] >= LOCKED_FROM.replace("-", ""):
        raise SystemExit(f"no file from {LOCKED_FROM} on is read")
    fetch = fetch or (lambda url: get(url, HEADERS, pause=PAUSE))
    last = max(stamps)
    if lines is None:
        lines = list(_lines(master_copy(out_dir, f"{last[:4]}-{last[4:6]}-{last[6:8]}")))
    out = []
    for stamp in stamps:
        day = f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}"
        entry = master_entries(lines, day, day).query("stamp == @stamp")
        if entry.empty:
            raise SystemExit(f"the master list has no GKG file at {stamp}")
        entry = entry.iloc[0]
        body = fetch(entry["url"])
        text = check_zip(body, int(entry["size_listed"]), entry["md5_listed"])
        records, bad = parse(text)
        pub = pd.to_datetime(records["pub_utc"].replace("", None), utc=True)
        out.append({"stamp": stamp, "MB": round(len(body) / 1e6, 2), "rows": len(records), "bad": bad,
                    "title_share": round((records["title"] != "").mean(), 3),
                    "pub_share": round(pub.notna().mean(), 3),
                    "pub_late": int((pub > records["seen_utc"] + pd.Timedelta(minutes=5)).sum())})
    return pd.DataFrame(out)


def main(argv: list) -> None:
    parser = argparse.ArgumentParser(prog="python -m stockwatch.gdelt_gkg")
    parser.add_argument("command", choices=["aliases", "run", "probe"])
    parser.add_argument("days", nargs="*", help="run: first and last UTC day, YYYY-MM-DD; probe: 14-digit stamps")
    args = parser.parse_args(argv)
    if args.command == "probe":
        if not args.days or not all(re.fullmatch(r"\d{14}", s) for s in args.days):
            raise SystemExit("probe needs one or more 14-digit UTC stamps")
        print(probe(args.days).to_string(index=False))
        return
    if args.command == "aliases":
        if ALIASES_PATH.exists():
            raise SystemExit(f"{ALIASES_PATH} exists: it is kept by hand now")
        table = build_aliases(pd.read_csv(NAMES_PATH, dtype=str, keep_default_na=False))
        table.to_csv(ALIASES_PATH, index=False, lineterminator="\n")
        print(f"{len(table)} aliases, {(table['decision'] == 'keep').sum()} kept -> {ALIASES_PATH}")
        return
    if len(args.days) != 2:
        raise SystemExit("run needs the first and the last day")
    first, last = (pd.Timestamp(d).strftime("%Y-%m-%d") for d in args.days)
    run(first, last)


if __name__ == "__main__":
    main(sys.argv[1:])

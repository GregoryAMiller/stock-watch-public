"""Each S&P 500 company's names by date, from the SEC submissions files already saved (no network).

``python -m stockwatch.sp500_names`` writes ``stockwatch/sp500_names_draft.csv``: one row per company
and name era. ``sec_name`` is the name the SEC writes for that era; ``phrase`` is the name as a
newspaper would write it, by the rule in ``phrase``; ``flag`` marks phrases that need a human look
(``common_word``, ``acronym``, ``no_sec``). Dates are New York days; a blank ``to`` means the name
is current.

The CIK table and the saved files are read through ``sp500_filings`` (``load_ciks``, ``saved_paths``).
"""
import json
import re
import sys
from pathlib import Path

import pandas as pd

from stockwatch import model_prices, sp500_filings

ROOT = Path(__file__).resolve().parents[1]
DRAFT = ROOT / "stockwatch" / "sp500_names_draft.csv"
LAST_DAY = "2026-12-18"         # the saved files are newer than this (sp500_filings.saved_paths)
ZONE = "America/New_York"
COLUMNS = ["company", "cik", "sec_name", "from", "to", "phrase", "flag", "note"]
LEGAL = {"inc", "incorporated", "corp", "corporation", "co", "company", "ltd", "limited", "plc", "llc", "lp",
         "nv", "sa", "ag", "holdings", "holding", "group", "trust"}
STATE_TAG = re.compile(r"\s*/[A-Za-z]{2,4}/?\s*$")    # "/DE/", "/NEW/" at the end of an old name
# One-word phrases that are ordinary English words and so match unrelated text, judged by hand from
# every one-word phrase the rule gives (a judgment, not a rule: a word not listed is not flagged).
# Proper nouns (Deere, Harris, Tyler) and names of places are left out; ACE and GAP are listed
# because they are capitals but also ordinary words.
COMMON_WORDS = {"ACE", "Anthem", "Apple", "Ball", "Block", "Booking", "Carnival", "Chevron", "Coach", "Coherent",
                "Deer", "Discovery", "Dover", "Eclair", "Flex", "Fossil", "Fox", "GAP", "Grace", "Holly", "Match",
                "Mosaic", "New", "News", "Northern", "Pool", "Progressive", "Rocky", "Signet", "Society", "Southern",
                "Square", "Staples", "Tango", "Tapestry", "Target", "Travelers", "Visa", "Waters", "West"}


def phrase(sec_name: str) -> str:
    """The name as a newspaper writes it. Rule: drop a trailing state tag; drop trailing legal words
    (and a "&" left before them) and a leading "The"; title-case all-capital words of more than three
    letters, keeping shorter ones (acronyms) and any word with a digit or "&" as typed; keep mixed-case
    words as typed; collapse spaces."""
    name = STATE_TAG.sub("", sec_name.strip()).replace(",", " ")
    words = name.split()
    while words and (words[-1].rstrip(".").lower() in LEGAL or words[-1] == "&"):
        words.pop()
    if words and words[0].lower() == "the":
        words.pop(0)
    return " ".join(_word(word) for word in words)


def _word(word: str) -> str:
    letters = word.replace("-", "")
    # kept as typed: a digit or "&" (3M, AT&T), any lower case (a mixed-case name), an acronym of up to three letters
    if not letters.isalpha() or any(c.islower() for c in letters) or len(letters) <= 3:
        return word
    return "-".join(part[:1].upper() + part[1:].lower() for part in word.split("-"))


def flag_for(name: str) -> str:
    if " " not in name and name in COMMON_WORDS:
        return "common_word"
    if re.fullmatch(r"[A-Z]{2,5}", name):
        return "acronym"
    return ""


def _day(stamp: str) -> str:
    """The New York day of an SEC timestamp such as 2007-01-10T05:00:00.000Z, or blank."""
    if not stamp:
        return ""
    return pd.Timestamp(stamp).tz_convert(ZONE).strftime("%Y-%m-%d")


def _clip(start: str, end: str, lo: str, hi: str):
    """The era cut to the CIK's own span (blank bound = open); None when nothing is left."""
    if lo and end and end < lo or hi and start and start > hi:
        return None
    if lo:
        start = max(start, lo) if start else lo
    if hi:
        end = min(end, hi) if end else hi
    if start and end and start > end:
        return None
    return start, end


def eras(main: Path, cik_from: str, cik_to: str) -> list:
    """(sec_name, from, to) for each name the company held under this CIK, clipped to the CIK's span."""
    data = json.loads(main.read_bytes())
    former = [(item["name"], _day(item.get("from")), _day(item.get("to"))) for item in data.get("formerNames", [])]
    current_from = max((end for _, _, end in former if end), default="")
    out = []
    for name, start, end in [*former, (data["name"], current_from, "")]:
        span = _clip(start, end, cik_from, cik_to)
        if span is not None:
            out.append((name, *span))
    return out


def build(ciks: pd.DataFrame, folder: Path = None) -> pd.DataFrame:
    """The draft table: one row per company and name era, one row for each company with no SEC filer."""
    filed = ciks[ciks["cik"] != ""]
    paths = sp500_filings.saved_paths(sorted(set(filed["cik"])), LAST_DAY, folder)
    mains = {path.name.split("_")[0][3:]: path for path in paths if "-submissions" not in path.name}
    rows = []
    for row in ciks.itertuples(index=False):
        if row.cik == "":
            rows.append({"company": row.company, "cik": "", "sec_name": "", "from": "", "to": "", "phrase": "",
                         "flag": "no_sec", "note": row.note})
            continue
        for name, start, end in eras(mains[row.cik], row.cik_from, row.cik_to):
            short = phrase(name)
            rows.append({"company": row.company, "cik": row.cik, "sec_name": name, "from": start, "to": end,
                         "phrase": short, "flag": flag_for(short),
                         "note": "current name" if not end else "former name"})
    return pd.DataFrame(rows, columns=COLUMNS).sort_values(["company", "from", "cik"], ignore_index=True)


def write_draft(table: pd.DataFrame, path: Path = DRAFT) -> None:
    table.to_csv(path, index=False, lineterminator="\n")


def main(argv: list) -> None:
    if argv:
        raise SystemExit("usage: python -m stockwatch.sp500_names")
    companies = model_prices.load_companies()
    ciks = sp500_filings.load_ciks(companies)
    table = build(ciks)
    write_draft(table)
    print(f"{len(table)} rows, {table['company'].nunique()} companies -> {DRAFT}")


if __name__ == "__main__":
    main(sys.argv[1:])

"""Reads the item 2.01 text of the 8-Ks with no action row near them (Q3's missed spin-offs).

``python -m stockwatch.sp500_distributions download <D>`` saves, for each filing in
``data/model/q3_201_not_in_actions_<D>.csv``, its EDGAR index page (data/raw/sec/filing_index/) and its
main 8-K document (data/raw/sec/main_8k/), gzipped as received, once each, at three requests a second.
``... text <D>`` writes ``data/model/q3_201_text_<D>.parquet``: per accession the item 2.01 section of
the main document and whether the whole document holds a word a distribution to shareholders would use
(``flagged``): the whole, because a section often only points to another item ("The information in
Item 1.01 is incorporated herein") and the section ends at that mention.
Whether shareholders received shares of another company is decided by reading, not here: every flagged
filing's verdict is in ``stockwatch/sp500_201_reads.csv``. ``... read <D>`` joins those verdicts to the
unflagged filings (not a distribution, by the screen) in ``data/model/q3_201_read_<D>.csv``
(docs/runbooks/stage6_model_data.md, Q3). No price is read.
"""
import argparse
import re
import sys
import time
from pathlib import Path

import pandas as pd

from stockwatch import sec, sec_exhibits
from stockwatch.download import fetch

DATA_DIR = sec_exhibits.DATA_DIR
INDEX_DIR = DATA_DIR / "raw" / "sec" / "filing_index"
MAIN_DIR = DATA_DIR / "raw" / "sec" / "main_8k"
PAUSE = 1 / 3           # seconds before each request: three a second, while another download shares the limit
TEXT_COLUMNS = ["accession", "document", "status", "chars", "section", "flagged", "words"]
READS_PATH = Path(__file__).with_name("sp500_201_reads.csv")
READ_COLUMNS = ["accession", "verdict", "distribution_day", "action_day", "date_basis", "deciding", "note"]
VERDICTS = ["distribution", "not_a_distribution", "unclear"]
# stated: the filing gives the first regular-way day; before_open: the distribution took effect before the
# open of a trading day, which is the day; rule: neither, so the first trading day after the distribution day
BASES = ["stated", "before_open", "rule"]
SCREENED = ["item_201", "no_item_201_heading"]
_HEADING = re.compile(r"Item\s*2\s*\.\s*01\.?\s*(?:Completion\s+of\s+(?:the\s+)?Acquisition\s+or\s+Disposition\s+of\s+Assets\.?)?",
                      re.IGNORECASE)
# a full stop before a capital, not one ending a company abbreviation such as "Inc." or "N.A."
_SENTENCE_END = re.compile(r"(?<!Inc)(?<!Corp)(?<!Co)(?<!Ltd)(?<!N\.A)(?<!U\.S)(?<!L\.P)(?<!No)\.(?=\s+[A-Z\u201c\"(])")
_ITEM = re.compile(r"Item\s*(\d)\s*\.\s*(\d\d)", re.IGNORECASE)
# words a distribution of another company's shares to the holders uses; a screen, broad on purpose:
# a filing without any of them is an acquisition or a sale for cash or assets
_DISTRIBUTION = re.compile(r"spin[\s-]*off|spun[\s-]*off|split[\s-]*off|distribut|pro[\s-]*rata|record\s+date|"
                           r"holders?\s+of\s+record|dividend|separation|exchange\s+offer", re.IGNORECASE)


def main_document(table: pd.DataFrame, form: str):
    """The filing's main document: the lowest-seq document of the filing's own form whose file is text;
    None when there is none."""
    # an inline-XBRL document's cell reads "name.htm  iXBRL": the file name is its first word
    table = table.assign(document=table["document"].str.split().str[0])
    rows = table[(table["type"] == form) & table["document"].str.lower().str.endswith(sec_exhibits.TEXT_SUFFIXES)]
    return None if rows.empty else rows.sort_values("seq").iloc[0]


def item_201(text: str):
    """The item 2.01 section of an 8-K's text: from its first "Item 2.01" heading to the next heading of
    another item; None when the text names no item 2.01."""
    marks = list(_ITEM.finditer(text))
    start = next((m for m in marks if m.groups() == ("2", "01")), None)
    if start is None:
        return None
    end = next((m.start() for m in marks if m.start() > start.end() and m.groups() != ("2", "01")), len(text))
    return text[start.start():end].strip()


def screen(section: str) -> list:
    """The distinct distribution words in ``section``, lower-cased, in order of first use."""
    seen = []
    for match in _DISTRIBUTION.finditer(section):
        word = " ".join(match.group().lower().split())
        if word not in seen:
            seen.append(word)
    return seen


def filings(day: str) -> pd.DataFrame:
    """The candidates: one row per accession of q3_201_not_in_actions_<day>.csv (its first company row)."""
    table = pd.read_csv(DATA_DIR / "model" / f"q3_201_not_in_actions_{day}.csv", dtype=str, keep_default_na=False)
    return table.drop_duplicates("accession").reset_index(drop=True)


def download(rows: pd.DataFrame, headers: dict, *, sleep=time.sleep) -> dict:
    """Save each filing's index page and main document; returns the count of each outcome."""
    counts = {}
    for row in rows.itertuples(index=False):
        index_name = f"{row.accession}-index.htm"
        folder = f"{sec_exhibits.ARCHIVES}/{int(row.cik)}/{row.accession.replace('-', '')}"
        try:
            if sec_exhibits.saved_path(INDEX_DIR, index_name) is None:
                fetch(f"{folder}/{index_name}", INDEX_DIR / f"{index_name}.gz", headers, sec_exhibits._check_index,
                      pause=PAUSE, sleep=sleep)
            table = sec_exhibits.documents(sec_exhibits.read_saved(INDEX_DIR, index_name).decode("utf-8", errors="replace"))
            chosen = main_document(table, row.form)
            if chosen is None:
                outcome = "no_main_document"
            else:
                name = f"{row.accession}_{chosen['document']}"
                if sec_exhibits.saved_path(MAIN_DIR, name) is None:
                    fetch(f"https://www.sec.gov{chosen['href']}", MAIN_DIR / f"{name}.gz", headers,
                          sec_exhibits._check_release, pause=PAUSE, sleep=sleep)
                outcome = "saved"
        except RuntimeError as error:
            if " answered 404 " not in str(error):
                raise       # a refusal or another error stops the run
            outcome = "missing"
        counts[outcome] = counts.get(outcome, 0) + 1
    return counts


def text_rows(rows: pd.DataFrame) -> pd.DataFrame:
    """One row per candidate: its main document, its item 2.01 section and the screen's words."""
    out = []
    for row in rows.itertuples(index=False):
        record = {"accession": row.accession, "document": "", "status": "not_saved", "chars": 0, "section": "",
                  "flagged": False, "words": ""}
        index_name = f"{row.accession}-index.htm"
        if sec_exhibits.saved_path(INDEX_DIR, index_name) is not None:
            table = sec_exhibits.documents(sec_exhibits.read_saved(INDEX_DIR, index_name).decode("utf-8", errors="replace"))
            chosen = main_document(table, row.form)
            if chosen is None:
                record["status"] = "no_main_document"
            elif sec_exhibits.saved_path(MAIN_DIR, f"{row.accession}_{chosen['document']}") is not None:
                html = sec_exhibits.read_saved(MAIN_DIR, f"{row.accession}_{chosen['document']}")
                text = sec_exhibits.visible_text(html.decode("utf-8", errors="replace"))
                section = item_201(text)
                words = screen(text)
                record.update(document=chosen["document"], chars=len(text),
                              status="item_201" if section is not None else "no_item_201_heading",
                              section=section if section is not None else text, flagged=bool(words),
                              words=", ".join(words))
        out.append(record)
    return pd.DataFrame(out, columns=TEXT_COLUMNS)


def first_sentence(section: str, limit: int = 300, least: int = 80) -> str:
    """The section's opening after its heading: up to the first sentence end past ``least`` characters,
    cut at ``limit``."""
    body = _HEADING.sub("", section, count=1).strip()
    end = _SENTENCE_END.search(body, least)
    return (body[:end.start() + 1] if end else body)[:limit]


def load_reads(path: Path = READS_PATH) -> pd.DataFrame:
    """The hand verdicts, checked: a known verdict, each accession once, both days on every distribution."""
    reads = pd.read_csv(path, dtype=str, keep_default_na=False)
    if list(reads.columns) != READ_COLUMNS:
        raise ValueError(f"the reads table must have the columns {READ_COLUMNS}")
    if not reads["verdict"].isin(VERDICTS).all():
        raise ValueError(f"a verdict is one of {VERDICTS}")
    if reads["accession"].duplicated().any():
        raise ValueError("an accession is read twice")
    dist = reads[reads["verdict"] == "distribution"]
    for column in ["distribution_day", "action_day"]:
        if not dist[column].str.fullmatch(r"\d{4}-\d{2}-\d{2}").all():
            raise ValueError(f"every distribution has its {column} as YYYY-MM-DD")
    if not dist["date_basis"].isin(BASES).all():
        raise ValueError(f"a distribution's date_basis is one of {BASES}")
    if ((reads["verdict"] == "unclear") & (reads["note"] == "")).any():
        raise ValueError("an unclear verdict says why in its note")
    return reads


def read_rows(candidates: pd.DataFrame, text: pd.DataFrame, reads: pd.DataFrame) -> pd.DataFrame:
    """One verdict per candidate: the hand verdict where there is one, else not a distribution by the
    screen. A flagged filing without a hand verdict stops the run: the screen never decides it."""
    joined = candidates[["accession", "company", "day"]].merge(text, on="accession", how="left", validate="1:1")
    unscreened = ~joined["status"].isin(SCREENED)   # a missing index page or main document was never screened
    unread = joined[(unscreened | joined["flagged"].fillna(True).astype(bool))
                    & ~joined["accession"].isin(reads["accession"])]
    if not unread.empty:
        raise ValueError(f"flagged or unscreened filings without a verdict: {unread['accession'].tolist()}")
    stray = set(reads["accession"]) - set(joined["accession"])
    if stray:
        raise ValueError(f"verdicts for accessions that are not candidates: {sorted(stray)}")
    out = joined.merge(reads, on="accession", how="left")
    screened = out["verdict"].isna()
    out.loc[screened, ["distribution_day", "action_day", "date_basis"]] = ""
    out.loc[screened, "verdict"] = "not_a_distribution"
    out.loc[screened, "deciding"] = out.loc[screened, "section"].map(first_sentence)
    out.loc[screened, "note"] = out.loc[screened, "status"].map(
        {"item_201": "screen: no distribution word in the item 2.01 section",
         "no_item_201_heading": "screen: no item 2.01 heading and no distribution word in the document"})
    return out[["accession", "company", "day"] + READ_COLUMNS[1:]]


def main(argv: list) -> None:
    parser = argparse.ArgumentParser(prog="python -m stockwatch.sp500_distributions")
    parser.add_argument("command", choices=["download", "text", "read"])
    parser.add_argument("day", help="the day of data/model/q3_201_not_in_actions_<day>.csv")
    args = parser.parse_args(argv)
    rows = filings(args.day)
    if args.command == "download":
        sec_exhibits.check_size(DATA_DIR, sec_exhibits.LIMIT_BYTES)
        counts = download(rows, {**sec._headers(), "Accept-Encoding": "gzip"})
        print(f"{len(rows)} filings: {counts}")
    elif args.command == "read":
        text = pd.read_parquet(DATA_DIR / "model" / f"q3_201_text_{args.day}.parquet")
        table = read_rows(rows, text, load_reads())
        out = DATA_DIR / "model" / f"q3_201_read_{args.day}.csv"
        table.to_csv(out, index=False, lineterminator="\n")
        print(f"{len(table)} filings -> {out}; {table['verdict'].value_counts().to_dict()}")
    else:
        table = text_rows(rows)
        out = DATA_DIR / "model" / f"q3_201_text_{args.day}.parquet"
        table.to_parquet(out, index=False)
        print(f"{len(table)} filings -> {out}; {table['status'].value_counts().to_dict()}; "
              f"flagged {int(table['flagged'].sum())}")


if __name__ == "__main__":
    main(sys.argv[1:])

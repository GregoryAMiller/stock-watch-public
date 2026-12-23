"""Reads an EDGAR filing index page's "Document Format Files" table (task Q4, docs/apis.md 2.4).

``documents(html)`` gives one row per document the filing holds: ``seq``, ``description``,
``document`` (its file name), ``href`` (its path under /Archives), ``type`` and ``size`` in bytes
(missing where the page leaves the cell blank). ``visible_text(html)`` is the page's text without
its markup, scripts or styles, for measuring a release.
"""
import argparse
import gzip
import sys
import time
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pandas as pd

from stockwatch import sec
from stockwatch.download import fetch

TABLE = "Document Format Files"
COLUMNS = ["seq", "description", "document", "href", "type", "size"]
VIEWER = "/ix?doc="     # the inline-XBRL viewer wraps a document's path in this form
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
ARCHIVES = "https://www.sec.gov/Archives/edgar/data"
PAUSE = 0.2             # seconds before each request (docs/apis.md 2.1)
LIMIT_BYTES = 8 * 10**9  # the run stops above this size of data/
EVERY = 500             # filings between a size check and a progress line
TEXT_SUFFIXES = (".htm", ".html", ".txt")
GZIP_MAGIC = b"\x1f\x8b"


class _Documents(HTMLParser):
    """Collects the cells of the one table whose summary is TABLE."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.in_table = False
        self.done = False
        self.in_cell = False
        self.row = None
        self.cells = []
        self.href = None
        self.text = []
        self.rows = []

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if tag == "table" and not self.done and not self.in_table and attributes.get("summary") == TABLE:
            self.in_table = True
        elif self.in_table and tag == "tr":
            self.row, self.cells, self.href = [], [], None
        elif self.in_table and tag == "td":
            self.in_cell, self.text = True, []
        elif self.in_table and tag == "a" and self.in_cell and self.href is None:
            self.href = attributes.get("href")

    def handle_data(self, data):
        if self.in_cell:
            self.text.append(data)

    def handle_endtag(self, tag):
        if not self.in_table:
            return
        if tag == "td":
            self.in_cell = False
            self.cells.append(("".join(self.text).strip(), self.href))
        elif tag == "tr" and self.cells:
            self.rows.append(self.cells)
        elif tag == "table":
            self.in_table, self.done = False, True


def _href(href):
    if href is None:
        return None
    if href.startswith(VIEWER):
        return parse_qs(urlsplit(href).query)["doc"][0]
    return href


def documents(html: str) -> pd.DataFrame:
    """The documents of one filing, from its index page's "Document Format Files" table."""
    parser = _Documents()
    parser.feed(html)
    if not parser.done:
        raise ValueError(f"not a filing index page: no {TABLE!r} table")
    rows = []
    for cells in parser.rows:
        # the table ends with the filing's complete submission files: no seq, not documents
        if not cells[0][0]:
            continue
        if len(cells) != 5:
            raise ValueError(f"a document row has {len(cells)} cells, not 5: {[text for text, _ in cells]}")
        (seq, _), (description, _), (document, link), (kind, _), (size, _) = cells
        rows.append({"seq": int(seq), "description": description, "document": document,
                     "href": _href(link), "type": kind, "size": int(size) if size else pd.NA})
    table = pd.DataFrame(rows, columns=COLUMNS)
    return table.astype({"seq": "int64", "size": "Int64"})


class _Text(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.skip = 0
        self.parts = []

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self.skip += 1

    def handle_endtag(self, tag):
        if tag in ("script", "style") and self.skip:
            self.skip -= 1

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)


def visible_text(html: str) -> str:
    """The page's text with tags, scripts and styles dropped and whitespace collapsed to one space."""
    parser = _Text()
    parser.feed(html)
    return " ".join("".join(parser.parts).split())


class Stop(Exception):
    """A run that must end: the SEC refused a request, or data/ is over its size limit."""


class Missing(Exception):
    """The SEC has no page at the address (404)."""


DOWNLOAD_COLUMNS = ["accession", "document", "type", "seq", "size_listed", "status"]
TEXT_COLUMNS = ["accession", "document", "type", "chars", "text"]


def data_bytes(folder) -> int:
    return sum(path.stat().st_size for path in Path(folder).rglob("*") if path.is_file())


def check_size(folder, limit: int) -> None:
    size = data_bytes(folder)
    if size > limit:
        raise Stop(f"data/ is {size / 1e9:.2f} GB, above the {limit / 1e9:.0f} GB limit: the run stops")


def _gunzip(body: bytes) -> bytes:
    # a plain answer means the SEC ignored Accept-Encoding: saving it under a .gz name would lie
    if body[:2] != GZIP_MAGIC:
        raise ValueError("the SEC answered without gzip although gzip was asked: nothing is saved")
    return gzip.decompress(body)


def _check_index(body: bytes) -> None:
    if TABLE.encode() not in _gunzip(body):
        raise ValueError("not a filing index page: no Document Format Files table")


def _check_release(body: bytes) -> None:
    if not _gunzip(body).strip():
        raise ValueError("an empty release is not saved")


def saved_path(folder, name: str):
    """The saved file for ``name``: ``<name>.gz`` if present, else ``<name>``; None when neither."""
    for path in (Path(folder) / f"{name}.gz", Path(folder) / name):
        if path.exists():
            return path
    return None


def read_saved(folder, name: str) -> bytes:
    """The decompressed bytes of a saved file, whichever spelling it was saved under."""
    path = saved_path(folder, name)
    if path is None:
        raise FileNotFoundError(f"{name} is not saved in {folder}")
    data = path.read_bytes()
    return gzip.decompress(data) if path.name.endswith(".gz") else data


def first_ex99(table: pd.DataFrame):
    """The lowest-seq EX-99 document of any spelling, text or not; None when there is none."""
    ex = table[table["type"].str.startswith("EX-99")]
    return None if ex.empty else ex.sort_values("seq").iloc[0]


def release(table: pd.DataFrame):
    """The main release: the lowest-seq EX-99 whose file is text (.htm, .html, .txt); None when there is none."""
    ex = table[table["type"].str.startswith("EX-99") & table["document"].str.lower().str.endswith(TEXT_SUFFIXES)]
    return None if ex.empty else ex.sort_values("seq").iloc[0]


def filings(path) -> pd.DataFrame:
    """One row per accession of an 8-K with item 2.02 in the 8-K table, oldest first."""
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    codes = table["items"].str.split(",").apply(lambda items: [code.strip() for code in items])
    wanted = table[(table["form"] == "8-K") & codes.apply(lambda c: "2.02" in c)]
    wanted = wanted.sort_values(["accepted_utc", "cik"]).drop_duplicates("accession")
    return wanted[["accession", "cik", "accepted_utc"]].reset_index(drop=True)


def _folders(data_dir):
    raw = Path(data_dir) / "raw" / "sec"
    return raw / "filing_index", raw / "exhibits"


def _fetch(url, dest, headers, check, sleep, calls: list):
    calls.append(url)
    try:
        return fetch(url, dest, headers, check, pause=PAUSE, sleep=sleep)
    except RuntimeError as error:
        # fetch raises RuntimeError only for an answer it will not retry; a refusal stops the run at once
        if " answered 403 " in str(error) or " answered 429 " in str(error):
            raise Stop(f"the SEC refused a request, the run stops: {error}") from error
        if " answered 404 " in str(error):      # one page gone must not end a run of thousands
            raise Missing(str(error)) from error
        raise


def _record(accession: str, row, status: str, skipped: bool = False) -> dict:
    if row is None:
        return {"accession": accession, "document": "", "type": "", "seq": "", "size_listed": "",
                "status": status, "skipped": skipped}
    size = row["size"]
    return {"accession": accession, "document": row["document"], "type": row["type"], "seq": int(row["seq"]),
            "size_listed": "" if pd.isna(size) else int(size), "status": status, "skipped": skipped}


def _process(row, headers, data_dir, sleep, calls: list) -> dict:
    accession = row.accession
    index_dir, exhibit_dir = _folders(data_dir)
    index_name = f"{accession}-index.htm"
    if saved_path(index_dir, index_name) is None:
        url = f"{ARCHIVES}/{int(row.cik)}/{accession.replace('-', '')}/{index_name}"
        try:
            _fetch(url, index_dir / f"{index_name}.gz", headers, _check_index, sleep, calls)
        except Missing:
            return _record(accession, None, "missing")
    table = documents(read_saved(index_dir, index_name).decode("utf-8", errors="replace"))
    chosen = release(table)
    lowest = first_ex99(table)
    if chosen is None:
        return _record(accession, lowest, "not_text" if lowest is not None else "no_exhibit")
    name = f"{accession}_{chosen['document']}"
    if saved_path(exhibit_dir, name) is None:
        try:
            _fetch(f"https://www.sec.gov{chosen['href']}", exhibit_dir / f"{name}.gz", headers, _check_release, sleep, calls)
        except Missing:
            return _record(accession, chosen, "missing")
    return _record(accession, chosen, "saved", skipped=lowest["seq"] != chosen["seq"])


def _progress(done: int, total: int, records: list, data_dir) -> str:
    counts = pd.Series([r["status"] for r in records]).value_counts().to_dict()
    skipped = sum(r["skipped"] for r in records)
    return (f"{done} of {total} filings: saved {counts.get('saved', 0)}, no_exhibit {counts.get('no_exhibit', 0)}, "
            f"not_text {counts.get('not_text', 0)}, missing {counts.get('missing', 0)}, lowest EX-99 not text (next used) {skipped}; "
            f"data/ {data_bytes(data_dir) / 1e9:.2f} GB")


def write_downloads(records: list, path) -> None:
    pd.DataFrame(records, columns=DOWNLOAD_COLUMNS).to_csv(path, index=False, lineterminator="\n")


def download(rows: pd.DataFrame, data_dir, *, csv_path, headers: dict, limit: int = None,
             sleep=time.sleep, limit_bytes: int = LIMIT_BYTES) -> tuple:
    """The index page and main release of each filing in ``rows``, saved as received (gzip).

    Returns the per-filing records and the number of requests made. The CSV is written even when
    the run stops early, so a rerun can see what was done.
    """
    check_size(data_dir, limit_bytes)
    todo = rows if limit is None else rows.head(limit)
    records, calls = [], []
    try:
        for done, row in enumerate(todo.itertuples(index=False), 1):
            records.append(_process(row, headers, data_dir, sleep, calls))
            if done % EVERY == 0:
                check_size(data_dir, limit_bytes)
                print(_progress(done, len(todo), records, data_dir), flush=True)
    finally:
        write_downloads(records, csv_path)
    return records, len(calls)


def read_all(rows: pd.DataFrame, data_dir) -> tuple:
    """(text, state) from the saved files alone, no request. ``text``: one row per accession whose
    main release is saved. ``state``: one row per accession of ``rows`` saying where it stands:
    ``saved``, ``no_exhibit`` or ``not_text`` (its index page says so), or ``pending`` (its index
    page or its release is not saved, so nothing is known yet)."""
    index_dir, exhibit_dir = _folders(data_dir)
    out, state = [], []
    for accession in rows["accession"]:
        index_name = f"{accession}-index.htm"
        if saved_path(index_dir, index_name) is None:
            state.append((accession, "pending"))
            continue
        table = documents(read_saved(index_dir, index_name).decode("utf-8", errors="replace"))
        chosen = release(table)
        if chosen is None:
            state.append((accession, "no_exhibit" if first_ex99(table) is None else "not_text"))
            continue
        name = f"{accession}_{chosen['document']}"
        if saved_path(exhibit_dir, name) is None:
            state.append((accession, "pending"))
            continue
        text = visible_text(read_saved(exhibit_dir, name).decode("utf-8", errors="replace"))
        out.append({"accession": accession, "document": chosen["document"], "type": chosen["type"],
                    "chars": len(text), "text": text})
        state.append((accession, "saved"))
    table = pd.DataFrame(out, columns=TEXT_COLUMNS)
    return table.astype({"chars": "int64"}), pd.DataFrame(state, columns=["accession", "status"])


def text_rows(rows: pd.DataFrame, data_dir) -> pd.DataFrame:
    """One row per accession whose main release is saved: its text, read from the saved file."""
    return read_all(rows, data_dir)[0]


def main(argv: list) -> None:
    parser = argparse.ArgumentParser(prog="python -m stockwatch.sec_exhibits")
    commands = parser.add_subparsers(dest="command", required=True)
    fetching = commands.add_parser("download", help="save the index page and main release of each 8-K with item 2.02")
    fetching.add_argument("day", help="the 8-K table's day, as in data/model/sec_8k_<day>.csv")
    fetching.add_argument("--limit", type=int, help="stop after this many filings, oldest first")
    reading = commands.add_parser("text", help="write the text of each saved main release, and where each filing stands")
    reading.add_argument("day")
    args = parser.parse_args(argv)
    rows = filings(DATA_DIR / "model" / f"sec_8k_{args.day}.csv")
    try:
        if args.command == "download":
            headers = {**sec._headers(), "Accept-Encoding": "gzip"}
            csv_path = DATA_DIR / "model" / f"q4_downloads_{args.day}.csv"
            records, requests = download(rows, DATA_DIR, csv_path=csv_path, headers=headers, limit=args.limit)
            print(f"{len(records)} filings, {requests} requests; {csv_path}")
        else:
            table, state = read_all(rows, DATA_DIR)
            out = DATA_DIR / "model" / f"earnings_text_{args.day}.parquet"
            table.to_parquet(out, index=False)
            # where every filing stands, so a reader of the text can tell "no release" from "not downloaded yet"
            state.to_csv(DATA_DIR / "model" / f"q4_status_{args.day}.csv", index=False, lineterminator="\n")
            print(f"{len(table)} rows, {int(table['chars'].sum())} characters -> {out}; "
                  f"{state['status'].value_counts().to_dict()}")
    except Stop as error:
        raise SystemExit(str(error))


if __name__ == "__main__":
    main(sys.argv[1:])

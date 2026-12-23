"""Alpaca news for S&P 500 members as items (task Q5, source ``alpaca_news``).

``python -m stockwatch.alpaca_news`` downloads every page of Alpaca's news for the tickers that
were S&P 500 members since 2016 (``sp500.ever_members``), from ``START`` to the day it runs, and
writes ``data/model/items/alpaca_news.parquet``. Each page is saved once under
``data/raw/alpaca/news/`` as received, so a second run on the same day makes no request. The
item format is in docs/data_contracts.md ("The items table"); how to call Alpaca is in
docs/apis.md, section 1.8.

Symbols are today's and past members' tickers, as Alpaca spells them. Alpaca gives news by the
ticker, so a company that held a symbol before its change is not separated from the one that
holds it now: ``symbol`` here is the ticker, not the company on the item's day (Q8's job).
"""
import hashlib
import json
import time
from pathlib import Path
from urllib.parse import urlencode

import pandas as pd

from stockwatch import sp500
from stockwatch.download import fetch
from stockwatch.env import read_key
from stockwatch.items import COLUMNS, DTYPES, KEY, write_items

NEWS_URL = "https://data.alpaca.markets/v1beta1/news"
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "alpaca" / "news"
OUT = ROOT / "data" / "model" / "items" / "alpaca_news.parquet"
START = "2026-04-29T00:00:00Z"     # the oldest news this account is served (docs/apis.md, 1.8)
SOURCE = "alpaca_news"
BATCH = 50                          # symbols per request
PER_PAGE = 50                       # Alpaca's maximum items a page
PAUSE = 0.3                         # seconds before each request: Alpaca's free plan allows 200 a minute


def _check_news(body: bytes) -> None:
    """Raise unless ``body`` is a news answer: an error page is never saved as data."""
    answer = json.loads(body)
    if not (isinstance(answer, dict) and isinstance(answer.get("news"), list) and "next_page_token" in answer):
        raise ValueError(f"not a news answer: {body[:200]!r}")


def batches(symbols: list) -> list:
    """The symbols in groups of ``BATCH``, in the order given."""
    return [symbols[i:i + BATCH] for i in range(0, len(symbols), BATCH)]


def download_news(groups: list, end: str, folder: Path, headers: dict, *, sleep=time.sleep) -> list:
    """Every page of news for each group of symbols, as the parsed answers, in order."""
    pages = []
    for group in groups:
        # the name holds the symbols' hash, so a membership change never reads another group's pages
        tag = hashlib.sha256(",".join(group).encode("utf-8")).hexdigest()[:8]
        params = {"symbols": ",".join(group), "start": START, "end": end, "limit": PER_PAGE,
                  "include_content": "false", "sort": "asc"}
        number = 1
        while True:
            path = folder / f"news_{tag}_end-{end[:10].replace('-', '')}_p{number:03d}.json"
            body = fetch(f"{NEWS_URL}?{urlencode(params)}", path, headers, _check_news, pause=PAUSE, sleep=sleep)
            answer = json.loads(body)
            pages.append(answer)
            if not answer["next_page_token"]:
                break
            params["page_token"] = answer["next_page_token"]
            number += 1
    return pages


def news_items(pages: list, members: set) -> pd.DataFrame:
    """One row per (item, member symbol) the item names, the first copy of each key kept.

    The same item can come back on two pages, or for two groups of symbols; ``KEY`` is unique, so
    the first copy seen stands. Symbols that are not members are dropped. ``first_seen_utc`` is
    left missing: this backfill was not collected live (docs/data_contracts.md).
    """
    rows = []
    for answer in pages:
        for item in answer["news"]:
            text = "\n".join(part for part in (item["headline"], item["summary"]) if part)
            extra = json.dumps({"author": item["author"], "source": item["source"],
                                "updated_at": item["updated_at"], "url": item["url"]}, sort_keys=True)
            for symbol in item["symbols"]:
                if symbol in members:
                    rows.append({"source": SOURCE, "item_id": str(item["id"]), "symbol": symbol,
                                 "published_utc": pd.Timestamp(item["created_at"]), "time_known": True,
                                 "kind": "headline", "text": text, "extra": extra})
    items = pd.DataFrame(rows, columns=COLUMNS).astype({c: t for c, t in DTYPES.items() if c != "first_seen_utc"})
    items["first_seen_utc"] = pd.Series(pd.NaT, index=items.index, dtype=DTYPES["first_seen_utc"])
    return items.drop_duplicates(KEY, keep="first", ignore_index=True)


def main() -> None:
    today = pd.Timestamp.now(tz="America/New_York").strftime("%Y-%m-%d")
    # end is the day's midnight UTC: the run's pages stay the same all day, so a rerun makes no request
    end = f"{today}T00:00:00Z"
    symbols = sp500.ever_members(sp500.membership(today), sp500.SINCE, today)
    headers = {"APCA-API-KEY-ID": read_key("ALPACA_KEY_ID"), "APCA-API-SECRET-KEY": read_key("ALPACA_SECRET_KEY"),
               "User-Agent": "python-urllib"}
    pages = download_news(batches(symbols), end, RAW_DIR, headers)
    items = news_items(pages, set(symbols))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    write_items(items, OUT)
    print(f"{len(pages)} pages for {len(symbols)} symbols; {len(items)} rows, "
          f"{items['item_id'].nunique()} distinct items -> {OUT}")


if __name__ == "__main__":
    main()

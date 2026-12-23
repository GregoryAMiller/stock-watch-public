"""The daily collector (task Q7): after day D's close, bring the model's inputs up to D.

``python -m stockwatch.collect <D>`` (D a past New York day, on or after the company table's last day)
adds to data/raw/ only what is new, never changing a saved file:

- Truth Social: the whole archive once a calendar month (UTC), as ``trump.py`` names it; on other
  runs only the posts that are new, changed (words, link, media or time) or gone since, with the
  time they were fetched, as ``truth_changes_<stamp>.json``. Like and repost counts are not compared:
  they are measured after the fact;
- Alpaca news of the last few days for every member since 2016, each page under the time it was
  requested, and ``data/model/items/alpaca_news_live.parquet``: the items first seen by these runs,
  ``first_seen_utc`` the time of the first request that returned them;
- the Cboe VIX file of the day and the Treasury par yields of D's year (``context.py``);
- daily bars: one recent window for every series of the company table, a few symbols a request
  (``bars_1Day_recent/``), joined to each series' newest full download; a full download to D is made
  again only where the two disagree on a day both hold (a dividend or split moves the past) or leave a
  gap. ``data/model/prices_daily_<D>.csv.gz`` is then the file ``model_prices`` would write for D,
  gzipped;
- EDGAR's latest 8-K filings (``sp500_filings.download_feed``), and a new submissions file for each
  CIK that filed since its newest one, so ``sp500_filings.model_filings(D)`` works for D.

The company table is extended to D in memory only (``extend_companies``). Each run prints one line
and appends it to data/collect.log; it refuses to start when data/ is within HEADROOM of the cap. It
prints counts and sizes only, never a price. How to run it: docs/runbooks/stage6_model_data.md (Q7).
"""
import gzip
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from urllib.parse import urlencode

import pandas as pd

from stockwatch import alpaca, alpaca_news, context, model_prices, sec, sp500, sp500_filings, trump
from stockwatch.download import fetch, get, record_hash
from stockwatch.items import write_items

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
LOG_PATH = DATA_DIR / "collect.log"
CAP = 20 * 10**9                # bytes: everything under data/ stays below 20 GB (CLAUDE.md)
HEADROOM = 5 * 10**8            # a run adds well under this, so one that starts below CAP - HEADROOM ends below CAP
RECENT_DIR = alpaca.RAW_DIR.parent / "bars_1Day_recent"
RECENT_DAYS = 14                # calendar days a recent window reaches back: about nine trading days of overlap
GROUP = 100                     # symbols a recent request
# A full download older than this many days is made again, so each run reads only the recent windows
# of the last months. The limit is 60 to 119 days by symbol, so the new downloads spread over the days.
CHAIN_DAYS = 60
NEWS_LIVE_DIR = alpaca_news.RAW_DIR.parent / "news_live"
NEWS_LIVE_OUT = alpaca_news.OUT.with_name("alpaca_news_live.parquet")
NEWS_DAYS = 3                   # calendar days of news each run asks for
TRUTH_KEYS = ("id", "created_at", "content", "url", "media")
_FULL = re.compile(r"(?P<symbol>[A-Z.]+)_asof-(?P<asof>\d{4}-\d{2}-\d{2})_" + alpaca._stamp(alpaca.START)
                   + r"_(?P<end>\d{8})T0000Z_p\d{2}\.json$")
_RECENT = re.compile(r"recent_asof-(?P<asof>\d{4}-\d{2}-\d{2})_[0-9a-f]{8}_(?P<start>\d{8})T0000Z_(?P<end>\d{8})T0000Z"
                     r"_p\d{2}\.json$")


def data_size(folder: Path = DATA_DIR) -> int:
    """Bytes of every file under ``folder``."""
    return sum(entry.stat().st_size for entry in folder.rglob("*") if entry.is_file())


def _day(stamp: str) -> str:
    return f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}"


def _next_day(day: str) -> str:
    return (pd.Timestamp(day) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")


def _save_new(dest: Path, body: bytes) -> None:
    """Save ``body`` as a new file in data/raw/ the way ``fetch`` does: never over an existing one."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(f"{dest.name}.{os.getpid()}.part")
    try:
        part.write_bytes(body)
        part.rename(dest)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    record_hash(dest)


# --- the company table ---------------------------------------------------------------------------

def extend_companies(table: pd.DataFrame, history: pd.DataFrame, last_day: str) -> pd.DataFrame:
    """The company table carried from its last day to ``last_day``: each row open on that day runs to
    the end of its membership span (``last_day`` while still a member) and a series row's ``asof`` moves
    with it; a ticker that joins after that day gets a row of its own, keyed by the ticker. A joining
    ticker already in the table (a company back, or a reused symbol) raises: its key is a hand decision."""
    end = table["to"].max()
    day = pd.Timestamp(last_day)
    if day < end:
        raise ValueError(f"{last_day} is before the company table's last day {end:%Y-%m-%d}")
    spans = model_prices.spans(history, model_prices.START, last_day)
    out = table.copy()
    for i in out.index[out["to"] == end]:
        ticker = out.at[i, "ticker"]
        span = spans[(spans["ticker"] == ticker) & (spans["from"] <= end) & (spans["to"] >= end)]
        if span.empty:
            raise ValueError(f"{ticker}: open on {end:%Y-%m-%d} in the company table but not a member then")
        out.at[i, "to"] = span["to"].iloc[0]
        if out.at[i, "series"] and out.at[i, "asof"] == f"{end:%Y-%m-%d}":
            out.at[i, "asof"] = f"{span['to'].iloc[0]:%Y-%m-%d}"
    rows = []
    for span in spans[spans["from"] > end].itertuples(index=False):
        if span.ticker in set(table["ticker"]) or span.ticker in set(table["company"]):
            raise ValueError(f"{span.ticker} joins on {span[1]:%Y-%m-%d} and is already in the company table: "
                             "add its row to stockwatch/sp500_companies.csv by hand")
        rows.append({"company": span.ticker, "ticker": span.ticker, "from": span[1], "to": span.to, "series": True,
                     "asof": f"{span.to:%Y-%m-%d}", "series_from": pd.NaT, "series_to": pd.NaT,
                     "note": "joined after the table's last day; added by the collector"})
    if rows:
        out = pd.concat([out, pd.DataFrame(rows, columns=out.columns)], ignore_index=True)
    model_prices.check_companies(out, spans)
    return out


def companies(last_day: str) -> pd.DataFrame:
    """The company table as ``model_prices.load_companies`` gives it, carried to ``last_day`` by
    ``extend_companies`` with the membership lists as they stood on ``last_day``. Reads saved files
    only: FileNotFoundError when the pinned membership files are not in data/raw/sp500/, ValueError
    from ``extend_companies`` when the day is before the table's last day or a joining ticker needs a
    hand row."""
    last_day = pd.Timestamp(last_day).strftime("%Y-%m-%d")
    for path in (sp500.RAW_DIR / f"sp500_history_{sp500.REPO_COMMIT[:10]}.csv",
                 sp500.RAW_DIR / f"wikipedia_sp500_changes_{sp500.WIKI_REVISION}.wiki"):
        if not path.exists():
            raise FileNotFoundError(f"{path} is not saved: run python -m stockwatch.sp500")
    return extend_companies(model_prices.load_companies(), sp500.membership(last_day), last_day)


# --- daily bars ----------------------------------------------------------------------------------

def full_sets(folder: Path) -> dict:
    """The saved full downloads (from START) in ``folder``: (symbol, asof) -> {end day: [pages]}."""
    sets = {}
    for path in sorted(folder.glob("*_asof-*.json")):
        name = _FULL.match(path.name)
        if name:
            sets.setdefault((name["symbol"], name["asof"]), {}).setdefault(_day(name["end"]), []).append(path)
    return sets


def read_recent(paths: list) -> pd.DataFrame:
    """The bars of one recent request's pages: date, symbol, adj_open, adj_close, volume, as
    ``alpaca.daily_prices`` gives them with ``full``. Two bars for one symbol and day raise."""
    parts = [alpaca.daily_prices([], full=True)]
    for path in paths:
        for symbol, bars in (json.loads(Path(path).read_bytes())["bars"] or {}).items():
            rows = pd.DataFrame(bars, columns=["t", "o", "c", "v"])
            parts.append(pd.DataFrame({"date": alpaca.bar_dates(rows["t"]).astype("str"), "symbol": symbol,
                                       "adj_open": rows["o"].astype("float64"), "adj_close": rows["c"].astype("float64"),
                                       "volume": rows["v"].astype("int64")}))
    out = pd.concat(parts, ignore_index=True)
    if out.duplicated(["date", "symbol"]).any():
        raise ValueError(f"{Path(paths[0]).name}: two bars for one symbol and day")
    return out


def chain_limit(symbol: str, last_day: str) -> str:
    """The oldest end day a full download of ``symbol`` may have and still be joined for ``last_day``."""
    days = CHAIN_DAYS + int(hashlib.sha256(symbol.encode("utf-8")).hexdigest(), 16) % CHAIN_DAYS
    return (pd.Timestamp(last_day) - pd.Timedelta(days=days)).strftime("%Y-%m-%d")


def recent_sets(folder: Path, since: str) -> list:
    """The saved recent requests in ``folder`` that end after ``since``, each a dict of asof, start,
    end (days; the window holds start to the day before end), the symbols it asked for, and its bars."""
    requests = {}
    for path in sorted(folder.glob("recent_asof-*_p??.json")):
        name = _RECENT.match(path.name)
        if not name:
            raise ValueError(f"{path.name} is not named as download_recent names a page")
        if _day(name["end"]) <= since:
            continue
        requests.setdefault(path.name.rsplit("_p", 1)[0], []).append(path)
    out = []
    for request, paths in requests.items():
        name = _RECENT.match(paths[0].name)
        symbols = json.loads((folder / f"{request}_symbols.json").read_bytes())
        if hashlib.sha256(",".join(symbols).encode("utf-8")).hexdigest()[:8] != request.split("_")[2]:
            raise ValueError(f"{request}_symbols.json does not list the symbols its name's hash was made from")
        bars = read_recent(paths)
        if not set(bars["symbol"]) <= set(symbols):
            raise ValueError(f"{request}: bars for symbols it did not ask for")
        out.append({"asof": name["asof"], "start": _day(name["start"]), "end": _day(name["end"]),
                    "symbols": frozenset(symbols), "bars": bars})
    return out


class NoBar(ValueError):
    """SPY's answer for D holds no bar on D: not saved, so a later run asks again."""


def download_recent(groups: dict, last_day: str, folder: Path, headers: dict, *, check=alpaca._check_bars,
                    sleep=time.sleep) -> int:
    """One recent window to ``last_day`` for each asof's symbols, GROUP symbols a request, every page
    saved; a saved page is read instead. Returns the number of requests sent or read."""
    start = (pd.Timestamp(last_day) - pd.Timedelta(days=RECENT_DAYS)).strftime("%Y-%m-%d")
    end = _next_day(last_day)
    count = 0
    for asof, symbols in sorted(groups.items()):
        symbols = sorted(symbols)
        for at in range(0, len(symbols), GROUP):
            chunk = symbols[at:at + GROUP]
            # the name holds the symbols' hash, so another set of symbols never reads these pages
            tag = hashlib.sha256(",".join(chunk).encode("utf-8")).hexdigest()[:8]
            params = {"symbols": ",".join(chunk), "timeframe": "1Day", "start": f"{start}T00:00:00Z",
                      "end": f"{end}T00:00:00Z", "limit": 10000, "adjustment": "all", "feed": "sip", "asof": asof}
            request = f"recent_asof-{asof}_{tag}_{alpaca._stamp(start)}_{alpaca._stamp(end)}"
            # what was asked for, so a symbol with no bars in the answer reads as none, not as not asked
            listed = folder / f"{request}_symbols.json"
            if not listed.exists():
                _save_new(listed, json.dumps(chunk).encode("utf-8"))
            number = 1
            while True:
                path = folder / f"{request}_p{number:02d}.json"
                body = fetch(f"{alpaca.BARS_URL}?{urlencode(params)}", path, headers, check,
                             pause=alpaca.PAUSE, sleep=sleep)
                count += 1
                token = json.loads(body)["next_page_token"]
                if not token:
                    break
                params["page_token"] = token
                number += 1
    return count


def stitch(full: dict, recents: list, symbol: str, asofs: tuple, last_day: str):
    """One series' bars from START to ``last_day``: its newest full download with an asof inside
    ``asofs`` (low, high) and ending by the day after ``last_day``, then the recent windows after it.
    None where they cannot be joined: no full download, one older than ``chain_limit``, a day left out
    between windows, or two files
    that disagree on a day both cover (a bar's open or close differs, or one has a bar the other lacks).
    Where they agree the newest file's bar stands, so a later volume correction is kept."""
    low, high = asofs
    limit = _next_day(last_day)
    bases = [(end, asof, paths) for (s, asof), ends in full.items() if s == symbol and low <= asof <= high
             for end, paths in ends.items() if end <= limit]
    if not bases:
        return None
    end, _, paths = max(bases, key=lambda base: base[:2])
    if recents and end < chain_limit(symbol, last_day):
        return None
    parts = [(alpaca.START, end, alpaca.daily_prices(paths, full=True))]
    reach = end
    for window in sorted((w for w in recents if low <= w["asof"] <= high and end < w["end"] <= limit
                          and symbol in w["symbols"]),
                         key=lambda w: (w["start"], w["end"])):
        if window["start"] > reach:
            return None
        reach = max(reach, window["end"])
        own = window["bars"][window["bars"]["symbol"] == symbol]
        parts.append((window["start"], window["end"], own.sort_values("date", ignore_index=True)))
    if reach < limit:
        return None
    for i, (start_a, end_a, bars_a) in enumerate(parts):
        for start_b, end_b, bars_b in parts[i + 1:]:
            low_day, high_day = max(start_a, start_b), min(end_a, end_b)
            a = bars_a[(bars_a["date"] >= low_day) & (bars_a["date"] < high_day)].set_index("date")
            b = bars_b[(bars_b["date"] >= low_day) & (bars_b["date"] < high_day)].set_index("date")
            # equals compares the days as well as the values
            if not a[["adj_open", "adj_close"]].equals(b[["adj_open", "adj_close"]]):
                return None
    # later windows come later in parts: their copy of a day is the one kept
    joined = pd.concat([bars for _, _, bars in parts], ignore_index=True)
    joined = joined.drop_duplicates("date", keep="last").assign(symbol=symbol)
    return joined.sort_values("date", ignore_index=True)


def series_lines(table: pd.DataFrame, table_end: str, last_day: str) -> list:
    """(company, ticker, asof to request, asofs a saved file may have, last day needed) of every series
    row: a row the collector carried on (its asof was the table's last day) takes files of any asof from
    that day on; any other row only files of its own asof."""
    lines = []
    for row in table[table["series"]].itertuples(index=False):
        carried = row.asof >= table_end
        lines.append((row.company, row.ticker, row.asof, (table_end, last_day) if carried else (row.asof, row.asof),
                      row.series_to))
    return lines


def collect_prices(table: pd.DataFrame, table_end: str, last_day: str, full_dir: Path, recent_dir: Path,
                   headers: dict, *, sleep=time.sleep) -> tuple:
    """(prices, counts): ``model_prices``'s long file for ``last_day`` from joined downloads, or None when
    SPY has no bar on ``last_day`` (no trading that day)."""
    counts = {"recent_requests": 0, "full_requests": 0}
    market_asofs = (table_end, last_day)
    def market_check(body):
        alpaca._check_bars(body)
        spy = (json.loads(body)["bars"] or {}).get(alpaca.MARKET) or []
        if not any(alpaca.bar_dates(pd.Series([bar["t"]])).iloc[0] == last_day for bar in spy):
            raise NoBar(f"no {alpaca.MARKET} bar on {last_day}")

    try:
        counts["recent_requests"] += download_recent({last_day: [alpaca.MARKET]}, last_day, recent_dir, headers,
                                                     check=market_check, sleep=sleep)
    except NoBar:
        # a weekend, a holiday, or a bar not built yet: nothing is saved, so a later run asks again
        counts["recent_requests"] += 1
        return None, counts
    # windows ending before every chain_limit can join nothing
    since = (pd.Timestamp(last_day) - pd.Timedelta(days=2 * CHAIN_DAYS + 1)).strftime("%Y-%m-%d")
    recents = recent_sets(recent_dir, since)
    lines = series_lines(table, table_end, last_day)
    full = full_sets(full_dir)
    groups = {}
    for company, ticker, asof, asofs, series_to in lines:
        # a series cut before the table's last day needs nothing after its full download
        if pd.isna(series_to) or f"{series_to:%Y-%m-%d}" >= table_end:
            groups.setdefault(asof, set()).add(ticker)
    counts["recent_requests"] += download_recent(groups, last_day, recent_dir, headers, sleep=sleep)
    recents = recent_sets(recent_dir, since)
    bars = {}
    for company, ticker, asof, asofs, series_to in [(alpaca.MARKET, alpaca.MARKET, last_day, market_asofs, pd.NaT)] + lines:
        cut = pd.notna(series_to) and f"{series_to:%Y-%m-%d}" < table_end
        got = (stitch(full, [], ticker, asofs, table_end) if cut else stitch(full, recents, ticker, asofs, last_day))
        if got is None:
            alpaca.download_daily([(ticker, asof)], last_day if not cut else table_end, full_dir, headers, sleep=sleep)
            counts["full_requests"] += 1
            full = full_sets(full_dir)
            got = stitch(full, [] if cut else recents, ticker, asofs, table_end if cut else last_day)
            if got is None:
                raise ValueError(f"{ticker} as of {asof}: a new full download still does not join")
        bars[company] = got
    market = bars.pop(alpaca.MARKET)
    alpaca.check_market(market, last_day)
    prices = pd.concat([model_prices.assemble(table, lambda row: bars[row.company]),
                        market.assign(company=alpaca.MARKET, ticker=alpaca.MARKET)[model_prices.OUT_COLUMNS]],
                       ignore_index=True)
    return prices.sort_values(["date", "company"]), counts


def write_gzip_csv(prices: pd.DataFrame, path: Path) -> None:
    """``prices`` as ``model_prices`` writes its CSV, gzipped with no name or time inside, so the same
    table always gives the same bytes. An existing file is never replaced."""
    body = gzip.compress(prices.to_csv(index=False, lineterminator="\n").encode("utf-8"), compresslevel=6, mtime=0)
    part = path.with_name(f"{path.name}.{os.getpid()}.part")
    try:
        part.write_bytes(body)
        part.rename(path)
    except BaseException:
        part.unlink(missing_ok=True)
        raise


# --- Truth Social --------------------------------------------------------------------------------

def _truth_list(body: bytes) -> list:
    posts = json.loads(body)
    if not isinstance(posts, list) or not posts:
        raise ValueError("the Truth Social archive is not a list of posts")
    for post in posts:
        if not (isinstance(post, dict) and set(TRUTH_KEYS) <= set(post) and isinstance(post["id"], str)):
            raise ValueError(f"a Truth Social post lacks one of {TRUTH_KEYS}")
    return posts


def _kept(post: dict) -> dict:
    return {key: post[key] for key in TRUTH_KEYS}


def truth_state(folder: Path) -> tuple:
    """(posts by id, the newest full archive's day) as the newest full archive and the change files
    after its day leave them. None for the day when no full archive is saved."""
    fulls = sorted(folder.glob("truth_archive_????-??-??.json"))
    if not fulls:
        return {}, None
    day = fulls[-1].stem.rsplit("_", 1)[1]
    state = {post["id"]: _kept(post) for post in _truth_list(fulls[-1].read_bytes())}
    # a change file from the full archive's own day may be from before it: left out, it only repeats
    for path in sorted(folder.glob("truth_changes_*.json")):
        if _day(path.stem.rsplit("_", 1)[1]) <= day:
            continue
        changes = json.loads(path.read_bytes())
        for post in changes["posts"]:
            state[post["id"]] = post
        for gone in changes["gone"]:
            state.pop(gone, None)
    return state, day


def truth_changes(state: dict, posts: list) -> tuple:
    """(posts new or changed since ``state``, ids in ``state`` the archive no longer holds), each sorted by id."""
    now = {post["id"]: _kept(post) for post in posts}
    changed = [now[i] for i in sorted(now) if state.get(i) != now[i]]
    return changed, sorted(set(state) - set(now))


def collect_truth(folder: Path, now: pd.Timestamp, *, getter=get) -> dict:
    """Fetch the archive; save it whole when no full archive of this UTC month is saved, else save the
    changes (if any). Returns counts."""
    body = getter(trump.TRUTH_URL, {"User-Agent": "python-urllib"})
    posts = _truth_list(body)
    state, day = truth_state(folder)
    if day is None or day[:7] != f"{now:%Y-%m}":
        dest = folder / f"truth_archive_{now:%Y-%m-%d}.json"
        if not dest.exists():
            _save_new(dest, body)
        return {"truth_posts": len(posts), "truth_full": 1, "truth_new_or_changed": 0, "truth_gone": 0}
    changed, gone = truth_changes(state, posts)
    if changed or gone:
        record = {"fetched_utc": f"{now:%Y-%m-%dT%H:%M:%SZ}", "posts": changed, "gone": gone}
        _save_new(folder / f"truth_changes_{now:%Y%m%dT%H%M%SZ}.json",
                  json.dumps(record, ensure_ascii=False, sort_keys=True).encode("utf-8"))
    return {"truth_posts": len(posts), "truth_full": 0, "truth_new_or_changed": len(changed), "truth_gone": len(gone)}


# --- Alpaca news ---------------------------------------------------------------------------------

def news_start(symbols: list, last_day: str, live_dir: Path, held_dir: Path) -> pd.Timestamp:
    """Where a run's news request starts: NEWS_DAYS before ``last_day``, or earlier, so a missed day or a
    run that stopped partway leaves no hole. A symbol is covered up to the newest live request that
    listed it and reached its last page, less NEWS_DAYS for items Alpaca indexes late; a symbol no
    live request covers, from the backfill's end."""
    start = pd.Timestamp(last_day, tz="UTC") - pd.Timedelta(days=NEWS_DAYS)
    covered = {}
    for listed in live_dir.glob("news_live_*_symbols.json"):
        _, _, tag, stamp, _ = listed.stem.split("_")
        # page numbers have three digits or more
        pages = sorted(live_dir.glob(f"news_live_{tag}_{stamp}_p[0-9][0-9][0-9]*.json"), key=lambda p: int(p.stem.rsplit("_p", 1)[1]))
        if not pages or json.loads(pages[-1].read_bytes())["next_page_token"]:
            continue        # a request that stopped before its last page covers nothing
        for symbol in json.loads(listed.read_bytes()):
            covered[symbol] = max(covered.get(symbol, pd.Timestamp(0, tz="UTC")), pd.Timestamp(stamp, tz="UTC"))
    ends = [pd.Timestamp(p.stem.split("_end-")[1][:8], tz="UTC") for p in held_dir.glob("news_*_end-*.json")]
    backfill = max(ends) if ends else start
    for symbol in symbols:
        start = min(start, covered[symbol] - pd.Timedelta(days=NEWS_DAYS) if symbol in covered else backfill)
    return start


def download_news_live(symbols: list, start: pd.Timestamp, folder: Path, headers: dict, now: pd.Timestamp, *,
                       sleep=time.sleep) -> int:
    """Every page of news for ``symbols`` from ``start`` to ``now``, saved under ``now``. Returns the
    number of pages."""
    stamp = now.strftime("%Y%m%dT%H%M%SZ")
    start = start.strftime("%Y-%m-%dT%H:%M:%SZ")
    count = 0
    for group in alpaca_news.batches(symbols):
        tag = hashlib.sha256(",".join(group).encode("utf-8")).hexdigest()[:8]
        params = {"symbols": ",".join(group), "start": start, "end": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
                  "limit": alpaca_news.PER_PAGE, "include_content": "false", "sort": "asc"}
        # what was asked for, so a later run knows which symbols a finished request covered
        listed = folder / f"news_live_{tag}_{stamp}_symbols.json"
        if not listed.exists():
            _save_new(listed, json.dumps(group).encode("utf-8"))
        number = 1
        while True:
            path = folder / f"news_live_{tag}_{stamp}_p{number:03d}.json"
            body = fetch(f"{alpaca_news.NEWS_URL}?{urlencode(params)}", path, headers, alpaca_news._check_news,
                         pause=alpaca_news.PAUSE, sleep=sleep)
            count += 1
            token = json.loads(body)["next_page_token"]
            if not token:
                break
            params["page_token"] = token
            number += 1
    return count


def live_items(live_dir: Path, held_dir: Path, members: set) -> pd.DataFrame:
    """The news items first seen by the collector's runs: items in no backfill page of ``held_dir``
    made before the first live run, one row per (item, member symbol) with ``first_seen_utc`` the time
    of the first run whose pages returned that item for that symbol (the request's time, seconds before
    the answer came); text from the same page."""
    live = sorted(live_dir.glob("news_live_*_p[0-9][0-9][0-9]*.json"),
                  key=lambda p: (p.stem.split("_")[3], int(p.stem.rsplit("_p", 1)[1]), p.name))
    # a backfill rerun later must not take items the live runs saw first
    first = live[0].stem.split("_")[3][:8] if live else "99999999"
    held = {str(item["id"]) for path in held_dir.glob("news_*_end-*.json") if path.stem.split("_end-")[1][:8] <= first
            for item in json.loads(path.read_bytes())["news"]}
    pages, seen = [], {}
    for path in live:
        moment = pd.Timestamp(path.stem.split("_")[3], tz="UTC")
        answer = json.loads(path.read_bytes())
        answer = {**answer, "news": [item for item in answer["news"] if str(item["id"]) not in held]}
        for item in answer["news"]:
            for symbol in item["symbols"]:
                seen.setdefault((str(item["id"]), symbol), moment)
        pages.append(answer)
    items = alpaca_news.news_items(pages, members)
    keys = pd.Series(list(zip(items["item_id"], items["symbol"])), index=items.index, dtype=object)
    items["first_seen_utc"] = pd.to_datetime(keys.map(seen), utc=True).astype(items["first_seen_utc"].dtype)
    return items


# --- the run -------------------------------------------------------------------------------------

def _alpaca_headers() -> dict:
    from stockwatch.env import read_key

    return {"APCA-API-KEY-ID": read_key("ALPACA_KEY_ID"), "APCA-API-SECRET-KEY": read_key("ALPACA_SECRET_KEY"),
            "User-Agent": "python-urllib"}


def refresh_submissions(ciks: list, last_day: str, folder: Path, feed: tuple, headers: dict, *, sleep=time.sleep) -> int:
    """A new submissions file for each CIK whose newest one may lack an 8-K made by the end of
    ``last_day`` (``sp500_filings.unseen``). Returns how many CIKs were refreshed."""
    stale = []
    for cik in ciks:
        mains = sorted(folder.glob(f"CIK{cik}_????-??-??.json"))
        day = mains[-1].stem.split("_")[-1] if mains else None
        if day is None or (day <= last_day and sp500_filings.unseen(cik, day, last_day, feed)):
            stale.append(cik)
    sec.download_submissions(stale, sp500_filings.FIRST_DAY, folder, headers, sleep=sleep)
    return len(stale)


def feed_until(ciks: list, last_day: str, folder: Path, intervals: list) -> pd.Timestamp:
    """How far back the feed must be read this run: to ``saved_from`` the oldest newest submissions file
    not after ``last_day``, or to where the saved runs' joined stretch from there ends."""
    days = []
    for cik in ciks:
        mains = sorted(folder.glob(f"CIK{cik}_????-??-??.json"))
        if mains and mains[-1].stem.split("_")[-1] <= last_day:
            days.append(mains[-1].stem.split("_")[-1])
    start = sp500_filings.saved_from(min(days) if days else last_day)
    reach = start
    for begin, finish in sorted(intervals):
        if begin > reach:
            break
        reach = max(reach, finish)
    return reach


def log_line(fields: dict) -> str:
    return " ".join(f"{key}={value}" for key, value in fields.items())


def run(last_day: str, now: pd.Timestamp) -> dict:
    """Everything one run does for ``last_day``; the fields of its log line."""
    fields = {}
    table_end = f"{model_prices.load_companies()['to'].max():%Y-%m-%d}"
    # before anything is saved: a joining ticker that needs a hand row stops the run here
    table = companies(last_day)
    history = sp500.membership(last_day)
    fields["companies"] = table["company"].nunique()
    ciks_table = pd.read_csv(sp500_filings.CIKS_PATH, dtype=str, keep_default_na=False)
    members = sp500.members(history, last_day)
    on_day = table[(table["from"] <= pd.Timestamp(last_day)) & (table["to"] >= pd.Timestamp(last_day))]
    fields["members"] = len(members)
    fields["members_without_cik_row"] = int((~on_day["company"].isin(ciks_table["company"])).sum())

    fields.update(collect_truth(trump.RAW_DIR, now))

    symbols = sp500.ever_members(history, sp500.SINCE, last_day)
    headers = _alpaca_headers()
    start = news_start(symbols, last_day, NEWS_LIVE_DIR, alpaca_news.RAW_DIR)
    fields["news_from"] = f"{start:%Y-%m-%dT%H:%M:%SZ}"
    fields["news_pages"] = download_news_live(symbols, start, NEWS_LIVE_DIR, headers, now)
    items = live_items(NEWS_LIVE_DIR, alpaca_news.RAW_DIR, set(symbols))
    NEWS_LIVE_OUT.parent.mkdir(parents=True, exist_ok=True)
    write_items(items, NEWS_LIVE_OUT)
    fields["news_live_items"] = items["item_id"].nunique()

    day = f"{now:%Y-%m-%d}"
    fetch(context.VIX_URL, context.vix_path(day), context.HEADERS, context._check_vix)
    year = int(last_day[:4])
    fetch(context.treasury_url(year), context.treasury_path(year, day), context.HEADERS, context._check_rates, pause=1.0)

    out = model_prices.MODEL_DIR / f"prices_daily_{last_day}.csv.gz"
    if out.exists():
        fields["prices"] = "kept"
    else:
        prices, counts = collect_prices(table, table_end, last_day, alpaca.RAW_DIR, RECENT_DIR, headers)
        fields.update(counts)
        if prices is None:
            fields["prices"] = "no_trading"
            return fields
        model_prices.MODEL_DIR.mkdir(parents=True, exist_ok=True)
        write_gzip_csv(prices, out)
        fields["prices"] = "written"
        fields["price_rows"] = len(prices)
        fields["price_companies"] = prices["company"].nunique()
        traded = set(prices.loc[prices["date"] == last_day, "company"])
        fields["members_without_bar_on_D"] = int((~on_day["company"].isin(traded)).sum())

    ciks = sorted(set(ciks_table["cik"]) - {""})
    sec_headers = sec._headers()
    sp500_filings.FEED_DIR.mkdir(parents=True, exist_ok=True)
    _, intervals = sp500_filings.read_feed()
    until = feed_until(ciks, last_day, sec.SUBMISSIONS_DIR, intervals)
    fields["feed_pages"] = len(sp500_filings.download_feed(sp500_filings.FEED_DIR, sec_headers, until, now=now))
    feed = sp500_filings.read_feed()
    fields["submissions_refreshed"] = refresh_submissions(ciks, last_day, sec.SUBMISSIONS_DIR, feed, sec_headers)
    filings, _ = sp500_filings.model_filings(last_day)
    fields["filings"] = len(filings)
    return fields


def main(argv: list) -> None:
    if len(argv) != 1:
        raise SystemExit("usage: python -m stockwatch.collect <D: a past New York day, YYYY-MM-DD>")
    last_day = pd.Timestamp(argv[0]).strftime("%Y-%m-%d")
    now = pd.Timestamp.now(tz="UTC").floor("s")
    today = f"{now.tz_convert(alpaca.MARKET_TZ):%Y-%m-%d}"
    fields = {"run_utc": f"{now:%Y-%m-%dT%H:%M:%SZ}", "D": last_day}
    began = time.monotonic()
    size = data_size()
    try:
        if last_day >= today:
            raise ValueError(f"D must be before today in New York ({today}), so its bar is final")
        if size >= CAP - HEADROOM:
            raise ValueError(f"data/ holds {size} bytes, within {HEADROOM} of the {CAP}-byte cap: nothing written")
        fields.update(run(last_day, now))
        fields["status"] = "ok"
    except Exception as error:
        fields["status"] = "failed"
        fields["error"] = f"{type(error).__name__}: {error}".replace("\n", " ")[:300]
        raise
    finally:
        fields["data_bytes_before"] = size
        fields["data_bytes_added"] = data_size() - size
        fields["seconds"] = round(time.monotonic() - began)
        line = log_line(fields)
        print(line)
        DATA_DIR.mkdir(exist_ok=True)
        with open(LOG_PATH, "a", encoding="utf-8", newline="\n") as log:
            log.write(line + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])

"""Alpaca's corporate actions for the S&P 500 model's companies: the source of stockwatch/sp500_actions.csv.

``python -m stockwatch.corporate_actions <D>`` downloads every action type but cash dividends for
every ticker in stockwatch/sp500_companies.csv from 2016-01-01 to D, into
data/raw/alpaca/corporate_actions/ (a saved page is read, not fetched again), and writes
``data/model/alpaca_actions_<D>.csv``: one row per action, with the company whose membership row
holds the action's symbol on its date ("" when the symbol was not a member then). It prints counts
only, never a price or a ratio.

The tracked table ``stockwatch/sp500_actions.csv`` is drafted from that file and kept by hand: each
row names its source. How it is used: docs/runbooks/stage6_model_table.md; the calls: docs/apis.md 1.9.
"""
import hashlib
import json
import time
from pathlib import Path

import pandas as pd

from stockwatch import alpaca, model_prices
from stockwatch.download import fetch

URL = "https://data.alpaca.markets/v1/corporate-actions"
RAW_DIR = alpaca.RAW_DIR.parent / "corporate_actions"
ACTIONS_PATH = Path(__file__).resolve().parent / "sp500_actions.csv"
START = "2016-01-01"
# every type but cash_dividend, which would be most of the rows and is already in the adjusted bars
TYPES = ("spin_off", "reverse_split", "forward_split", "unit_split", "stock_dividend", "cash_merger", "stock_merger",
         "stock_and_cash_merger", "redemption", "name_change", "worthless_removal", "rights_distribution")
CHUNK = 50                  # symbols a request
COLUMNS = ["type", "symbol", "date", "other_symbol", "old_cusip", "new_cusip", "whole_ratio", "id"]
# split_or_spin: a forward split, or a reverse split with blank CUSIPs, which is how Alpaca files many
# spin-offs (DHR's Fortive 2016-07-05 as a forward split with a CUSIP; UTX's Carrier and Otis
# 2020-04-03 as a whole reverse split). The record cannot tell them from real splits, which are kept
# on purpose
# (the lead's ruling, 2026-12-19: a row costs one overnight move, a missing spin-off a false loss)
KINDS = ("spin_off", "split_or_spin", "new_series")
ACTION_COLUMNS = ["company", "ticker", "date", "kind", "source", "confirmed", "note"]


def _check(body: bytes) -> None:
    data = json.loads(body)
    if not isinstance(data, dict) or not isinstance(data.get("corporate_actions"), dict):
        raise ValueError("not a corporate-actions answer")


def download(symbols: list, start: str, end: str, folder: Path, headers: dict, *, sleep=time.sleep) -> list:
    """Every page of the answers for ``symbols`` in chunks of CHUNK, sorted so a rerun names the
    same files; a saved page is read, not fetched again."""
    symbols = sorted(set(symbols))
    paths = []
    for i in range(0, len(symbols), CHUNK):
        part = symbols[i:i + CHUNK]
        token, page = None, 1
        while True:
            url = (f"{URL}?symbols={','.join(part)}&types={','.join(TYPES)}&start={start}&end={end}&limit=1000"
                   + (f"&page_token={token}" if token else ""))
            # the hash names the chunk's exact symbols: a changed chunk is fetched anew, never read from an old file
            digest = hashlib.sha1(",".join(part).encode()).hexdigest()[:8]
            path = folder / f"{part[0]}-{part[-1]}_{len(part)}_{digest}_{start}_{end}_p{page:02d}.json"
            data = json.loads(fetch(url, path, headers, _check, pause=alpaca.PAUSE, sleep=sleep))
            paths.append(path)
            token = data.get("next_page_token")
            if not token:
                break
            page += 1
    return paths


def _whole(row: dict):
    """For a split: whether new_rate/old_rate is a whole-number ratio either way (a real split), else
    None. A spin-off recorded as a split carries a fraction such as 1/0.86."""
    if "new_rate" not in row or "old_rate" not in row:
        return None
    big, small = sorted([float(row["new_rate"]), float(row["old_rate"])], reverse=True)
    ratio = big / small
    return abs(ratio - round(ratio)) < 1e-6


def actions(paths: list) -> pd.DataFrame:
    """One row per action in the saved pages: its type (singular, as in TYPES), the symbol it is
    about, its date (ex_date, else effective_date, else process_date), the other symbol (a
    spin-off's new symbol, a rename's new symbol, a merger's acquirer), the CUSIPs, whether a
    split's ratio is whole, and Alpaca's id. An action on several pages is kept once."""
    rows = []
    for path in paths:
        for group, items in json.loads(Path(path).read_bytes())["corporate_actions"].items():
            kind = group.removesuffix("s")
            for item in items:
                symbol = item.get("source_symbol") or item.get("symbol") or item.get("old_symbol") or item.get("acquiree_symbol")
                other = item.get("new_symbol") if "source_symbol" in item or "old_symbol" in item else item.get("acquirer_symbol")
                rows.append({"type": kind, "symbol": symbol or "",
                             "date": item.get("ex_date") or item.get("effective_date") or item.get("process_date"),
                             "other_symbol": other or "",
                             "old_cusip": item.get("old_cusip") or item.get("source_cusip") or item.get("cusip") or "",
                             "new_cusip": item.get("new_cusip") or item.get("cusip") or "", "whole_ratio": _whole(item), "id": item["id"]})
    out = pd.DataFrame(rows, columns=COLUMNS).drop_duplicates("id")
    if out["date"].isna().any():
        raise ValueError(f"actions without a date: {out.loc[out['date'].isna(), 'id'].tolist()}")
    return out.sort_values(["date", "symbol", "type", "id"], ignore_index=True)


RENAME_GRACE = pd.Timedelta(days=5)


def with_company(found: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """``found`` with the company whose row of the company table holds the symbol on the action's
    date, and that company's ticker that day. An action Alpaca files under the old symbol on a
    rename day (UTX on 2020-04-03) falls just after the old ticker's row: a row of the symbol ending
    within RENAME_GRACE before the date gives the company, if it has a row on the date. Both are ""
    when nothing holds the symbol then (not a member's action).
    shortcut: a rename that starts a new company key (DLPH_2017 to APTV, ARNC_2020 to HWM) is not
    followed; those few are added to the table by hand. Upgrade if a rerun meets more."""
    found = found.copy()
    found["company"], found["ticker"] = "", ""
    days = pd.to_datetime(found["date"], format="%Y-%m-%d")
    for i, (symbol, day) in enumerate(zip(found["symbol"], days)):
        mine = table[table["ticker"] == symbol]
        hit = mine[(mine["from"] <= day) & (mine["to"] >= day)]
        if hit.empty:
            hit = mine[(mine["to"] < day) & (mine["to"] >= day - RENAME_GRACE)]
        if hit.empty:
            continue
        company = hit["company"].iloc[0]
        today = table[(table["company"] == company) & (table["from"] <= day) & (table["to"] >= day)]
        if len(today):
            found.iloc[i, found.columns.get_loc("company")] = company
            found.iloc[i, found.columns.get_loc("ticker")] = today["ticker"].iloc[0]
    return found


def drafted(found: pd.DataFrame, table: pd.DataFrame, bars: pd.DataFrame) -> pd.DataFrame:
    """The rows of the actions table that Alpaca's records give: every spin_off, every forward split
    and every reverse split with blank CUSIPs (split_or_spin); a reverse split with a CUSIP change is
    a real one and left out. An action off
    every member's day (``found`` from with_company has no company) goes to the one company of the
    table that uses its symbol, if that company's bars (``bars``: date, company) cover the date;
    else it is left out (a reused symbol's later owner, or a series cut there)."""
    spin = found["type"] == "spin_off"
    split = (found["type"] == "forward_split") \
        | ((found["type"] == "reverse_split") & (found["old_cusip"] == "") & (found["new_cusip"] == ""))
    rows = found[spin | split].copy()
    rows["kind"] = rows["type"].where(rows["type"] == "spin_off", "split_or_spin")
    span = bars.assign(date=pd.to_datetime(bars["date"])).groupby("company")["date"].agg(["min", "max"])
    owners = table.groupby("ticker")["company"].unique()
    for i in rows.index[rows["company"] == ""]:
        day = pd.Timestamp(rows.at[i, "date"])
        covered = [c for c in owners.get(rows.at[i, "symbol"], [])
                   if c in span.index and span.at[c, "min"] <= day <= span.at[c, "max"]]
        if len(covered) == 1:
            rows.at[i, "company"], rows.at[i, "ticker"] = covered[0], rows.at[i, "symbol"]
    rows = rows[rows["company"] != ""]
    out = pd.DataFrame({"company": rows["company"], "ticker": rows["ticker"], "date": rows["date"], "kind": rows["kind"],
                        "source": "Alpaca " + rows["type"] + " " + rows["id"], "confirmed": "no",
                        "note": "Alpaca: " + rows["symbol"] + rows["other_symbol"].map(lambda s: f" spun off {s}" if s else "")
                        + rows["type"].map({"forward_split": "; forward split record", "reverse_split": "; reverse split record, blank CUSIPs"}).fillna("")
                        + rows["whole_ratio"].map({True: ", whole ratio", False: ", fractional ratio"}).fillna("")})
    out.loc[out["kind"] == "spin_off", "confirmed"] = "yes"
    # one row per company, day and kind: an event filed twice (XRX 2026-02-09) or two spin-offs on one
    # day keep every source id
    out = out.groupby(["company", "date", "kind"], as_index=False, sort=False).agg(
        {"ticker": "first", "source": "; ".join, "confirmed": "first", "note": "; ".join})
    return out[ACTION_COLUMNS].sort_values(["date", "company"], ignore_index=True)


def load_actions(table: pd.DataFrame, path: Path = None) -> pd.DataFrame:
    """The tracked actions table, checked against the company table: a known kind, a source on
    every row, a company of the table under one of its tickers, no row twice. A date may fall
    outside membership: history before a company joined feeds trailing measures."""
    actions_table = pd.read_csv(path or ACTIONS_PATH, dtype=str, keep_default_na=False)
    if list(actions_table.columns) != ACTION_COLUMNS:
        raise ValueError(f"the actions table must have the columns {ACTION_COLUMNS}")
    if not actions_table["kind"].isin(KINDS).all():
        raise ValueError(f"an action's kind is one of {KINDS}")
    if (actions_table["source"] == "").any():
        raise ValueError("every action names its source")
    if not actions_table["confirmed"].isin(["yes", "no"]).all():
        raise ValueError("confirmed is yes or no")
    if actions_table.duplicated(["company", "date", "kind"]).any():
        raise ValueError("an action is on the table twice")
    days = pd.to_datetime(actions_table["date"], format="%Y-%m-%d", errors="coerce")
    bad_day = days.isna() | ~actions_table["date"].str.fullmatch(r"\d{4}-\d{2}-\d{2}")
    if bad_day.any():
        raise ValueError(f"an action's date must be YYYY-MM-DD: {actions_table.loc[bad_day, 'company'].tolist()}")
    known = set(zip(table["company"], table["ticker"]))
    bad = [f"{c} {t}" for c, t in zip(actions_table["company"], actions_table["ticker"]) if (c, t) not in known]
    if bad:
        raise ValueError(f"not a company of the company table under that ticker: {bad}")
    return actions_table.assign(date=days)


def main(argv: list) -> None:
    from stockwatch.env import read_key

    if len(argv) != 1:
        raise SystemExit("usage: python -m stockwatch.corporate_actions <D: last complete trading day, YYYY-MM-DD>")
    last_day = pd.Timestamp(argv[0]).strftime("%Y-%m-%d")
    table = model_prices.load_companies()
    headers = {"APCA-API-KEY-ID": read_key("ALPACA_KEY_ID"), "APCA-API-SECRET-KEY": read_key("ALPACA_SECRET_KEY"),
               "User-Agent": "python-urllib"}
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    paths = download(table["ticker"].tolist(), START, last_day, RAW_DIR, headers)
    found = with_company(actions(paths), table)
    out = model_prices.MODEL_DIR / f"alpaca_actions_{last_day}.csv"
    found.to_csv(out, index=False, lineterminator="\n")
    members = found[found["company"] != ""]
    print(f"{len(paths)} pages, {sum(p.stat().st_size for p in paths)} bytes; {len(found)} actions, "
          f"{len(members)} on a member's day -> {out}")
    print("on a member's day, by type:", members["type"].value_counts().to_dict())


if __name__ == "__main__":
    import sys

    main(sys.argv[1:])

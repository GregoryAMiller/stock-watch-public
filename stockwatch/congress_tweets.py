"""Congress members' posts from alexlitel/congresstweets (MIT licence for the repo; the posts are the members' own), in data/raw/congresstweets/.

``python -m stockwatch.congress_tweets download`` pins the repo's master branch to one commit, saves the
commit and the file tree of that commit, and saves each daily ``data/YYYY-MM-DD.json`` of that commit.
Every daily file is checked against its size in the tree before it is kept. The repo has no users file
(account -> member, party, chamber), so ``load()`` cannot give those three columns.
"""
import json
import sys
from pathlib import Path

import pandas as pd

from stockwatch.download import fetch

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "congresstweets"
REPO = "alexlitel/congresstweets"
API = f"https://api.github.com/repos/{REPO}"
RAW_URL = f"https://raw.githubusercontent.com/{REPO}"
HEADERS = {"User-Agent": "research"}
DAY = "2026-12-20"          # the download date, for the snapshot of a branch that moves
TWITTER_EPOCH_MS = 1288834974657     # the epoch of tweet IDs (snowflake), in milliseconds since 1970
MOST_APART = pd.Timedelta(minutes=1)  # the ID's time against the file's; all 5.07M posts agree within 1 s


def _check_commit(body: bytes) -> None:
    if "sha" not in json.loads(body):
        raise ValueError("the GitHub answer has no commit sha")


def _check_tree(body: bytes) -> None:
    tree = json.loads(body)
    if tree.get("truncated") or "tree" not in tree:
        raise ValueError("the GitHub file tree is truncated or missing")


def _size_check(name: str, size: int):
    def check(body: bytes) -> None:
        if len(body) != size:
            raise ValueError(f"{name}: {len(body)} bytes, the tree says {size}")
        json.loads(body)
    return check


def download() -> None:
    commit = json.loads(fetch(f"{API}/commits/master", RAW / f"commit_master_{DAY}.json", HEADERS, _check_commit,
                              pause=0.3))
    sha = commit["sha"]
    tree = json.loads(fetch(f"{API}/git/trees/{sha}?recursive=1", RAW / f"tree_{sha}.json", HEADERS, _check_tree,
                            pause=0.3))
    for entry in tree["tree"]:
        path = entry["path"]
        if entry["type"] != "blob" or not path.startswith("data/") or path.count("/") != 1:
            continue
        name = path.removeprefix("data/")
        fetch(f"{RAW_URL}/{sha}/{path}", RAW / name, HEADERS, _size_check(name, entry["size"]), pause=0.1)


def _posts(path: Path):
    """The posts of one daily file. One day's file (2018-10-29) holds an entry with the posts in
    ``today`` and ``yesterday`` lists instead of a post; those posts are whole, so they are read too."""
    for entry in json.loads(path.read_bytes()):
        if "id" in entry:
            yield entry
            continue
        if set(entry) - {"today", "yesterday"}:
            raise ValueError(f"{path.name}: an entry is neither a post nor a day's today/yesterday list")
        yield from entry["today"]
        yield from entry["yesterday"]


def load(folder: Path = RAW) -> pd.DataFrame:
    """One row per post in the daily files: id, created_utc, text, is_retweet, account, user_id.

    The time is read from the tweet ID and must agree with the file's own time within MOST_APART,
    else the load stops. A post seen in two daily files is kept once.
    """
    rows = []
    for path in sorted(folder.glob("????-??-??.json")):
        for post in _posts(path):
            rows.append((post["id"], post["text"], post["screen_name"], post["user_id"], post["time"]))
    raw = pd.DataFrame(rows, columns=["id", "text", "account", "user_id", "time"], dtype="string")
    ids = raw["id"].astype("int64").to_numpy()
    table = pd.DataFrame({
        "id": raw["id"],
        "created_utc": pd.to_datetime((ids >> 22) + TWITTER_EPOCH_MS, unit="ms", utc=True).astype("datetime64[us, UTC]"),
        "text": raw["text"],
        "is_retweet": raw["text"].str.startswith("RT @").astype(bool),
        "account": raw["account"],
        "user_id": raw["user_id"],
    })
    apart = (table["created_utc"] - pd.to_datetime(raw["time"], utc=True)).abs()
    if (apart > MOST_APART).any():
        raise ValueError(f"{int((apart > MOST_APART).sum())} posts' ID time differs from the file's time by more than {MOST_APART}"
                         f", first {raw['id'][apart > MOST_APART].iloc[0]}")
    return table[~table["id"].duplicated()].reset_index(drop=True)


def main(argv: list) -> None:
    if argv != ["download"]:
        raise SystemExit("usage: python -m stockwatch.congress_tweets download")
    download()


if __name__ == "__main__":
    main(sys.argv[1:])

"""The alias table: the names, handles and products that count as naming a company.

``aliases.csv`` is kept by hand, written from the posts and never from which stocks moved.
One row is one pattern for one ticker over a span of dates:

  ticker       the symbol traded on the day of the post, so a renamed company has a row per symbol
  company      for the reader
  kind         name, handle or product
  pattern      a regular expression, matched as a whole word (see ``compile_pattern``)
  match_case   yes or no
  valid_from, valid_to   first and last day the row applies, empty for no limit
  note         why a row is the way it is

``python -m stockwatch.aliases`` writes ``alias_candidates.csv``: the companies the table finds
in his own-words posts of the tested period, with how many posts name each. It also writes the
candidate calls (one row per post and ticker, not yet labelled): ``trump_candidate_calls.csv``
from his own words and ``trump_candidate_calls_others.csv`` from other people's words he passed
on. Run it again after any change to the table; a test fails while a list is older than the table.
"""
import hashlib
import re
from pathlib import Path

import pandas as pd

from stockwatch import calls
from stockwatch.timing import MARKET_TZ

PATH = Path(__file__).with_name("aliases.csv")
CANDIDATES_PATH = Path(__file__).with_name("alias_candidates.csv")
CANDIDATE_CALLS_PATH = Path(__file__).with_name("trump_candidate_calls.csv")
OTHERS_CANDIDATE_CALLS_PATH = Path(__file__).with_name("trump_candidate_calls_others.csv")
COLUMNS = ["ticker", "company", "kind", "pattern", "match_case", "valid_from", "valid_to", "note"]
KINDS = ("name", "handle", "product")
TESTED_FROM = "2016-11-09"
# the candidate files' columns after the calls table's: read them with calls.read_calls(path, extra=EXTRA)
EXTRA = ("kind", "snapshot", "aliases_sha256")
OWN_KINDS = ("original", "quote")
OTHERS_KINDS = ("retweet", "quoted_fan", "repost")
# His own posts passed on again. Truth Social glues the next word to the handle
# ("RT @realDonaldTrumpThe economy"), so this is a plain prefix, not a whole word.
SELF_REPOST = "RT @realDonaldTrump"
REVIEW_COLUMNS = ["row", "right_company", "note", "company", "matched", "text", "when_new_york", "ticker", "source",
                  "kind", "source_id"]


def compile_pattern(pattern: str, match_case: bool) -> re.Pattern:
    """The pattern as a whole word: no letter, digit or underscore directly before or after.

    Not the spaces around it: the Truth Social archive joins paragraphs with no space and some
    posts hold an invisible character beside a word.
    """
    return re.compile(rf"(?<!\w)(?:{pattern})(?!\w)", 0 if match_case else re.IGNORECASE)


def _alternatives(pattern: str) -> list:
    """The pattern split at each ``|`` that is outside any brackets."""
    parts, depth, in_class, start, at = [], 0, False, 0, 0
    while at < len(pattern):
        char = pattern[at]
        if char == "\\":
            at += 1
        elif in_class:
            in_class = char != "]"
        elif char == "[":
            in_class = True
        elif char in "()":
            depth += 1 if char == "(" else -1
        elif char == "|" and depth == 0:
            parts.append(pattern[start:at])
            start = at + 1
        at += 1
    return parts + [pattern[start:]]


def _new_york_day(posts: pd.DataFrame) -> pd.Series:
    return posts["time_utc"].dt.tz_convert(MARKET_TZ).dt.tz_localize(None).dt.normalize()


def load_aliases(path=PATH) -> pd.DataFrame:
    """The table with ``match_case`` as true/false and the two dates as days (NaT for no limit).

    Raises on a missing or extra column, a ticker that is not capitals and dots, an empty
    company or pattern, two company names for one ticker, an unknown kind, a ``match_case``
    that is not yes or no, a pattern that does not compile or that matches nothing at all, a
    date that does not read or a span that ends before it starts, and on one wording given to
    two tickers (or twice to one) for the same day. A wording is one ``|`` alternative of a
    pattern, compared without case when either row ignores case; two different expressions
    that happen to match the same text are not caught.
    """
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    if list(table.columns) != COLUMNS:
        raise ValueError(f"{path} must have exactly the columns {COLUMNS}")
    if not table["ticker"].str.fullmatch(r"[A-Z.]+").all():
        raise ValueError(f"{path} has a ticker that is not capital letters and dots")
    for column in ("company", "pattern"):
        if (table[column].str.strip() == "").any():
            raise ValueError(f"{path} has a row with no {column}")
    if (table.groupby("ticker")["company"].nunique() > 1).any():
        raise ValueError(f"{path} gives one ticker two company names")
    if not table["kind"].isin(KINDS).all():
        raise ValueError(f"{path} has a kind that is not one of {KINDS}")
    if not table["match_case"].isin(["yes", "no"]).all():
        raise ValueError(f"{path} has a match_case that is not yes or no")
    table["match_case"] = table["match_case"] == "yes"
    for pattern, match_case in zip(table["pattern"], table["match_case"]):
        try:
            compile_pattern(pattern, match_case)
        except re.error as error:
            raise ValueError(f"{path} has a pattern that does not compile: {pattern!r} ({error})") from error
        if any(re.fullmatch(f"(?:{part})", "") for part in _alternatives(pattern)):
            raise ValueError(f"{path} has a pattern that matches nothing at all: {pattern!r}")
    for column in ("valid_from", "valid_to"):
        try:
            table[column] = pd.to_datetime(table[column].where(table[column] != ""), format="%Y-%m-%d")
        except ValueError as error:
            raise ValueError(f"{path} has a {column} that is not a YYYY-MM-DD date") from error
    if (table["valid_to"] < table["valid_from"]).any():
        raise ValueError(f"{path} has a row whose valid_to is before its valid_from")
    start = table["valid_from"].fillna(pd.Timestamp.min)
    end = table["valid_to"].fillna(pd.Timestamp.max)
    wordings = {}
    for row, (pattern, match_case) in enumerate(zip(table["pattern"], table["match_case"])):
        for part in _alternatives(pattern):
            wordings.setdefault(part.casefold(), []).append((row, part, match_case))
    for uses in wordings.values():
        uses.sort(key=lambda use: start[use[0]])
        for (earlier, part, case), (later, other, other_case) in zip(uses, uses[1:]):
            # two spellings that differ only in case are one wording unless both rows match case
            same = part == other or not (case and other_case)
            if same and start[later] <= end[earlier]:
                raise ValueError(f"{path} gives the wording {part!r} to {table['ticker'][earlier]} and "
                                 f"{table['ticker'][later]} for the same day")
    return table


def match(posts: pd.DataFrame, aliases: pd.DataFrame) -> pd.DataFrame:
    """One row per (post, ticker) the table finds: the post's index label, ``ticker``, ``matched``.

    ``posts`` has ``text`` and ``time_utc``; ``aliases`` is from ``load_aliases``. ``matched`` is
    the words that produced the ticker, in the order found, joined by " | ".
    """
    # shortcut: a row's dates are compared with the post's New York calendar day, not its event
    # date, so a post after the close on a symbol's last day keeps the old symbol; upgrade if
    # P2 reports such a call with no price
    if not posts.index.is_unique:
        raise ValueError("posts must have a unique index: it is what a match is reported by")
    day = _new_york_day(posts)
    found = {}
    for alias in aliases.itertuples():
        regex = compile_pattern(alias.pattern, alias.match_case)
        valid = pd.Series(True, index=posts.index)
        if pd.notna(alias.valid_from):
            valid &= day >= alias.valid_from
        if pd.notna(alias.valid_to):
            valid &= day <= alias.valid_to
        for label, text in posts.loc[valid, "text"].items():
            for hit in regex.finditer(text):
                words = found.setdefault((label, alias.ticker), [])
                if hit.group() not in words:
                    words.append(hit.group())
    rows = [(label, ticker, " | ".join(words)) for (label, ticker), words in found.items()]
    table = pd.DataFrame(rows, columns=["post", "ticker", "matched"]).astype({"ticker": "str", "matched": "str"})
    return table.sort_values(["post", "ticker"], ignore_index=True)


def table_sha256(path=PATH) -> str:
    """The table's fingerprint, written into the candidate list so a stale list shows."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def candidates(posts: pd.DataFrame, aliases: pd.DataFrame) -> pd.DataFrame:
    """One row per ticker found in ``posts``: its company, how many posts name it, and the
    first and last New York day."""
    found = match(posts, aliases)
    day = _new_york_day(posts).dt.strftime("%Y-%m-%d")[found["post"]].to_numpy()
    grouped = found.assign(day=day).groupby("ticker")["day"].agg(posts="count", first_day="min", last_day="max")
    grouped = grouped.reset_index()
    company = aliases.drop_duplicates("ticker").set_index("ticker")["company"]
    return grouped.assign(company=grouped["ticker"].map(company))[["ticker", "company", "posts", "first_day", "last_day"]]


def tested_posts(posts: pd.DataFrame, kinds) -> pd.DataFrame:
    """The posts of the tested period (docs/analysis_plan.md, "Sample") whose kind is in ``kinds``,
    less his own posts passed on again, which are neither his main sample nor other people's words."""
    keep = posts["kind"].isin(kinds) & (posts["time_utc"] >= TESTED_FROM) & ~posts["text"].str.startswith(SELF_REPOST)
    return posts[keep]


def candidate_calls(posts: pd.DataFrame, aliases: pd.DataFrame, person: str) -> pd.DataFrame:
    """One candidate call per (post, ticker) that ``match`` finds: the ten calls columns, not yet
    labelled (``direction`` missing, ``topic`` ""), then the post's ``kind``.

    ``posts`` has the columns of ``trump.load_posts``. Ordered by ``time_utc``, ``source``,
    ``source_id``, ``ticker``.
    """
    found = match(posts, aliases)
    # match reports a post by its index label, which need not be its position
    post = posts.loc[found["post"]].reset_index(drop=True)
    n = len(found)
    table = pd.DataFrame({
        "source": post["source"], "source_id": post["source_id"], "ticker": found["ticker"],
        "person": pd.Series([person] * n, dtype="str"), "time_utc": post["time_utc"],
        "direction": pd.array([pd.NA] * n, dtype="Int8"), "topic": pd.Series([""] * n, dtype="str"),
        "text": post["text"], "matched": found["matched"], "is_deleted": post["is_deleted"], "kind": post["kind"],
    })
    return table.sort_values(["time_utc", "source", "source_id", "ticker"], ignore_index=True)


def excel_safe(cells: pd.Series) -> pd.Series:
    """A leading space on a cell Excel would read as a formula: one that starts with =, +, - or @."""
    return cells.where(~cells.str.match(r"[=+\-@]"), " " + cells)


def review_sheet(candidates: pd.DataFrame, aliases: pd.DataFrame, seed: int) -> pd.DataFrame:
    """The owner's A2 review sheet: 50 candidates drawn with ``seed`` (round k uses 200 + k, fixed
    in docs/runbooks/stage1_calls.md), in time order, numbered from 1, with empty columns to mark.

    ``candidates`` is a candidate file as ``calls.read_calls`` gives it, in file order. Write the
    sheet with ``encoding="utf-8-sig"`` so that Excel shows curly quotes and emoji.
    """
    sample = candidates.sample(n=50, random_state=seed).sort_values(["time_utc", "ticker"], ignore_index=True)
    company = aliases.drop_duplicates("ticker").set_index("ticker")["company"]
    sheet = sample.assign(
        row=range(1, len(sample) + 1), right_company="", note="", company=sample["ticker"].map(company),
        when_new_york=sample["time_utc"].dt.tz_convert(MARKET_TZ).dt.strftime("%Y-%m-%d %H:%M"))[REVIEW_COLUMNS]
    text = [column for column in REVIEW_COLUMNS if column != "row"]
    return sheet.assign(**{column: excel_safe(sheet[column].astype("str")) for column in text})


def _write_candidate_calls(posts: pd.DataFrame, aliases: pd.DataFrame, snapshot: Path, path: Path) -> None:
    table = candidate_calls(posts, aliases, "donald_trump").assign(snapshot=snapshot.name, aliases_sha256=table_sha256())
    table = table.astype({"snapshot": "str", "aliases_sha256": "str"})
    calls.write_calls(table, path, extra=EXTRA)
    print(f"{len(table)} rows in {len(table.drop_duplicates(['source', 'source_id']))} posts, {table['ticker'].nunique()} tickers, "
          f"from {len(posts)} posts -> {path}")


if __name__ == "__main__":
    import sys

    from stockwatch import trump

    if len(sys.argv) != 2:
        sys.exit("usage: python -m stockwatch.aliases <Truth Social snapshot, e.g. data/raw/trump/truth_archive_2026-11-30.json>")
    snapshot = Path(sys.argv[1])
    posts = trump.load_posts(snapshot)
    aliases = load_aliases()
    own = tested_posts(posts, OWN_KINDS)
    table = candidates(own, aliases).assign(snapshot=snapshot.name, aliases_sha256=table_sha256())
    table.to_csv(CANDIDATES_PATH, index=False, lineterminator="\n")
    print(f"{len(table)} companies in {len(own)} posts -> {CANDIDATES_PATH}")
    _write_candidate_calls(own, aliases, snapshot, CANDIDATE_CALLS_PATH)
    others = tested_posts(posts, OTHERS_KINDS)
    passed_on = posts["kind"].isin(OTHERS_KINDS) & (posts["time_utc"] >= TESTED_FROM)
    print(f"{passed_on.sum() - len(others)} of his own posts passed on again left out of the others file")
    _write_candidate_calls(others, aliases, snapshot, OTHERS_CANDIDATE_CALLS_PATH)

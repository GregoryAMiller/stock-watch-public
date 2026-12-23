"""Donald Trump's posts: the tweet archive (2009 to Jan 2021) and Truth Social (2022 on).

Run ``python -m stockwatch.trump`` to download both archives into data/raw/trump/.
``load_posts`` reads both into one table. Sources and their terms are in docs/data_sources.md.
"""
import html
import json
import re
import unicodedata
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd

from stockwatch.download import download

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw" / "trump"

# Pinned to one commit of the dataset, so the bytes cannot change under the same name.
TWEETS_URL = ("https://huggingface.co/datasets/fschlatt/trump-tweets/resolve/"
              "3f93610b09a08463c73a978e8a5009360f1a691b/data/train-00000-of-00001-4349c5d45dbcd707.parquet")
TRUTH_URL = "https://ix.cnn.io/data/truth-social/truth_archive.json"
TWEETS_PATH = RAW_DIR / TWEETS_URL.rsplit("/", 1)[1]

# A tweet id holds the millisecond it was posted, counted from this moment, above its low 22 bits.
TWITTER_EPOCH_MS = 1288834974657
# Ids below this are the sequential kind used before November 2010 and hold no time.
FIRST_TIMED_TWEET_ID = 2**40
# A Truth Social id holds the millisecond since 1970 above its low 16 bits.
TRUTH_ID_TIME_SHIFT = 16

REPEAT_WINDOW = pd.Timedelta(hours=2)
# Share of letters two texts have in common, 0 to 1. A deleted tweet and its replacement nearly
# always score above 0.9. Between 0.6 and 0.7 the archive holds as many separate tweets (two parts
# of one thread, two thank-yous) as rewrites. A missed copy only leaves a duplicate; a wrong drop
# loses a post's words, so the bar sits above that band.
REPEAT_SIMILARITY = 0.7

# A tweet that opens with a quote mark, straight or curly (“), and then a user's handle.
_QUOTED_USER = '["“]+@'
# A link, or the stump of one where the archive cut a post short: "https:/" and an ellipsis, or "http:" at the very end.
# The first two forms are links the archives run straight into the words after them: a Truth
# Social post (every id has 18 digits; "RT: " in front marks the post being passed on) and a
# t.co short link (always 10 characters).
# shortcut: any other link still takes a word glued to its end with it (about 15 of his own
# posts, none naming a company), upgrade if a matcher misses a name for that reason
_LINK = re.compile(r"(?:RT: )?https?://truthsocial\.com/\S*?/\d{18}|https?://t\.co/\w{10}|https?://\S+"
                   r"|https?:?/{0,2}(?:\u2026|\.\.\.|$)", re.IGNORECASE)
# "&amp;" and the like. The tweet archive has a comma where the semicolon should be.
_ENTITY = re.compile(r"&(?:#\d+|#x[0-9a-fA-F]+|[a-zA-Z][a-zA-Z0-9]*);|&(?:amp|lt|gt),")
# What a character outside ASCII turns into when its UTF-8 bytes are each read as one character.
_MOJIBAKE = re.compile("[\xc2-\xf4][\x80-\xbf]+")
# Bold, italic and other styled letters and digits from the mathematical block, used for emphasis.
_STYLED_LETTERS = re.compile("[\U0001d400-\U0001d7ff]+")


def load_tweets(path: Path = TWEETS_PATH) -> pd.DataFrame:
    """One row per archived tweet: ``source_id`` (text), ``time_utc``, ``text``, ``kind``, ``is_deleted``.

    ``kind`` is one of:
      retweet     someone else's tweet: the archive's flag, or an "RT @" start where it missed one
      quoted_fan  someone else's words pasted in quote marks, the '"@user: ..."' style
      bare_link   nothing but links, which is also how the archive shows a lone picture or video
      original    everything else: his own words

    The time is read from the id. The file's own time column is cut to the second and is 12
    hours off on 328 rows; it is used only for the 179 tweets from before November 2010, whose
    ids hold no time. One id appears on two rows, and both are kept.

    The archive passed through a CSV file: a tweet holding a quote mark came out wrapped in
    quote marks with every one inside doubled. ``text`` has that undone and is otherwise as
    archived, and ``kind`` is read from it, so a wrapped retweet still counts as a retweet.
    """
    raw = pd.read_parquet(path, columns=["id", "text", "is_retweet", "is_deleted", "datetime"])
    if raw.isna().any().any():
        raise ValueError(f"{path} has rows with a missing id, text, flag or time")
    if raw["id"].dtype != "int64":
        raise ValueError(f"{path} has ids stored as {raw['id'].dtype}, not whole numbers; "
                         "an id read as a decimal number has already lost its last digits")
    ids = raw["id"].to_numpy()
    from_id = pd.Series(pd.to_datetime((ids >> 22) + TWITTER_EPOCH_MS, unit="ms", utc=True), index=raw.index)
    from_file = raw["datetime"].dt.tz_localize("UTC")
    text = raw["text"].map(_without_csv_quoting)
    words = text.str.replace(_LINK, "", regex=True).str.strip()
    kind = np.select([raw["is_retweet"] | text.str.match("RT @"), text.str.match(_QUOTED_USER), words == ""],
                     ["retweet", "quoted_fan", "bare_link"], default="original")
    return pd.DataFrame({"source_id": raw["id"].astype(str),
                         "time_utc": from_id.where(ids >= FIRST_TIMED_TWEET_ID, from_file),
                         "text": text,
                         "kind": kind,
                         "is_deleted": raw["is_deleted"]})


def _without_csv_quoting(text: str) -> str:
    if len(text) >= 2 and text[0] == text[-1] == '"':
        inner = text[1:-1]
        # a tweet that is one plain quotation has no doubled quote mark inside and is left alone
        if '""' in inner and '"' not in inner.replace('""', ""):
            return inner.replace('""', '"')
    return text


def load_truth(path: Path) -> pd.DataFrame:
    """One row per archived Truth Social post: ``source_id`` (text), ``time_utc``, ``text``, ``kind``.

    ``path`` is one dated snapshot. The archive has no repost flag, only an "RT" start, so
    ``kind`` is read from the text and is one of:
      repost      someone else's post passed on with no comment: "RT @user..." or a lone "RT: <link>"
      quote       his own comment on someone else's post: "RT: <link>" with words after it
      media_only  no words, only a picture or video
      empty       no words and no media
      bare_link   nothing but links
      original    everything else: his own words
    A file that is not a list of posts, a post whose text or media list is missing, an id that
    is not all digits, and a time that disagrees with the time held in the id by more than a
    second all raise: each means the file's layout has changed or the download was not the archive.
    """
    with open(path, encoding="utf-8") as f:
        posts = json.load(f)
    if not isinstance(posts, list) or not posts:
        raise ValueError(f"{path} is not a list of posts")
    raw = pd.DataFrame(posts, columns=["id", "created_at", "content", "media"])
    if not raw["id"].map(lambda i: isinstance(i, str) and i.isascii() and i.isdigit()).all():
        raise ValueError(f"{path} has ids that are not text made only of digits")
    if not (raw["content"].map(type) == str).all() or not (raw["media"].map(type) == list).all():
        raise ValueError(f"{path} has posts with no text field or no media list")
    time_utc = pd.to_datetime(raw["created_at"], utc=True)
    from_id = pd.to_datetime(raw["id"].astype("int64").to_numpy() >> TRUTH_ID_TIME_SHIFT, unit="ms", utc=True)
    if not ((time_utc - from_id).abs() <= pd.Timedelta(seconds=1)).all():
        raise ValueError(f"{path} has times that disagree with the time held in the post's id")
    content = raw["content"].str.strip()
    words = content.str.replace(_LINK, "", regex=True).str.strip()
    reposted_link = content.str.match("RT: https?://")
    kind = np.select([content.str.match("RT @") | (reposted_link & (words == "")),
                      reposted_link,
                      (content == "") & (raw["media"].str.len() > 0),
                      content == "",
                      words == ""],
                     ["repost", "quote", "media_only", "empty", "bare_link"], default="original")
    return pd.DataFrame({"source_id": raw["id"], "time_utc": time_utc, "text": raw["content"], "kind": kind})


def _as_utf8(damaged: re.Match) -> str:
    try:
        return damaged.group().encode("latin-1").decode("utf-8")
    except UnicodeDecodeError:
        return damaged.group()      # real text that only looked damaged, or a character cut in half


def _clean(text: str) -> str:
    text = _MOJIBAKE.sub(_as_utf8, text)
    text = _STYLED_LETTERS.sub(lambda styled: unicodedata.normalize("NFKC", styled.group()), text)
    # links go before the "&amp;" step so that a "&name" inside an address is never touched
    text = _LINK.sub("", text)
    text = _ENTITY.sub(lambda entity: html.unescape(entity.group()[:-1] + ";"), text)
    return text.replace("\xa0", " ").strip()


def clean_text(text: pd.Series) -> pd.Series:
    """Post text with the archives' damage undone and links removed, for matching company names.

    Undone: UTF-8 read as Latin-1 on Truth Social posts, where an apostrophe shows as an
    accented "a" and two invisible characters; bold and italic letters, turned back into plain
    ones; "&amp;"-style codes; non-breaking spaces. Links are removed because an address can
    spell a company's name without the post being about it.
    """
    return text.map(_clean)


def drop_repeats(posts: pd.DataFrame) -> pd.DataFrame:
    """``posts``, oldest first, without the later copies of a post put up again within two hours.

    ``posts`` has ``time_utc``, cleaned ``text`` and ``is_deleted``. A post is a later copy when
    an earlier post in the two hours before it has the same words, or was deleted and has nearly
    the same words. The earliest stays, typos and all: it is the one the market saw first.

    shortcut: a company named only in the corrected copy is lost with it (a handful of known cases, all
    news outlets' handles), upgrade by matching the dropped copies too if business mentions go missing
    """
    posts = posts.sort_values("time_utc", kind="stable")
    times = posts["time_utc"].dt.tz_localize(None).to_numpy()
    texts = posts["text"].str.lower().to_list()
    deleted = posts["is_deleted"].to_numpy()
    window = REPEAT_WINDOW.to_timedelta64()
    is_copy = np.zeros(len(posts), dtype=bool)
    for later, words in enumerate(texts):
        if not words:
            continue        # a post with no words (media only, a bare link) is a copy of nothing
        earlier = later - 1
        while earlier >= 0 and times[later] - times[earlier] <= window:
            # shortcut: two different retweets of one account can score as copies when the first
            # was deleted, upgrade if retweets ever enter a tested sample
            # autojunk off: left on, it ignores common letters in a long text and scores a
            # one-letter fix to a 280-character tweet near zero
            if words == texts[earlier] or (deleted[earlier] and texts[earlier] and SequenceMatcher(
                    None, texts[earlier], words, autojunk=False).ratio() >= REPEAT_SIMILARITY):
                is_copy[later] = True
                break
            earlier -= 1
    return posts[~is_copy]


def load_posts(truth_path: Path, tweets_path: Path = TWEETS_PATH) -> pd.DataFrame:
    """Both archives as one table, oldest first, one row per post.

    Columns: ``source`` ("trump_twitter" or "trump_truth"), ``source_id``, ``time_utc``, cleaned
    ``text``, ``kind`` (see ``load_tweets`` and ``load_truth``), ``is_deleted``. The Truth Social
    archive drops a post once it is deleted, so every post in a snapshot counts as not deleted.
    """
    tweets = load_tweets(tweets_path).assign(source="trump_twitter")
    truth = load_truth(truth_path).assign(source="trump_truth", is_deleted=False)
    posts = pd.concat([tweets, truth], ignore_index=True)
    # one retweet id carries two different texts in the tweet archive; the first is kept
    posts = posts.drop_duplicates(["source", "source_id"])
    posts["text"] = clean_text(posts["text"])
    columns = ["source", "source_id", "time_utc", "text", "kind", "is_deleted"]
    return drop_repeats(posts)[columns].reset_index(drop=True)


def main() -> None:
    # The Truth Social file is rewritten every few minutes, so each download is a dated snapshot.
    today = datetime.now(timezone.utc).date().isoformat()
    targets = [(TWEETS_URL, RAW_DIR / TWEETS_URL.rsplit("/", 1)[1]),
               (TRUTH_URL, RAW_DIR / f"truth_archive_{today}.json")]
    for url, dest in targets:
        if download(url, dest):
            print(f"saved {dest.name}: {dest.stat().st_size:,} bytes")
        else:
            print(f"kept existing {dest.name}")


if __name__ == "__main__":
    main()

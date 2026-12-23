import json
import tempfile
import unittest
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd

from stockwatch.trump import clean_text, drop_repeats, load_posts, load_truth, load_tweets

BOEING_ID = 806134244384899072      # the tweet about Air Force One's cost, 2016-12-06 13:52:35.768 UTC
OLD_STYLE_ID = 29674109995          # November 2010, the largest id in the archive that holds no time
POST_LINK = "https://truthsocial.com/users/someone/statuses/110663665080092155"
NBSP = chr(0xa0)


def tweet_rows() -> pd.DataFrame:
    return pd.DataFrame({
        "id": [BOEING_ID, OLD_STYLE_ID, 1218010753434820608, 1100000000000000001,
               500000000000000001, 500000000000000002, 1178309108899991552, 815989154555297792],
        # the last three came through the archive's CSV step wrapped in quote marks
        "text": ["Boeing is building a brand new 747", "Be sure to tune in", "READ: Letter to surveillance court",
                 "RT @SharylAttkisson: From what I can tell", "“@fan: please run”",
                 '"""@fan: @realDonaldTrump right on!!"""',
                 '"RT @RJCCW: Mark Levin: ""the best"" on Fox"',
                 '"@CNN just released a book called ""Unprecedented"""'],
        "is_retweet": [False, False, True, False, False, False, False, False],
        "is_deleted": [False, True, False, False, False, False, False, False],
        # the first is 12 hours off, like the archive's damaged rows
        "datetime": pd.to_datetime(["2016-12-07 01:52:35", "2010-11-04 15:00:52", "2020-01-17 03:22:47",
                                    "2019-02-25 20:12:11", "2014-08-15 09:54:01", "2014-08-15 09:54:01",
                                    "2019-09-29 14:23:10", "2017-01-02 18:32:29"]),
    })


def truth_posts(contents) -> list[dict]:
    """Archive rows one minute apart, each with the id its time implies. ``contents`` is (text, media) pairs."""
    posts = []
    for minute, (content, media) in enumerate(contents):
        when = pd.Timestamp("2025-04-09 17:18:00.123", tz="UTC") + pd.Timedelta(minutes=minute)
        millis = int(when.timestamp() * 1000)
        posts.append({"id": str((millis << 16) + 77), "content": content, "media": media,
                      "created_at": when.strftime("%Y-%m-%dT%H:%M:%S.") + f"{millis % 1000:03d}Z",
                      "url": "https://example.com", "replies_count": 1})
    return posts


class LoadTweets(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "tweets.parquet"
        self.rows = tweet_rows()

    def load(self):
        self.rows.to_parquet(self.path)
        return load_tweets(self.path)

    def test_time_comes_from_the_id_not_the_files_column(self):
        self.assertEqual(self.load()["time_utc"][0], pd.Timestamp("2016-12-06 13:52:35.768", tz="UTC"))

    def test_an_id_with_no_time_in_it_uses_the_files_column_as_utc(self):
        self.assertEqual(self.load()["time_utc"][1], pd.Timestamp("2010-11-04 15:00:52", tz="UTC"))

    def test_ids_are_text_with_every_digit(self):
        got = self.load()
        self.assertEqual(list(got["source_id"]), [str(i) for i in self.rows["id"]])
        self.assertEqual(list(got["is_deleted"]), list(self.rows["is_deleted"]))

    def test_kind_separates_his_words_from_other_peoples(self):
        # by the flag alone, by an "RT @" start alone, by a curly then a straight quote mark,
        # then a wrapped retweet and a wrapped tweet of his own that opens with a handle
        self.assertEqual(list(self.load()["kind"]), ["original", "original", "retweet", "retweet", "quoted_fan",
                                                     "quoted_fan", "retweet", "original"])

    def test_a_tweet_that_is_only_links_is_not_his_words(self):
        self.rows = self.rows.iloc[:3].assign(text=["https://t.co/4qwCKQOiOw https://t.co/VlEu8yyovv ",
                                                    "Watch: https://t.co/4qwCKQOiOw", "https://t.co/4qwCKQOiOw"])
        # the third carries the archive's retweet flag, which comes first
        self.assertEqual(list(self.load()["kind"]), ["bare_link", "original", "retweet"])

    def test_csv_quoting_is_undone(self):
        self.assertEqual(list(self.load()["text"][5:]), ['"@fan: @realDonaldTrump right on!!"',
                                                         'RT @RJCCW: Mark Levin: "the best" on Fox',
                                                         '@CNN just released a book called "Unprecedented"'])

    def test_a_real_quotation_keeps_its_quote_marks(self):
        real = ['"Dominion-izing the Vote" is a must read', '"A full quote."', '"',
                '"A ""big"" deal" he said "ok"', '"He said ""no"" twice" and left']
        self.rows = self.rows.iloc[:len(real)].assign(text=real)
        self.assertEqual(list(self.load()["text"]), real)

    def test_a_missing_text_is_rejected(self):
        self.rows.loc[3, "text"] = None
        with self.assertRaises(ValueError):
            self.load()

    def test_ids_that_were_stored_as_decimals_are_rejected(self):
        self.rows["id"] = self.rows["id"].astype(float)
        with self.assertRaises(ValueError):
            self.load()


class LoadTruth(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "truth.json"
        self.kinds = ["original", "repost", "repost", "quote", "media_only", "empty", "bare_link",
                      "original", "original", "bare_link", "original", "original", "original", "quote"]
        self.posts = truth_posts([
            ("Tariffs are working. Apple will build here!", []),
            ("RT @someone: so true", []),
            (f"RT: {POST_LINK}", [{"type": "image"}]),
            (f"RT: {POST_LINK}Their ice cream is TERRIBLE!", []),
            ("", [{"type": "video"}]),
            ("", []),
            (" https://example.com/story ", []),
            (f"{POST_LINK}CORRECT!!!", []),
            ("RTX makes engines. https://example.com/a https://example.com/b", []),
            ("https://example.com/a https://example.com/b", []),
            ("RT: not a link", []),
            ("rt @someone is wrong about Ford", []),
            ("As I said: RT @someone was right", []),
            (f"RT: {POST_LINK}Look at this chart!", [{"type": "image"}]),
        ])

    def load(self, posts=None):
        self.path.write_text(json.dumps(self.posts if posts is None else posts), encoding="utf-8")
        return load_truth(self.path)

    def test_each_post_gets_one_kind(self):
        self.assertEqual(list(self.load()["kind"]), self.kinds)

    def test_ids_stay_text_and_times_are_utc(self):
        got = self.load()
        self.assertEqual(list(got["source_id"]), [post["id"] for post in self.posts])
        self.assertEqual(got["time_utc"][0], pd.Timestamp("2025-04-09 17:18:00.123", tz="UTC"))
        self.assertEqual(got["text"][6], " https://example.com/story ")     # the text is kept as archived

    def test_a_time_that_disagrees_with_the_id_is_rejected(self):
        self.posts[2]["created_at"] = "2025-04-09T17:20:05.123Z"            # five seconds late
        with self.assertRaises(ValueError):
            self.load()

    def test_an_id_that_is_not_text_made_of_digits_is_rejected(self):
        right = self.posts[0]["id"]
        for bad in (int(right), " " + right):       # each still holds the right time
            self.posts[0]["id"] = bad
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.load()

    def test_a_file_that_is_not_a_list_of_posts_is_rejected(self):
        for bad in ({"error": "rate limited"}, {"posts": self.posts}, []):
            with self.subTest(bad=type(bad)), self.assertRaises(ValueError):
                self.load(bad)

    def test_a_post_with_no_text_or_no_media_list_is_rejected(self):
        for field in ("content", "media"):
            posts = truth_posts([("hello", []), ("world", [])])
            posts[1][field] = None
            with self.subTest(field=field, how="null"), self.assertRaises(ValueError):
                self.load(posts)
            del posts[1][field]
            with self.subTest(field=field, how="absent"), self.assertRaises(ValueError):
                self.load(posts)


class CleanText(unittest.TestCase):
    def cleaned(self, text: str) -> str:
        return clean_text(pd.Series([text]))[0]

    def test_quote_marks_are_left_alone(self):
        for text in ('"Dominion-izing the Vote" is a must read', '"A ""full"" quote."'):
            self.assertEqual(self.cleaned(text), text)

    def test_ampersand_codes_become_characters(self):
        self.assertEqual(self.cleaned("Jobs &amp, growth &lt,3 &gt, AT&T, R&D"), "Jobs & growth <3 > AT&T, R&D")
        self.assertEqual(self.cleaned("Tom &amp; Jerry&#39;s S&P, Q&A;"), "Tom & Jerry's S&P, Q&A;")

    def test_utf8_read_as_latin1_is_repaired(self):
        right = "I’m “here”… — 🇺🇸"
        damaged = right.encode("utf-8").decode("latin-1")
        self.assertNotEqual(damaged, right)
        self.assertEqual(self.cleaned(f"A {damaged} B"), f"A {right} B")
        self.assertNotIn("â", self.cleaned(damaged))

    def test_damaged_accents_and_non_breaking_spaces_are_repaired(self):
        # two bytes each, where the quote marks and flags above are three and four
        right = f"Pokémon{NBSP}café, Éire"
        damaged = right.encode("utf-8").decode("latin-1")
        self.assertNotEqual(damaged, right)
        self.assertEqual(self.cleaned(damaged), "Pokémon café, Éire")

    def test_a_character_cut_in_half_is_left_as_it_is(self):
        damaged = "🇺🇸".encode("utf-8").decode("latin-1")
        self.assertEqual(self.cleaned("MAGA " + damaged[:-1]), "MAGA 🇺" + damaged[4:-1])

    def test_bold_letters_become_plain_ones(self):
        bold = "".join(chr(0x1D400 + ord(letter) - ord("A")) for letter in "BOEING")
        self.assertNotEqual(bold, "BOEING")
        self.assertEqual(self.cleaned(f"{bold} is great… café"), "BOEING is great… café")

    def test_real_accents_are_left_alone(self):
        text = "Nguyễn Xuân Phúc at the café, ¡olé! Â"
        self.assertEqual(self.cleaned(text), text)

    def test_links_are_removed(self):
        self.assertEqual(self.cleaned("Read this https://t.co/abc123 now"), "Read this  now")
        self.assertEqual(self.cleaned("Great news https:/…"), "Great news")
        self.assertEqual(self.cleaned("Great news http…"), "Great news")
        for stump in ("http:", "http://", "https:/...", "http"):
            self.assertEqual(self.cleaned(f"pls rd hlp & rt  {stump}"), "pls rd hlp & rt", msg=stump)
        self.assertEqual(self.cleaned("http is a protocol"), "http is a protocol")
        self.assertEqual(self.cleaned("WATCH: HTTPS://EXAMPLE.GOV/NOW today"), "WATCH:  today")
        # a code inside an address is not turned into a character first: that would cut the address in two
        self.assertEqual(self.cleaned("https://example.com/?a=1&nbsp;b=2 Tom"), "Tom")

    def test_a_short_link_is_cut_from_the_word_it_runs_into(self):
        self.assertEqual(self.cleaned("Join me https://t.co/GqpIidk017NOW"), "Join me NOW")
        self.assertEqual(self.cleaned("See https://t.co/ikyhB27ZO8 Google it"), "See  Google it")

    def test_a_truth_social_post_link_is_cut_from_the_words_it_runs_into(self):
        self.assertEqual(self.cleaned(f"RT: {POST_LINK}Their ice cream is TERRIBLE!"), "Their ice cream is TERRIBLE!")
        self.assertEqual(self.cleaned(f"{POST_LINK}2024 will be great"), "2024 will be great")
        self.assertEqual(self.cleaned("https://truthsocial.com/@someone/117213089504225513The Dumocrats CHEAT"),
                         "The Dumocrats CHEAT")

    def test_non_breaking_spaces_become_spaces(self):
        self.assertEqual(self.cleaned(f"Home{NBSP}Depot{NBSP}"), "Home Depot")


class DropRepeats(unittest.TestCase):
    FIRST = "Alex Baldwin, whose dieing mediocre career was saved by his impersonation of me on SNL"
    FIXED = "Alec Baldwin, whose dying mediocre career was saved by his terrible impersonation of me on SNL"

    def kept(self, *posts) -> list[str]:
        """``posts`` are (minutes after noon, text, is_deleted); returns the texts that stay, in order."""
        noon = pd.Timestamp("2018-03-02 12:00", tz="UTC")
        frame = pd.DataFrame({"time_utc": [noon + pd.Timedelta(minutes=minutes) for minutes, _, _ in posts],
                              "text": [text for _, text, _ in posts],
                              "is_deleted": [is_deleted for _, _, is_deleted in posts]})
        return list(drop_repeats(frame)["text"])

    def test_a_deleted_post_and_its_corrected_copy_give_one_post_the_earliest(self):
        self.assertEqual(self.kept((0, self.FIRST, True), (25, self.FIXED, False)), [self.FIRST])

    def test_the_same_words_twice_give_one_post(self):
        self.assertEqual(self.kept((0, "MAKE AMERICA GREAT AGAIN!", False), (90, "Make America Great Again!", False)),
                         ["MAKE AMERICA GREAT AGAIN!"])

    def test_a_chain_of_copies_keeps_only_the_first(self):
        self.assertEqual(self.kept((0, self.FIRST, True), (25, self.FIXED, True), (40, self.FIXED + "!", False)),
                         [self.FIRST])

    def test_a_rewrite_is_a_copy_and_a_loose_likeness_is_not(self):
        # the letters shared are 0.75 for the first pair and 0.68 for the second
        first = "“Stock had the Best First Half since 1997.” @WallStreetJour  Our Country is doing great - the talk of the world!"
        again = "“Stocks Cap Best First Half Since 1997” @WSJ Our Country is doing great!"
        self.assertEqual(self.kept((0, first, True), (10, again, False)), [first])
        self.assertEqual(self.kept((0, "Thank you IDAHO! #MAGA", True), (10, "Love it, thank you! #MAGA", False)),
                         ["Thank you IDAHO! #MAGA", "Love it, thank you! #MAGA"])

    def test_one_changed_word_in_a_long_post_is_still_a_copy(self):
        first = "the great deal is on and china said the deal is great " * 5
        fixed = first.replace("said", "sdia", 1)
        # the default settings of the comparison would call these two unrelated
        self.assertLess(SequenceMatcher(None, first, fixed).ratio(), 0.5)
        self.assertEqual(self.kept((0, first, True), (10, fixed, False)), [first])

    def test_a_copy_is_found_past_an_unrelated_post_in_between(self):
        self.assertEqual(self.kept((0, self.FIRST, True), (5, "Jobs, jobs, jobs!", False), (25, self.FIXED, False)),
                         [self.FIRST, "Jobs, jobs, jobs!"])

    def test_similar_words_stay_when_the_earlier_post_was_not_deleted(self):
        self.assertEqual(self.kept((0, "THANK YOU, VIRGINIA—MAGA!", False), (25, "THANK YOU, ARKANSAS—MAGA!", False)),
                         ["THANK YOU, VIRGINIA—MAGA!", "THANK YOU, ARKANSAS—MAGA!"])
        # only the earlier post's deletion says the later one replaced it
        self.assertEqual(self.kept((0, self.FIRST, False), (25, self.FIXED, True)), [self.FIRST, self.FIXED])

    def test_different_words_stay_after_a_deleted_post(self):
        self.assertEqual(self.kept((0, self.FIRST, True), (25, "Jobs, jobs, jobs!", False)),
                         [self.FIRST, "Jobs, jobs, jobs!"])

    def test_a_copy_more_than_two_hours_later_stays(self):
        self.assertEqual(self.kept((0, self.FIRST, True), (120, self.FIXED, False)), [self.FIRST])
        self.assertEqual(self.kept((0, self.FIRST, True), (121, self.FIXED, False)), [self.FIRST, self.FIXED])
        self.assertEqual(self.kept((0, "MAGA!", False), (121, "MAGA!", False)), ["MAGA!", "MAGA!"])

    def test_posts_with_no_words_are_never_copies(self):
        self.assertEqual(self.kept((0, "", True), (1, "", False), (2, "", False)), ["", "", ""])

    def test_the_result_is_oldest_first(self):
        self.assertEqual(self.kept((50, "second", False), (0, "first", False)), ["first", "second"])


class LoadPosts(unittest.TestCase):
    def test_both_archives_come_out_as_one_clean_table(self):
        tweets = tweet_rows()
        tweets.loc[len(tweets)] = [1218010753434820608, "RT @someone_else: a second text under one id", True, False,
                                   pd.Timestamp("2020-01-17 03:22:47")]
        tweets.loc[0, "text"] = "Boeing &amp, Lockheed https://t.co/abc"
        with tempfile.TemporaryDirectory() as folder:
            # the two Apple posts are the same words only once their links are gone
            truth = truth_posts([(f"RT: {POST_LINK}Their ice cream is TERRIBLE!", []),
                                 ("Buy Apple! https://example.com/1", []), ("Buy Apple! https://example.com/2", [])])
            (Path(folder) / "truth.json").write_text(json.dumps(truth), encoding="utf-8")
            # a tweet and a Truth Social post may share an id; they are different posts
            tweets.loc[len(tweets)] = [int(truth[0]["id"]), "Same id, other archive", False, False,
                                       pd.Timestamp("2013-06-01 12:00:00")]
            tweets.to_parquet(Path(folder) / "tweets.parquet")
            got = load_posts(Path(folder) / "truth.json", Path(folder) / "tweets.parquet")
        self.assertEqual(list(got.columns), ["source", "source_id", "time_utc", "text", "kind", "is_deleted"])
        self.assertTrue(got["time_utc"].is_monotonic_increasing)
        self.assertFalse(got.duplicated(["source", "source_id"]).any())
        self.assertEqual(got["source"].value_counts().to_dict(), {"trump_twitter": 9, "trump_truth": 2})
        boeing = got[got["source_id"] == str(BOEING_ID)].iloc[0]
        self.assertEqual(boeing["text"], "Boeing & Lockheed")
        self.assertEqual(boeing["time_utc"], pd.Timestamp("2016-12-06 13:52:35.768", tz="UTC"))
        self.assertEqual(got.loc[got["source_id"] == "1218010753434820608", "text"].item(),
                         "READ: Letter to surveillance court")
        truth_rows = got[got["source"] == "trump_truth"]
        self.assertEqual(list(truth_rows["text"]), ["Their ice cream is TERRIBLE!", "Buy Apple!"])
        self.assertEqual(list(truth_rows["kind"]), ["quote", "original"])
        self.assertFalse(truth_rows["is_deleted"].any())
        self.assertTrue(got.loc[got["source_id"] == str(OLD_STYLE_ID), "is_deleted"].item())


if __name__ == "__main__":
    unittest.main()

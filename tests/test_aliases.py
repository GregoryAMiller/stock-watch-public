import tempfile
import unittest
from pathlib import Path

import pandas as pd

from stockwatch.aliases import (CANDIDATE_CALLS_PATH, CANDIDATES_PATH, COLUMNS, EXTRA, OTHERS_CANDIDATE_CALLS_PATH,
                                OTHERS_KINDS, OWN_KINDS, TESTED_FROM, candidate_calls, candidates, compile_pattern,
                                excel_safe, load_aliases, match, review_sheet, table_sha256, tested_posts)
from stockwatch.calls import COLUMNS as COLUMNS_OF_CALLS
from stockwatch.calls import read_calls, validate

HEADER = ",".join(COLUMNS)


def posts_of(*rows) -> pd.DataFrame:
    """Posts from (UTC time, text) pairs."""
    return pd.DataFrame({"time_utc": pd.to_datetime([time for time, _ in rows], utc=True),
                         "text": [text for _, text in rows]})


class LoadAliases(unittest.TestCase):
    def load(self, *rows) -> pd.DataFrame:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "aliases.csv"
            path.write_text("\n".join([HEADER, *rows]) + "\n", encoding="utf-8")
            return load_aliases(path)

    def test_types(self):
        got = self.load("FB,Facebook,name,Facebook,no,,2022-06-08,", "BA,Boeing,name,Boeing,yes,,,why")
        self.assertEqual(got["match_case"].tolist(), [False, True])
        self.assertTrue(pd.isna(got["valid_from"][0]))
        self.assertEqual(got["valid_to"][0], pd.Timestamp("2022-06-08"))
        self.assertEqual(got["note"].tolist(), ["", "why"])

    def test_one_pattern_for_two_tickers_on_the_same_day_raises(self):
        with self.assertRaisesRegex(ValueError, "'Facebook' to FB and META"):
            self.load("FB,Facebook,name,Facebook,no,,2022-06-09,", "META,Meta,name,Facebook,no,2022-06-09,,")
        with self.assertRaisesRegex(ValueError, "same day"):
            self.load("FB,Facebook,name,Facebook,no,,,", "META,Meta,name,Facebook,no,,,")
        with self.assertRaisesRegex(ValueError, "same day"):
            self.load("BA,Boeing,name,Boeing,no,,,", "BA,Boeing,product,Boeing,no,2020-01-01,,")

    def test_one_wording_inside_two_different_patterns_raises(self):
        with self.assertRaisesRegex(ValueError, "'Chrysler' to FCAU and STLA"):
            self.load("FCAU,Fiat Chrysler,name,Fiat Chrysler|Chrysler,no,,,", "STLA,Stellantis,name,Stellantis|Chrysler,no,,,")
        with self.assertRaisesRegex(ValueError, "same day"):
            self.load("FB,Facebook,name,Facebook,no,,,", "META,Meta,name,facebook,yes,,,")
        # a bar inside brackets does not split the pattern, and two cases can be two wordings
        got = self.load("GM,General Motors,name,G(?:M|eneral Motors),yes,,,", "X,Other,name,M[|]x,yes,,,",
                        "Y,Why,name,gm,yes,,,", r"Z,Zed,name,a\|M,yes,,,")
        self.assertEqual(len(got), 4)

    def test_one_pattern_may_change_ticker_over_time(self):
        got = self.load("META,Meta,name,Facebook,no,2022-06-09,,", "FB,Facebook,name,Facebook,no,,2022-06-08,")
        self.assertEqual(len(got), 2)

    def test_bad_rows_raise(self):
        bad = {
            "not capital letters": ",Boeing,name,Boeing,no,,,",
            "capital letters and dots": "ba ,Boeing,name,Boeing,no,,,",
            "no company": "BA,,name,Boeing,no,,,",
            "two company names": "BA,Boeing,name,Boeing,no,,,\nBA,Boing,name,737 Max,no,,,",
            "matches nothing": "BA,Boeing,name,Boeing|,no,,,",
            "no pattern": "BA,Boeing,name,,no,,,",
            "kind": "BA,Boeing,nickname,Boeing,no,,,",
            "match_case": "BA,Boeing,name,Boeing,maybe,,,",
            "does not compile": "BA,Boeing,name,Boeing(,no,,,",
            "valid_from that is not": "BA,Boeing,name,Boeing,no,June 2020,,",
            "valid_to that is not": "BA,Boeing,name,Boeing,no,,2020-13-01,",
            "before its valid_from": "BA,Boeing,name,Boeing,no,2020-02-01,2020-01-01,",
        }
        for message, row in bad.items():
            with self.assertRaisesRegex(ValueError, message):
                self.load(row)

    def test_wrong_columns_raise(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "aliases.csv"
            path.write_text("ticker,pattern\nBA,Boeing\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "exactly the columns"):
                load_aliases(path)


class CompilePattern(unittest.TestCase):
    def test_a_name_is_found_without_spaces_around_it(self):
        regex = compile_pattern("Boeing", False)
        for text in ("Stefanik!“Boeing”", "thanks.Boeing is", "@Boeing", "Boeing​", "BOEING!", "Boeing’s"):
            self.assertTrue(regex.search(text), text)

    def test_a_name_inside_a_longer_word_is_not_found(self):
        regex = compile_pattern("Boeing|GM", False)
        for text in ("Boeings", "aBoeing", "Boeing_1", "GMO", "@GMA"):
            self.assertFalse(regex.search(text), text)

    def test_match_case(self):
        self.assertFalse(compile_pattern("Apple", True).search("an apple a day"))
        self.assertTrue(compile_pattern("Apple", False).search("an apple a day"))


class Match(unittest.TestCase):
    def aliases(self) -> pd.DataFrame:
        return pd.DataFrame({
            "ticker": ["FB", "META", "BA", "BA", "LMT"],
            "company": ["Facebook", "Meta", "Boeing", "Boeing", "Lockheed"],
            "pattern": ["Facebook", "Facebook", "Boeing", "Air Force One", "Lockheed(?: Martin)?|F-35"],
            "match_case": [False, False, False, False, False],
            "valid_from": pd.to_datetime([None, "2022-06-09", None, None, None]),
            "valid_to": pd.to_datetime(["2022-06-08", None, None, None, None]),
        })

    def test_one_row_per_post_and_ticker_with_the_words_found(self):
        posts = posts_of(("2016-12-22 22:26", "the Lockheed Martin F-35, I have asked Boeing"),
                         ("2017-01-01 12:00", "nothing here"),
                         ("2017-02-01 12:00", "Boeing! On Air Force One. BOEING. Boeing"))
        got = match(posts, self.aliases())
        self.assertEqual(got.values.tolist(), [[0, "BA", "Boeing"], [0, "LMT", "Lockheed Martin | F-35"],
                                               [2, "BA", "Boeing | BOEING | Air Force One"]])

    def test_the_ticker_is_the_one_valid_on_the_posts_new_york_day(self):
        posts = posts_of(("2022-06-08 12:00", "Facebook"),
                         ("2022-06-09 03:00", "Facebook"),      # still 8 June in New York
                         ("2022-06-09 12:00", "Facebook"))
        self.assertEqual(match(posts, self.aliases())["ticker"].tolist(), ["FB", "FB", "META"])

    def test_a_match_is_reported_by_the_posts_own_label(self):
        posts = posts_of(("2017-01-01 12:00", "nothing"), ("2022-06-09 12:00", "Facebook"), ("2017-01-01 12:00", "Boeing"))
        posts.index = [70, 50, 60]
        self.assertEqual(match(posts, self.aliases()).values.tolist(), [[50, "META", "Facebook"], [60, "BA", "Boeing"]])
        self.assertEqual(candidates(posts, self.aliases())["first_day"].tolist(), ["2017-01-01", "2022-06-09"])
        posts.index = [70, 70, 60]
        with self.assertRaisesRegex(ValueError, "unique index"):
            match(posts, self.aliases())

    def test_no_match_gives_an_empty_table(self):
        got = match(posts_of(("2017-01-01 12:00", "nothing here")), self.aliases())
        self.assertEqual((len(got), list(got.columns)), (0, ["post", "ticker", "matched"]))
        # the same text type as when something matches, so the calls table accepts it either way
        self.assertEqual((got["ticker"].dtype, got["matched"].dtype), ("str", "str"))
        self.assertEqual(len(candidates(posts_of(("2017-01-01 12:00", "nothing here")), self.aliases())), 0)

    def test_candidates_counts_posts_per_ticker(self):
        # 03:00 UTC on 2 March is still 1 March in New York
        posts = posts_of(("2017-02-01 12:00", "Boeing and Boeing"), ("2017-03-02 03:00", "Air Force One"),
                         ("2017-01-15 12:00", "F-35"))
        got = candidates(posts, self.aliases())
        self.assertEqual(got.values.tolist(), [["BA", "Boeing", 2, "2017-02-01", "2017-03-01"],
                                               ["LMT", "Lockheed", 1, "2017-01-15", "2017-01-15"]])


def full_posts(*rows) -> pd.DataFrame:
    """Posts in ``trump.load_posts``'s columns from (source, id, UTC time, text, kind, is_deleted)."""
    columns = ["source", "source_id", "time_utc", "text", "kind", "is_deleted"]
    posts = pd.DataFrame(rows, columns=columns).astype({"source": "str", "source_id": "str", "text": "str",
                                                        "kind": "str", "is_deleted": "bool"})
    posts["time_utc"] = pd.to_datetime(posts["time_utc"], utc=True, format="ISO8601").astype("datetime64[us, UTC]")
    return posts


class CandidateCalls(unittest.TestCase):
    aliases = Match.aliases

    def posts(self) -> pd.DataFrame:
        posts = full_posts(
            ("trump_truth", "115939860152214301", "2026-01-22 17:11:00", "Facebook", "quote", False),
            ("trump_twitter", "812061677160202240", "2016-12-22 22:26:05.868",
             "the Lockheed Martin F-35, I have asked Boeing", "original", True),
            ("trump_twitter", "800000000000000000", "2016-12-01 12:00:00", "nothing here", "original", False))
        # labels that are not positions, so .loc and .iloc would pick different posts, and whose
        # order is not time order, so the result must be sorted
        posts.index = [3, 7, 5]
        return posts

    def test_known_answers_on_every_column(self):
        got = candidate_calls(self.posts(), self.aliases(), "donald_trump")
        self.assertEqual(list(got.columns), COLUMNS_OF_CALLS + ["kind"])
        validate(got[COLUMNS_OF_CALLS])
        self.assertEqual(got[["source", "source_id", "ticker", "matched", "kind", "is_deleted"]].values.tolist(), [
            ["trump_twitter", "812061677160202240", "BA", "Boeing", "original", True],
            ["trump_twitter", "812061677160202240", "LMT", "Lockheed Martin | F-35", "original", True],
            ["trump_truth", "115939860152214301", "META", "Facebook", "quote", False]])
        self.assertEqual(got["time_utc"].tolist()[1:],
                         [pd.Timestamp("2016-12-22 22:26:05.868", tz="UTC"), pd.Timestamp("2026-01-22 17:11", tz="UTC")])
        self.assertEqual(got["text"][1], "the Lockheed Martin F-35, I have asked Boeing")
        self.assertEqual(got["person"].unique().tolist(), ["donald_trump"])
        self.assertTrue(got["direction"].isna().all())
        self.assertEqual(got["topic"].unique().tolist(), [""])
        self.assertEqual(got.index.tolist(), [0, 1, 2])

    def test_no_match_gives_an_empty_table_that_is_still_a_calls_table(self):
        got = candidate_calls(self.posts().iloc[[2]], self.aliases(), "donald_trump")
        self.assertEqual(len(got), 0)
        validate(got[COLUMNS_OF_CALLS])

    def test_eight_companies_give_eight_rows(self):
        posts = full_posts(("trump_truth", "1", "2019-06-03 15:00:00", "Boeing, Lockheed Martin, General Motors, "
                            "Apple, Pfizer, Nvidia, Walmart and Microsoft", "original", False))
        got = candidate_calls(posts, load_aliases(), "donald_trump")
        self.assertEqual(sorted(got["ticker"]), ["AAPL", "BA", "GM", "LMT", "MSFT", "NVDA", "PFE", "WMT"])

    def test_the_tested_sample(self):
        posts = full_posts(
            ("trump_twitter", "1", "2016-11-08 23:59:59", "too early", "original", False),
            ("trump_twitter", "2", "2016-11-09 00:00:00", "first day", "original", False),
            ("trump_truth", "3", "2022-03-01 12:00:00", "his quote", "quote", False),
            ("trump_truth", "4", "2022-03-01 12:00:00", "RT @seanhannity@realDonaldTrump reacts", "repost", False),
            ("trump_truth", "5", "2022-03-01 12:00:00", "RT @realDonaldTrumpThe economy", "repost", False),
            ("trump_twitter", "6", "2017-03-01 12:00:00", "RT @realDonaldTrump: Jobs", "retweet", False),
            ("trump_twitter", "7", "2017-03-01 12:00:00", "\"@fan: you are great", "quoted_fan", False),
            ("trump_truth", "8", "2022-03-01 12:00:00", "", "media_only", False))
        self.assertEqual(tested_posts(posts, OWN_KINDS)["source_id"].tolist(), ["2", "3"])
        # his own posts passed on again are his words, not someone else's: in neither file
        self.assertEqual(tested_posts(posts, OTHERS_KINDS)["source_id"].tolist(), ["4", "7"])


class ReviewSheet(unittest.TestCase):
    def test_the_sheet(self):
        # every fourth day from January to August, so the sheet's clock must follow summer time
        days = pd.date_range("2017-01-01 15:00", periods=60, freq="4D").strftime("%Y-%m-%d %H:%M:%S")
        posts = full_posts(*[("trump_twitter", str(800000000000000000 + i), days[i],
                              f"@Boeing {i}" if i % 3 else f"@FoxNews {i}", "original", False) for i in range(60)])
        cands = candidate_calls(posts, load_aliases(), "donald_trump")
        sheet = review_sheet(cands, load_aliases(), seed=201)
        self.assertEqual(list(sheet.columns), ["row", "right_company", "note", "company", "matched", "text",
                                               "when_new_york", "ticker", "source", "kind", "source_id"])
        self.assertEqual(sheet["row"].tolist(), list(range(1, 51)))
        self.assertTrue(sheet["when_new_york"].is_monotonic_increasing)
        self.assertEqual(sheet.groupby("ticker")["company"].unique().map(list).to_dict(),
                         {"BA": ["Boeing"], "FOXA": ["Fox"]})
        self.assertEqual((sheet["right_company"] + sheet["note"]).unique().tolist(), [""])
        # the same seed draws the same rows, which are the ones pandas' sample picks
        expected = cands.sample(n=50, random_state=201)["source_id"]
        self.assertEqual(sorted(sheet["source_id"]), sorted(expected))
        # 15:00 UTC is 10:00 in New York until 12 March 2017 and 11:00 after
        winter = sheet["when_new_york"] < "2017-03-12"
        self.assertTrue(sheet.loc[winter, "when_new_york"].str.endswith(" 10:00").all())
        self.assertTrue(sheet.loc[~winter, "when_new_york"].str.endswith(" 11:00").all())
        self.assertTrue(winter.any() and (~winter).any())
        self.assertTrue(sheet["text"].str.match(r" @(Boeing|FoxNews) ").all())
        self.assertEqual(sorted(sheet.loc[sheet["ticker"] == "FOXA", "matched"].unique()), [" @FoxNews | FoxNews"])

    def test_a_cell_excel_would_read_as_a_formula_gets_a_leading_space(self):
        self.assertEqual(excel_safe(pd.Series(["=1+1", "+1", "-1", "@Boeing", "Boeing", ""], dtype="str")).tolist(),
                         [" =1+1", " +1", " -1", " @Boeing", "Boeing", ""])


class TheTable(unittest.TestCase):
    """The tracked table itself, on wordings taken from the posts."""

    @classmethod
    def setUpClass(cls):
        cls.table = load_aliases()

    def tickers(self, text, time="2017-06-01 15:00") -> list:
        return match(posts_of((time, text)), self.table)["ticker"].tolist()

    def test_the_six_companies_the_index_file_missed(self):
        for text, ticker in (("treated so unfairly by @Nordstrom", "JWN"), ("Macy’s at 34th. Street", "M"),
                             ("the great workers of Carrier", "UTX"), ("Harley-Davidson", "HOG"),
                             ("Toyota Motor said", "TM"), ("Twitter", "TWTR")):
            self.assertEqual(self.tickers(text), [ticker], text)

    def test_products_and_handles(self):
        self.assertEqual(self.tickers("cost overruns of the Lockheed Martin F-35, I have asked Boeing"), ["BA", "LMT"])
        self.assertEqual(self.tickers("The F-35 program and cost is out of control"), ["LMT"])
        self.assertEqual(self.tickers("the new Air Force One"), ["BA"])
        self.assertEqual(self.tickers("CEO of @LockheedMartin about @Sikorsky"), ["LMT"])

    def test_ordinary_words_and_other_people_are_not_companies(self):
        for text in ("Christine Blasey Ford", "the USS Gerald R. Ford", "the Senate Intel Committee", "Intel leakers",
                     "Aircraft Carrier Abraham Lincoln", "Sending $8.3M in funding", "a Target of the DOJ",
                     "Hurricane Delta", "Governor Abbott", "the Big Apple", "Uber Left Elizabeth Warren",
                     "the U.S. steel industry", "Dan Goldman", "the Dow is up", "President DJT",
                     "one BAD APPLE", "Survival in the Amazon", "Thank you Goodyear, Arizona!", "RUSSIA AMD UKRAINE",
                     "get ready to Rumble", "a Visa Lottery", "Capital One Arena", "Doug Ford", "the Intel Community",
                     "an apple", "a fox", "ups and downs", "gm", "the abc of it", "ge", "ibm", "nbc", "at&t"):
            self.assertEqual(self.tickers(text), [], text)

    def test_the_same_names_as_companies(self):
        for text, ticker in (("Thank you to Ford for", "F"), ("CEO of @Intel.", "INTC"), ("We hit 3M hard", "MMM"),
                             ("Target CEO raves", "TGT"), ("Delta computer outage", "DAL"), ("U.S. Steel is back", "X"),
                             ("The CEO of INTEL is", "INTC"), ("A Great Ad by FORD!", "F"), ("Apple, Visa, Goldman Sachs", None),
                             ("The GREAT B-2 pilots", "NOC")):
            if ticker is None:
                self.assertEqual(self.tickers(text), ["AAPL", "GS", "V"], text)
                continue
            self.assertEqual(self.tickers(text), [ticker], text)

    def test_a_renamed_company_gets_the_symbol_of_the_day(self):
        self.assertEqual(self.tickers("Carrier", "2026-05-30 15:00"), ["CARR"])
        self.assertEqual(self.tickers("Fake News CNN", "2017-06-01 15:00"), ["TWX"])
        self.assertEqual(self.tickers("Fake News CNN", "2019-06-03 15:00"), ["T"])
        self.assertEqual(self.tickers("Fake News CNN", "2023-06-01 15:00"), ["WBD"])
        self.assertEqual(self.tickers("Twitter", "2023-06-01 15:00"), [])
        for day, ticker in (("2022-06-08", "FB"), ("2022-06-09", "META")):
            self.assertEqual(self.tickers("Facebook", day + " 15:00"), [ticker])
        for day, ticker in (("2024-03-25", "DWAC"), ("2024-03-26", "DJT"), ("2021-10-20", None)):
            self.assertEqual(self.tickers("Truth Social", day + " 15:00"), [ticker] if ticker else [])
        for day, ticker in (("2019-12-04", "CBS"), ("2019-12-05", "VIAC"), ("2022-02-17", "PARA"), ("2025-08-07", "PSKY")):
            self.assertEqual(self.tickers("CBS", day + " 15:00"), [ticker])

    def test_the_candidate_list_is_current(self):
        listed = pd.read_csv(CANDIDATES_PATH, keep_default_na=False)
        self.assertEqual(sorted(listed["ticker"]), sorted(self.table["ticker"].unique()))
        self.assertEqual(listed["snapshot"].unique().tolist(), ["truth_archive_2026-11-30.json"])
        self.assertEqual(listed["aliases_sha256"].unique().tolist(), [table_sha256()],
                         "the table changed after the list was made: run python -m stockwatch.aliases again")


if __name__ == "__main__":
    unittest.main()

"""sp500.py on a made-up membership history and a made-up piece of Wikipedia's changes table."""
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from stockwatch import sp500

HISTORY = """date,tickers
2016-01-04,"AAA,BBB,CCC,DD.D"
2016-03-21,"AAA,BBB,DD.D,EEE"
2017-06-19,"AAA,DD.D,EEE,FFF"
2018-01-02,"AAA,DD.D,EEE,GGG"
"""

# the shape of the table on "Historical components of the S&P 500": seven cells a row, the last the refs
WIKI = """intro text
{| class="wikitable sortable" id="changes"
|-
! data-sort-type="date" rowspan="2" | Effective Date
! colspan="2" | Added
! colspan="2" | Removed
! rowspan="2" | Reason
! rowspan="2" | Refs
|-
! Ticker || Security || Ticker || Security
|-
|December 21, 2026
|ZZZ
|[[Zed Corp]]
|AAA
|[[Aaa Inc]]
|Market capitalization changes.
|<ref name="x">{{Cite web |title=a | b}}</ref>
|-
|| January 2, 2018
|| GGG
|| [[Gee]]
|| FFF |
|| [[Eff]]
|| Eff was acquired.
|| <ref name=y/>
|-
|June 19, 2017
|FFF|| [[Eff]]
|BBB
|[[Bee]]
|Bee was acquired.
|-
|March 18, 2016
|EEE
|[[Eee]]
|CCC
|[[Cee]]
|Index review.
|<ref name=z/>
|-
|April 1, 2015
|BBB
|[[Bee]]
|
|
|Added.
|
|}

==See also==
"""


def history():
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "history.csv"
        path.write_text(HISTORY, encoding="utf-8")
        return sp500.load_history(path)


class Members(unittest.TestCase):
    def test_the_last_row_on_or_before_the_day(self):
        table = history()
        self.assertEqual(sp500.members(table, "2016-01-04"), {"AAA", "BBB", "CCC", "DD.D"})
        self.assertEqual(sp500.members(table, "2016-03-20"), {"AAA", "BBB", "CCC", "DD.D"})
        self.assertEqual(sp500.members(table, "2016-03-21"), {"AAA", "BBB", "DD.D", "EEE"})
        # removed in 2017: present before, absent after
        self.assertIn("BBB", sp500.members(table, "2017-06-18"))
        self.assertNotIn("BBB", sp500.members(table, "2017-06-19"))
        self.assertEqual(sp500.members(table, "2026-12-01"), {"AAA", "DD.D", "EEE", "GGG"})

    def test_a_moment_is_taken_as_its_new_york_day(self):
        # 20:00 New York on 2016-03-20 is 00:00 UTC on 2016-03-21: still the 20th's list
        self.assertIn("CCC", sp500.members(history(), pd.Timestamp("2016-03-21 00:00", tz="UTC")))
        self.assertNotIn("CCC", sp500.members(history(), pd.Timestamp("2016-03-21 05:00", tz="UTC")))

    def test_a_day_before_the_history_raises(self):
        with self.assertRaisesRegex(ValueError, "before"):
            sp500.members(history(), "2016-01-03")

    def test_every_member_in_a_span(self):
        self.assertEqual(sp500.ever_members(history(), "2016-06-01", "2017-12-31"), ["AAA", "BBB", "DD.D", "EEE", "FFF"])
        self.assertEqual(sp500.ever_members(history(), "2016-01-04", "2016-01-04"), ["AAA", "BBB", "CCC", "DD.D"])

    def test_a_bad_history_raises(self):
        for text in ("date,tickers\n2016-01-04,\"A,B\"\n2016-01-04,\"A,C\"\n", "date,tickers\n2016-02-01,A\n2016-01-04,A\n",
                     "day,tickers\n2016-01-04,A\n", "date,tickers\n2016-01-04,\"A,A\"\n"):
            with self.subTest(text), tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "h.csv"
                path.write_text(text, encoding="utf-8")
                with self.assertRaises(ValueError):
                    sp500.load_history(path)


class WikiChanges(unittest.TestCase):
    def test_rows_read_and_future_rows_left_out(self):
        got = sp500.wiki_changes(WIKI, "2026-12-19")
        self.assertEqual(list(got.columns), ["date", "added", "removed", "reason"])
        self.assertEqual(got["date"].dt.strftime("%Y-%m-%d").tolist(), ["2015-04-01", "2016-03-18", "2017-06-19", "2018-01-02"])
        self.assertEqual(got["added"].tolist(), ["BBB", "EEE", "FFF", "GGG"])
        self.assertEqual(got["removed"].tolist(), ["", "CCC", "BBB", "FFF"])
        self.assertEqual(got["reason"].iloc[3], "Eff was acquired.")
        # on the day itself the change is in force
        self.assertEqual(len(sp500.wiki_changes(WIKI, "2026-12-21")), 5)

    def test_a_template_closing_at_a_line_start_does_not_end_the_table_silently(self):
        # the rows after it are not lost: the row it sits in fails the cell count instead
        with self.assertRaisesRegex(ValueError, "8 cells"):
            sp500.wiki_changes(WIKI.replace("|<ref name=\"x\">{{Cite web |title=a | b}}</ref>",
                                              "|<ref name=\"x\">{{Cite web |title=a\n|}}</ref>"), "2026-12-21")

    def test_a_row_of_another_shape_raises(self):
        with self.assertRaisesRegex(ValueError, "cells"):
            sp500.wiki_changes(WIKI.replace("|Index review.\n|<ref name=z/>\n", ""), "2026-12-19")
        with self.assertRaisesRegex(ValueError, "cells"):
            sp500.wiki_changes(WIKI.replace("|Index review.\n", "|Index review.\n|extra\n"), "2026-12-19")
        with self.assertRaisesRegex(ValueError, "ticker"):
            sp500.wiki_changes(WIKI.replace("|ZZZ\n", "|{{NYSE|ZZZ}}\n"), "2026-12-19")


class Extend(unittest.TestCase):
    def test_wikipedias_changes_after_the_history_ends_are_applied(self):
        table = sp500.extend(history(), sp500.wiki_changes(WIKI, "2026-12-21"))
        self.assertEqual(table["date"].iloc[-1], pd.Timestamp("2026-12-21"))
        self.assertEqual(sp500.members(table, "2026-12-20"), {"AAA", "DD.D", "EEE", "GGG"})
        self.assertEqual(sp500.members(table, "2026-12-21"), {"ZZZ", "DD.D", "EEE", "GGG"})
        # nothing after the history's end: unchanged
        self.assertEqual(len(sp500.extend(history(), sp500.wiki_changes(WIKI, "2026-12-19"))), len(history()))

    def test_a_removal_of_a_non_member_raises(self):
        with self.assertRaisesRegex(ValueError, "AAA"):
            sp500.extend(history().iloc[:1].assign(tickers=[frozenset({"BBB"})]),
                         sp500.wiki_changes(WIKI, "2026-12-21").iloc[-1:])


CORRECTIONS = """ticker,from,to,action,into,evidence,source
CCC,2016-01-04,2016-03-20,drop,,made up,test
BBB,2016-06-01,2017-06-18,rename,BB.X,made up,test
"""


def corrections(text=CORRECTIONS):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "c.csv"
        path.write_text(text, encoding="utf-8")
        return sp500.load_corrections(path)


class Correct(unittest.TestCase):
    def test_a_span_dropped_and_a_span_renamed(self):
        table = sp500.correct(history(), corrections())
        self.assertEqual(sp500.members(table, "2016-01-04"), {"AAA", "BBB", "DD.D"})
        self.assertEqual(sp500.members(table, "2016-03-21"), {"AAA", "BBB", "DD.D", "EEE"})
        self.assertEqual(sp500.members(table, "2016-05-31"), {"AAA", "BBB", "DD.D", "EEE"})
        self.assertEqual(sp500.members(table, "2016-06-01"), {"AAA", "BB.X", "DD.D", "EEE"})
        self.assertEqual(sp500.members(table, "2017-06-18"), {"AAA", "BB.X", "DD.D", "EEE"})
        self.assertEqual(sp500.members(table, "2017-06-19"), {"AAA", "DD.D", "EEE", "FFF"})
        # the lists outside the corrected spans are untouched
        self.assertEqual(sp500.members(table, "2018-01-02"), sp500.members(history(), "2018-01-02"))

    def test_a_correction_ending_inside_a_list_restores_the_file_the_next_day(self):
        table = sp500.correct(history(), corrections(CORRECTIONS + "AAA,2017-07-01,2017-09-30,rename,A.A,made up,test\n"))
        self.assertEqual(sp500.members(table, "2017-06-30"), {"AAA", "DD.D", "EEE", "FFF"})
        self.assertEqual(sp500.members(table, "2017-09-30"), {"A.A", "DD.D", "EEE", "FFF"})
        self.assertEqual(sp500.members(table, "2017-10-01"), {"AAA", "DD.D", "EEE", "FFF"})

    def test_a_correction_the_file_does_not_bear_out_raises(self):
        for row, message in (("ZZZ,2016-01-04,2016-03-20,drop,,x,y", "ZZZ"), ("AAA,2016-01-04,2016-03-20,rename,DD.D,x,y", "DD.D"),
                             ("AAA,2016-01-04,2019-01-01,drop,,x,y", "last"), ("AAA,2016-03-20,2016-01-04,drop,,x,y", "from"),
                             ("AAA,2016-01-04,2016-03-20,merge,,x,y", "action"), ("AAA,2016-01-04,2016-03-20,drop,,,y", "evidence")):
            with self.subTest(row), self.assertRaisesRegex(ValueError, message):
                sp500.correct(history(), corrections("ticker,from,to,action,into,evidence,source\n" + row + "\n"))


class Compare(unittest.TestCase):
    def test_disagreements_since_a_day(self):
        got = sp500.compare(history(), sp500.wiki_changes(WIKI, "2026-12-19"), "2016-01-01")
        self.assertEqual(list(got.columns), ["side", "date", "ticker", "change", "what", "days_off"])
        rows = {(r.side, r.ticker, r.change): (r.what, r.days_off) for r in got.itertuples()}
        # Wikipedia's 2016-03-18 is a trading day before the history's 2016-03-21
        self.assertEqual(rows[("wikipedia", "EEE", "added")], ("history has it 3 days later", 3))
        self.assertEqual(rows[("wikipedia", "CCC", "removed")], ("history has it 3 days later", 3))
        # the history's 2017-06-19 and 2018-01-02 changes agree with Wikipedia: not listed
        self.assertNotIn(("wikipedia", "FFF", "added"), rows)
        self.assertNotIn(("history", "GGG", "added"), rows)
        self.assertEqual(len(got), 2)

    def test_wikipedia_changes_after_the_history_ends_are_not_disagreements(self):
        got = sp500.compare(history(), sp500.wiki_changes(WIKI, "2026-12-21"), "2016-01-01")
        self.assertNotIn("ZZZ", set(got["ticker"]))

    def test_a_change_one_side_lacks(self):
        wiki = sp500.wiki_changes(WIKI.replace("|GGG\n", "|HHH\n").replace("|| GGG\n", "|| HHH\n"), "2026-12-19")
        got = sp500.compare(history(), wiki, "2016-01-01")
        rows = {(r.side, r.ticker, r.change): r.what for r in got.itertuples()}
        self.assertEqual(rows[("wikipedia", "HHH", "added")], "not in the history within 10 days")
        self.assertEqual(rows[("history", "GGG", "added")], "not on Wikipedia within 10 days")
        self.assertTrue(pd.isna(got.loc[got["ticker"] == "HHH", "days_off"].iloc[0]))

    def test_dates_more_than_10_days_apart_are_not_one_change(self):
        got = sp500.compare(history(), sp500.wiki_changes(WIKI.replace("June 19, 2017", "July 3, 2017"), "2026-12-19"),
                            "2016-01-01")
        rows = {(r.side, r.ticker, r.change): r.what for r in got.itertuples()}
        self.assertEqual(rows[("wikipedia", "FFF", "added")], "not in the history within 10 days")
        self.assertEqual(rows[("history", "BBB", "removed")], "not on Wikipedia within 10 days")


class MonthEnds(unittest.TestCase):
    def test_count_on_each_month_end(self):
        got = sp500.month_end_counts(history(), "2016-01-01", "2016-04-30")
        self.assertEqual(got.index.strftime("%Y-%m-%d").tolist(), ["2016-01-29", "2016-02-29", "2016-03-31", "2016-04-29"])
        self.assertEqual(got.tolist(), [4, 4, 4, 4])


if __name__ == "__main__":
    unittest.main()

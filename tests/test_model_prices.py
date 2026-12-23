"""model_prices.py on a made-up membership history and made-up prices: no request, no return."""
import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from stockwatch import model_prices

HISTORY = pd.DataFrame({"date": pd.to_datetime(["2015-06-01", "2016-03-21", "2016-06-01"]),
                        "tickers": [frozenset({"AAA", "BBB"}), frozenset({"AAA", "CCC"}), frozenset({"AAA", "CCC", "DDD"})]})


class Spans(unittest.TestCase):
    def test_each_membership_span_with_its_first_and_last_day(self):
        got = model_prices.spans(HISTORY, "2016-01-04", "2016-12-30")
        # BBB left on 2016-03-21, so its last member day is the day before
        self.assertEqual([tuple(r) for r in got.astype(str).values.tolist()],
                         [("AAA", "2016-01-04", "2016-12-30"), ("BBB", "2016-01-04", "2016-03-20"),
                          ("CCC", "2016-03-21", "2016-12-30"), ("DDD", "2016-06-01", "2016-12-30")])

    def test_a_ticker_that_leaves_and_rejoins_has_two_spans(self):
        history = pd.concat([HISTORY, pd.DataFrame({"date": pd.to_datetime(["2016-09-01"]),
                                                    "tickers": [frozenset({"AAA", "BBB", "DDD"})]})], ignore_index=True)
        got = model_prices.spans(history, "2016-01-04", "2016-12-30")
        self.assertEqual(got.loc[got["ticker"] == "BBB", ["from", "to"]].astype(str).values.tolist(),
                         [["2016-01-04", "2016-03-20"], ["2016-09-01", "2016-12-30"]])
        self.assertEqual(got.loc[got["ticker"] == "CCC", "to"].astype(str).tolist(), ["2016-08-31"])

    def test_a_member_that_left_before_the_start_is_not_in_it(self):
        got = model_prices.spans(HISTORY, "2016-04-01", "2016-05-02")
        self.assertEqual(got["ticker"].tolist(), ["AAA", "CCC"])
        self.assertEqual(got["from"].astype(str).tolist(), ["2016-04-01", "2016-04-01"])


class Coverage(unittest.TestCase):
    def test_share_of_member_days_with_a_bar_of_their_company(self):
        calendar = pd.DatetimeIndex(["2016-03-17", "2016-03-18", "2016-03-21", "2016-03-22"])
        days = model_prices.company_days(companies(), HISTORY, calendar)
        self.assertEqual(sorted(set(days["company"])), ["AAA", "BBB_2016", "CCC"])
        # AAA has a bar on one of its four member-days: served, though rarely
        prices = pd.DataFrame({"date": ["2016-03-17", "2016-03-21"], "company": ["AAA", "CCC"]})
        got = model_prices.coverage(prices, days)
        # member-days: AAA 4, BBB_2016 2 (17th, 18th), CCC 2 (21st, 22nd) = 8; with a bar: AAA 1, CCC 1 = 2
        self.assertEqual((got["member_days"], got["with_price"]), (8, 2))
        self.assertEqual(got["not_served"], ["BBB_2016"])
        self.assertEqual(got["by_company"].to_dict(), {"AAA": 0.25, "BBB_2016": 0.0, "CCC": 0.5})


COMPANIES = """company,ticker,from,to,series,asof,series_from,series_to,note
AAA,AAA,2016-01-04,2016-12-30,true,2016-12-30,,,x
BBB_2016,BBB,2016-01-04,2016-03-20,true,2016-03-20,,2016-03-20,joined to another company after
CCC,BBB,2016-09-01,2016-12-30,false,,,,renamed
CCC,CCC,2016-03-21,2016-08-31,true,2016-08-31,2016-03-21,,x
DDD,DDD,2016-06-01,2016-12-30,false,,,,unsettled
"""
REJOIN = pd.concat([HISTORY, pd.DataFrame({"date": pd.to_datetime(["2016-09-01"]),
                                           "tickers": [frozenset({"AAA", "BBB", "DDD"})]})], ignore_index=True)


def companies(text=COMPANIES):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "c.csv"
        path.write_text(text, encoding="utf-8")
        return model_prices.load_companies(path)


class Companies(unittest.TestCase):
    def test_every_member_day_on_one_row(self):
        table = companies()
        model_prices.check_companies(table, model_prices.spans(REJOIN, "2016-01-04", "2016-12-30"))
        self.assertEqual(model_prices.series_requests(table), [("AAA", "2016-12-30"), ("BBB", "2016-03-20"), ("CCC", "2016-08-31")])

    def test_a_gap_an_overlap_or_two_series_raise(self):
        spans = model_prices.spans(REJOIN, "2016-01-04", "2016-12-30")
        for old, new, message in (("CCC,CCC,2016-03-21,2016-08-31", "CCC,CCC,2016-03-22,2016-08-31", "not covered"),
                                  ("AAA,AAA,2016-01-04,2016-12-30,true,2016-12-30,,,x",
                                   "AAA,AAA,2016-01-04,2016-12-30,true,2016-12-30,,,x\nAAA,AAA,2016-05-01,2016-05-02,false,,,,y", "twice"),
                                  ("CCC,BBB,2016-09-01,2016-12-30,false,", "CCC,BBB,2016-09-01,2016-12-30,true,2016-12-30", "two series"),
                                  ("DDD,DDD,2016-06-01,2016-12-30,false,,,,unsettled", "DDD,DDD,2016-06-01,2016-12-30,true,,,,x", "asof"),
                                  ("CCC,CCC,2016-03-21,2016-08-31", "CCC,CCC,2016-03-21,2016-09-01", "not inside"),
                                  ("CCC,CCC,2016-03-21,2016-08-31", "CCC,CCC,2016-03-21,2016-08-30", "not covered"),
                                  ("AAA,AAA,2016-01-04,2016-12-30,true,2016-12-30,,,x",
                                   "AAA,AAA,2016-01-04,2016-05-01,true,2016-12-30,,,x\nAAA,AAA,2016-05-03,2016-12-30,false,,,,y", "not covered")):
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                model_prices.check_companies(companies(COMPANIES.replace(old, new)), spans)


class CompanyDays(unittest.TestCase):
    def test_a_member_day_on_no_row_raises(self):
        table = companies(COMPANIES.replace("CCC,CCC,2016-03-21,2016-08-31", "CCC,CCC,2016-03-22,2016-08-31"))
        with self.assertRaisesRegex(ValueError, "no row"):
            model_prices.company_days(table, HISTORY, pd.DatetimeIndex(["2016-03-21"]))


def bars(symbol, rows):
    """A bars answer: rows of (day, open, close, volume), stamped at midnight New York."""
    out = [{"t": pd.Timestamp(d, tz="America/New_York").tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ"),
            "o": o, "h": c, "l": c, "c": c, "v": v} for d, o, c, v in rows]
    return json.dumps({"bars": {symbol: out}, "next_page_token": None}).encode()


class Build(unittest.TestCase):
    def test_each_company_from_its_series_request_cut_to_its_dates(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            files = {("AAA", "2016-12-30"): bars("AAA", [("2016-03-18", 1, 2, 10), ("2016-03-21", 2, 3, 0)]),
                     ("BBB", "2016-03-20"): bars("BBB", [("2016-03-18", 5, 6, 10), ("2016-03-21", 6, 7, 10)]),
                     ("CCC", "2016-08-31"): bars("CCC", [("2016-03-18", 8, 9, 10), ("2016-09-01", 9, 9, 10)])}
            paths = {}
            for (symbol, asof), body in files.items():
                paths[(symbol, asof)] = folder / f"{symbol}_asof-{asof}_20160104T0000Z_20161231T0000Z_p01.json"
                paths[(symbol, asof)].write_bytes(body)
            got = model_prices.build(companies(), list(paths.values()))
        self.assertEqual(list(got.columns), ["date", "company", "ticker", "adj_open", "adj_close", "volume"])
        rows = [tuple(r) for r in got[["date", "company", "ticker"]].values.tolist()]
        # AAA's zero-volume bar is not a bar; BBB_2016 stops at its series_to; CCC starts at its series_from
        # and carries the ticker of the row whose span holds the day
        self.assertEqual(rows, [("2016-03-18", "AAA", "AAA"), ("2016-03-18", "BBB_2016", "BBB"), ("2016-09-01", "CCC", "BBB")])

    def test_the_studys_company_changes_do_not_cut_the_models_series(self):
        # FOXA is in alpaca.COMPANY_CHANGES with change day 2019-03-19; the model's own table cuts the series
        table = companies("""company,ticker,from,to,series,asof,series_from,series_to,note
FOXA_2019,FOXA,2019-03-01,2019-03-18,true,2019-03-01,,2019-03-18,x
FOXA,FOXA,2019-03-19,2019-03-29,true,2019-03-29,2019-03-19,,x
""")
        with tempfile.TemporaryDirectory() as folder:
            old = Path(folder) / "FOXA_asof-2019-03-01_20190301T0000Z_20190330T0000Z_p01.json"
            new = Path(folder) / "FOXA_asof-2019-03-29_20190301T0000Z_20190330T0000Z_p01.json"
            old.write_bytes(bars("FOXA", [("2019-03-18", 1, 2, 10), ("2019-03-19", 2, 3, 10)]))
            new.write_bytes(bars("FOXA", [("2019-03-18", 4, 5, 10), ("2019-03-19", 5, 6, 10), ("2019-03-20", 6, 7, 10)]))
            got = model_prices.build(table, [old, new])
        self.assertEqual([tuple(r) for r in got[["date", "company", "adj_close"]].values.tolist()],
                         [("2019-03-18", "FOXA_2019", 2.0), ("2019-03-19", "FOXA", 6.0), ("2019-03-20", "FOXA", 7.0)])


class RatioSteps(unittest.TestCase):
    def test_steps_of_an_older_request_against_its_series_before_a_day(self):
        days = ["2016-09-01", "2016-09-02", "2016-09-06", "2016-10-03", "2016-10-04"]
        old = [(d, 1, c, 10) for d, c in zip(days, [10.0, 20.0, 20.0, 40.0, 40.0])]
        new = [(d, 1, c, 10) for d, c in zip(days, [5.0, 5.0, 5.0, 5.0, 5.0])]
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            paths = []
            for symbol, asof, rows in (("BBB", "2016-12-30", old), ("CCC", "2016-08-31", new)):
                paths.append(folder / f"{symbol}_asof-{asof}_20160104T0000Z_20161231T0000Z_p01.json")
                paths[-1].write_bytes(bars(symbol, rows))
            got = model_prices.ratio_steps(companies(), paths, "2016-10-01")
        # the CCC company's older BBB request doubles against CCC's on 2016-09-02 and again on
        # 2016-10-03, which is on or after the cut-off and not read
        self.assertEqual(got.values.tolist(), [["CCC", "BBB", 3, 1, "2016-09-02"]])


class Reports(unittest.TestCase):
    def test_jumps_before_the_locked_period_only(self):
        prices = pd.DataFrame({"date": ["2016-01-04", "2016-01-05", "2016-01-07", "2016-01-08", "2025-01-21", "2025-01-22"],
                               "company": "AAA", "ticker": "AAA", "adj_close": [10.0, 21.0, 10.4, 10.0, 30.0, 30.0]})
        got = model_prices.jumps(prices, "2025-01-21")
        # 10 to 21 more than doubles; 21 to 10.4 falls by more than half; 2025-01-21 opens the locked period
        self.assertEqual(got.values.tolist(), [["AAA", "AAA", "2016-01-05"], ["AAA", "AAA", "2016-01-07"]])
        self.assertEqual(list(got.columns), ["company", "ticker", "date"])

    def test_a_last_close_in_the_locked_period_is_left_blank(self):
        prices = pd.DataFrame({"date": ["2016-03-17", "2016-03-18"], "company": "AAA", "ticker": "AAA", "adj_close": [1.0, 2.0]})
        days = pd.DataFrame({"date": pd.to_datetime(["2016-03-22"]), "company": ["AAA"]})
        got = model_prices.ended_early(prices, days, "2016-03-22", "2016-03-18")
        self.assertEqual(got["last_date"].tolist(), ["2016-03-18"])
        self.assertTrue(got["last_close"].isna().all())

    def test_companies_whose_bars_end_while_members(self):
        prices = pd.DataFrame({"date": ["2016-03-17", "2016-03-18", "2016-03-18", "2016-03-22"],
                               "company": ["BBB_2016", "BBB_2016", "AAA", "CCC"], "ticker": ["BBB", "BBB", "AAA", "CCC"],
                               "adj_close": [5.0, 6.0, 1.0, 2.0]})
        days = pd.DataFrame({"date": pd.to_datetime(["2016-03-18", "2016-03-18", "2016-03-22", "2016-03-22"]),
                             "company": ["BBB_2016", "AAA", "AAA", "CCC"]})
        got = model_prices.ended_early(prices, days, "2016-03-22", "2016-03-22")
        # a company whose bars run on after it left: listed within 10 days of leaving, not after
        later = pd.DataFrame({"date": ["2016-03-01", "2016-03-11", "2016-03-12"], "company": "EEE", "ticker": "EEE", "adj_close": 1.0})
        for last_bar, listed in (("2016-03-11", True), ("2016-03-12", False)):
            with self.subTest(last_bar):
                p = pd.concat([prices, later[later["date"] <= last_bar]], ignore_index=True)
                d = pd.concat([days, pd.DataFrame({"date": pd.to_datetime(["2016-03-01"]), "company": ["EEE"]})], ignore_index=True)
                self.assertEqual("EEE" in set(model_prices.ended_early(p, d, "2016-03-22", "2016-03-22")["company"]), listed)
        # AAA's last bar is 4 days before its last member day: listed; CCC runs to D: not listed
        self.assertEqual(got.values.tolist(), [["AAA", "AAA", "2016-03-18", 1.0, "2016-03-22"],
                                               ["BBB_2016", "BBB", "2016-03-18", 6.0, "2016-03-18"]])


if __name__ == "__main__":
    unittest.main()

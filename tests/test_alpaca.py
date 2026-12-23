"""alpaca.py on made-up answers in Alpaca's shape (docs/apis.md 1.2). The network is always a mock."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from urllib.parse import parse_qs, urlparse

import pandas as pd

from stockwatch import alpaca
from stockwatch.prices import load_returns
from tests.test_download import SECRET_HEADERS, answer, http_error


def bar(day: str, close: float) -> dict:
    """A daily bar stamped at midnight New York, as Alpaca stamps them."""
    t = pd.Timestamp(day, tz="America/New_York").tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
    return {"t": t, "o": close, "h": close, "l": close, "c": close, "v": 100, "n": 10, "vw": close}


def page(symbol: str, bars: list, token=None) -> bytes:
    return json.dumps({"bars": {symbol: bars} if bars else {}, "next_page_token": token, "currency": "USD"}).encode()


class Folder(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def save(self, name: str, body: bytes) -> Path:
        path = self.folder / name
        path.write_bytes(body)
        return path


class BarDates(unittest.TestCase):
    def test_a_bar_at_midnight_new_york_gives_its_day(self):
        got = alpaca.bar_dates(pd.Series(["2016-12-06T05:00:00Z", "2016-07-05T04:00:00Z"]))
        self.assertEqual(got.tolist(), ["2016-12-06", "2016-07-05"])

    def test_a_bar_at_any_other_time_raises(self):
        for t in ("2016-12-06T00:00:00Z", "2016-12-07T14:30:00Z", "2016-07-05T05:00:00Z"):
            with self.subTest(t), self.assertRaisesRegex(ValueError, "midnight New York"):
                alpaca.bar_dates(pd.Series([t]))


class DailyPrices(Folder):
    def test_two_symbols_make_the_long_file_load_returns_reads(self):
        paths = [self.save("SPY_asof-2016-12-07_20160104T0000Z_20161208T0000Z_p01.json",
                           page("SPY", [bar("2016-12-05", 200.0), bar("2016-12-06", 202.0), bar("2016-12-07", 201.0)])),
                 self.save("BA_asof-2016-12-06_20160104T0000Z_20161208T0000Z_p01.json",
                           page("BA", [bar("2016-12-05", 150.0), bar("2016-12-06", 153.0), bar("2016-12-07", 150.0)]))]
        prices = alpaca.daily_prices(paths)
        out = self.folder / "prices.csv"
        alpaca.write_prices(prices, out)
        self.assertEqual(out.read_text(encoding="utf-8"),
                         "date,symbol,adj_close\n2016-12-05,BA,150.0\n2016-12-06,BA,153.0\n2016-12-07,BA,150.0\n"
                         "2016-12-05,SPY,200.0\n2016-12-06,SPY,202.0\n2016-12-07,SPY,201.0\n")
        returns = load_returns(out, "SPY")
        self.assertAlmostEqual(returns.loc["2016-12-06", "BA"], 0.02)
        self.assertAlmostEqual(returns.loc["2016-12-07", "SPY"], 201 / 202 - 1)

    def test_a_symbol_with_no_bars_gives_no_rows(self):
        bodies = [page("ZZZ", []), b'{"bars": null, "next_page_token": null}',
                  b'{"bars": {}, "next_page_token": null}']
        for i, body in enumerate(bodies):
            path = self.save(f"ZZZ_asof-2016-12-06_20160104T0000Z_20161208T0000Z_p0{i + 1}.json", body)
            self.assertEqual(len(alpaca.daily_prices([path])), 0)

    def test_two_bars_for_one_symbol_and_day_raise(self):
        paths = [self.save(f"BA_asof-2016-12-06_20160104T0000Z_{end}_p01.json", page("BA", [bar("2016-12-06", 1.0)]))
                 for end in ("20161208T0000Z", "20161209T0000Z")]
        with self.assertRaisesRegex(ValueError, "two bars"):
            alpaca.daily_prices(paths)

    def test_bars_for_another_symbol_than_asked_raise(self):
        path = self.save("BA_asof-2016-12-06_20160104T0000Z_20161208T0000Z_p01.json", page("LMT", [bar("2016-12-06", 1.0)]))
        with self.assertRaisesRegex(ValueError, "LMT"):
            alpaca.daily_prices([path])

    def test_one_symbol_two_companies_leaves_out_the_change_day(self):
        change = alpaca.CompanyChange("FOXA", "2019-03-19", "2017-01-03", "2019-06-03", "made up for the test")
        days = ["2019-03-15", "2019-03-18", "2019-03-19", "2019-03-20", "2019-03-21"]
        old = self.save("FOXA_asof-2017-01-03_20160104T0000Z_20190322T0000Z_p01.json",
                        page("FOXA", [bar(d, 30.0 + i) for i, d in enumerate(days[:3])]))
        new = self.save("FOXA_asof-2019-06-03_20160104T0000Z_20190322T0000Z_p01.json",
                        page("FOXA", [bar(d, 40.0 + i) for i, d in enumerate(days[2:])]))
        spy = self.save("SPY_asof-2019-03-21_20160104T0000Z_20190322T0000Z_p01.json",
                        page("SPY", [bar(d, 280.0) for d in days]))
        prices = alpaca.daily_prices([old, new, spy], changes=(change,))
        # without the change, as the S&P 500 model calls it, the change day's bar stays
        self.assertIn("2019-03-19", alpaca.daily_prices([new])["date"].tolist())
        foxa = prices[prices["symbol"] == "FOXA"]
        self.assertEqual(list(zip(foxa["date"], foxa["adj_close"])),
                         [("2019-03-15", 30.0), ("2019-03-18", 31.0), ("2019-03-20", 41.0), ("2019-03-21", 42.0)])
        out = self.folder / "prices.csv"
        alpaca.write_prices(prices, out)
        returns = load_returns(out, "SPY")["FOXA"]
        # no return runs across the change: not on the change day, nor the day after
        self.assertTrue(returns.loc[["2019-03-19", "2019-03-20"]].isna().all())
        self.assertAlmostEqual(returns.loc["2019-03-21"], 42 / 41 - 1)


class Opens(Folder):
    def test_the_adjusted_open_and_the_volume_are_kept_when_asked(self):
        bars = [dict(bar("2016-12-05", 150.0), o=149.0, v=1200), dict(bar("2016-12-06", 153.0), o=151.5, v=900)]
        path = self.save("BA_asof-2016-12-06_20160104T0000Z_20161208T0000Z_p01.json", page("BA", bars))
        got = alpaca.daily_prices([path], full=True)
        self.assertEqual(list(got.columns), ["date", "symbol", "adj_open", "adj_close", "volume"])
        self.assertEqual(got["adj_open"].tolist(), [149.0, 151.5])
        self.assertEqual(got["volume"].tolist(), [1200, 900])
        self.assertEqual(list(alpaca.daily_prices([path]).columns), ["date", "symbol", "adj_close"])


class Requests(unittest.TestCase):
    def test_a_plain_list_of_symbols_spy_first(self):
        self.assertEqual(alpaca.symbol_requests({"MSFT": "2026-12-18", "AABA": "2017-06-16", "SPY": "2020-01-02"}, "2026-12-18"),
                         [("SPY", "2026-12-18"), ("AABA", "2017-06-16"), ("MSFT", "2026-12-18")])

    def test_spy_first_then_each_ticker_as_of_its_first_calls_new_york_day(self):
        calls = pd.DataFrame({"ticker": ["BA", "LMT", "BA", "FOXA"],
                              "time_utc": pd.to_datetime(["2016-12-06 13:52", "2016-12-13 03:00", "2016-11-20 12:00",
                                                          "2018-01-02 15:00"], utc=True)})
        with mock.patch.object(alpaca, "COMPANY_CHANGES", ()):
            self.assertEqual(alpaca.requests_for([calls], "2026-12-18"),
                             [("SPY", "2026-12-18"), ("BA", "2016-11-20"), ("FOXA", "2018-01-02"), ("LMT", "2016-12-12")])
        change = alpaca.CompanyChange("FOXA", "2019-03-19", "2017-01-03", "2019-06-03", "made up")
        with mock.patch.object(alpaca, "COMPANY_CHANGES", (change,)):
            got = alpaca.requests_for([calls.iloc[:2], calls.iloc[2:]], "2026-12-18")
        self.assertEqual(got, [("SPY", "2026-12-18"), ("BA", "2016-11-20"), ("FOXA", "2017-01-03"),
                               ("FOXA", "2019-06-03"), ("LMT", "2016-12-12")])


class DownloadDaily(Folder):
    def test_pages_are_followed_saved_apart_and_read_with_no_second_request(self):
        first = page("BA", [bar("2016-12-05", 150.0)], token="abc")
        second = page("BA", [bar("2016-12-06", 153.0)])
        waits = []
        with mock.patch("stockwatch.download.urlopen", side_effect=[answer(first), answer(second)]) as urlopen:
            paths = alpaca.download_daily([("BA", "2016-12-06")], "2016-12-07", self.folder, SECRET_HEADERS,
                                          sleep=waits.append)
        self.assertEqual([p.name for p in paths], ["BA_asof-2016-12-06_20160104T0000Z_20161208T0000Z_p01.json",
                                                   "BA_asof-2016-12-06_20160104T0000Z_20161208T0000Z_p02.json"])
        self.assertEqual(waits, [alpaca.PAUSE, alpaca.PAUSE])
        requests = [call.args[0] for call in urlopen.call_args_list]
        query = parse_qs(urlparse(requests[0].full_url).query)
        self.assertEqual({k: v[0] for k, v in query.items()}, {
            "symbols": "BA", "timeframe": "1Day", "start": "2016-01-04T00:00:00Z", "end": "2016-12-08T00:00:00Z",
            "limit": "10000", "adjustment": "all", "feed": "sip", "asof": "2016-12-06"})
        self.assertEqual(parse_qs(urlparse(requests[1].full_url).query)["page_token"], ["abc"])
        self.assertTrue(requests[0].full_url.startswith(alpaca.BARS_URL + "?"))
        self.assertEqual(requests[0].get_header("Apca-api-key-id"), "test-key-id")
        self.assertEqual(alpaca.daily_prices(paths)["date"].tolist(), ["2016-12-05", "2016-12-06"])
        before = {p.name: p.read_bytes() for p in self.folder.iterdir()}
        with mock.patch("stockwatch.download.urlopen", side_effect=AssertionError("network used")):
            again = alpaca.download_daily([("BA", "2016-12-06")], "2016-12-07", self.folder, SECRET_HEADERS)
        self.assertEqual(again, paths)
        self.assertEqual({p.name: p.read_bytes() for p in self.folder.iterdir()}, before)

    def test_spy_is_downloaded_and_checked_before_any_other_symbol(self):
        spy = page("SPY", [bar("2016-01-04", 200.0), bar("2016-12-07", 201.0)])
        ba = page("BA", [bar("2016-12-07", 150.0)])
        with mock.patch("stockwatch.download.urlopen", side_effect=[answer(spy), answer(ba)]):
            paths = alpaca.download_checked([("SPY", "2016-12-07"), ("BA", "2016-12-06")], "2016-12-07",
                                            self.folder, SECRET_HEADERS, sleep=lambda s: None)
        self.assertEqual([p.name[:3] for p in paths], ["SPY", "BA_"])
        # a D that is not SPY's last day (a holiday, a typo) stops before anything else is saved for good
        other = self.folder / "other"
        with mock.patch("stockwatch.download.urlopen", side_effect=[answer(spy)]) as urlopen:
            with self.assertRaisesRegex(ValueError, "SPY"):
                alpaca.download_checked([("SPY", "2016-12-08"), ("BA", "2016-12-06")], "2016-12-08",
                                        other, SECRET_HEADERS, sleep=lambda s: None)
        self.assertEqual(urlopen.call_count, 1)
        self.assertEqual([p.name[:3] for p in other.iterdir() if p.name != "SHA256SUMS"], ["SPY"])

    def test_an_answer_without_bars_is_not_kept(self):
        with mock.patch("stockwatch.download.urlopen", side_effect=[answer(b'{"message": "x"}')]):
            with self.assertRaises(ValueError):
                alpaca.download_daily([("BA", "2016-12-06")], "2016-12-07", self.folder, SECRET_HEADERS)
        self.assertEqual(list(self.folder.iterdir()), [])

    def test_an_error_never_shows_a_key(self):
        with mock.patch("stockwatch.download.urlopen", side_effect=[http_error(401)]):
            with self.assertRaises(RuntimeError) as caught:
                alpaca.download_daily([("BA", "2016-12-06")], "2016-12-07", self.folder, SECRET_HEADERS)
        self.assertNotIn("test-key-id", str(caught.exception))
        self.assertNotIn("test-secret", str(caught.exception))


class CheckMarket(unittest.TestCase):
    def prices(self, first, last):
        return pd.DataFrame({"date": [first, last], "symbol": ["SPY", "SPY"], "adj_close": [1.0, 1.0]})

    def test_spy_must_run_from_the_first_day_to_the_last(self):
        alpaca.check_market(self.prices("2016-01-04", "2026-12-18"), "2026-12-18")
        for first, last in (("2016-01-05", "2026-12-18"), ("2016-01-04", "2026-12-17")):
            with self.subTest(first=first, last=last), self.assertRaisesRegex(ValueError, "SPY"):
                alpaca.check_market(self.prices(first, last), "2026-12-18")
        with self.assertRaisesRegex(ValueError, "SPY"):
            alpaca.check_market(self.prices("2016-01-04", "2026-12-18").assign(symbol="BA"), "2026-12-18")


class Missing(unittest.TestCase):
    def test_one_call_for_each_reason(self):
        calendar = pd.bdate_range("2017-01-02", periods=400)
        rows = [("SPY", day) for day in calendar]
        spans = {"B": range(200, 400), "C": range(0, 101), "D": [p for p in range(400) if p != 249],
                 "E": range(100, 400), "F": [p for p in range(400) if p != 180], "G": range(400),
                 "H": range(0, 313), "I": [p for p in range(400) if p != 109]}
        for symbol, positions in spans.items():
            rows += [(symbol, calendar[p]) for p in positions]
        prices = pd.DataFrame(rows, columns=["symbol", "date"]).assign(adj_close=1.0)
        prices["date"] = prices["date"].dt.strftime("%Y-%m-%d")
        at = lambda p: calendar[p] + pd.Timedelta(hours=15)     # 10:00 or 11:00 New York, before the close
        cases = [("ZZZ", at(250), "symbol_not_served"), ("B", at(150), "before_first_bar"),
                 ("C", at(150), "after_last_bar"), ("D", at(250), "no_bar_on_event_date"),
                 ("D", at(249), "no_bar_on_event_date"), ("E", at(200), "short_history"),
                 ("F", at(250), "gap_in_window"), ("G", at(250), "ok"), ("G", at(141), "ok"),
                 ("G", at(140), "short_history"),
                 # the 63-day measure runs from the event date to 62 days after; the history needs 141 days before
                 ("H", at(250), "ok"), ("H", at(251), "gap_in_window"), ("I", at(251), "ok"), ("I", at(250), "gap_in_window"),
                 # a window that would run past the calendar's last day cannot be measured whole
                 ("G", at(337), "ok"), ("G", at(338), "gap_in_window"), ("G", at(399), "gap_in_window"),
                 ("G", calendar[0] - pd.Timedelta(days=3), "before_first_bar"),
                 ("G", calendar[-1] + pd.Timedelta(days=3), "after_last_bar")]
        calls = pd.DataFrame({"source": "trump_truth", "source_id": [str(i) for i in range(len(cases))],
                              "ticker": [c[0] for c in cases],
                              "time_utc": pd.DatetimeIndex([c[1] for c in cases]).tz_localize("UTC")})
        got = alpaca.missing(calls, prices)
        self.assertEqual(list(got.columns), ["source", "source_id", "ticker", "time_utc", "event_date", "reason",
                                             "first_bar", "last_bar"])
        self.assertEqual(got["reason"].tolist(), [c[2] for c in cases])
        self.assertEqual(got["event_date"][7], calendar[250])
        self.assertTrue(pd.isna(got["event_date"].iloc[-1]))
        self.assertTrue(pd.isna(got["first_bar"][0]))
        self.assertEqual((got["first_bar"][1], got["last_bar"][2]), (calendar[200], calendar[100]))


class Overlap(unittest.TestCase):
    def test_share_of_days_within_a_thousandth_and_no_market_symbol(self):
        days = pd.DatetimeIndex(["2016-01-04", "2016-01-05", "2016-01-06", "2016-01-07", "2016-01-08", "2020-07-01"])
        new = pd.DataFrame({"SPY": 0.0, "^sp500": 0.0, "BA": [None, 0.010, 0.020, 0.030, 0.040, 0.5],
                            "NEW": 0.0}, index=days)
        old = pd.DataFrame({"SPY": 1.0, "^sp500": 1.0, "BA": [0.9, 0.0105, 0.0209, 0.0320, 0.0400, 0.0],
                            "OLD": 0.0}, index=days)
        got = alpaca.overlap(new, old)
        self.assertEqual(got.to_dict("records"), [{"symbol": "BA", "n_days": 4, "n_agree": 3, "share": 0.75}])


if __name__ == "__main__":
    unittest.main()

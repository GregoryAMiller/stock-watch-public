"""collect.py on made-up tables, posts, news and prices. No request leaves: every fetch is a fake."""
import gzip
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from urllib.parse import parse_qs, urlparse

import pandas as pd

from stockwatch import alpaca, collect, model_prices

HISTORY = pd.DataFrame({"date": pd.to_datetime(["2015-06-01", "2016-03-21", "2017-01-10"]),
                        "tickers": [frozenset({"AAA", "BBB"}), frozenset({"AAA", "CCC"}), frozenset({"AAA", "EEE"})]})
TABLE = """company,ticker,from,to,series,asof,series_from,series_to,note
AAA,AAA,2016-01-04,2016-12-30,true,2016-12-30,,,
BBB,BBB,2016-01-04,2016-03-20,true,2016-03-20,,,
CCC,CCC,2016-03-21,2016-12-30,true,2016-12-30,,,
"""


def table_of(text):
    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, encoding="utf-8") as f:
        f.write(text)
    try:
        return model_prices.load_companies(f.name)
    finally:
        Path(f.name).unlink()


class ExtendCompanies(unittest.TestCase):
    def test_open_rows_run_on_a_leaver_ends_and_a_joiner_gets_a_key(self):
        got = collect.extend_companies(table_of(TABLE), HISTORY, "2017-01-20").set_index("company")
        self.assertEqual(f"{got.at['AAA', 'to']:%Y-%m-%d}", "2017-01-20")
        self.assertEqual(got.at["AAA", "asof"], "2017-01-20")
        # CCC left on 2017-01-10: its last member day, and its series asof with it
        self.assertEqual((f"{got.at['CCC', 'to']:%Y-%m-%d}", got.at["CCC", "asof"]), ("2017-01-09", "2017-01-09"))
        self.assertEqual((f"{got.at['BBB', 'to']:%Y-%m-%d}", got.at["BBB", "asof"]), ("2016-03-20", "2016-03-20"))
        self.assertEqual((f"{got.at['EEE', 'from']:%Y-%m-%d}", f"{got.at['EEE', 'to']:%Y-%m-%d}", got.at["EEE", "asof"]),
                         ("2017-01-10", "2017-01-20", "2017-01-20"))
        self.assertTrue(got.at["EEE", "series"])

    def test_the_table_s_own_last_day_leaves_it_as_it_is(self):
        table = table_of(TABLE)
        pd.testing.assert_frame_equal(collect.extend_companies(table, HISTORY, "2016-12-30"), table)

    def test_a_day_before_the_table_ends_or_a_ticker_back_in_raises(self):
        with self.assertRaisesRegex(ValueError, "before the company table"):
            collect.extend_companies(table_of(TABLE), HISTORY, "2016-12-29")
        back = pd.concat([HISTORY, pd.DataFrame({"date": pd.to_datetime(["2017-01-12"]),
                                                 "tickers": [frozenset({"AAA", "EEE", "BBB"})]})], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "BBB joins on 2017-01-12 and is already"):
            collect.extend_companies(table_of(TABLE), back, "2017-01-20")


# --- a fake Alpaca serving windows of one made-up series per symbol ---

def ny_midnight(day):
    return pd.Timestamp(day).tz_localize("America/New_York").tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")


class FakeAlpaca:
    """Answers bars requests from ``self.series``: symbol -> {day: (open, close, volume)}."""

    def __init__(self, series):
        self.series, self.requests = series, []

    def fetch(self, url, dest, headers, check, **kwargs):
        if dest.exists():
            return dest.read_bytes()
        query = {key: values[0] for key, values in parse_qs(urlparse(url).query).items()}
        self.requests.append(query)
        start, end = query["start"][:10], query["end"][:10]
        bars = {}
        for symbol in query["symbols"].split(","):
            rows = [{"t": ny_midnight(day), "o": o, "c": c, "v": v}
                    for day, (o, c, v) in sorted(self.series.get(symbol, {}).items()) if start <= day < end]
            if rows:
                bars[symbol] = rows
        body = json.dumps({"bars": bars, "next_page_token": None}).encode("utf-8")
        check(body)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(body)
        return body


DAYS = [f"{d:%Y-%m-%d}" for d in pd.bdate_range("2016-01-04", "2017-02-28")]


def series(scale=1.0, until=None, cut_after=None):
    out = {}
    for i, day in enumerate(DAYS):
        if cut_after and day > cut_after:
            break
        factor = scale if until and day < until else 1.0
        out[day] = (round((10 + i % 7) * factor, 4), round((11 + i % 5) * factor, 4), 1000 + i)
    return out


def expected(fake, table, last_day, folder):
    """model_prices' file for ``last_day`` from fresh full downloads."""
    requests = [(alpaca.MARKET, last_day)] + model_prices.series_requests(table)
    with mock.patch("stockwatch.alpaca.fetch", fake.fetch):
        paths = alpaca.download_daily(requests, last_day, folder, {}, sleep=lambda s: None)
    market = alpaca.daily_prices(paths[:1], full=True)
    prices = pd.concat([model_prices.build(table, paths[1:]),
                        market.assign(company="SPY", ticker="SPY")[model_prices.OUT_COLUMNS]], ignore_index=True)
    return prices.sort_values(["date", "company"])


class CollectPrices(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.full, self.recent, self.fresh = root / "full", root / "recent", root / "fresh"
        self.fake = FakeAlpaca({"SPY": series(), "AAA": series(), "CCC": series(), "BBB": series(cut_after="2016-12-20"),
                                "EEE": series()})
        self.table = table_of(TABLE)
        # the full downloads made for the table's last day, as model_prices makes them
        with mock.patch("stockwatch.alpaca.fetch", self.fake.fetch):
            alpaca.download_daily([("SPY", "2016-12-30")] + model_prices.series_requests(self.table), "2016-12-30",
                                  self.full, {}, sleep=lambda s: None)
        self.fake.requests.clear()

    def tearDown(self):
        self.tmp.cleanup()

    def collect(self, last_day):
        table = collect.extend_companies(self.table, HISTORY, last_day)
        with mock.patch("stockwatch.alpaca.fetch", self.fake.fetch), mock.patch("stockwatch.collect.fetch", self.fake.fetch):
            prices, counts = collect.collect_prices(table, "2016-12-30", last_day, self.full, self.recent, {},
                                                    sleep=lambda s: None)
        return table, prices, counts

    def test_joined_windows_give_the_file_a_full_download_gives(self):
        for day in ("2017-01-05", "2017-01-06", "2017-01-12"):
            with self.subTest(day):
                table, got, counts = self.collect(day)
                # EEE joins on 2017-01-10 with no full download yet: its series is fetched whole, once
                self.assertEqual(counts["full_requests"], 1 if day == "2017-01-12" else 0)
                want = expected(self.fake, table, day, self.fresh / day)
                pd.testing.assert_frame_equal(got.reset_index(drop=True), want.reset_index(drop=True))
                self.assertEqual(got.to_csv(index=False), want.to_csv(index=False))
                self.assertEqual(sorted(set(got["company"])), sorted(["AAA", "BBB", "CCC", "SPY"] + (["EEE"] if day >= "2017-01-10" else [])))

    def test_a_dividend_that_moves_the_past_brings_a_new_full_download(self):
        self.collect("2017-01-05")
        self.fake.series["AAA"] = series(scale=0.99, until="2017-01-06")
        table, got, counts = self.collect("2017-01-06")
        self.assertEqual(counts["full_requests"], 1)
        want = expected(self.fake, table, "2017-01-06", self.fresh)
        self.assertEqual(got.to_csv(index=False), want.to_csv(index=False))

    def test_a_day_with_no_trading_writes_nothing_after_its_market_window(self):
        table = collect.extend_companies(self.table, HISTORY, "2017-01-07")
        with mock.patch("stockwatch.alpaca.fetch", self.fake.fetch), mock.patch("stockwatch.collect.fetch", self.fake.fetch):
            prices, counts = collect.collect_prices(table, "2016-12-30", "2017-01-07", self.full, self.recent, {},
                                                    sleep=lambda s: None)
        self.assertIsNone(prices)
        self.assertEqual(counts, {"recent_requests": 1, "full_requests": 0})
        self.assertEqual([q["symbols"] for q in self.fake.requests], ["SPY"])
        # the answer without D's bar is not kept, so a later run asks again
        self.assertEqual(list(self.recent.glob("*_p??.json")), [])

    def test_a_weekday_answer_missing_d_s_bar_is_asked_again_later(self):
        self.fake.series["SPY"] = series(cut_after="2017-01-04")
        _, prices, _ = self.collect("2017-01-05")
        self.assertIsNone(prices)
        self.fake.series["SPY"] = series()
        table, prices, counts = self.collect("2017-01-05")
        self.assertEqual(prices.to_csv(index=False), expected(self.fake, table, "2017-01-05", self.fresh).to_csv(index=False))

    def test_a_second_run_on_a_day_makes_no_request(self):
        self.collect("2017-01-05")
        before = len(self.fake.requests)
        _, again, counts = self.collect("2017-01-05")
        self.assertEqual(len(self.fake.requests), before)
        self.assertEqual(counts["full_requests"], 0)


def write_full(folder, symbol, asof, end, bars):
    path = folder / f"{symbol}_asof-{asof}_20160104T0000Z_{end.replace('-', '')}T0000Z_p01.json"
    path.write_text(json.dumps({"bars": {symbol: [{"t": ny_midnight(d), "o": o, "c": c, "v": v} for d, (o, c, v) in bars.items()]},
                                "next_page_token": None}))


def write_recent(folder, asof, start, end, symbols, bars):
    tag = hashlib.sha256(",".join(symbols).encode("utf-8")).hexdigest()[:8]
    request = f"recent_asof-{asof}_{tag}_{start.replace('-', '')}T0000Z_{end.replace('-', '')}T0000Z"
    (folder / f"{request}_symbols.json").write_text(json.dumps(symbols))
    (folder / f"{request}_p01.json").write_text(json.dumps({"bars": {
        s: [{"t": ny_midnight(d), "o": o, "c": c, "v": v} for d, (o, c, v) in rows.items()] for s, rows in bars.items()},
        "next_page_token": None}))
    return request


def bars(days, close=11.0, volume=100):
    return {d: (10.0, close, volume) for d in days}


class Stitch(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)
        write_full(self.folder, "AAA", "2026-12-18", "2026-12-08", bars(["2026-12-03", "2026-12-04", "2026-12-07"]))

    def tearDown(self):
        self.tmp.cleanup()

    def stitch(self, last_day="2026-12-10", asofs=("2026-12-18", "2026-12-31")):
        return collect.stitch(collect.full_sets(self.folder), collect.recent_sets(self.folder, "2026-01-01"), "AAA",
                              asofs, last_day)

    def test_agreeing_files_join_and_the_newest_bar_stands(self):
        write_recent(self.folder, "2026-12-18", "2026-12-04", "2026-12-11", ["AAA"],
                     {"AAA": {**bars(["2026-12-04", "2026-12-07"]), **bars(["2026-12-08", "2026-12-10"], volume=7)}})
        write_recent(self.folder, "2026-12-18", "2026-12-07", "2026-12-11", ["AAA"],
                     {"AAA": {**bars(["2026-12-07", "2026-12-08"]), **bars(["2026-12-10"], volume=9)}})
        got = self.stitch()
        self.assertEqual(got["date"].tolist(), ["2026-12-03", "2026-12-04", "2026-12-07", "2026-12-08", "2026-12-10"])
        self.assertEqual(got["volume"].tolist(), [100, 100, 100, 100, 9])

    def test_files_that_disagree_or_leave_a_gap_do_not_join(self):
        cases = {"close differs": {"AAA": bars(["2026-12-04", "2026-12-07", "2026-12-08"], close=10.9)},
                 "a bar the base lacks": {"AAA": bars(["2026-12-04", "2026-12-05", "2026-12-07", "2026-12-08"])},
                 "a bar the base has, missing": {"AAA": bars(["2026-12-04", "2026-12-08"])}}
        for name, answer in cases.items():
            with self.subTest(name):
                request = write_recent(self.folder, "2026-12-18", "2026-12-04", "2026-12-11", ["AAA"], answer)
                self.assertIsNone(self.stitch())
                for path in self.folder.glob(f"{request}*"):
                    path.unlink()
        write_recent(self.folder, "2026-12-18", "2026-12-09", "2026-12-11", ["AAA"], {"AAA": bars(["2026-12-09"])})
        self.assertIsNone(self.stitch())       # 2026-12-08 is in no file

    def test_windows_that_stop_before_the_day_do_not_join(self):
        write_recent(self.folder, "2026-12-18", "2026-12-04", "2026-12-10", ["AAA"], {"AAA": bars(["2026-12-04", "2026-12-07"])})
        self.assertIsNone(self.stitch(last_day="2026-12-10"))       # 2026-12-10 is in no file
        self.assertEqual(len(self.stitch(last_day="2026-12-09")), 3)

    def test_a_window_that_did_not_ask_for_the_symbol_is_not_read_as_no_bars(self):
        write_recent(self.folder, "2026-12-18", "2026-12-04", "2026-12-11", ["AAA"], {"AAA": bars(["2026-12-04", "2026-12-07"])})
        write_recent(self.folder, "2026-12-18", "2026-12-01", "2026-12-11", ["SPY"], {"SPY": bars(["2026-12-03"])})
        self.assertEqual(len(self.stitch()), 3)

    def test_only_files_up_to_the_day_and_of_the_asofs_given_count(self):
        write_recent(self.folder, "2026-12-18", "2026-12-04", "2026-12-11", ["AAA"], {"AAA": bars(["2026-12-04", "2026-12-07"])})
        write_recent(self.folder, "2026-12-18", "2026-12-04", "2026-12-15", ["AAA"], {"AAA": bars(["2026-12-04", "2026-12-14"], close=9.0)})
        self.assertEqual(self.stitch()["date"].max(), "2026-12-07")
        self.assertIsNone(self.stitch(asofs=("2026-12-01", "2026-12-17")))     # no full download of that asof
        # a newer full download of another asof (another company may have had the symbol) is not this series'
        write_full(self.folder, "AAA", "2026-11-01", "2026-12-11", bars(["2026-12-03"]))
        self.assertEqual(len(self.stitch()), 3)
        write_full(self.folder, "AAA", "2026-12-18", "2026-12-31", bars(["2026-12-03"]))
        self.assertEqual(len(self.stitch()), 3)                                 # a later full download is not D's

    def test_a_full_download_past_its_chain_limit_is_made_again(self):
        write_recent(self.folder, "2026-12-18", "2026-12-04", "2027-06-01", ["AAA"], {"AAA": bars(["2026-12-04", "2026-12-07"])})
        self.assertIsNone(self.stitch(last_day="2027-05-31", asofs=("2026-12-18", "2027-05-31")))

    def test_a_symbol_list_that_does_not_match_its_name_raises(self):
        request = write_recent(self.folder, "2026-12-18", "2026-12-04", "2026-12-11", ["AAA"], {"AAA": {}})
        (self.folder / f"{request}_symbols.json").write_text(json.dumps(["AAA", "BBB"]))
        with self.assertRaisesRegex(ValueError, "hash"):
            collect.recent_sets(self.folder, "2026-01-01")
        (self.folder / f"{request}_symbols.json").write_text(json.dumps(["AAA"]))
        (self.folder / f"{request}_p01.json").write_text(json.dumps({"bars": {"BBB": [{"t": ny_midnight("2026-12-04"), "o": 1, "c": 1, "v": 1}]}, "next_page_token": None}))
        with self.assertRaisesRegex(ValueError, "did not ask for"):
            collect.recent_sets(self.folder, "2026-01-01")


class GzipCsv(unittest.TestCase):
    def test_same_table_same_bytes_and_never_over_a_file(self):
        prices = pd.DataFrame({"date": ["2026-12-18"], "company": ["AAA"], "ticker": ["AAA"], "adj_open": [1.5],
                               "adj_close": [2.25], "volume": [10]})
        with tempfile.TemporaryDirectory() as folder:
            a, b = Path(folder) / "a.csv.gz", Path(folder) / "b.csv.gz"
            collect.write_gzip_csv(prices, a)
            collect.write_gzip_csv(prices, b)
            self.assertEqual(a.read_bytes(), b.read_bytes())
            self.assertEqual(a.read_bytes()[4:8], bytes(4))        # the header's time field holds no time
            self.assertEqual(gzip.decompress(a.read_bytes()).decode("utf-8"), prices.to_csv(index=False, lineterminator="\n"))
            with self.assertRaises(OSError):
                collect.write_gzip_csv(prices, a)
            self.assertEqual(sorted(p.name for p in Path(folder).iterdir()), ["a.csv.gz", "b.csv.gz"])


def post(i, content="words", favourites=0):
    return {"id": str(i), "created_at": "2026-12-01T00:00:00.000Z", "content": content, "url": f"u{i}", "media": [],
            "replies_count": 0, "reblogs_count": 0, "favourites_count": favourites}


class Truth(unittest.TestCase):
    def test_a_full_copy_each_month_and_only_changes_between(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            answer = [post(1), post(2), post(3)]
            getter = lambda url, headers: json.dumps(answer).encode("utf-8")
            got = collect.collect_truth(folder, pd.Timestamp("2026-12-21T11:00Z"), getter=getter)
            self.assertEqual(got["truth_full"], 1)
            self.assertTrue((folder / "truth_archive_2026-12-21.json").exists())
            # a like count moving is no change; new words, a new post and a deleted one are
            answer = [post(1, favourites=50), post(2, content="edited"), post(4)]
            got = collect.collect_truth(folder, pd.Timestamp("2026-12-22T11:00Z"), getter=getter)
            self.assertEqual((got["truth_full"], got["truth_new_or_changed"], got["truth_gone"]), (0, 2, 1))
            change = json.loads((folder / "truth_changes_20261222T110000Z.json").read_bytes())
            self.assertEqual([p["id"] for p in change["posts"]], ["2", "4"])
            self.assertEqual((change["gone"], change["fetched_utc"]), (["3"], "2026-12-22T11:00:00Z"))
            self.assertNotIn("favourites_count", change["posts"][0])
            # the same answer again saves nothing
            got = collect.collect_truth(folder, pd.Timestamp("2026-12-23T11:00Z"), getter=getter)
            self.assertEqual((got["truth_new_or_changed"], got["truth_gone"]), (0, 0))
            self.assertEqual(len(list(folder.glob("truth_changes_*.json"))), 1)
            state, day = collect.truth_state(folder)
            self.assertEqual((sorted(state), state["2"]["content"], day), (["1", "2", "4"], "edited", "2026-12-21"))
            # a new month: a full copy again
            got = collect.collect_truth(folder, pd.Timestamp("2027-01-04T11:00Z"), getter=getter)
            self.assertEqual(got["truth_full"], 1)

    def test_a_change_file_from_the_full_copy_s_own_day_is_left_out(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            (folder / "truth_archive_2026-12-21.json").write_text(json.dumps([post(1, content="newer")]))
            # saved earlier that day than a full copy taken by hand: applying it would bring back old words
            (folder / "truth_changes_20261221T080000Z.json").write_text(json.dumps(
                {"fetched_utc": "2026-12-21T08:00:00Z", "posts": [collect._kept(post(1, content="older"))], "gone": []}))
            (folder / "truth_changes_20261222T080000Z.json").write_text(json.dumps(
                {"fetched_utc": "2026-12-22T08:00:00Z", "posts": [collect._kept(post(2))], "gone": []}))
            state, day = collect.truth_state(folder)
            self.assertEqual((state["1"]["content"], sorted(state), day), ("newer", ["1", "2"], "2026-12-21"))

    def test_an_answer_that_is_not_the_archive_raises_and_saves_nothing(self):
        with tempfile.TemporaryDirectory() as folder:
            for body in (b"{}", b"[]", json.dumps([{"id": "1"}]).encode("utf-8")):
                with self.subTest(body), self.assertRaises(ValueError):
                    collect.collect_truth(Path(folder), pd.Timestamp("2026-12-21T11:00Z"), getter=lambda u, h: body)
            self.assertEqual(list(Path(folder).iterdir()), [])


def news_page(*items):
    return {"news": [{"id": i, "headline": f"h{i}", "summary": "", "author": "", "created_at": "2026-12-21T10:00:00Z",
                      "updated_at": "2026-12-21T10:00:00Z", "url": None, "symbols": ["AAA", "ZZZ"], "source": "s"}
                     for i in items], "next_page_token": None}


class LiveNews(unittest.TestCase):
    def test_first_seen_is_the_first_run_that_returned_it_and_held_items_are_left_out(self):
        with tempfile.TemporaryDirectory() as root:
            held, live = Path(root) / "held", Path(root) / "live"
            held.mkdir()
            live.mkdir()
            (held / "news_abc_end-20261219_p001.json").write_text(json.dumps(news_page(1)))
            (live / "news_live_aaaa_20261222T110000Z_p001.json").write_text(json.dumps(news_page(1, 2)))
            (live / "news_live_bbbb_20261221T110000Z_p001.json").write_text(json.dumps(news_page(2)))
            (live / "news_live_aaaa_20261223T110000Z_p001.json").write_text(json.dumps(news_page(2, 3)))
            got = collect.live_items(live, held, {"AAA"})
            self.assertEqual(got["item_id"].tolist(), ["2", "3"])
            self.assertEqual(got["symbol"].tolist(), ["AAA", "AAA"])
            self.assertEqual(got["first_seen_utc"].dt.strftime("%Y-%m-%dT%H:%MZ").tolist(),
                             ["2026-12-21T11:00Z", "2026-12-23T11:00Z"])


class LiveNewsWindows(unittest.TestCase):
    def test_a_run_asks_from_where_each_symbol_s_news_was_last_fetched_whole(self):
        def run(live, tag, stamp, symbols, token=None):
            (live / f"news_live_{tag}_{stamp}_symbols.json").write_text(json.dumps(symbols))
            (live / f"news_live_{tag}_{stamp}_p001.json").write_text(json.dumps({"news": [], "next_page_token": token}))

        with tempfile.TemporaryDirectory() as root:
            held, live = Path(root) / "held", Path(root) / "live"
            held.mkdir()
            live.mkdir()
            start = lambda: collect.news_start(["AAA", "BBB"], "2026-12-21", live, held)
            self.assertEqual(start(), pd.Timestamp("2026-12-18", tz="UTC"))
            (held / "news_abc_end-20261210_p001.json").write_text(json.dumps(news_page()))
            self.assertEqual(start(), pd.Timestamp("2026-12-10", tz="UTC"))       # no live run yet
            run(live, "aaaa", "20261219T110000Z", ["AAA"])
            run(live, "bbbb", "20261219T110000Z", ["BBB"], token="more")           # stopped before its last page
            self.assertEqual(start(), pd.Timestamp("2026-12-10", tz="UTC"))
            (live / "news_live_bbbb_20261219T110000Z_p002.json").write_text(json.dumps({"news": [], "next_page_token": None}))
            self.assertEqual(start(), pd.Timestamp("2026-12-16T11:00Z"))           # 12-19 less NEWS_DAYS
            run(live, "aaaa", "20261220T110000Z", ["AAA", "BBB"])
            self.assertEqual(start(), pd.Timestamp("2026-12-17T11:00Z"))
            self.assertEqual(len(collect.live_items(live, held, {"AAA"})), 0)    # symbol lists are not pages

    def test_each_request_saves_its_symbols_then_every_page(self):
        answers = [{"news": [], "next_page_token": "t"}, {"news": [], "next_page_token": None}]

        def fake(url, dest, headers, check, **kwargs):
            body = json.dumps(answers.pop(0)).encode("utf-8")
            dest.write_bytes(body)
            return body

        with tempfile.TemporaryDirectory() as folder, mock.patch("stockwatch.collect.fetch", side_effect=fake) as fetch:
            folder = Path(folder)
            count = collect.download_news_live(["AAA", "BBB"], pd.Timestamp("2026-12-18", tz="UTC"), folder, {},
                                               pd.Timestamp("2026-12-22T11:00Z"), sleep=lambda s: None)
            tag = hashlib.sha256(b"AAA,BBB").hexdigest()[:8]
            self.assertEqual(count, 2)
            self.assertEqual(json.loads((folder / f"news_live_{tag}_20261222T110000Z_symbols.json").read_bytes()), ["AAA", "BBB"])
            self.assertIn("page_token=t", fetch.call_args.args[0])
            self.assertIn("start=2026-12-18T00%3A00%3A00Z", fetch.call_args.args[0])
            self.assertIn("end=2026-12-22T11%3A00%3A00Z", fetch.call_args.args[0])

    def test_a_symbol_added_later_is_first_seen_when_it_appears(self):
        with tempfile.TemporaryDirectory() as root:
            held, live = Path(root) / "held", Path(root) / "live"
            held.mkdir()
            live.mkdir()
            one, two = news_page(5), news_page(5)
            one["news"][0]["symbols"] = ["AAA"]
            two["news"][0]["symbols"] = ["AAA", "BBB"]
            two["news"][0]["headline"] = "edited"
            (live / "news_live_aaaa_20261221T110000Z_p001.json").write_text(json.dumps(one))
            (live / "news_live_aaaa_20261222T110000Z_p001.json").write_text(json.dumps(two))
            got = collect.live_items(live, held, {"AAA", "BBB"}).set_index("symbol")
            self.assertEqual(f"{got.at['AAA', 'first_seen_utc']:%d}", "21")
            self.assertEqual((f"{got.at['BBB', 'first_seen_utc']:%d}", got.at["BBB", "text"]), ("22", "edited"))

    def test_a_backfill_made_after_the_live_runs_began_takes_nothing_from_them(self):
        with tempfile.TemporaryDirectory() as root:
            held, live = Path(root) / "held", Path(root) / "live"
            held.mkdir()
            live.mkdir()
            (live / "news_live_aaaa_20261222T110000Z_p001.json").write_text(json.dumps(news_page(7)))
            (held / "news_abc_end-20270101_p001.json").write_text(json.dumps(news_page(7)))
            self.assertEqual(collect.live_items(live, held, {"AAA"})["item_id"].tolist(), ["7"])
            (held / "news_abc_end-20261219_p001.json").write_text(json.dumps(news_page(7)))
            self.assertEqual(len(collect.live_items(live, held, {"AAA"})), 0)


class Submissions(unittest.TestCase):
    def test_only_ciks_whose_file_may_lack_an_8k_are_fetched_again(self):
        t = lambda s: pd.Timestamp(s, tz="UTC")
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            for name in ("CIK0000000001_2026-12-19.json", "CIK0000000002_2026-12-19.json", "CIK0000000003_2026-12-23.json"):
                (folder / name).write_text("{}")
            entries = pd.DataFrame({"cik": ["0000000002", "0000000003"], "accession": ["a", "b"], "form": ["8-K", "8-K"],
                                    "accepted_utc": [t("2026-12-21T15:00Z"), t("2026-12-21T15:00Z")]})
            feed = (entries, [(t("2026-12-18T14:00Z"), t("2026-12-22T11:00Z"))])
            with mock.patch("stockwatch.sec.download_submissions") as download:
                count = collect.refresh_submissions(["0000000001", "0000000002", "0000000003", "0000000004"],
                                                    "2026-12-21", folder, feed, {})
            # 2 filed; 4 has no file; 3's file is from after the day; 1's file is shown complete by the feed
            self.assertEqual(download.call_args.args[0], ["0000000002", "0000000004"])
            self.assertEqual(count, 2)
            # the feed must reach back to the oldest such file's New York day, or as far as saved runs join from there
            # Friday 12-18 17:30 New York: an 8-K after it may not have been listed when the 12-19 file was saved
            self.assertEqual(collect.feed_until(["0000000001", "0000000003"], "2026-12-21", folder, []), t("2026-12-18T22:30Z"))
            self.assertEqual(collect.feed_until(["0000000001"], "2026-12-21", folder, feed[1]), t("2026-12-22T11:00Z"))


class Main(unittest.TestCase):
    def test_a_full_data_folder_refuses_and_logs_one_line(self):
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "collect.log"
            with mock.patch.object(collect, "LOG_PATH", log), mock.patch.object(collect, "DATA_DIR", Path(folder)), \
                    mock.patch.object(collect, "data_size", return_value=collect.CAP - collect.HEADROOM), \
                    mock.patch.object(collect, "run", side_effect=AssertionError("ran")) as run, \
                    mock.patch("builtins.print"):
                with self.assertRaisesRegex(ValueError, "cap: nothing written"):
                    collect.main(["2026-12-18"])
                with self.assertRaisesRegex(ValueError, "before today"):
                    collect.main([f"{pd.Timestamp.now(tz='America/New_York'):%Y-%m-%d}"])
            run.assert_not_called()
            lines = log.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 2)
            self.assertIn("D=2026-12-18 status=failed error=ValueError:", lines[0])
            self.assertIn("data_bytes_added=0", lines[0])


if __name__ == "__main__":
    unittest.main()

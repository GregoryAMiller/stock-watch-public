import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from urllib.parse import parse_qs, urlsplit

import pandas as pd

from stockwatch import alpaca_news, sp500
from stockwatch.alpaca_news import batches, download_news, main, news_items
from stockwatch.items import COLUMNS, read_items, validate


def article(item_id, created, symbols, headline="Boeing wins", summary="Details here"):
    return {"id": item_id, "headline": headline, "summary": summary, "author": "Desk", "source": "fiscal.ai",
            "created_at": created, "updated_at": created, "url": None, "symbols": symbols,
            "content": "", "images": []}


def page(articles, token):
    return json.dumps({"news": articles, "next_page_token": token}).encode("utf-8")


def stub_fetch(bodies):
    """Stands in for download.fetch: saves each body in turn, as the real one does, and keeps the URLs."""
    urls = []

    def fetch_stub(url, dest, headers, check, **kwargs):
        urls.append(url)
        fetch_stub.dests.append(dest)
        body = bodies[len(urls) - 1]
        check(body)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(body)
        return body
    fetch_stub.dests = []
    return fetch_stub, urls


class Batches(unittest.TestCase):
    def test_splits_into_groups_of_fifty_in_order(self):
        symbols = [f"S{i}" for i in range(120)]
        groups = batches(symbols)
        self.assertEqual([len(g) for g in groups], [50, 50, 20])
        self.assertEqual([s for g in groups for s in g], symbols)


class CheckNews(unittest.TestCase):
    def test_refuses_an_error_answer(self):
        with self.assertRaises(ValueError):
            alpaca_news._check_news(b'{"code": 42210000, "message": "no"}')

    def test_accepts_a_news_answer(self):
        alpaca_news._check_news(page([], None))


class Download(unittest.TestCase):
    def test_follows_next_page_token_and_keeps_the_other_parameters(self):
        bodies = [page([article(1, "2026-05-01T13:45:00Z", ["BA"])], "tok"),
                  page([article(2, "2026-05-02T09:00:00Z", ["BA"])], None)]
        fetch_stub, urls = stub_fetch(bodies)
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(alpaca_news, "fetch", fetch_stub):
            pages = download_news([["BA", "LMT"]], "2026-12-19T00:00:00Z", Path(folder), {}, sleep=lambda s: None)
        self.assertEqual(len(pages), 2)
        self.assertEqual(len(urls), 2)
        self.assertIn("symbols=BA%2CLMT", urls[0])
        self.assertIn("sort=asc", urls[0])
        self.assertIn("include_content=false", urls[0])
        self.assertIn("page_token=tok", urls[1])
        self.assertNotIn("page_token", urls[0])

    def test_failure_on_a_later_page_raises(self):
        bodies = [page([article(1, "2026-05-01T13:45:00Z", ["BA"])], "tok"), b'{"message": "rate limited"}']
        fetch_stub, _ = stub_fetch(bodies)
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(alpaca_news, "fetch", fetch_stub):
            with self.assertRaises(ValueError):
                download_news([["BA"]], "2026-12-19T00:00:00Z", Path(folder), {}, sleep=lambda s: None)


class NewsItems(unittest.TestCase):
    def items(self, articles, members):
        return news_items([page_body(articles)], members)

    def test_one_row_per_member_symbol_and_non_members_dropped(self):
        items = self.items([article(7, "2026-05-01T13:45:00Z", ["BA", "LMT", "XYZ"])], {"BA", "LMT"})
        self.assertEqual(list(items["symbol"]), ["BA", "LMT"])
        self.assertEqual(set(items["item_id"]), {"7"})

    def test_an_item_with_no_member_symbol_gives_no_row(self):
        items = self.items([article(8, "2026-05-01T13:45:00Z", ["XYZ"])], {"BA"})
        self.assertEqual(len(items), 0)
        self.assertEqual(list(items.columns), COLUMNS)

    def test_duplicate_ids_across_pages_are_kept_once(self):
        first = page_body([article(9, "2026-05-01T13:45:00Z", ["BA"], headline="First copy")])
        again = page_body([article(9, "2026-05-01T13:45:00Z", ["BA"], headline="Second copy")])
        items = news_items([first, again], {"BA"})
        self.assertEqual(len(items), 1)
        self.assertEqual(items["text"].iloc[0], "First copy\nDetails here")

    def test_times_are_utc_and_the_row_is_timed(self):
        items = self.items([article(1, "2026-05-01T13:45:00Z", ["BA"])], {"BA"})
        self.assertEqual(str(items["published_utc"].dt.tz), "UTC")
        self.assertEqual(items["published_utc"].iloc[0], pd.Timestamp("2026-05-01T13:45:00Z"))
        self.assertTrue(items["time_known"].iloc[0])

    def test_first_seen_is_missing_on_every_backfill_row(self):
        items = self.items([article(1, "2026-05-01T13:45:00Z", ["BA"]),
                            article(2, "2026-05-02T09:00:00Z", ["BA"])], {"BA"})
        self.assertTrue(items["first_seen_utc"].isna().all())
        self.assertEqual(str(items["first_seen_utc"].dtype), "datetime64[us, UTC]")

    def test_text_joins_headline_and_summary_and_skips_empty_parts(self):
        items = self.items([article(1, "2026-05-01T13:45:00Z", ["BA"]),
                            article(2, "2026-05-01T13:46:00Z", ["BA"], summary=""),
                            article(3, "2026-05-01T13:47:00Z", ["BA"], headline="", summary="Only this")],
                           {"BA"})
        self.assertEqual(list(items["text"]), ["Boeing wins\nDetails here", "Boeing wins", "Only this"])

    def test_extra_is_strict_sorted_json_with_the_four_fields(self):
        items = self.items([article(1, "2026-05-01T13:45:00Z", ["BA"])], {"BA"})
        self.assertEqual(json.loads(items["extra"].iloc[0]),
                         {"author": "Desk", "source": "fiscal.ai", "updated_at": "2026-05-01T13:45:00Z", "url": None})
        self.assertEqual(list(json.loads(items["extra"].iloc[0])), ["author", "source", "updated_at", "url"])

    def test_the_table_passes_validate_and_round_trips(self):
        items = self.items([article(1, "2026-05-01T13:45:00Z", ["BA", "LMT"]),
                            article(2, "2026-05-02T09:00:00Z", ["LMT"], headline="")], {"BA", "LMT"})
        validate(items)
        self.assertEqual(set(items["source"]), {"alpaca_news"})
        self.assertEqual(set(items["kind"]), {"headline"})
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "items.parquet"
            items.to_parquet(path, index=False)
            again = read_items(path)
        self.assertEqual(len(again), 3)
        self.assertEqual(again["text"].iloc[2], "Details here")


def page_body(articles):
    return {"news": articles, "next_page_token": None}


class Main(unittest.TestCase):
    def run_main(self, bodies, folder):
        fetch_stub, _ = stub_fetch(bodies)
        out = Path(folder) / "out" / "alpaca_news.parquet"
        history = mock.Mock()
        with mock.patch.object(alpaca_news, "RAW_DIR", Path(folder) / "raw"), \
             mock.patch.object(alpaca_news, "OUT", out), \
             mock.patch.object(alpaca_news, "fetch", fetch_stub), \
             mock.patch.object(alpaca_news, "read_key", return_value="not-a-real-key"), \
             mock.patch.object(sp500, "membership", return_value=history), \
             mock.patch.object(sp500, "ever_members", return_value=["BA", "LMT"]), \
             mock.patch("builtins.print"):
            main()
        return out

    def test_writes_the_file_when_every_page_arrives(self):
        with tempfile.TemporaryDirectory() as folder:
            out = self.run_main([page([article(1, "2026-05-01T13:45:00Z", ["BA"])], None)], folder)
            self.assertTrue(out.exists())
            self.assertEqual(len(read_items(out)), 1)

    def test_nothing_is_written_when_a_download_fails_midway(self):
        bodies = [page([article(1, "2026-05-01T13:45:00Z", ["BA"])], "tok"), b'{"message": "server error"}']
        with tempfile.TemporaryDirectory() as folder:
            fetch_stub, _ = stub_fetch(bodies)
            out = Path(folder) / "out" / "alpaca_news.parquet"
            with mock.patch.object(alpaca_news, "RAW_DIR", Path(folder) / "raw"), \
                 mock.patch.object(alpaca_news, "OUT", out), \
                 mock.patch.object(alpaca_news, "fetch", fetch_stub), \
                 mock.patch.object(alpaca_news, "read_key", return_value="not-a-real-key"), \
                 mock.patch.object(sp500, "membership", return_value=mock.Mock()), \
                 mock.patch.object(sp500, "ever_members", return_value=["BA"]):
                with self.assertRaises(ValueError):
                    main()
            self.assertFalse(out.exists())


class PageFiles(unittest.TestCase):
    def test_each_page_of_a_group_gets_its_own_file(self):
        bodies = [page([article(1, "2026-05-01T13:45:00Z", ["BA"])], "t1"),
                  page([article(2, "2026-05-02T09:00:00Z", ["BA"])], "t2"),
                  page([article(3, "2026-05-03T09:00:00Z", ["BA"])], None)]
        fetch_stub, _ = stub_fetch(bodies)
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(alpaca_news, "fetch", fetch_stub):
            download_news([["BA"]], "2026-12-19T00:00:00Z", Path(folder), {}, sleep=lambda s: None)
        names = [d.name for d in fetch_stub.dests]
        self.assertEqual(len(set(names)), 3)
        for name, number in zip(names, ["001", "002", "003"]):
            self.assertTrue(name.endswith(f"_p{number}.json"), name)

    def test_groups_get_different_names_and_a_repeat_gets_the_same_name(self):
        body = [page([article(1, "2026-05-01T13:45:00Z", ["BA"])], None)]
        names = []
        with tempfile.TemporaryDirectory() as folder:
            for group in (["BA"], ["LMT"], ["BA"]):
                fetch_stub, _ = stub_fetch(body)
                with mock.patch.object(alpaca_news, "fetch", fetch_stub):
                    download_news([group], "2026-12-19T00:00:00Z", Path(folder), {}, sleep=lambda s: None)
                names.append(fetch_stub.dests[0].name)
        self.assertNotEqual(names[0], names[1])
        self.assertEqual(names[0], names[2])


class RequestParameters(unittest.TestCase):
    def test_the_url_carries_the_window_limits_symbols_and_page_token(self):
        fetch_stub, urls = stub_fetch([page([article(1, "2026-05-01T13:45:00Z", ["BA"])], "tok"),
                                       page([], None)])
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(alpaca_news, "fetch", fetch_stub):
            download_news([["BA", "LMT"]], "2026-12-19T00:00:00Z", Path(folder), {}, sleep=lambda s: None)
        self.assertEqual(parse_qs(urlsplit(urls[0]).query), {
            "symbols": ["BA,LMT"], "start": ["2026-04-29T00:00:00Z"], "end": ["2026-12-19T00:00:00Z"],
            "limit": ["50"], "include_content": ["false"], "sort": ["asc"]})
        second = parse_qs(urlsplit(urls[1]).query)
        self.assertEqual(second["page_token"], ["tok"])
        self.assertEqual(second["start"], ["2026-04-29T00:00:00Z"])


class PageShape(unittest.TestCase):
    def test_refuses_each_body_that_is_not_a_news_page(self):
        for body in [b'{"message": "forbidden"}', b'{"news": "x", "next_page_token": null}',
                     b'{"news": []}', b'[]']:
            with self.subTest(body=body), self.assertRaises(ValueError):
                alpaca_news._check_news(body)

    def test_accepts_an_empty_news_page_with_no_further_token(self):
        alpaca_news._check_news(b'{"news": [], "next_page_token": null}')


class ExtraText(unittest.TestCase):
    def test_extra_is_the_exact_sorted_json_for_one_item(self):
        items = news_items([page_body([article(1, "2026-05-01T13:45:00Z", ["BA"])])], {"BA"})
        self.assertEqual(items["extra"].iloc[0],
                         '{"author": "Desk", "source": "fiscal.ai", "updated_at": "2026-05-01T13:45:00Z", "url": null}')


class ItemIds(unittest.TestCase):
    def test_ids_sharing_a_prefix_stay_two_rows_with_full_text_ids(self):
        items = news_items([page_body([article(1234567890123, "2026-05-01T13:45:00Z", ["BA"]),
                                       article(1234599999999, "2026-05-02T09:00:00Z", ["BA"])])], {"BA"})
        self.assertEqual(len(items), 2)
        self.assertEqual(set(items["item_id"]), {"1234567890123", "1234599999999"})


if __name__ == "__main__":
    unittest.main()

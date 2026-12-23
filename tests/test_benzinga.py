import contextlib
import csv
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

from stockwatch import benzinga
from stockwatch.benzinga import HEADER, load, main
from stockwatch.items import read_items, validate

ROWS = [
    ["2016-01-15 09:30:00", "BA", "Boeing wins", "https://x/1", "pubA", ""],           # winter, known
    ["2016-07-15 09:30:00", "BA", "Boeing summer", "https://x/2", "pubB", ""],         # summer, known
    ["2016-03-02 00:00:00", "LMT", "Lockheed unknown", "https://x/3", "pubC", ""],     # no time of day
    ["2016-01-15 09:30:00", "BA", "Boeing wins", "https://x/1", "pubZ", ""],          # repeat of row 1
    ["2016-05-02 10:00:00", "BA", "Shared headline", "https://x/5", "pubD", ""],
    ["2016-05-02 10:00:00", "LMT", "Shared headline", "https://x/5", "pubD", ""],     # second symbol
]


def write_source(folder: Path, rows, name: str = "news.csv") -> Path:
    path = folder / name
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(HEADER)
        writer.writerows(rows)
    return path


def item_id(date: str, headline: str, url: str) -> str:
    return hashlib.sha256(json.dumps([date, headline, url], ensure_ascii=False).encode("utf-8")).hexdigest()[:16]


class Load(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.items = load(write_source(Path(self.folder.name), ROWS))

    def load_rows(self, rows) -> pd.DataFrame:
        return load(write_source(Path(self.folder.name), rows))

    def test_the_result_is_a_valid_items_table(self):
        validate(self.items)
        self.assertEqual(self.items["source"].unique().tolist(), ["benzinga_a3"])
        self.assertEqual(self.items["kind"].unique().tolist(), ["headline"])
        self.assertTrue(self.items["first_seen_utc"].isna().all())

    def test_a_row_that_fails_validation_is_refused(self):
        with self.assertRaisesRegex(ValueError, "symbol"):
            self.load_rows([["2016-01-15 09:30:00", "BA ", "Padded", "https://x/7", "p", ""]])

    def test_a_known_new_york_time_becomes_utc_in_winter_and_summer(self):
        winter = self.items.loc[self.items["text"] == "Boeing wins"].iloc[0]
        summer = self.items.loc[self.items["text"] == "Boeing summer"].iloc[0]
        self.assertEqual(winter["published_utc"], pd.Timestamp("2016-01-15 14:30:00", tz="UTC"))
        self.assertEqual(summer["published_utc"], pd.Timestamp("2016-07-15 13:30:00", tz="UTC"))
        self.assertTrue(winter["time_known"])
        self.assertTrue(summer["time_known"])

    def test_a_date_with_no_time_is_the_last_second_of_its_new_york_day(self):
        unknown = self.items.loc[self.items["text"] == "Lockheed unknown"].iloc[0]
        self.assertEqual(unknown["published_utc"], pd.Timestamp("2016-03-03 04:59:59", tz="UTC"))
        self.assertFalse(unknown["time_known"])

    def test_the_date_only_rule_holds_in_summer_and_on_the_change_days(self):
        rows = [["2016-07-15 00:00:00", "BA", "July", "https://x/a", "p", ""],
                ["2016-03-13 00:00:00", "BA", "March", "https://x/b", "p", ""],
                ["2016-11-06 00:00:00", "BA", "November", "https://x/c", "p", ""]]
        got = self.load_rows(rows).set_index("text")["published_utc"]
        self.assertEqual(got["July"], pd.Timestamp("2016-07-16 03:59:59", tz="UTC"))
        self.assertEqual(got["March"], pd.Timestamp("2016-03-14 03:59:59", tz="UTC"))
        self.assertEqual(got["November"], pd.Timestamp("2016-11-07 04:59:59", tz="UTC"))

    def test_half_past_midnight_is_a_known_time(self):
        got = self.load_rows([["2016-07-15 00:30:00", "BA", "Early", "https://x/d", "p", ""]])
        self.assertTrue(got["time_known"].iloc[0])
        self.assertEqual(got["published_utc"].iloc[0], pd.Timestamp("2016-07-15 04:30:00", tz="UTC"))

    def test_a_repeat_on_one_symbol_is_dropped_and_the_first_copy_kept(self):
        self.assertEqual(len(self.items), 5)
        kept = self.items.loc[self.items["text"] == "Boeing wins"]
        self.assertEqual(len(kept), 1)
        self.assertIn('"publisher": "pubA"', kept["extra"].iloc[0])

    def test_one_headline_for_two_symbols_keeps_both_rows_with_one_id(self):
        shared = self.items.loc[self.items["text"] == "Shared headline"]
        self.assertEqual(sorted(shared["symbol"]), ["BA", "LMT"])
        self.assertEqual(shared["item_id"].nunique(), 1)

    def test_item_id_is_the_first_16_hex_characters_of_sha256_of_the_json_row(self):
        expected = item_id("2016-05-02 10:00:00", "Shared headline", "https://x/5")
        self.assertEqual(self.items.loc[self.items["text"] == "Shared headline", "item_id"].iloc[0], expected)

    def test_tabs_in_the_fields_cannot_make_two_rows_share_an_id(self):
        got = self.load_rows([["2016-05-02 10:00:00", "BA", "x\ty", "z", "p", ""],
                              ["2016-05-02 10:00:00", "BA", "x", "y\tz", "p", ""]])
        self.assertEqual(len(got), 2)
        self.assertEqual(got["item_id"].nunique(), 2)

    def test_a_non_ascii_headline_gets_the_id_of_its_utf8_bytes(self):
        headline = "Société Générale raises target"
        got = self.load_rows([["2016-05-02 10:00:00", "GLE", headline, "https://x/e", "p", ""]])
        self.assertEqual(got["item_id"].iloc[0], item_id("2016-05-02 10:00:00", headline, "https://x/e"))
        self.assertEqual(got["text"].iloc[0], headline)

    def test_empty_publisher_and_url_and_text_named_na_or_null_load_as_text(self):
        got = self.load_rows([["2016-05-02 10:00:00", "BA", "NA", "", "", ""],
                              ["2016-05-03 10:00:00", "BA", "null", "", "", ""]])
        self.assertEqual(got["text"].tolist(), ["NA", "null"])
        self.assertEqual(got["extra"].iloc[0], '{"publisher": "", "url": ""}')

    def test_extra_is_a_json_object_with_sorted_keys(self):
        extra = self.items.loc[self.items["text"] == "Boeing summer", "extra"].iloc[0]
        self.assertEqual(extra, '{"publisher": "pubB", "url": "https://x/2"}')

    def test_a_missing_or_unreadable_date_raises_its_own_message(self):
        for bad in ("", "not a date"):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "a row has no date"):
                self.load_rows([[bad, "BA", "No date", "https://x/f", "p", ""]])

    def test_a_clock_time_that_does_not_exist_in_new_york_raises(self):
        # 2016-03-13 02:30 is skipped when clocks go forward in New York
        with self.assertRaisesRegex(ValueError, "does not exist or is ambiguous"):
            self.load_rows([["2016-03-13 02:30:00", "BA", "Gap", "https://x/9", "p", ""]])

    def test_an_ambiguous_clock_time_in_new_york_raises(self):
        # 2016-11-06 01:30 happens twice when clocks go back in New York
        with self.assertRaisesRegex(ValueError, "does not exist or is ambiguous"):
            self.load_rows([["2016-11-06 01:30:00", "BA", "Twice", "https://x/8", "p", ""]])


class Paths(unittest.TestCase):
    def test_the_source_is_the_assignment_file_and_the_output_is_outside_it(self):
        self.assertEqual(benzinga.SOURCE.relative_to(benzinga.ROOT).parts, ("Assignment_3", "datasets", "news.csv"))
        self.assertEqual(benzinga.OUT.relative_to(benzinga.ROOT).parts, ("data", "model", "items", "benzinga_a3.parquet"))


class Main(unittest.TestCase):
    def test_main_writes_exactly_one_file_that_reads_back(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = write_source(root, ROWS)
            out = root / "items" / "benzinga_a3.parquet"
            with mock.patch.object(benzinga, "SOURCE", source), mock.patch.object(benzinga, "OUT", out), \
                    contextlib.redirect_stdout(io.StringIO()):
                main()
            written = sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())
            self.assertEqual(written, ["items/benzinga_a3.parquet", "news.csv"])
            self.assertEqual(len(read_items(out)), 5)


if __name__ == "__main__":
    unittest.main()

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from stockwatch.items import COLUMNS, DTYPES, read_items, validate, write_items


def some_items() -> pd.DataFrame:
    return pd.DataFrame({
        "source": ["benzinga_a3", "benzinga_a3", "benzinga_a3"],
        "item_id": ["0123456789abcdef", "0123456789abcdef", "fedcba9876543210"],
        "symbol": ["BA", "LMT", "BA"],
        "published_utc": pd.to_datetime(["2016-01-15 14:30:00", "2016-01-15 14:30:00",
                                         "2016-07-16 03:59:59"], utc=True),
        "time_known": [True, True, False],
        "first_seen_utc": pd.to_datetime([None, None, None], utc=True),
        "kind": ["headline", "headline", "headline"],
        "text": ["Boeing wins a contract", "Boeing wins a contract", ""],
        "extra": ['{"publisher": "x", "url": "https://example.com/a"}',
                  '{"publisher": "x", "url": "https://example.com/a"}', "{}"],
    }).astype(DTYPES)


class Validate(unittest.TestCase):
    def assert_rejected(self, items: pd.DataFrame, message: str = ""):
        with self.assertRaisesRegex(ValueError, message):
            validate(items)

    def test_a_good_table_passes(self):
        validate(some_items())

    def test_an_empty_table_with_the_right_columns_and_types_passes(self):
        validate(some_items().iloc[:0])

    def test_columns_must_be_exactly_the_contract_columns_in_order(self):
        self.assertEqual(COLUMNS, ["source", "item_id", "symbol", "published_utc", "time_known",
                                   "first_seen_utc", "kind", "text", "extra"])
        self.assert_rejected(some_items().drop(columns="text"), "columns")
        self.assert_rejected(some_items().assign(likes=5), "columns")
        self.assert_rejected(some_items()[COLUMNS[::-1]], "columns")

    def test_each_column_must_have_its_type(self):
        wrong = {"symbol": "object", "time_known": "int64", "published_utc": "datetime64[ms, UTC]",
                 "first_seen_utc": "datetime64[ms, UTC]", "text": "object"}
        for column, dtype in wrong.items():
            with self.subTest(column=column):
                self.assert_rejected(some_items().astype({column: dtype}), "type")

    def test_the_text_columns_must_be_text_not_objects(self):
        for column in ("source", "item_id", "kind", "extra"):
            with self.subTest(column=column):
                self.assert_rejected(some_items().astype({column: "object"}), "type")

    def test_a_time_without_a_zone_is_rejected(self):
        items = some_items()
        items["published_utc"] = items["published_utc"].dt.tz_localize(None)
        self.assert_rejected(items, "type")

    def test_a_missing_value_is_rejected_except_in_first_seen(self):
        for column, missing in (("item_id", None), ("published_utc", pd.NaT), ("text", None),
                                ("extra", None), ("kind", None)):
            items = some_items()
            items.loc[0, column] = missing
            with self.subTest(column=column):
                self.assert_rejected(items, "missing")
        items = some_items()
        items.loc[0, "first_seen_utc"] = pd.Timestamp("2016-01-15 14:31:00", tz="UTC")
        validate(items)

    def test_an_empty_or_padded_identity_field_is_rejected(self):
        for column in ("source", "item_id", "symbol", "kind"):
            for bad in ("", " BA", "BA "):
                items = some_items()
                items.loc[2, column] = bad
                with self.subTest(column=column, bad=bad):
                    self.assert_rejected(items, column)

    def test_a_padded_source_on_every_row_is_rejected_by_the_spacing_rule(self):
        items = some_items()
        items["source"] = " benzinga_a3"
        self.assert_rejected(items, "source is empty")

    def test_a_kind_outside_the_four_is_rejected(self):
        items = some_items()
        items.loc[0, "kind"] = "tweet"
        self.assert_rejected(items, "kind")

    def test_the_rating_kind_is_accepted(self):
        items = some_items()
        items.loc[0, "kind"] = "rating"
        validate(items)

    def test_extra_must_parse_as_a_json_object(self):
        for bad in ("not json", "[1, 2]", '"text"'):
            items = some_items()
            items.loc[0, "extra"] = bad
            with self.subTest(bad=bad):
                self.assert_rejected(items, "extra")

    def test_extra_rejects_a_repeated_key(self):
        items = some_items()
        items.loc[0, "extra"] = '{"a": 1, "a": 2}'
        self.assert_rejected(items, "extra")

    def test_extra_rejects_nan_and_infinity(self):
        for bad in ('{"a": NaN}', '{"a": Infinity}', '{"a": -Infinity}'):
            items = some_items()
            items.loc[0, "extra"] = bad
            with self.subTest(bad=bad):
                self.assert_rejected(items, "extra")

    def test_extra_keys_must_be_sorted_on_every_row(self):
        items = some_items()
        items.loc[2, "extra"] = '{"b": 1, "a": 2}'
        self.assert_rejected(items, "extra")
        items.loc[2, "extra"] = '{"a": 1, "b": 2}'
        validate(items)

    def test_extra_nested_too_deep_is_a_value_error_not_a_recursion_error(self):
        items = some_items()
        items.loc[0, "extra"] = "[" * 200000 + "]" * 200000
        self.assert_rejected(items, "extra")

    def test_an_unknown_time_must_be_the_last_second_of_its_new_york_day(self):
        cases = {
            "summer": "2016-07-16 03:59:59",
            "change day in March": "2016-03-14 03:59:59",
            "change day in November": "2016-11-07 04:59:59",
        }
        for name, utc in cases.items():
            items = some_items()
            items.loc[2, "published_utc"] = pd.Timestamp(utc, tz="UTC")
            with self.subTest(name=name):
                validate(items)
        for wrong in ("2016-07-16 03:59:58", "2016-07-15 13:30:00", "2016-07-16 04:00:00"):
            items = some_items()
            items.loc[2, "published_utc"] = pd.Timestamp(wrong, tz="UTC")
            with self.subTest(wrong=wrong):
                self.assert_rejected(items, "23:59:59")

    def test_a_known_time_may_be_any_time(self):
        items = some_items()
        items.loc[0, "published_utc"] = pd.Timestamp("2016-01-15 12:00:00", tz="UTC")
        validate(items)

    def test_two_rows_with_one_key_are_rejected(self):
        items = some_items()
        items.loc[1, "symbol"] = "BA"
        self.assert_rejected(items, "share")

    def test_two_sources_in_one_frame_are_rejected(self):
        items = some_items()
        items.loc[2, "source"] = "sec_8k"
        self.assert_rejected(items, "source")


class RoundTrip(unittest.TestCase):
    def test_a_written_table_reads_back_identical(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "items.parquet"
            write_items(some_items(), path)
            got = read_items(path)
        pd.testing.assert_frame_equal(got, some_items())

    def test_an_empty_table_reads_back_identical(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "items.parquet"
            write_items(some_items().iloc[:0], path)
            got = read_items(path)
        pd.testing.assert_frame_equal(got, some_items().iloc[:0])

    def test_fractional_seconds_survive_in_both_time_columns(self):
        items = some_items()
        items["published_utc"] = pd.to_datetime(["2016-01-15 14:30:00.000001", "2016-01-15 14:30:00.999999",
                                                 "2016-07-16 03:59:59.000000"], utc=True)
        items["first_seen_utc"] = pd.to_datetime(["2016-01-15 14:31:00.999999", "2016-01-15 14:31:00.000001",
                                                  None], utc=True)
        items = items.astype(DTYPES)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "items.parquet"
            write_items(items, path)
            got = read_items(path)
        pd.testing.assert_frame_equal(got, items)

    def test_write_sorts_by_time_before_key(self):
        items = some_items()
        items.loc[0, "item_id"] = "0000000000000000"
        items.loc[0, "published_utc"] = pd.Timestamp("2017-01-01 12:00:00", tz="UTC")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "items.parquet"
            write_items(items, path)
            got = read_items(path)
        self.assertTrue(got["published_utc"].is_monotonic_increasing)
        self.assertEqual(got["symbol"].iloc[0], "LMT")
        self.assertEqual(got["published_utc"].iloc[-1], pd.Timestamp("2017-01-01 12:00:00", tz="UTC"))

    def test_read_refuses_a_bad_file_written_outside_write_items(self):
        bad = some_items()
        bad.loc[0, "kind"] = "tweet"
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "items.parquet"
            bad.to_parquet(path, index=False)
            with self.assertRaisesRegex(ValueError, "kind"):
                read_items(path)

    def test_a_bad_table_is_neither_written_nor_read(self):
        bad = some_items()
        bad.loc[0, "kind"] = "tweet"
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "items.parquet"
            with self.assertRaises(ValueError):
                write_items(bad, path)
            self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()

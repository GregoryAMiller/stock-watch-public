import tempfile
import unittest
from pathlib import Path

import pandas as pd

from stockwatch.calls import DTYPES, read_calls, validate, write_calls


def some_calls() -> pd.DataFrame:
    return pd.DataFrame({
        "source": ["trump_twitter", "trump_twitter", "house_trades"],
        "source_id": ["812061677160202240", "812061677160202240", "20012345-7"],
        "ticker": ["LMT", "BA", "NA"],
        "person": ["donald_trump", "donald_trump", "some_member"],
        "time_utc": pd.to_datetime(["2016-12-22 22:26:05.768", "2016-12-22 22:26:05.768",
                                    "2024-03-01 21:00:00.000"], utc=True),
        "direction": [-1, 1, None],
        "topic": ["business", "business", ""],
        "text": ['Based on the "tremendous" cost, I have asked Boeing\nto price-out a comparable F-18, null',
                 'Based on the "tremendous" cost, I have asked Boeing\nto price-out a comparable F-18, null', ""],
        "matched": ["F-35", "Boeing", ""],
        "is_deleted": [False, True, False],
    }).astype(DTYPES)


class RoundTrip(unittest.TestCase):
    def test_a_written_table_reads_back_identical(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "calls.csv"
            write_calls(some_calls(), path)
            got = read_calls(path)
            on_disk = path.read_text(encoding="utf-8")
        # the file itself is the record: other tools read it, so its spelling of a time is fixed
        self.assertIn("trump_twitter,812061677160202240,LMT,donald_trump,2016-12-22T22:26:05.768000Z,-1,business,",
                      on_disk)
        pd.testing.assert_frame_equal(got, some_calls())
        self.assertEqual(got["time_utc"][0], pd.Timestamp("2016-12-22 22:26:05.768", tz="UTC"))
        self.assertEqual(got["source_id"][0], "812061677160202240")
        self.assertTrue(pd.isna(got["direction"][2]))
        self.assertEqual(got["ticker"][2], "NA")
        self.assertIn("\n", got["text"][0])


class ExtraColumns(unittest.TestCase):
    """A candidate file is a calls table with extra text columns after the ten."""

    EXTRA = ("kind", "snapshot")

    def with_extras(self) -> pd.DataFrame:
        return some_calls().assign(kind=pd.Series(["NA", "original", "x"], dtype="str"),
                                   snapshot=pd.Series(["null", "a.json", "a.json"], dtype="str"))

    def test_extra_columns_read_back_identical(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "calls.csv"
            write_calls(self.with_extras(), path, extra=self.EXTRA)
            got = read_calls(path, extra=self.EXTRA)
        pd.testing.assert_frame_equal(got, self.with_extras())
        self.assertEqual((got["kind"][0], got["snapshot"][0]), ("NA", "null"))

    def test_read_refuses_extras_missing_reordered_or_not_named(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "calls.csv"
            write_calls(self.with_extras(), path, extra=self.EXTRA)
            for extra in (("kind",), ("snapshot", "kind"), ("kind", "snapshot", "sha")):
                with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, "columns"):
                    read_calls(path, extra=extra)
            # the guard that keeps a candidate file from being read as calls
            with self.assertRaisesRegex(ValueError, "columns"):
                read_calls(path)

    def test_write_refuses_extras_that_differ_from_extra(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "calls.csv"
            for frame, extra in ((self.with_extras(), ("kind",)), (self.with_extras(), ("snapshot", "kind")),
                                 (self.with_extras(), ()), (some_calls(), self.EXTRA)):
                with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, "columns"):
                    write_calls(frame, path, extra=extra)
            self.assertFalse(path.exists())

    def test_a_bad_calls_column_or_extra_column_still_raises(self):
        bad_topic = self.with_extras()
        bad_topic.loc[0, "topic"] = "politics"
        missing = self.with_extras()
        missing.loc[1, "kind"] = None
        not_text = self.with_extras().astype({"kind": "object"})
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "calls.csv"
            for name, frame in (("topic", bad_topic), ("missing", missing), ("type", not_text)):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    write_calls(frame, path, extra=self.EXTRA)
            self.assertFalse(path.exists())
            bad_topic.to_csv(path, index=False, date_format="%Y-%m-%dT%H:%M:%S.%fZ")
            with self.assertRaisesRegex(ValueError, "topic"):
                read_calls(path, extra=self.EXTRA)


class Validate(unittest.TestCase):
    def assert_rejected(self, calls: pd.DataFrame):
        with self.assertRaises(ValueError):
            validate(calls)

    def test_a_good_table_passes(self):
        validate(some_calls())

    def test_two_rows_with_one_key_are_rejected(self):
        calls = some_calls()
        calls.loc[1, "ticker"] = "LMT"
        self.assert_rejected(calls)

    def test_a_time_without_a_zone_is_rejected(self):
        calls = some_calls()
        calls["time_utc"] = calls["time_utc"].dt.tz_localize(None)
        self.assert_rejected(calls)

    def test_an_id_stored_as_a_number_is_rejected(self):
        calls = some_calls().iloc[:2]
        calls["source_id"] = calls["source_id"].astype("int64")
        self.assert_rejected(calls)

    def test_a_direction_other_than_up_or_down_is_rejected(self):
        calls = some_calls()
        calls.loc[0, "direction"] = 0
        self.assert_rejected(calls)

    def test_an_unknown_topic_is_rejected(self):
        calls = some_calls()
        calls.loc[0, "topic"] = "politics"
        self.assert_rejected(calls)

    def test_a_missing_or_empty_ticker_is_rejected(self):
        for bad in ("", None):
            calls = some_calls()
            calls.loc[0, "ticker"] = bad
            with self.subTest(bad=bad):
                self.assert_rejected(calls)

    def test_a_missing_text_or_time_is_rejected(self):
        for column, missing in (("text", None), ("matched", None), ("time_utc", pd.NaT)):
            calls = some_calls()
            calls.loc[0, column] = missing
            with self.subTest(column=column):
                self.assertEqual(calls[column].dtype, DTYPES[column])
                self.assert_rejected(calls)

    def test_a_missing_or_extra_column_is_rejected(self):
        self.assert_rejected(some_calls().drop(columns="matched"))
        self.assert_rejected(some_calls().assign(likes=5))

    def test_a_column_of_the_wrong_type_is_rejected(self):
        wrong = {"ticker": "object", "direction": "float64", "is_deleted": "object",
                 "time_utc": "datetime64[ms, UTC]", "text": "object"}
        for column, dtype in wrong.items():
            with self.subTest(column=column):
                self.assert_rejected(some_calls().astype({column: dtype}))

    def test_an_empty_or_padded_key_or_person_is_rejected(self):
        for column in ("source", "source_id", "ticker", "person"):
            for bad in ("", " BA", "BA "):
                calls = some_calls()
                calls.loc[2, column] = bad
                with self.subTest(column=column, bad=bad):
                    self.assert_rejected(calls)

    def test_a_bad_table_is_neither_written_nor_read(self):
        bad = some_calls()
        bad.loc[0, "topic"] = "politics"
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "calls.csv"
            with self.assertRaises(ValueError):
                write_calls(bad, path)
            self.assertFalse(path.exists())
            bad.to_csv(path, index=False, date_format="%Y-%m-%dT%H:%M:%S.%fZ")
            with self.assertRaises(ValueError):
                read_calls(path)
            bad.drop(columns="time_utc").to_csv(path, index=False)
            with self.assertRaises(ValueError):
                read_calls(path)


if __name__ == "__main__":
    unittest.main()

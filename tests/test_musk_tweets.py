import hashlib
import unittest
from pathlib import Path

import pandas as pd

from stockwatch import musk_tweets

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "musk_tweets_sample.csv"


class Load(unittest.TestCase):
    def setUp(self):
        self.table = musk_tweets.load(FIXTURE).set_index("text")

    def test_a_post_with_a_full_id_takes_its_time_from_the_id(self):
        row = self.table.loc["example post one"]
        self.assertEqual(row["id"], "1882553086138634445")
        self.assertEqual(row["created_utc"], pd.Timestamp("2025-01-23 22:16:46.537", tz="UTC"))
        self.assertEqual(row["time_source"], "id")

    def test_an_unquoted_full_id_is_read_too(self):
        row = self.table.loc["RT @example: example post four"]
        self.assertEqual(row["id"], "1853179959164207471")
        self.assertEqual(row["time_source"], "id")

    def test_a_damaged_id_takes_the_file_time_less_three_hours(self):
        row = self.table.loc["example post two"]
        self.assertEqual(row["id"], "")
        self.assertEqual(row["created_utc"], pd.Timestamp("2024-11-03 03:22", tz="UTC"))
        self.assertEqual(row["time_source"], "created_at")

    def test_a_repeated_id_is_kept_once(self):
        self.assertEqual(musk_tweets.load(FIXTURE)["id"].tolist().count("1852914164093550795"), 1)

    def test_the_retweet_flag_comes_from_the_text(self):
        self.assertTrue(self.table.loc["RT @example: example post four", "is_retweet"])
        self.assertFalse(self.table.loc["example post one", "is_retweet"])

    def test_one_row_per_post_with_the_columns(self):
        self.assertEqual(list(musk_tweets.load(FIXTURE).columns),
                         ["id", "created_utc", "text", "is_retweet", "time_source", "id_window", "source_row"])
        self.assertEqual(len(musk_tweets.load(FIXTURE)), 6)

    def test_a_created_at_row_inside_its_window_is_marked_inside(self):
        self.assertEqual(self.table.loc["example post two", "id_window"], "inside")

    def test_a_created_at_row_outside_its_window_is_marked_outside(self):
        self.assertEqual(self.table.loc["example post outside", "id_window"], "outside")

    def test_a_created_at_row_with_no_usable_window_is_marked_none(self):
        self.assertEqual(self.table.loc["example post none", "id_window"], "none")

    def test_an_id_row_has_no_window_mark(self):
        self.assertEqual(self.table.loc["example post one", "id_window"], "")

    def test_the_window_of_a_rounded_id_covers_its_own_id(self):
        self.assertEqual(musk_tweets._id_window("1.85E+18"), (1845000000000000000, 1855000000000000000))
        self.assertIsNone(musk_tweets._id_window("1234567890"))

    def test_a_damaged_row_is_keyed_by_its_place_in_the_file(self):
        row = self.table.loc["example post two"]
        self.assertEqual(row["source_row"], 1)


class Download(unittest.TestCase):
    def test_a_file_with_another_md5_is_refused(self):
        body = b"not the archive"
        with self.assertRaisesRegex(ValueError, "MD5"):
            musk_tweets._md5_check("0" * 32, "x.csv")(body)

    def test_a_file_with_the_listed_md5_passes(self):
        body = b"the archive"
        musk_tweets._md5_check(hashlib.md5(body).hexdigest(), "x.csv")(body)

    def test_the_pdf_has_a_local_name_and_an_unknown_csv_is_refused(self):
        self.assertEqual(musk_tweets._local_name("Any title.pdf"), "musk_profiling_paper.pdf")
        with self.assertRaisesRegex(ValueError, "no local name"):
            musk_tweets._local_name("Unknown.csv")


if __name__ == "__main__":
    unittest.main()

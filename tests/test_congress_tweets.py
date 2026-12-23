import tempfile
import unittest
from pathlib import Path

import pandas as pd

from stockwatch import congress_tweets

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "congresstweets"


class Load(unittest.TestCase):
    def setUp(self):
        self.table = congress_tweets.load(FIXTURE)

    def test_one_row_per_post_with_the_columns(self):
        self.assertEqual(list(self.table.columns), ["id", "created_utc", "text", "is_retweet", "account", "user_id"])
        self.assertEqual(len(self.table), 4)

    def test_a_day_summary_entry_yields_its_posts(self):
        self.assertIn("example post five", self.table["text"].tolist())

    def test_an_entry_that_is_neither_a_post_nor_a_day_list_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "2017-06-23.json").write_text('[{"other": 1}]', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "neither a post"):
                congress_tweets.load(Path(folder))

    def test_the_time_comes_from_the_id(self):
        row = self.table.set_index("id").loc["877527846745026617"]
        self.assertEqual(row["created_utc"], pd.Timestamp("2017-06-21 14:05:17", tz="UTC"))
        self.assertEqual(row["account"], "ExampleRep")
        self.assertEqual(row["user_id"], "1001")

    def test_an_id_that_disagrees_with_the_files_time_is_refused(self):
        post = ('[{"id":"877527846745026617","screen_name":"A","time":"2017-06-21T11:05:17-04:00",'
                '"text":"x","user_id":"1"}]')
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "2017-06-21.json").write_text(post, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "differs from the file's time"):
                congress_tweets.load(Path(folder))

    def test_a_post_in_two_daily_files_is_kept_once(self):
        self.assertEqual(self.table["id"].tolist().count("877628166108098617"), 1)

    def test_a_retweet_is_flagged_from_its_text(self):
        flags = self.table.set_index("id")["is_retweet"]
        self.assertTrue(flags["877628166108098617"])
        self.assertFalse(flags["877527846745026617"])


if __name__ == "__main__":
    unittest.main()

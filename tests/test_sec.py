"""sec.py on made-up submissions files in the shape docs/apis.md 2.3 gives. No request reaches the SEC.

The shape is from memory (docs/apis.md marks it so). Once the first real file is saved, replace
these made-up rows with a few real ones (docs/runbooks/stage2_daily.md, C2 test 1).
"""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from urllib.parse import urlparse

import pandas as pd

from stockwatch import sec
from tests.test_download import answer, http_error

CONTACT = "contact@example.com"
HEADERS = {"User-Agent": f"research {CONTACT}"}
CIK = "0000012927"


def submissions(rows: list, files=None) -> dict:
    """A company's submissions file: rows of (accession, filingDate, acceptanceDateTime, form, items)."""
    columns = ["accessionNumber", "filingDate", "acceptanceDateTime", "form", "items"]
    recent = {column: [row[i] for row in rows] for i, column in enumerate(columns)}
    return {"cik": CIK, "name": "Made-up Co", "filings": {"recent": recent, "files": files or []}}


def older(rows: list) -> dict:
    """An older submissions file: the same arrays, at the top level."""
    return submissions(rows)["filings"]["recent"]


RECENT = [("0000012927-24-000010", "2024-01-31", "2024-01-31T07:30:12.000Z", "8-K", "2.02,9.01"),
          ("0000012927-24-000011", "2024-02-01", "2024-01-31T18:05:00.000Z", "10-K", "")]
OLD = [("0000012927-16-000020", "2016-10-26", "2016-10-26T07:31:00.000Z", "8-K", "2.02,9.01")]


class LoadCiks(unittest.TestCase):
    def load(self, *rows):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "ciks.csv"
            path.write_text("\n".join(["ticker,cik,company,from,to,note", *rows]) + "\n", encoding="utf-8")
            return sec.load_ciks(path)

    def test_types_and_a_shared_cik(self):
        got = self.load("FB,0001326801,Meta Platforms,,,renamed 2022-06-09", "META,0001326801,Meta Platforms,,,",
                        "NA,0000000001,Made up,,,")
        self.assertEqual(got["cik"].tolist(), ["0001326801", "0001326801", "0000000001"])
        self.assertEqual(got["ticker"].tolist(), ["FB", "META", "NA"])
        self.assertEqual(got["note"].tolist(), ["renamed 2022-06-09", "", ""])

    def test_bad_rows_raise(self):
        for message, row in (("10 digits", "BA,12927,Boeing,,,"), ("10 digits", "BA,00000129270,Boeing,,,"),
                             ("ticker", "ba,0000012927,Boeing,,,"), ("company", "BA,0000012927,,,,"),
                             ("YYYY-MM-DD", "BA,0000012927,Boeing,2019-3-19,,"), ("YYYY-MM-DD", "BA,0000012927,Boeing,,2019-02-30,"),
                             ("after", "BA,0000012927,Boeing,2019-03-20,2019-03-19,")):
            with self.subTest(row), self.assertRaisesRegex(ValueError, message):
                self.load(row)
        with self.assertRaisesRegex(ValueError, "overlap"):
            self.load("BA,0000012927,Boeing,,,", "BA,0000012927,Boeing,,,")
        with self.assertRaisesRegex(ValueError, "columns"):
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "ciks.csv"
                path.write_text("ticker,cik,company,note\nBA,0000012927,Boeing,\n", encoding="utf-8")
                sec.load_ciks(path)

    def test_spans_of_one_ticker(self):
        old, new = "DIS,0001001039,Walt Disney Co,,2019-03-19,", "DIS,0001744489,Walt Disney Co,2019-03-20,,"
        got = self.load(new, old)
        for day, cik in (("2017-01-25", "0001001039"), ("2019-03-19", "0001001039"), ("2019-03-20", "0001744489"),
                         ("2026-11-20", "0001744489")):
            with self.subTest(day):
                self.assertEqual(sec.cik_on(got, "DIS", day), cik)
        self.assertIsNone(sec.cik_on(got, "BA", "2019-03-20"))
        gap = self.load("DIS,0001001039,Walt Disney Co,,2019-03-18,", new)
        self.assertEqual(sec.cik_on(gap, "DIS", "2019-03-19"), "")
        for bad in (("DIS,0001001039,Walt Disney Co,,2019-03-20,", new),          # one shared day
                    ("DIS,0001001039,Walt Disney Co,2016-01-01,2020-01-01,", new),  # one inside the other's open end
                    ("DIS,0001001039,Walt Disney Co,2016-01-01,2017-01-01,", "DIS,0001744489,Walt Disney Co,2016-06-01,2016-07-01,")):
            with self.subTest(bad), self.assertRaisesRegex(ValueError, "overlap"):
                self.load(*bad)


class DraftCiks(unittest.TestCase):
    def test_listed_tickers_padded_and_the_rest_named(self):
        body = json.dumps({"0": {"cik_str": 12927, "ticker": "BA", "title": "BOEING CO"},
                           "1": {"cik_str": 1326801, "ticker": "META", "title": "Meta Platforms, Inc."}}).encode()
        found, lacking = sec.draft_ciks(body, ["META", "BA", "FB", "BA"], "company_tickers_2026-12-19.json")
        self.assertEqual(found.values.tolist(), [["BA", "0000012927", "BOEING CO", "", "", "company_tickers_2026-12-19.json"],
                                                 ["META", "0001326801", "Meta Platforms, Inc.", "", "", "company_tickers_2026-12-19.json"]])
        self.assertEqual(lacking, ["FB"])
        with self.assertRaises(ValueError):
            sec.draft_ciks(b'{"0": {"ticker": "BA"}}', ["BA"], "x")


class DownloadSubmissions(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def download(self, first_day, effects):
        with mock.patch("stockwatch.download.urlopen", side_effect=effects) as urlopen:
            paths = sec.download_submissions([CIK], first_day, self.folder, HEADERS, day="2026-12-19",
                                             sleep=lambda s: None)
        return paths, urlopen

    def test_recent_filings_that_reach_back_far_enough_need_one_request(self):
        files = [{"name": "CIK0000012927-submissions-001.json", "filingCount": 1, "filingFrom": "2016-01-01",
                  "filingTo": "2016-11-05"}]     # overlaps the events, but the recent filings already cover them
        body = json.dumps(submissions(OLD + RECENT, files)).encode()
        paths, urlopen = self.download("2016-11-09", [answer(body)])
        self.assertEqual([p.name for p in paths], ["CIK0000012927_2026-12-19.json"])
        request = urlopen.call_args.args[0]
        self.assertEqual(request.full_url, "https://data.sec.gov/submissions/CIK0000012927.json")
        self.assertEqual(request.get_header("User-agent"), f"research {CONTACT}")
        self.assertEqual(paths[0].read_bytes(), body)
        self.assertEqual(len(self.folder.joinpath("SHA256SUMS").read_text(encoding="utf-8").splitlines()), 1)
        # a second run reads the saved file
        again, urlopen = self.download("2016-11-09", AssertionError("network used"))
        self.assertEqual(again, paths)

    def test_older_files_only_where_the_recent_ones_stop_short(self):
        files = [{"name": "CIK0000012927-submissions-001.json", "filingCount": 1, "filingFrom": "2016-01-01",
                  "filingTo": "2023-12-31"},
                 {"name": "CIK0000012927-submissions-002.json", "filingCount": 1, "filingFrom": "1994-01-01",
                  "filingTo": "2015-12-31"}]
        main = json.dumps(submissions(RECENT, files)).encode()
        paths, urlopen = self.download("2016-11-09", [answer(main), answer(json.dumps(older(OLD)).encode())])
        self.assertEqual([p.name for p in paths], ["CIK0000012927_2026-12-19.json",
                                                   "CIK0000012927-submissions-001_2026-12-19.json"])
        self.assertEqual(urlparse(urlopen.call_args_list[1].args[0].full_url).path,
                         "/submissions/CIK0000012927-submissions-001.json")

    def test_an_answer_that_is_not_a_submissions_file_is_not_kept(self):
        for body in (b"<html>Undeclared Automated Tool</html>", b'{"message": "not found"}'):
            with self.subTest(body), self.assertRaises(ValueError):
                self.download("2016-11-09", [answer(body)])
        self.assertFalse(any(self.folder.iterdir()))

    def test_an_error_never_shows_the_contact(self):
        with self.assertRaises(RuntimeError) as caught:
            self.download("2016-11-09", [http_error(403, body=b"<html>Your Request Originates from an Undeclared Automated Tool</html>")])
        self.assertNotIn(CONTACT, str(caught.exception))


class Filings(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.paths = [self.folder / "CIK0000012927_2026-12-19.json",
                      self.folder / "CIK0000012927-submissions-001_2026-12-19.json"]
        self.paths[0].write_text(json.dumps(submissions(RECENT)), encoding="utf-8")
        self.paths[1].write_text(json.dumps(older(OLD)), encoding="utf-8")

    def test_one_row_per_filing_with_the_time_read_in_new_york(self):
        got = sec.filings(self.paths, "America/New_York")
        self.assertEqual(list(got.columns), ["cik", "form", "accepted_utc", "filing_date", "accession", "items"])
        self.assertEqual(got["accession"].tolist(), ["0000012927-16-000020", "0000012927-24-000010",
                                                     "0000012927-24-000011"])
        self.assertEqual(got["cik"].unique().tolist(), [CIK])
        # 18:05 New York in winter is 23:05 UTC; 07:31 in October (summer time) is 11:31 UTC
        self.assertEqual(got["accepted_utc"].tolist(), [pd.Timestamp("2016-10-26 11:31", tz="UTC"),
                                                        pd.Timestamp("2024-01-31 12:30:12", tz="UTC"),
                                                        pd.Timestamp("2024-01-31 23:05", tz="UTC")])
        self.assertEqual(got["filing_date"].tolist(), pd.to_datetime(["2016-10-26", "2024-01-31", "2024-02-01"]).tolist())
        self.assertEqual(got["items"].tolist(), ["2.02,9.01", "2.02,9.01", ""])

    def test_or_as_utc_if_that_is_what_the_check_finds(self):
        got = sec.filings(self.paths, "UTC")
        self.assertEqual(got["accepted_utc"].iloc[2], pd.Timestamp("2024-01-31 18:05", tz="UTC"))

    def test_the_zone_must_be_settled(self):
        for zone in (None, "Europe/London"):
            with self.subTest(zone), self.assertRaisesRegex(ValueError, "2.6"):
                sec.filings(self.paths, zone)

    def test_a_joint_filing_is_kept_for_each_company(self):
        other = self.folder / "CIK0000000002_2026-12-19.json"
        other.write_text(json.dumps(submissions(RECENT[:1])), encoding="utf-8")
        got = sec.filings(self.paths + [other], "America/New_York")
        self.assertEqual(sorted(got.loc[got["accession"] == RECENT[0][0], "cik"]), ["0000000002", CIK])

    def test_a_filing_without_an_acceptance_time_raises(self):
        self.paths[1].write_text(json.dumps(older([("0000012927-16-000021", "2016-10-27", "", "8-K", "")])),
                                 encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "acceptance"):
            sec.filings(self.paths, "America/New_York")

    def test_one_accession_with_two_different_rows_raises(self):
        self.paths[1].write_text(json.dumps(older([("0000012927-24-000010", "2024-01-31", "2024-01-31T07:30:12.000Z",
                                                    "8-K/A", "")])), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "accession"):
            sec.filings(self.paths, "America/New_York")


if __name__ == "__main__":
    unittest.main()

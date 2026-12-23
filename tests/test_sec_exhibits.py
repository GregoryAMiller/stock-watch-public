import csv
import gzip
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

from stockwatch import sec_exhibits
from stockwatch.sec_exhibits import (COLUMNS, ARCHIVES, Stop, _check_index, _check_release, download, documents,
                                     filings, first_ex99, read_saved, release, saved_path, text_rows,
                                     visible_text)

FIXTURES = Path(__file__).parent / "fixtures"


def fixture(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


class Documents(unittest.TestCase):
    def test_lists_each_document_with_its_type_and_size(self):
        table = documents(fixture("sec_index_exhibits.htm"))
        self.assertEqual(list(table.columns), ["seq", "description", "document", "href", "type", "size"])
        self.assertEqual(list(table["document"]), ["made-up_8k.htm", "made-up_ex99d1.htm", "made-up_ex99d2.htm",
                                                   "made-up.gif"])
        self.assertEqual(list(table["type"]), ["8-K", "EX-99.1", "EX-99.2", "GRAPHIC"])
        self.assertEqual(list(table["seq"]), [1, 2, 3, 4])
        self.assertEqual(list(table["size"][:3]), [30219, 722578, 49077])

    def test_the_complete_submission_rows_are_not_documents(self):
        table = documents(fixture("sec_index_exhibits.htm"))
        self.assertFalse(table["document"].str.endswith(".txt").any())
        self.assertEqual(len(table), 4)

    def test_a_blank_size_is_missing_and_sizes_are_integers(self):
        table = documents(fixture("sec_index_exhibits.htm"))
        self.assertTrue(pd.isna(table["size"].iloc[3]))
        self.assertEqual(str(table["size"].dtype), "Int64")

    def test_an_inline_viewer_link_is_unwrapped_to_the_document_path(self):
        table = documents(fixture("sec_index_no_exhibit.htm"))
        self.assertEqual(table["href"].iloc[0], "/Archives/edgar/data/7654321/000000000026000002/made-up_8k.htm")
        self.assertEqual(table["document"].iloc[0], "made-up_8k.htm")

    def test_a_filing_with_no_exhibit_99_has_no_99_row(self):
        table = documents(fixture("sec_index_no_exhibit.htm"))
        self.assertEqual(list(table["type"]), ["8-K", "EX-4.1"])
        self.assertFalse(table["type"].str.startswith("EX-99").any())

    def test_a_page_without_the_table_is_refused(self):
        with self.assertRaises(ValueError):
            documents("<html><body><p>Service unavailable</p></body></html>")


class VisibleText(unittest.TestCase):
    def test_drops_tags_scripts_and_styles_and_collapses_spaces(self):
        html = ("<html><head><style>p {color: red}</style></head><body>"
                "<script>var x = 'hidden';</script>"
                "<p>Acme   reports\n\n  record   revenue&nbsp;today.</p>"
                "</body></html>")
        self.assertEqual(visible_text(html), "Acme reports record revenue today.")


ACCESSION = "0000000000-26-000001"
CIK = "0001234567"
INDEX_URL = f"{ARCHIVES}/1234567/000000000026000001/{ACCESSION}-index.htm"
RELEASE_URL = f"{ARCHIVES}/1234567/000000000026000001/made-up_ex99d1.htm"
RELEASE = b"<html><body><p>Made-up Corp reports results.</p></body></html>"


def table_of(rows):
    """A documents table built by hand: rows of (seq, type, document)."""
    frame = pd.DataFrame([{"seq": seq, "description": kind, "document": name, "href": f"/x/{name}",
                           "type": kind, "size": pd.NA} for seq, kind, name in rows], columns=COLUMNS)
    return frame.astype({"seq": "int64", "size": "Int64"})


def serve(answers: dict):
    """A stand-in for download.fetch: checks each body as the real one does, then saves it unchanged."""
    calls = []

    def stub(url, dest, headers, check, **kwargs):
        calls.append(url)
        body = answers[url]
        if isinstance(body, Exception):
            raise body
        check(body)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(body)
        return body
    return stub, calls


def index_gz() -> bytes:
    return gzip.compress(fixture("sec_index_exhibits.htm").encode("utf-8"))


def write_filings(folder: Path, rows) -> Path:
    path = folder / "sec_8k_test.csv"
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["company", "ticker", "cik", "accession", "form", "items", "accepted_utc", "filing_date"])
        writer.writerows(rows)
    return path


class GzipChecks(unittest.TestCase):
    def test_plain_answers_are_refused(self):
        with self.assertRaises(ValueError):
            _check_index(fixture("sec_index_exhibits.htm").encode("utf-8"))
        with self.assertRaises(ValueError):
            _check_release(RELEASE)

    def test_a_gzip_index_and_release_are_accepted_and_an_empty_release_is_refused(self):
        _check_index(index_gz())
        _check_release(gzip.compress(RELEASE))
        with self.assertRaises(ValueError):
            _check_release(gzip.compress(b"  \n"))


class ReleaseChoice(unittest.TestCase):
    def test_lowest_seq_ex99_of_any_spelling_that_is_text(self):
        table = table_of([(1, "8-K", "k.htm"), (2, "EX-99.01", "x.pdf"), (3, "EX-99.(A)", "y.htm"),
                          (4, "EX-99.2", "z.htm")])
        self.assertEqual(release(table)["document"], "y.htm")
        self.assertEqual(first_ex99(table)["document"], "x.pdf")

    def test_double_dot_spelling_counts_as_ex99(self):
        table = table_of([(5, "EX-99..1", "r.txt"), (6, "EX-99.1", "q.htm")])
        self.assertEqual(release(table)["document"], "r.txt")

    def test_no_ex99_gives_none(self):
        table = table_of([(1, "8-K", "k.htm"), (2, "EX-4.1", "e.htm")])
        self.assertIsNone(release(table))
        self.assertIsNone(first_ex99(table))


class SavedFiles(unittest.TestCase):
    def test_read_saved_returns_the_decompressed_bytes_of_either_spelling(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            (folder / "plain.htm").write_bytes(RELEASE)
            (folder / "packed.htm.gz").write_bytes(gzip.compress(RELEASE))
            self.assertEqual(read_saved(folder, "plain.htm"), RELEASE)
            self.assertEqual(read_saved(folder, "packed.htm"), RELEASE)
            self.assertEqual(saved_path(folder, "packed.htm").name, "packed.htm.gz")
            self.assertIsNone(saved_path(folder, "missing.htm"))


class Downloader(unittest.TestCase):
    def run_download(self, answers, rows, data_dir, **kwargs):
        stub, calls = serve(answers)
        csv_path = Path(data_dir) / "out.csv"
        with mock.patch.object(sec_exhibits, "fetch", stub):
            records, requests = download(rows, data_dir, csv_path=csv_path, headers={}, sleep=lambda s: None,
                                         **kwargs)
        return records, requests, calls, csv_path

    def one_filing(self):
        return pd.DataFrame([{"accession": ACCESSION, "cik": CIK, "accepted_utc": "2026-01-02T10:00:00Z"}])

    def test_fetches_index_then_release_and_saves_both_compressed(self):
        with tempfile.TemporaryDirectory() as folder:
            records, requests, calls, csv_path = self.run_download(
                {INDEX_URL: index_gz(), RELEASE_URL: gzip.compress(RELEASE)}, self.one_filing(), folder)
            self.assertEqual(calls, [INDEX_URL, RELEASE_URL])
            self.assertTrue((Path(folder) / "raw/sec/filing_index" / f"{ACCESSION}-index.htm.gz").exists())
            self.assertTrue((Path(folder) / "raw/sec/exhibits" / f"{ACCESSION}_made-up_ex99d1.htm.gz").exists())
            self.assertEqual(records[0]["status"], "saved")
            self.assertEqual(records[0]["type"], "EX-99.1")
            self.assertEqual(records[0]["size_listed"], 722578)
            self.assertEqual(requests, 2)
            self.assertIn("status", csv_path.read_text(encoding="utf-8").splitlines()[0])

    def test_nothing_is_saved_when_the_answer_is_not_compressed(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):
                self.run_download({INDEX_URL: fixture("sec_index_exhibits.htm").encode("utf-8")},
                                  self.one_filing(), folder)
            self.assertEqual(list(Path(folder).rglob("*.gz")), [])

    def test_a_403_stops_the_run_at_once(self):
        rows = pd.DataFrame([{"accession": ACCESSION, "cik": CIK, "accepted_utc": "2026-01-02T10:00:00Z"},
                             {"accession": "0000000000-26-000009", "cik": "0009999999",
                              "accepted_utc": "2026-01-03T10:00:00Z"}])
        refused = RuntimeError(f"{INDEX_URL} answered 403 Forbidden: ")
        stub, calls = serve({INDEX_URL: refused, f"{ARCHIVES}/0009999999/000000000026000009/0000000000-26-000009-index.htm": index_gz()})
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(sec_exhibits, "fetch", stub):
            with self.assertRaises(Stop):
                download(rows, folder, csv_path=Path(folder) / "out.csv", headers={}, sleep=lambda s: None)
        self.assertEqual(calls, [INDEX_URL])

    def test_a_page_the_sec_does_not_have_is_recorded_and_the_run_goes_on(self):
        other = "0000000000-26-000009"
        rows = pd.DataFrame([{"accession": other, "cik": "0009999999", "accepted_utc": "2026-01-01T10:00:00Z"},
                             {"accession": ACCESSION, "cik": CIK, "accepted_utc": "2026-01-02T10:00:00Z"}])
        gone = f"{ARCHIVES}/9999999/000000000026000009/{other}-index.htm"
        with tempfile.TemporaryDirectory() as folder:
            records, _, calls, _ = self.run_download(
                {gone: RuntimeError(f"{gone} answered 404 Not Found: "), INDEX_URL: index_gz(),
                 RELEASE_URL: RuntimeError(f"{RELEASE_URL} answered 404 Not Found: ")}, rows, folder)
            self.assertEqual(calls, [gone, INDEX_URL, RELEASE_URL])
            self.assertEqual([(r["accession"], r["status"], r["type"]) for r in records],
                             [(other, "missing", ""), (ACCESSION, "missing", "EX-99.1")])
            self.assertEqual(list(Path(folder).rglob("*exhibits*/*")), [])

    def test_another_error_answer_still_ends_the_run(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(RuntimeError, "answered 500"):
                self.run_download({INDEX_URL: RuntimeError(f"{INDEX_URL} answered 500 Server Error: ")}, self.one_filing(), folder)

    def test_a_429_stops_the_run_too(self):
        refused = RuntimeError(f"{INDEX_URL} answered 429 Too Many Requests: ")
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(Stop):
                self.run_download({INDEX_URL: refused}, self.one_filing(), folder)

    def test_the_size_stop_fires_before_any_request(self):
        stub, calls = serve({INDEX_URL: index_gz()})
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(sec_exhibits, "fetch", stub):
            (Path(folder) / "big.bin").write_bytes(b"x" * 100)
            with self.assertRaises(Stop):
                download(self.one_filing(), folder, csv_path=Path(folder) / "out.csv", headers={},
                         sleep=lambda s: None, limit_bytes=10)
        self.assertEqual(calls, [])

    def test_limit_stops_after_n_filings(self):
        rows = pd.DataFrame([{"accession": f"0000000000-26-00000{i}", "cik": CIK,
                              "accepted_utc": f"2026-01-0{i}T10:00:00Z"} for i in range(1, 4)])
        answers = {}
        for i in range(1, 4):
            accession = f"0000000000-26-00000{i}"
            folder_name = accession.replace("-", "")
            answers[f"{ARCHIVES}/1234567/{folder_name}/{accession}-index.htm"] = index_gz()
            answers[f"{ARCHIVES}/1234567/000000000026000001/made-up_ex99d1.htm"] = gzip.compress(RELEASE)
        with tempfile.TemporaryDirectory() as folder:
            records, requests, calls, _ = self.run_download(answers, rows, folder, limit=1)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["accession"], "0000000000-26-000001")

    def test_saved_files_in_either_spelling_are_not_fetched_again(self):
        with tempfile.TemporaryDirectory() as folder:
            index_dir = Path(folder) / "raw/sec/filing_index"
            exhibit_dir = Path(folder) / "raw/sec/exhibits"
            index_dir.mkdir(parents=True)
            exhibit_dir.mkdir(parents=True)
            (index_dir / f"{ACCESSION}-index.htm").write_bytes(fixture("sec_index_exhibits.htm").encode("utf-8"))
            (exhibit_dir / f"{ACCESSION}_made-up_ex99d1.htm.gz").write_bytes(gzip.compress(RELEASE))
            records, requests, calls, _ = self.run_download({}, self.one_filing(), folder)
        self.assertEqual(calls, [])
        self.assertEqual(records[0]["status"], "saved")

    def test_a_filing_with_no_exhibit_is_recorded_not_an_error(self):
        with tempfile.TemporaryDirectory() as folder:
            records, _, calls, _ = self.run_download(
                {INDEX_URL: gzip.compress(fixture("sec_index_no_exhibit.htm").encode("utf-8"))},
                self.one_filing(), folder)
        self.assertEqual(records[0]["status"], "no_exhibit")
        self.assertEqual(calls, [INDEX_URL])

    def test_an_exhibit_that_is_not_text_is_recorded(self):
        pdf_index = fixture("sec_index_exhibits.htm").replace("made-up_ex99d1.htm", "made-up_ex99d1.pdf") \
            .replace("made-up_ex99d2.htm", "made-up_ex99d2.pdf")
        with tempfile.TemporaryDirectory() as folder:
            records, _, calls, _ = self.run_download({INDEX_URL: gzip.compress(pdf_index.encode("utf-8"))},
                                                     self.one_filing(), folder)
        self.assertEqual(records[0]["status"], "not_text")
        self.assertEqual(records[0]["document"], "made-up_ex99d1.pdf")

    def test_an_accession_on_two_company_rows_is_fetched_once(self):
        with tempfile.TemporaryDirectory() as folder:
            path = write_filings(Path(folder), [
                ["A", "AAA", CIK, ACCESSION, "8-K", "2.02,9.01", "2026-01-02T10:00:00Z", "2026-01-02"],
                ["B", "BBB", "0007654321", ACCESSION, "8-K", "2.02,9.01", "2026-01-02T10:00:00Z", "2026-01-02"],
            ])
            rows = filings(path)
        self.assertEqual(len(rows), 1)
        self.assertEqual(list(rows["accession"]), [ACCESSION])


class FilingChoice(unittest.TestCase):
    def test_only_8k_with_item_202_exactly_and_oldest_first(self):
        with tempfile.TemporaryDirectory() as folder:
            path = write_filings(Path(folder), [
                ["A", "AAA", CIK, "0000000000-26-000003", "8-K", " 2.02 , 9.01", "2026-03-01T10:00:00Z", "2026-03-01"],
                ["A", "AAA", CIK, "0000000000-26-000002", "8-K", "2.021,9.01", "2026-02-01T10:00:00Z", "2026-02-01"],
                ["A", "AAA", CIK, "0000000000-26-000001", "8-K/A", "2.02", "2026-01-01T10:00:00Z", "2026-01-01"],
                ["A", "AAA", CIK, "0000000000-26-000004", "8-K", "7.01", "2026-04-01T10:00:00Z", "2026-04-01"],
            ])
            rows = filings(path)
        self.assertEqual(list(rows["accession"]), ["0000000000-26-000003"])


class TextCommand(unittest.TestCase):
    def test_reads_a_gz_and_a_plain_release_one_row_each(self):
        second = "0000000000-26-000002"
        with tempfile.TemporaryDirectory() as folder:
            data = Path(folder)
            index_dir = data / "raw/sec/filing_index"
            exhibit_dir = data / "raw/sec/exhibits"
            index_dir.mkdir(parents=True)
            exhibit_dir.mkdir(parents=True)
            (index_dir / f"{ACCESSION}-index.htm.gz").write_bytes(index_gz())
            (exhibit_dir / f"{ACCESSION}_made-up_ex99d1.htm.gz").write_bytes(gzip.compress(RELEASE))
            (index_dir / f"{second}-index.htm").write_bytes(fixture("sec_index_exhibits.htm").encode("utf-8"))
            (exhibit_dir / f"{second}_made-up_ex99d1.htm").write_bytes(RELEASE)
            third, fourth = "0000000000-26-000003", "0000000000-26-000004"
            (index_dir / f"{third}-index.htm").write_bytes(fixture("sec_index_no_exhibit.htm").encode("utf-8"))
            (index_dir / f"{fourth}-index.htm").write_bytes(fixture("sec_index_exhibits.htm").encode("utf-8"))
            rows = pd.DataFrame([{"accession": ACCESSION}, {"accession": second}, {"accession": third},
                                 {"accession": fourth}, {"accession": "0000000000-26-000009"}])
            table = text_rows(rows, data)
            again, state = sec_exhibits.read_all(rows, data)
        pd.testing.assert_frame_equal(again, table)
        # the third's page lists no exhibit 99; the fourth's release and the fifth's page are not saved yet
        self.assertEqual(state.values.tolist(), [[ACCESSION, "saved"], [second, "saved"], [third, "no_exhibit"],
                                                 [fourth, "pending"], ["0000000000-26-000009", "pending"]])
        self.assertEqual(list(table["accession"]), [ACCESSION, second])
        self.assertEqual(list(table["type"]), ["EX-99.1", "EX-99.1"])
        self.assertTrue(all("Made-up Corp reports results." in text for text in table["text"]))
        self.assertEqual(list(table["chars"]), [len("Made-up Corp reports results.")] * 2)


if __name__ == "__main__":
    unittest.main()

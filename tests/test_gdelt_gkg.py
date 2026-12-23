"""gdelt_gkg.py on a hand-made GKG file and made-up aliases and members: no network."""
import gzip
import hashlib
import io
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import pandas as pd

from stockwatch import gdelt_gkg

FIXTURE = Path(__file__).parent / "fixtures" / "gdelt_gkg_sample.zip"
BODY = FIXTURE.read_bytes()
MD5 = hashlib.md5(BODY).hexdigest()
URL = "http://data.gdeltproject.org/gdeltv2/20190305020000.gkg.csv.zip"

ALIASES = pd.DataFrame([
    # alias, company, cik, from, to, phrase, decision, reason
    ("boeing", "BA", "1", "", "", "Boeing", "keep", "r"),
    ("apple", "AAPL", "2", "", "", "Apple", "keep", "r"),
    ("walmart", "WMT", "3", "2019-03-05", "", "Walmart", "keep", "r"),     # a name taken on later
    ("visa", "V", "4", "", "", "Visa", "drop", "r"),
    ("alphabet", "GOOG", "5", "", "", "Alphabet", "keep", "r"),
    ("alphabet", "GOOGL", "5", "", "", "Alphabet", "keep", "r"),
    ("facebook", "META", "6", "", "", "Facebook", "keep", "r"),
    ("meta platforms", "META", "6", "", "", "Meta Platforms", "keep", "r"),
], columns=gdelt_gkg.ALIAS_COLUMNS)
MEMBERS = pd.DataFrame({"company": ["BA", "AAPL", "WMT", "V", "GOOG", "GOOGL", "META"],
                        "ticker": ["BA", "AAPL", "WMT", "V", "GOOG", "GOOGL", "FB"]})


def lookup_on(seen):
    def lookup(day):
        seen.append(day)
        return gdelt_gkg.aliases_on(ALIASES, MEMBERS, day)
    return lookup


class Names(unittest.TestCase):
    def test_norm_drops_case_punctuation_and_company_words(self):
        self.assertEqual(gdelt_gkg.norm("The Boeing Company"), "boeing")
        self.assertEqual(gdelt_gkg.norm("AT&T Inc."), "at and t")
        self.assertEqual(gdelt_gkg.norm("McDonald's Corp"), "mcdonalds")
        self.assertEqual(gdelt_gkg.norm("Johnson & Johnson"), "johnson and johnson")
        # "companies" and "limited" stay, or these would be a surname and a common word
        self.assertEqual(gdelt_gkg.norm("Williams Companies, Inc."), "williams companies")
        self.assertEqual(gdelt_gkg.norm("Limited Brands"), "limited brands")

    def test_orgs_of_takes_the_offset_only_when_it_is_a_number(self):
        self.assertEqual(gdelt_gkg.orgs_of("Apple, Inc,12;Apple, Inc,40;Boeing;Boeing, Co"),
                         [("Apple, Inc", [12, 40]), ("Boeing", [None]), ("Boeing, Co", [None])])

    def test_build_aliases_with_hand_decisions(self):
        names = pd.DataFrame([
            ("V", "4", "VISA INC.", "", "", "Visa Inc.", "", ""),       # unflagged: dropped by the hand list
            ("AAPL", "2", "Apple Inc.", "", "", "Apple", "common_word", ""),
            ("KEY", "6", "SOCIETY CORP", "1990-01-01", "1994-03-01", "Silly Thing", "common_word", ""),
            ("TT", "8", "Ingersoll-Rand plc", "2009-07-01", "2020-02-24", "Ingersoll-Rand", "", ""),
            ("HPQ", "7", "HP INC", "", "", "HP", "acronym", ""),
            ("BA", "1", "BOEING CO", "", "", "Boeing", "", ""),
            ("GOOGL", "5", "Alphabet Inc.", "", "", "Alphabet", "", ""),
            ("GOOG", "5", "Alphabet Inc.", "", "", "Alphabet", "", ""),
        ], columns=["company", "cik", "sec_name", "from", "to", "phrase", "flag", "note"])
        table = gdelt_gkg.build_aliases(names).set_index(["alias", "company"])
        self.assertEqual(table.loc[("visa", "V"), "decision"], "drop")
        self.assertEqual(table.loc[("apple", "AAPL"), "decision"], "keep")
        self.assertEqual(table.loc[("silly thing", "KEY"), "decision"], "drop")
        # a former name ends with the SEC's record of it, and starts unbounded: membership decides
        self.assertEqual(tuple(table.loc[("silly thing", "KEY"), ["from", "to"]]), ("", "1994-03-01"))
        self.assertEqual(tuple(table.loc[("boeing", "BA"), ["from", "to"]]), ("", ""))
        self.assertEqual(table.loc[("hp", "HPQ"), "decision"], "drop")
        self.assertEqual(table.loc[("boeing", "BA"), "decision"], "keep")
        # a dropped short form keeps its full name
        self.assertEqual(table.loc[("visa inc", "V"), "decision"], "keep")
        # no invented forms, and a former name gets no full name: other firms may use it
        self.assertNotIn(("visa corporation", "V"), table.index)
        self.assertNotIn("society corp", table.index.get_level_values(0))
        # a brand added by hand reaches every company key of its filer
        self.assertEqual(sorted(table.loc["google"].index), ["GOOG", "GOOGL"])
        self.assertTrue((table["reason"] != "").all())
        # a name that meant this member only for a span carries the span
        self.assertEqual(tuple(table.loc[("ingersoll rand", "TT"), ["from", "to"]]), ("", "2020-02-23"))

    def test_load_aliases_refuses_a_row_without_reason_or_decision(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "a.csv"
            for bad in (ALIASES.assign(reason=""), ALIASES.assign(decision="maybe")):
                bad.to_csv(path, index=False)
                with self.assertRaises(ValueError):
                    gdelt_gkg.load_aliases(path)
            ALIASES.to_csv(path, index=False)
            self.assertEqual(len(gdelt_gkg.load_aliases(path)), len(ALIASES))

    def test_aliases_on_a_day_members_only_one_ticker_per_filer(self):
        got = gdelt_gkg.aliases_on(ALIASES, MEMBERS, "2019-03-04")
        self.assertEqual(got, {"boeing": [("BA", "BA")], "apple": [("AAPL", "AAPL")], "alphabet": [("GOOG", "GOOG")],
                               "facebook": [("FB", "META")], "meta platforms": [("FB", "META")]})
        self.assertIn("walmart", gdelt_gkg.aliases_on(ALIASES, MEMBERS, "2019-03-05"))
        # a company that is not a member that day matches nothing
        self.assertNotIn("boeing", gdelt_gkg.aliases_on(ALIASES, MEMBERS[MEMBERS["company"] != "BA"], "2019-03-04"))


class Files(unittest.TestCase):
    def test_master_entries_takes_the_gkg_files_of_the_days(self):
        lines = [f"10 aa http://x/gdeltv2/20190303234500.gkg.csv.zip",
                 f"11 bb http://x/gdeltv2/20190304000000.export.CSV.zip",
                 f"12 cc http://x/gdeltv2/20190304000000.gkg.csv.zip",
                 f"13 dd http://x/gdeltv2/20190304234500.gkg.csv.zip",
                 "",
                 f"14 ee http://x/gdeltv2/20190305000000.gkg.csv.zip"]
        got = gdelt_gkg.master_entries(lines, "2019-03-04", "2019-03-04")
        self.assertEqual(got["stamp"].tolist(), ["20190304000000", "20190304234500"])
        self.assertEqual(got["size_listed"].tolist(), [12, 13])

    def test_check_zip_refuses_a_wrong_size_or_md5(self):
        self.assertTrue(gdelt_gkg.check_zip(BODY, len(BODY), MD5).startswith(b"20190305020000-0"))
        with self.assertRaisesRegex(ValueError, "size"):
            gdelt_gkg.check_zip(BODY, len(BODY) + 1, MD5)
        with self.assertRaisesRegex(ValueError, "MD5"):
            gdelt_gkg.check_zip(BODY, len(BODY), "0" * 32)

    def test_parse_the_fields_and_count_bad_rows(self):
        records, bad = gdelt_gkg.parse(gdelt_gkg.check_zip(BODY, len(BODY), MD5))
        self.assertEqual(bad, 1)
        self.assertEqual(len(records), 3)
        first = records.iloc[0]
        # each name once, in order of first appearance, with all its offsets
        self.assertEqual(first["orgs"], [("Boeing", [10, 90]), ("The Boeing Company", [40]), ("Visa", [55])])
        # the publication time as UTC text; a malformed one (a date only) is left blank
        self.assertEqual(first["pub_utc"], "2019-03-05T01:55:00Z")
        self.assertEqual(records.iloc[1]["pub_utc"], "")
        self.assertEqual((first["tone"], first["pos"], first["neg"], first["polarity"], first["wordcount"]),
                         ("-2.5", "1.0", "3.5", "4.5", "250"))
        self.assertEqual(first["title"], "Boeing shares fall")
        self.assertEqual(records.iloc[1]["title"], "")
        self.assertEqual(str(records["seen_utc"].dt.tz), "UTC")
        self.assertEqual(first["seen_utc"], pd.Timestamp("2019-03-05 02:00", tz="UTC"))

    def test_match_on_the_new_york_day_once_per_ticker(self):
        records, _ = gdelt_gkg.parse(gdelt_gkg.check_zip(BODY, len(BODY), MD5))
        seen = []
        got = gdelt_gkg.match(records, lookup_on(seen))
        # 02:00 UTC on the 5th is the 4th in New York: Walmart's name is not taken yet, Visa is dropped
        self.assertEqual(set(seen), {"2019-03-04"})
        self.assertEqual(list(zip(got["record_id"], got["ticker"], got["matched_org"])),
                         [("20190305020000-0", "BA", "Boeing"), ("20190305020000-1", "FB", "Facebook"),
                          ("20190305020000-1", "AAPL", "Apple Inc")])
        self.assertEqual(list(got.columns), gdelt_gkg.OUT_COLUMNS)
        # Boeing three times under two names, first at 10, and named in the URL; Facebook a platform
        self.assertEqual(got[["mentions", "first_offset", "platform", "url_names"]].values.tolist(),
                         [[3, 10, False, True], [1, 2, True, False], [1, 5, False, False]])

    def test_a_platform_name_with_the_company_name_is_not_a_platform_row(self):
        records = pd.DataFrame({"record_id": ["r"], "source": ["s"], "url": ["https://x/meta-platforms-results"],
                                "orgs": [[("Facebook", [30]), ("Meta Platforms", [4, None])]], "pub_utc": [""],
                                "tone": ["0"], "pos": ["0"], "neg": ["0"], "polarity": ["0"], "wordcount": ["1"],
                                "title": ["t"], "seen_utc": [pd.Timestamp("2019-03-05 15:00", tz="UTC")]})
        got = gdelt_gkg.match(records, lookup_on([])).iloc[0]
        self.assertEqual((got["matched_org"], got["mentions"], got["first_offset"], got["platform"], got["url_names"]),
                         ("Meta Platforms", 3, 4, False, True))
        # an alias inside a longer word of the URL does not count
        records = records.assign(url=["https://x/pineapple-cake"], orgs=[[("Apple Inc", [1])]])
        self.assertFalse(gdelt_gkg.match(records, lookup_on([])).iloc[0]["url_names"])
        # the URL's words are made as the aliases are: an apostrophe is dropped, not a space
        records = records.assign(url=["https://x/mcdonald's-earnings"], orgs=[[("McDonald's", [1])]])
        got = gdelt_gkg.match(records, lambda day: {"mcdonalds": [("MCD", "MCD")]}).iloc[0]
        self.assertTrue(got["url_names"])


class Run(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.out = Path(self.temp.name)
        (self.out / "parts").mkdir()
        self.entry = pd.Series({"url": URL, "stamp": "20190305020000", "size_listed": len(BODY), "md5_listed": MD5})

    def tearDown(self):
        self.temp.cleanup()

    def entry_tuple(self, **change):
        return next(pd.DataFrame([{**self.entry.to_dict(), **change}]).itertuples(index=False))

    def test_a_file_that_fails_once_is_tried_again(self):
        answers = [ConnectionError("dropped"), BODY]

        def fetch(url):
            answer = answers.pop(0)
            if isinstance(answer, Exception):
                raise answer
            return answer
        row = gdelt_gkg.process(self.entry_tuple(), self.out, lookup_on([]), fetch=fetch, sleep=lambda s: None)
        self.assertEqual((row["status"], row["error"], row["rows_read"], row["rows_bad"], row["rows_kept"]),
                         ("ok", "", 3, 1, 3))
        self.assertEqual(row["bytes_read"], len(BODY))
        with gzip.open(self.out / "parts" / "20190305020000.csv.gz", "rt", encoding="utf-8") as handle:
            part = pd.read_csv(handle, dtype=str)
        self.assertEqual(part["seen_utc"].tolist(), ["2019-03-05T02:00:00Z"] * 3)

    def test_a_file_with_no_match_is_ok_and_keeps_an_empty_part(self):
        row = gdelt_gkg.process(self.entry_tuple(), self.out, lambda day: {}, fetch=lambda url: BODY,
                                sleep=lambda s: None)
        self.assertEqual((row["status"], row["rows_kept"]), ("ok", 0))
        with gzip.open(self.out / "parts" / "20190305020000.csv.gz", "rt", encoding="utf-8") as handle:
            self.assertEqual(handle.readline().strip().split(","), gdelt_gkg.OUT_COLUMNS)

    def test_a_full_name_matches_where_the_short_form_is_dropped(self):
        records = pd.DataFrame({"record_id": ["r"], "source": ["s"], "url": ["u"], "orgs": [[("Visa Inc", [1]), ("Visa", [9])]], "pub_utc": [""],
                                "tone": ["0"], "pos": ["0"], "neg": ["0"], "polarity": ["0"], "wordcount": ["1"],
                                "title": ["t"], "seen_utc": [pd.Timestamp("2019-03-05 15:00", tz="UTC")]})
        got = gdelt_gkg.match(records, lambda day: {"visa inc": [("V", "V")]})
        self.assertEqual(list(zip(got["ticker"], got["matched_org"])), [("V", "Visa Inc")])

    def test_a_file_whose_md5_never_matches_is_written_down_as_failed(self):
        row = gdelt_gkg.process(self.entry_tuple(md5_listed="0" * 32), self.out, lookup_on([]),
                                fetch=lambda url: BODY, sleep=lambda s: None)
        self.assertEqual(row["status"], "failed")
        self.assertIn(f"try {gdelt_gkg.TRIES}: ValueError: MD5", row["error"])
        self.assertEqual(row["bytes_read"], gdelt_gkg.TRIES * len(BODY))
        self.assertFalse((self.out / "parts" / "20190305020000.csv.gz").exists())

    def test_run_resumes_and_joins_a_day_only_when_every_file_is_ok(self):
        other = URL.replace("020000", "021500")
        lines = [f"{len(BODY)} {MD5} {URL}", f"{len(BODY)} {'0' * 32} {other}"]
        calls = []

        def fake_get(url, headers, **kwargs):
            calls.append(url)
            return BODY
        with mock.patch.object(gdelt_gkg, "get", fake_get), mock.patch.object(gdelt_gkg.time, "sleep"), \
                mock.patch("builtins.print"):
            with self.assertRaises(SystemExit):     # the second file never matches its MD5
                gdelt_gkg.run("2019-03-05", "2019-03-05", self.out, lines=lines, lookup=lookup_on([]), tables="a")
            self.assertFalse((self.out / "2019-03-05.csv.gz").exists())
            self.assertEqual(calls.count(URL), 1)
            # the list is corrected: the run reads only the failed file again, then joins the day
            calls.clear()
            lines[1] = f"{len(BODY)} {MD5} {other}"
            manifest = gdelt_gkg.run("2019-03-05", "2019-03-05", self.out, lines=lines, lookup=lookup_on([]), tables="a")
        self.assertEqual(calls, [other])
        # every read is kept in the file; the run gives each file's latest line
        self.assertEqual(gdelt_gkg.read_manifest(self.out / "manifest.csv")["status"].tolist(), ["ok", "failed", "ok"])
        self.assertEqual(manifest["status"].tolist(), ["ok", "ok"])
        with gzip.open(self.out / "2019-03-05.csv.gz", "rt", encoding="utf-8") as handle:
            day = pd.read_csv(handle, dtype=str)
        # the same records in both files count once
        self.assertEqual(day["ticker"].tolist(), ["BA", "FB", "AAPL"])
        # the day is written and checked: its parts are gone, its tables noted
        self.assertEqual(list((self.out / "parts").iterdir()), [])
        self.assertEqual((self.out / "2019-03-05.tables").read_text(encoding="utf-8"),
                         "a\n20190305020000,20190305021500\n")

    def test_a_file_listed_after_its_day_was_joined_is_joined_too(self):
        later = URL.replace("020000", "023000")
        lines = [f"{len(BODY)} {MD5} {URL}"]
        calls = []

        def fake_get(url, headers, **kwargs):
            calls.append(url)
            return BODY
        with mock.patch.object(gdelt_gkg, "get", fake_get), mock.patch("builtins.print"):
            gdelt_gkg.run("2019-03-05", "2019-03-05", self.out, lines=lines, lookup=lookup_on([]), tables="a")
            lines.append(f"{len(BODY)} {MD5} {later}")
            gdelt_gkg.run("2019-03-05", "2019-03-05", self.out, lines=lines, lookup=lookup_on([]), tables="a")
        # the first file's part was deleted at the first join, so both are read again and joined
        self.assertEqual(calls, [URL, URL, later])
        note = (self.out / "2019-03-05.tables").read_text(encoding="utf-8")
        self.assertEqual(note, "a\n20190305020000,20190305023000\n")
        self.assertEqual(list((self.out / "parts").iterdir()), [])

    def test_a_manifest_with_fewer_columns_is_read_and_rewritten(self):
        path = self.out / "manifest.csv"
        path.write_text(",".join(gdelt_gkg.MANIFEST_COLUMNS[:-1]) + "\n" + ",".join(["u"] + ["1"] * 11) + "\n",
                        encoding="utf-8")
        gdelt_gkg._append(path, dict.fromkeys(gdelt_gkg.MANIFEST_COLUMNS, "2"))
        got = gdelt_gkg.read_manifest(path)
        self.assertEqual(got["tables"].tolist(), ["", "2"])
        self.assertEqual(path.read_text(encoding="utf-8").splitlines()[0], ",".join(gdelt_gkg.MANIFEST_COLUMNS))

    def test_a_day_file_of_another_run_is_removed_when_the_day_is_not_complete(self):
        stale = self.out / "2019-03-05.csv.gz"
        stale.write_bytes(b"old")
        lines = [f"{len(BODY)} {'0' * 32} {URL}"]
        with mock.patch.object(gdelt_gkg, "get", lambda url, headers, **kw: BODY), \
                mock.patch.object(gdelt_gkg.time, "sleep"), mock.patch("builtins.print"):
            with self.assertRaises(SystemExit):
                gdelt_gkg.run("2019-03-05", "2019-03-05", self.out, lines=lines, lookup=lookup_on([]), tables="c")
        self.assertFalse(stale.exists())

    def test_a_part_matched_with_other_tables_is_read_again(self):
        lines = [f"{len(BODY)} {MD5} {URL}"]
        calls = []

        def fake_get(url, headers, **kwargs):
            calls.append(url)
            return BODY
        with mock.patch.object(gdelt_gkg, "get", fake_get), mock.patch("builtins.print"):
            for tables in ("a", "a", "b", "b", "a"):
                gdelt_gkg.run("2019-03-05", "2019-03-05", self.out, lines=lines, lookup=lookup_on([]), tables=tables)
        # back to "a": the part was overwritten under "b", so the file is read again
        self.assertEqual(calls, [URL, URL, URL])

    def test_the_master_list_is_saved_once_and_reused_while_it_covers_the_range(self):
        bodies = []

        def fetch(url):
            bodies.append(url)
            return f"{len(BODY)} {MD5} {URL}\n".encode()
        first = gdelt_gkg.master_copy(self.out, "2019-03-10", today="2026-12-20", fetch=fetch)
        again = gdelt_gkg.master_copy(self.out, "2019-03-10", today="2026-12-21", fetch=fetch)
        self.assertEqual((first.name, again, len(bodies)), ("masterfilelist_2026-12-20.txt", first, 1))
        # a copy taken the day after a range may lack its last files: a newer copy is taken
        newer = gdelt_gkg.master_copy(self.out, "2026-12-19", today="2026-12-21", fetch=fetch)
        self.assertEqual((newer.name, len(bodies)), ("masterfilelist_2026-12-21.txt", 2))
        with self.assertRaises(ValueError):
            gdelt_gkg.master_copy(self.out, "2026-12-21", today="2026-12-22", fetch=lambda url: b"<html>")

    def test_probe_measures_a_file_and_keeps_nothing(self):
        lines = [f"{len(BODY)} {MD5} {URL}"]
        got = gdelt_gkg.probe(["20190305020000"], self.out, lines=lines, fetch=lambda url: BODY).iloc[0]
        self.assertEqual((got["rows"], got["bad"], got["title_share"], got["pub_share"], got["pub_late"]),
                         (3, 1, round(2 / 3, 3), round(1 / 3, 3), 0))
        self.assertEqual(list((self.out / "parts").iterdir()), [])
        with self.assertRaises(SystemExit):
            gdelt_gkg.probe(["20250121000000"], self.out, lines=lines, fetch=lambda url: BODY)

    def test_probe_counts_a_publication_time_well_after_the_time_seen(self):
        fields = [""] * 27
        fields[:5] = ["r1", "20190305020000", "1", "s", "u"]
        late, fine = list(fields), list(fields)
        late[26] = "<PAGE_PRECISEPUBTIMESTAMP>20190305021000</PAGE_PRECISEPUBTIMESTAMP>"
        fine[26] = "<PAGE_PRECISEPUBTIMESTAMP>20190305020400</PAGE_PRECISEPUBTIMESTAMP>"
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("20190305020000.gkg.csv", "\t".join(late) + "\n" + "\t".join(fine) + "\n")
        body = buffer.getvalue()
        lines = [f"{len(body)} {hashlib.md5(body).hexdigest()} {URL}"]
        got = gdelt_gkg.probe(["20190305020000"], self.out, lines=lines, fetch=lambda url: body).iloc[0]
        self.assertEqual((got["pub_share"], got["pub_late"]), (1.0, 1))

    def test_no_day_of_the_locked_period_is_read(self):
        lines = [f"{len(BODY)} {MD5} http://x/gdeltv2/20250121000000.gkg.csv.zip"]
        with self.assertRaisesRegex(SystemExit, "no file from 2025-01-21 on"), \
                mock.patch.object(gdelt_gkg, "get", side_effect=AssertionError("a file was read")):
            gdelt_gkg.run("2025-01-21", "2025-01-21", self.out, lines=lines, lookup=lookup_on([]), tables="a")


if __name__ == "__main__":
    unittest.main()

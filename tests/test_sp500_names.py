import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from stockwatch import sp500_names
from stockwatch.sp500_names import COMMON_WORDS, build, eras, flag_for, phrase, write_draft

# Real names from the saved SEC files (sp500_ciks.csv and data/raw/sec/submissions), with the phrase
# the rule gives. Two outputs are not what a newspaper writes, and are kept as the rule's known misses:
# "Jpmorgan Chase" (JPMorgan) and "Mcdonalds" (McDonald's), and "Ebay" (eBay).
PHRASES = [
    ("INTERNATIONAL BUSINESS MACHINES CORP", "International Business Machines"),
    ("AT&T INC.", "AT&T"),
    ("3M CO", "3M"),
    ("COCA COLA CO", "Coca Cola"),
    ("PROCTER & GAMBLE Co", "Procter & Gamble"),
    ("JPMORGAN CHASE & CO", "Jpmorgan Chase"),
    ("T-Mobile US, Inc.", "T-Mobile US"),
    ("BERKSHIRE HATHAWAY INC", "Berkshire Hathaway"),
    ("Alphabet Inc.", "Alphabet"),
    ("Meta Platforms, Inc.", "Meta Platforms"),
    ("Facebook Inc", "Facebook"),
    ("AIR PRODUCTS & CHEMICALS INC /DE/", "AIR Products & Chemicals"),  # a three-letter capital is kept as an acronym
    ("Air Products & Chemicals, Inc.", "Air Products & Chemicals"),
    ("Apple Inc.", "Apple"),
    ("NORWEST CORP", "Norwest"),
    ("CBS CORP", "CBS"),
    ("ACE LTD", "ACE"),
    ("EBAY INC", "Ebay"),
    ("MCDONALDS CORP", "Mcdonalds"),
    ("Jefferies Financial Group Inc.", "Jefferies Financial"),
    ("Ceridian HCM Holding Inc.", "Ceridian HCM"),
    ("Nielsen Holdings B.V.", "Nielsen Holdings B.V."),
    ("GE HealthCare Technologies Inc.", "GE HealthCare Technologies"),
    ("UNITED PARCEL SERVICE INC", "United Parcel Service"),
    ("Valaris Ltd", "Valaris"),
    ("TEXAS INSTRUMENTS INC", "Texas Instruments"),
    ("ROLLINS INC", "Rollins"),
    ("FREEPORT-MCMORAN INC", "Freeport-Mcmoran"),
    ("WABTEC CORP", "Wabtec"),
    ("ALTRIA GROUP INC", "Altria"),
    ("Os76, Inc.", "Os76"),
    ("GAP INC", "GAP"),
    ("Hewlett Packard Enterprise Co", "Hewlett Packard Enterprise"),
]


def submissions(folder: Path, cik: str, name: str, former=(), day="2026-12-19") -> None:
    data = {"name": name, "formerNames": [{"name": n, "from": f, "to": t} for n, f, t in former], "filings": {}}
    (folder / f"CIK{cik}_{day}.json").write_text(json.dumps(data), encoding="utf-8")


class Phrase(unittest.TestCase):
    def test_the_rule_on_real_names(self):
        for sec_name, expected in PHRASES:
            with self.subTest(sec_name=sec_name):
                self.assertEqual(phrase(sec_name), expected)

    def test_a_leading_the_and_repeated_legal_words_are_dropped(self):
        self.assertEqual(phrase("The Acme Holdings Group Inc"), "Acme")
        self.assertEqual(phrase("  Acme   Widgets  Co., Ltd.  "), "Acme Widgets")


class Flags(unittest.TestCase):
    def test_a_common_word_is_flagged_and_a_capital_short_name_is_an_acronym(self):
        self.assertEqual(flag_for("Apple"), "common_word")
        self.assertEqual(flag_for("GAP"), "common_word")
        self.assertEqual(flag_for("CBS"), "acronym")
        self.assertEqual(flag_for("Nike"), "")
        self.assertEqual(flag_for("Facebook"), "")
        self.assertEqual(flag_for("American Tower"), "")

    def test_the_common_word_list_holds_one_word_each(self):
        for word in COMMON_WORDS:
            with self.subTest(word=word):
                self.assertNotIn(" ", word)


class Eras(unittest.TestCase):
    def test_former_names_then_the_current_name_from_the_last_change(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "CIK0000000001_2026-12-19.json"
            submissions(Path(folder), "0000000001", "Foo Inc.",
                        [("OLD FOO CO", "2000-01-01T05:00:00.000Z", "2005-06-01T04:00:00.000Z")])
            self.assertEqual(eras(path, "", ""), [("OLD FOO CO", "2000-01-01", "2005-06-01"),
                                                 ("Foo Inc.", "2005-06-01", "")])

    def test_a_name_with_no_former_names_has_blank_dates(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "CIK0000000002_2026-12-19.json"
            submissions(Path(folder), "0000000002", "Bar Corp")
            self.assertEqual(eras(path, "", ""), [("Bar Corp", "", "")])

    def test_eras_are_clipped_to_the_cik_span(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "CIK0000000001_2026-12-19.json"
            submissions(Path(folder), "0000000001", "Foo Inc.",
                        [("OLD FOO CO", "2000-01-01T05:00:00.000Z", "2005-06-01T04:00:00.000Z")])
            self.assertEqual(eras(path, "2003-01-01", "2010-01-01"), [("OLD FOO CO", "2003-01-01", "2005-06-01"),
                                                                     ("Foo Inc.", "2005-06-01", "2010-01-01")])
            self.assertEqual(eras(path, "2006-01-01", ""), [("Foo Inc.", "2006-01-01", "")])


class Build(unittest.TestCase):
    def ciks(self) -> pd.DataFrame:
        return pd.DataFrame([
            {"company": "FOO", "cik": "0000000001", "cik_from": "", "cik_to": "", "sec_name": "Foo Inc.",
             "how": "ticker list", "note": ""},
            {"company": "BAR", "cik": "", "cik_from": "", "cik_to": "", "sec_name": "", "how": "",
             "note": "a bank: no SEC filer"},
        ], dtype=str)

    def test_one_row_per_name_era_and_one_row_for_a_company_with_no_sec_filer(self):
        with tempfile.TemporaryDirectory() as folder:
            submissions(Path(folder), "0000000001", "Foo Inc.",
                        [("FOOBAR INDUSTRIES CO", "2000-01-01T05:00:00.000Z", "2005-06-01T04:00:00.000Z")])
            table = build(self.ciks(), Path(folder))
        self.assertEqual(list(table["company"]), ["BAR", "FOO", "FOO"])
        self.assertEqual(list(table["sec_name"]), ["", "FOOBAR INDUSTRIES CO", "Foo Inc."])
        self.assertEqual(list(table["phrase"]), ["", "Foobar Industries", "Foo"])
        self.assertEqual(list(table["flag"]), ["no_sec", "", ""])
        self.assertEqual(table.iloc[0]["note"], "a bank: no SEC filer")

    def test_the_draft_is_written_with_lf_line_endings(self):
        with tempfile.TemporaryDirectory() as folder:
            submissions(Path(folder), "0000000001", "Foo Inc.")
            table = build(self.ciks(), Path(folder))
            path = Path(folder) / "draft.csv"
            write_draft(table, path)
            raw = path.read_bytes()
            written = pd.read_csv(path, dtype=str, keep_default_na=False)
        self.assertNotIn(b"\r", raw)
        self.assertEqual(written.columns.tolist(), sp500_names.COLUMNS)


if __name__ == "__main__":
    unittest.main()

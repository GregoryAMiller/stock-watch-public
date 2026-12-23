import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from stockwatch import model_prices, sp500_filings, sp500_industries
from stockwatch.sp500_industries import COLUMNS, build, division, load_industries, write_industries


def cik_row(company: str, cik: str, cik_from: str = "", cik_to: str = "", note: str = "") -> dict:
    return {"company": company, "cik": cik, "cik_from": cik_from, "cik_to": cik_to,
            "sec_name": f"{company} SEC" if cik else "", "how": "by hand" if cik else "", "note": note}


def filer(folder: Path, cik: str, sic: str) -> None:
    data = {"name": cik, "sic": sic, "sicDescription": f"SIC {sic}", "filings": {"files": []}}
    (folder / f"CIK{cik}_2026-12-19.json").write_text(json.dumps(data), encoding="utf-8")


def ciks_table(rows: list) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=sp500_filings.CIK_COLUMNS)


def companies_with_sic(folder: Path, prefix: str, count: int, sic: str, first: int) -> list:
    rows = []
    for number in range(first, first + count):
        cik = f"{number:010d}"
        filer(folder, cik, sic)
        rows.append(cik_row(f"{prefix}{number}", cik))
    return rows


class Division(unittest.TestCase):
    def test_a_major_group_with_no_division_is_an_error(self):
        with self.assertRaises(ValueError):
            division("18")

    def test_a_major_group_maps_to_its_division_range(self):
        self.assertEqual(division("28"), "20-39")
        self.assertEqual(division("63"), "60-67")
        self.assertEqual(division("96"), "91-99")


class Build(unittest.TestCase):
    def test_a_major_group_of_eight_companies_keeps_its_two_digits_and_a_smaller_one_merges(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            rows = companies_with_sic(path, "C", 8, "2834", 1) + companies_with_sic(path, "S", 7, "2100", 100)
            table = build(ciks_table(rows), path).set_index("company")
        self.assertEqual(table.at["C1", "group"], "28")
        self.assertEqual(table.at["C1", "group_name"], "Chemicals and allied products")
        self.assertEqual(table.at["S100", "group"], "20-39")
        self.assertEqual(table.at["S100", "group_name"], "Manufacturing")

    def test_several_ciks_take_the_latest_window_and_say_so_when_the_sics_differ(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            filer(path, "0000000010", "1000")
            filer(path, "0000000011", "2834")
            filer(path, "0000000020", "3571")
            filer(path, "0000000021", "3571")
            rows = [cik_row("MOVED", "0000000010", cik_to="2010-01-01"),
                    cik_row("MOVED", "0000000011", cik_from="2010-01-02"),
                    cik_row("SAME", "0000000020", cik_to="2010-01-01"),
                    cik_row("SAME", "0000000021", cik_from="2010-01-02")]
            table = build(ciks_table(rows), path).set_index("company")
        self.assertEqual(table.at["MOVED", "cik"], "0000000011")
        self.assertEqual(table.at["MOVED", "sic"], "2834")
        self.assertEqual(table.at["MOVED", "note"], "CIK 0000000010 has SIC 1000, not used: its window is not the latest")
        self.assertEqual(table.at["SAME", "cik"], "0000000021")
        self.assertEqual(table.at["SAME", "note"], "")

    def test_an_open_window_is_later_than_a_closed_one(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            filer(path, "0000000030", "1000")
            filer(path, "0000000031", "2834")
            rows = [cik_row("OPEN", "0000000030", cik_from="2015-01-01"),
                    cik_row("OPEN", "0000000031", cik_to="2014-12-31")]
            table = build(ciks_table(rows), path).set_index("company")
        self.assertEqual(table.at["OPEN", "cik"], "0000000030")

    def test_a_blank_cik_is_a_bank_with_the_reason_in_note(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            rows = companies_with_sic(path, "B", 7, "6021", 1)
            rows.append(cik_row("FRC", "", note="a bank: filed with the FDIC, not the SEC"))
            table = build(ciks_table(rows), path).set_index("company")
        self.assertEqual(table.at["FRC", "cik"], "")
        self.assertEqual(table.at["FRC", "sic"], "")
        self.assertEqual(table.at["FRC", "group"], "60")
        self.assertEqual(table.at["FRC", "note"], "a bank: filed with the FDIC, not the SEC")

    def test_a_file_with_no_sic_is_group_none(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            filer(path, "0000000040", "")
            table = build(ciks_table([cik_row("NOSIC", "0000000040")]), path).set_index("company")
        self.assertEqual(table.at["NOSIC", "group"], "none")
        self.assertEqual(table.at["NOSIC", "group_name"], "No SIC on file")
        self.assertEqual(table.at["NOSIC", "note"], "the SEC file has no SIC")


class Load(unittest.TestCase):
    def full_table(self) -> pd.DataFrame:
        keys = sorted(set(model_prices.load_companies()["company"]))
        return pd.DataFrame({"company": keys, "cik": "", "sic": "", "sic_description": "", "group": "none",
                             "group_name": "No SIC on file", "note": ""}, columns=COLUMNS)

    def write(self, folder: str, table: pd.DataFrame) -> Path:
        path = Path(folder) / "industries.csv"
        write_industries(table, path)
        return path

    def test_a_table_with_every_company_key_once_loads(self):
        with tempfile.TemporaryDirectory() as folder:
            path = self.write(folder, self.full_table())
            loaded = load_industries(path)
        self.assertEqual(len(loaded), len(set(model_prices.load_companies()["company"])))

    def test_the_wrong_columns_are_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            path = self.write(folder, self.full_table().rename(columns={"sic": "SIC"}))
            with self.assertRaises(ValueError):
                load_industries(path)

    def test_a_company_key_on_two_rows_is_refused(self):
        table = self.full_table()
        table = pd.concat([table, table.iloc[[0]]], ignore_index=True)
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, "twice"):
                load_industries(self.write(folder, table))

    def test_a_company_key_with_no_row_is_refused(self):
        table = self.full_table().iloc[1:]
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, "missing"):
                load_industries(self.write(folder, table))

    def test_a_key_that_is_not_a_company_is_refused(self):
        table = pd.concat([self.full_table(), self.full_table().iloc[[0]].assign(company="NOT_A_COMPANY")],
                          ignore_index=True)
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, "unknown"):
                load_industries(self.write(folder, table))


class Module(unittest.TestCase):
    def test_the_written_table_has_lf_line_endings_and_the_columns(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "industries.csv"
            write_industries(pd.DataFrame([{c: "x" for c in COLUMNS}]), path)
            raw = path.read_bytes()
        self.assertNotIn(b"\r", raw)
        self.assertEqual(raw.split(b"\n")[0].decode(), ",".join(COLUMNS))


if __name__ == "__main__":
    unittest.main()

import contextlib
import io
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

from stockwatch import context
from stockwatch.context import (VIX_HEADER, _check_rates, _check_vix, load_rates, load_vix, main,
                                treasury_path, treasury_url, vix_path)


def vix_text(closes, start="1990-01-02") -> str:
    days = pd.bdate_range(start, periods=len(closes))
    return VIX_HEADER + "\n" + "".join(f"{day:%m/%d/%Y},{c},{c},{c},{c}\n" for day, c in zip(days, closes))


def rates_text(rows, header='Date,"1 Mo","3 Mo","10 Yr"') -> str:
    return header + "\n" + "".join(rows)


def write(folder: Path, name: str, text: str) -> Path:
    path = folder / name
    path.write_text(text, encoding="utf-8", newline="")
    return path


class VixLoader(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.dir = Path(self.folder.name)

    def test_a_good_file_loads_as_a_daily_close_series(self):
        series = load_vix(write(self.dir, "vix.csv", vix_text([17.24, 18.19, 19.22])))
        self.assertEqual(series.name, "vix")
        self.assertEqual(list(series), [17.24, 18.19, 19.22])
        self.assertEqual(series.index[0], pd.Timestamp("1990-01-02"))
        self.assertIsNone(series.index.tz)
        self.assertTrue(series.index.is_unique)

    def test_a_wrong_header_raises(self):
        text = "DATE,OPEN,HIGH,LOW,CLOSE,VOLUME\n" + vix_text([17.24]).split("\n", 1)[1]
        with self.assertRaisesRegex(ValueError, "header"):
            load_vix(write(self.dir, "vix.csv", text))

    def test_a_duplicate_day_raises(self):
        text = VIX_HEADER + "\n01/02/1990,17.24,17.24,17.24,17.24\n01/02/1990,18.00,18.00,18.00,18.00\n"
        with self.assertRaisesRegex(ValueError, "duplicate"):
            load_vix(write(self.dir, "vix.csv", text))

    def test_a_value_that_is_not_positive_raises(self):
        for bad in ("0", "-1.5"):
            with self.subTest(bad=bad):
                path = write(self.dir, "vix.csv", vix_text([17.24, float(bad)]))
                with self.assertRaisesRegex(ValueError, "positive"):
                    load_vix(path)

    def test_a_file_newest_first_raises(self):
        text = VIX_HEADER + "\n01/03/1990,18.19,18.19,18.19,18.19\n01/02/1990,17.24,17.24,17.24,17.24\n"
        with self.assertRaisesRegex(ValueError, "sorted"):
            load_vix(write(self.dir, "vix.csv", text))

    def test_an_empty_close_raises(self):
        text = VIX_HEADER + "\n01/02/1990,17.24,17.24,17.24,\n"
        with self.assertRaises(ValueError):
            load_vix(write(self.dir, "vix.csv", text))


class RatesLoader(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.dir = Path(self.folder.name)

    def test_a_good_file_loads_in_percent_under_the_two_names(self):
        path = write(self.dir, "par_yield_2015.csv", rates_text(["12/31/2015,0.14,0.16,2.27\n"]))
        rates = load_rates([path])
        self.assertEqual(list(rates.columns), ["rate_3m", "rate_10y"])
        self.assertEqual(rates.loc["2015-12-31", "rate_3m"], 0.16)
        self.assertEqual(rates.loc["2015-12-31", "rate_10y"], 2.27)
        self.assertIsInstance(rates.index, pd.DatetimeIndex)

    def test_a_header_that_does_not_start_with_date_raises(self):
        path = write(self.dir, "par.csv", rates_text(["x"], header='Day,"3 Mo","10 Yr"'))
        with self.assertRaisesRegex(ValueError, "header"):
            load_rates([path])

    def test_a_header_without_the_ten_year_column_raises(self):
        path = write(self.dir, "par.csv", rates_text(["x"], header='Date,"3 Mo","2 Yr"'))
        with self.assertRaisesRegex(ValueError, "header"):
            load_rates([path])

    def test_a_day_in_two_files_raises(self):
        first = write(self.dir, "a.csv", rates_text(["12/31/2015,0.14,0.16,2.27\n"]))
        second = write(self.dir, "b.csv", rates_text(["12/31/2015,0.14,0.17,2.28\n"]))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            load_rates([first, second])

    def test_a_day_twice_in_one_file_raises(self):
        path = write(self.dir, "a.csv", rates_text(["12/31/2015,0.14,0.16,2.27\n", "12/31/2015,0.14,0.16,2.27\n"]))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            load_rates([path])

    def test_an_empty_rate_stays_missing(self):
        path = write(self.dir, "a.csv", rates_text(["12/30/2015,0.08,,2.31\n"]))
        rates = load_rates([path])
        self.assertTrue(pd.isna(rates.loc["2015-12-30", "rate_3m"]))
        self.assertEqual(rates.loc["2015-12-30", "rate_10y"], 2.31)

    def test_a_rate_that_is_not_a_number_raises(self):
        path = write(self.dir, "a.csv", rates_text(["12/30/2015,0.08,n/a,2.31\n"]))
        with self.assertRaises(ValueError):
            load_rates([path])

    def test_a_newest_first_file_comes_out_sorted(self):
        path = write(self.dir, "a.csv", rates_text(["12/31/2015,0.14,0.16,2.27\n",
                                                    "12/30/2015,0.08,0.21,2.31\n"]))
        rates = load_rates([path])
        self.assertTrue(rates.index.is_monotonic_increasing)
        self.assertEqual(rates.index[0], pd.Timestamp("2015-12-30"))

    def test_a_day_missing_from_the_file_is_absent(self):
        path = write(self.dir, "a.csv", rates_text(["12/31/2015,0.14,0.16,2.27\n"]))
        self.assertNotIn(pd.Timestamp("2015-12-30"), load_rates([path]).index)

    def test_no_files_raises(self):
        with self.assertRaises(ValueError):
            load_rates([])


class Checks(unittest.TestCase):
    def test_the_vix_body_must_have_the_header_and_more_than_9000_lines(self):
        _check_vix(vix_text([20.0] * 9000).encode("utf-8"))
        with self.assertRaisesRegex(ValueError, "lines"):
            _check_vix(vix_text([20.0] * 8999).encode("utf-8"))
        with self.assertRaisesRegex(ValueError, "header"):
            _check_vix(b"<html>not the file</html>\n" * 10000)

    def test_the_rates_body_must_start_with_date_and_name_the_two_columns(self):
        _check_rates(rates_text(["12/31/2015,0.14,0.16,2.27\n"]).encode("utf-8"))
        with self.assertRaisesRegex(ValueError, "header"):
            _check_rates(rates_text(["x"], header='Date,"3 Mo","2 Yr"').encode("utf-8"))
        with self.assertRaisesRegex(ValueError, "header"):
            _check_rates(b"<html>error</html>\n")


class Names(unittest.TestCase):
    def test_the_treasury_urls_follow_the_pages_own_links(self):
        base = "https://home.treasury.gov/resource-center/data-chart-center/interest-rates"
        self.assertEqual(treasury_url(2026),
                         f"{base}/daily-treasury-rates.csv/2026/all?type=daily_treasury_yield_curve"
                         "&page=&_format=csv&field_tdr_date_value=2026")
        self.assertEqual(treasury_url(2022), f"{base}/daily-treasury-rate-archives/par-yield-curve-rates-2022.csv")

    def test_the_saved_names_carry_the_download_day(self):
        self.assertEqual(vix_path("2026-12-19").relative_to(context.RAW_DIR).as_posix(),
                         "cboe/VIX_History_2026-12-19.csv")
        self.assertEqual(treasury_path(2015, "2026-12-19").relative_to(context.RAW_DIR).as_posix(),
                         "treasury/par_yield_2015_2026-12-19.csv")


class Main(unittest.TestCase):
    def fake_fetch(self, calls):
        def fake(url, dest, headers, check, *, pause=0.0, **keyword):
            calls.append((url, dest.name))
            if "VIX_History" in url:
                body = vix_text([20.0] * 9001).encode("utf-8")
            else:
                year = re.search(r"(\d{4})", dest.name).group(1)
                body = rates_text([f"12/31/{year},0.14,0.16,2.27\n"]).encode("utf-8")
            check(body)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(body)
            return body
        return fake

    def test_main_downloads_each_file_once_and_prints_one_line_per_file(self):
        calls = []
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.object(context, "RAW_DIR", Path(folder)), \
                mock.patch.object(context, "fetch", side_effect=self.fake_fetch(calls)), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            main()
        lines = out.getvalue().splitlines()
        names = [name for _, name in calls]
        self.assertEqual(len(names), 13)
        self.assertEqual(len(set(names)), 13)
        self.assertTrue(any(name.startswith("par_yield_2026_") for name in names))
        self.assertEqual(len(lines), 13)
        self.assertRegex(lines[0], r"^VIX_History_\d{4}-\d{2}-\d{2}\.csv ")
        self.assertIn("1990-01-02", lines[0])


if __name__ == "__main__":
    unittest.main()

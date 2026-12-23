import io
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from stockwatch.prices import load_returns

FIXTURE = Path(__file__).parent / "fixtures" / "assignment3_A_2008.csv"


def returns_from(rows: str) -> pd.DataFrame:
    return load_returns(io.StringIO("date,symbol,adj_close\n" + rows), market="MKT")


class LoadReturns(unittest.TestCase):
    def test_matches_assignment3_daily_returns(self):
        got = load_returns(FIXTURE, market="^sp500")
        want = pd.read_csv(FIXTURE, parse_dates=["date"])
        want = want[want["symbol"] == "A"].set_index("date")["daily_return"]
        self.assertTrue(got.index.equals(want.index))
        np.testing.assert_allclose(got["A"].values, want.values, rtol=1e-6, atol=1e-9, equal_nan=True)

    def test_calendar_is_the_markets_trading_days(self):
        got = returns_from("2024-01-02,MKT,100\n2024-01-03,MKT,110\n2024-01-05,MKT,121\n"
                           "2024-01-02,X,10\n2024-01-03,X,11\n2024-01-04,X,50\n2024-01-05,X,22\n")
        self.assertEqual(list(got.index), list(pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-05"])))
        self.assertAlmostEqual(got.loc["2024-01-05", "X"], 1.0)     # 11 -> 22, not from the dropped 50

    def test_a_gap_in_a_stock_blanks_that_day_and_the_next(self):
        got = returns_from("2024-01-02,MKT,100\n2024-01-03,MKT,101\n2024-01-04,MKT,102\n2024-01-05,MKT,103\n"
                           "2024-01-02,X,10\n2024-01-04,X,12\n2024-01-05,X,15\n")
        self.assertTrue(got["X"].iloc[:3].isna().all())
        self.assertAlmostEqual(got["X"].iloc[3], 0.25)

    def test_a_ticker_spelled_like_missing_is_kept(self):
        got = returns_from("2024-01-02,MKT,100\n2024-01-03,MKT,101\n2024-01-02,NA,10\n2024-01-03,NA,11\n")
        self.assertAlmostEqual(got["NA"].iloc[1], 0.1)

    def test_repeated_row_is_rejected(self):
        with self.assertRaises(ValueError):
            returns_from("2024-01-02,MKT,100\n2024-01-02,MKT,101\n")

    def test_unreadable_or_missing_date_is_rejected(self):
        with self.assertRaises(ValueError):
            returns_from("2024-01-02,MKT,100\n01/03/2024,MKT,101\n")
        with self.assertRaises(ValueError):
            returns_from("2024-01-02,MKT,100\n,MKT,101\n")

    def test_date_with_a_time_or_zone_is_rejected(self):
        with self.assertRaises(ValueError):
            returns_from("2024-01-02T05:00:00Z,MKT,100\n2024-01-03T05:00:00Z,MKT,101\n")
        with self.assertRaises(ValueError):
            returns_from("2024-01-02 05:00:00,MKT,100\n2024-01-03 05:00:00,MKT,101\n")

    def test_price_that_is_not_a_positive_number_is_rejected(self):
        for bad in ("nan", "0", "-5"):
            with self.assertRaises(ValueError, msg=bad):
                returns_from(f"2024-01-02,MKT,100\n2024-01-03,MKT,{bad}\n")

    def test_unknown_market_symbol_is_rejected(self):
        with self.assertRaises(ValueError):
            load_returns(io.StringIO("date,symbol,adj_close\n2024-01-02,X,10\n"), market="MKT")


if __name__ == "__main__":
    unittest.main()

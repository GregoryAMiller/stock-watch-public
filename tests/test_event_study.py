import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from stockwatch.event_study import EST_GAP, EST_WINDOW, bhar, car, daily_returns, market_model

FIXTURE = Path(__file__).parent / "fixtures" / "assignment3_A_2008.csv"
FIRST_VALID = EST_WINDOW + EST_GAP      # 140: first day with a complete estimation window
JUMP_DAY, JUMP = 200, 0.05


class KnownAnswer(unittest.TestCase):
    """A stock that is exactly 0.001 + 1.5 * market, plus one 5% jump."""

    def setUp(self):
        rm = pd.Series(np.random.default_rng(0).normal(0, 0.01, 300))
        r = 0.001 + 1.5 * rm
        r[JUMP_DAY] += JUMP
        self.r, self.rm = r, rm
        self.alpha, self.beta = market_model(r, rm)

    def test_recovers_alpha_and_beta(self):
        self.assertTrue(self.alpha[:FIRST_VALID].isna().all())
        self.assertAlmostEqual(self.alpha[FIRST_VALID], 0.001)
        self.assertAlmostEqual(self.beta[FIRST_VALID], 1.5)

    def test_jump_is_the_abnormal_return(self):
        ar = car(self.r, self.rm, self.alpha, self.beta, days=1)
        self.assertAlmostEqual(ar[JUMP_DAY], JUMP)
        self.assertAlmostEqual(ar[JUMP_DAY - 1], 0)

    def test_car_sums_the_window(self):
        car3 = car(self.r, self.rm, self.alpha, self.beta, days=3)
        self.assertAlmostEqual(car3[JUMP_DAY - 2], JUMP)
        self.assertAlmostEqual(car3[JUMP_DAY], JUMP)
        self.assertAlmostEqual(car3[JUMP_DAY + 1], 0)
        self.assertTrue(car3[-2:].isna().all())

    def test_estimate_uses_nothing_from_the_gap(self):
        # The jump may not reach alpha until the estimation window covers it, EST_GAP + 1 days later.
        self.assertAlmostEqual(self.alpha[JUMP_DAY + EST_GAP], 0.001)
        self.assertNotAlmostEqual(self.alpha[JUMP_DAY + EST_GAP + 1], 0.001)

    def test_alpha_zero_gives_the_beta_adjusted_return(self):
        adjusted = car(self.r, self.rm, 0, self.beta, days=3)
        self.assertAlmostEqual(adjusted[JUMP_DAY], JUMP + 3 * 0.001)
        self.assertAlmostEqual(adjusted[JUMP_DAY + 1], 3 * 0.001)

    def test_different_indexes_are_rejected(self):
        shifted = self.rm.set_axis(self.rm.index + 1)
        with self.assertRaises(ValueError):
            market_model(self.r, shifted)
        with self.assertRaises(ValueError):
            car(self.r, shifted, self.alpha, self.beta, days=1)
        with self.assertRaises(ValueError):
            bhar(self.r, shifted, days=1)
        # estimates from the full history must not be paired with a slice that was renumbered
        r, rm = self.r[150:].reset_index(drop=True), self.rm[150:].reset_index(drop=True)
        with self.assertRaises(ValueError):
            car(r, rm, self.alpha, self.beta, days=1)
        with self.assertRaises(ValueError):
            car(r, rm, 0, self.beta, days=1)


class MissingReturn(unittest.TestCase):
    """One missing return blanks every window that contains it, and no others."""

    GAP_DAY = 150

    def setUp(self):
        rm = pd.Series(np.random.default_rng(0).normal(0, 0.01, 300))
        r = 0.001 + 1.5 * rm
        r[self.GAP_DAY] = np.nan
        self.r, self.rm = r, rm
        self.alpha, self.beta = market_model(r, rm)

    def test_estimates_are_missing_while_the_window_holds_the_gap(self):
        first = self.GAP_DAY + EST_GAP + 1                  # the window's last day is the gap
        last = self.GAP_DAY + EST_GAP + EST_WINDOW          # the window's first day is the gap
        self.assertAlmostEqual(self.alpha[first - 1], 0.001)
        self.assertTrue(self.alpha[first:last + 1].isna().all())
        self.assertAlmostEqual(self.alpha[last + 1], 0.001)

    def test_measures_are_missing_only_for_windows_over_the_gap(self):
        for measure in (car(self.r, self.rm, self.alpha, self.beta, days=3),
                        bhar(self.r, self.rm, days=3)):
            self.assertTrue(measure[self.GAP_DAY - 2:self.GAP_DAY + 1].isna().all())
            self.assertTrue(pd.notna(measure[self.GAP_DAY - 3]))
            self.assertTrue(pd.notna(measure[self.GAP_DAY + 1]))


class BuyAndHold(unittest.TestCase):
    def test_compounds_each_side_then_subtracts(self):
        r = pd.Series([0.10, 0.10, -0.50, 0.00])
        rm = pd.Series([0.00, 0.05, 0.00, 0.00])
        got = bhar(r, rm, days=2)
        self.assertAlmostEqual(got[0], 1.1 * 1.1 - 1.05)
        self.assertAlmostEqual(got[1], 1.1 * 0.5 - 1.05)
        self.assertAlmostEqual(got[2], 0.5 - 1.0)
        self.assertTrue(pd.isna(got[3]))

    def test_a_total_loss_is_minus_one_not_missing(self):
        got = bhar(pd.Series([0.10, -1.00, 0.20]), pd.Series([0.0, 0.0, 0.0]), days=2)
        self.assertAlmostEqual(got[0], -1.0)
        self.assertAlmostEqual(got[1], -1.0)


class RunUpWithoutAnEvent(unittest.TestCase):
    """A stock that beat the market by 0.3% a day while alpha was being fitted, then tracked it."""

    DAYS, DAY = 63, 160     # on day 160 the estimation window (days 20..139) is all run-up

    def setUp(self):
        self.rm = pd.Series(np.random.default_rng(0).normal(0, 0.01, 300))
        self.r = self.rm.copy()
        self.r[:FIRST_VALID] += 0.003
        self.alpha, self.beta = market_model(self.r, self.rm)

    def test_market_model_car_reports_an_effect_that_is_not_there(self):
        fitted = car(self.r, self.rm, self.alpha, self.beta, self.DAYS)
        self.assertAlmostEqual(fitted[self.DAY], -self.DAYS * 0.003)

    def test_the_long_horizon_measures_report_none(self):
        self.assertAlmostEqual(car(self.r, self.rm, 0, self.beta, self.DAYS)[self.DAY], 0)
        self.assertAlmostEqual(bhar(self.r, self.rm, self.DAYS)[self.DAY], 0)


class MatchesAssignment3(unittest.TestCase):
    """Same numbers as Assignment 3's historical_impacts_values.csv for one stock."""

    def test_columns_match(self):
        df = pd.read_csv(FIXTURE)
        stock = df[df["symbol"] == "A"].set_index("date")
        index = df[df["symbol"] == "^sp500"].set_index("date")
        r, rm = daily_returns(stock["adj_close"]), daily_returns(index["adj_close"])
        alpha, beta = market_model(r, rm)
        got = {"daily_return": r, "alpha": alpha, "beta": beta,
               "AR": car(r, rm, alpha, beta, days=1), "CAR": car(r, rm, alpha, beta, days=3)}
        self.assertGreater(stock["CAR"].notna().sum(), 100)
        # The fixture stops on 2009-03-31, so its last two 3-day CARs need prices it does not hold.
        rows = slice(None, -2)
        for col, series in got.items():
            np.testing.assert_allclose(series.values[rows], stock[col].values[rows], rtol=1e-6,
                                       atol=1e-9, equal_nan=True, err_msg=col)


if __name__ == "__main__":
    unittest.main()

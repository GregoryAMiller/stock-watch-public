import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from stockwatch.prices import load_returns
from stockwatch.score import COLUMNS, score

FIXTURE = Path(__file__).parent / "fixtures" / "assignment3_BA_LMT_2016.csv"

ALPHA, BETA = 0.001, 1.5
EVENT, JUMP = 200, 0.05             # the event day's own jump
BEFORE, RUN_UP = 197, 0.02          # a move inside the five days before it
LATER, SECOND_JUMP = 230, 0.03      # a move only the 63-day window reaches
Y_ALPHA, Y_BETA, Y_JUMP = -0.002, 0.5, -0.04


class Score(unittest.TestCase):
    """X is exactly ALPHA + BETA * market plus three jumps; Y has other numbers and one jump on EVENT."""

    def setUp(self):
        days = pd.bdate_range("2020-01-01", periods=300)
        rm = pd.Series(np.random.default_rng(0).normal(0, 0.01, 300), index=days)
        x = ALPHA + BETA * rm
        x.iloc[EVENT] += JUMP
        x.iloc[BEFORE] += RUN_UP
        x.iloc[LATER] += SECOND_JUMP
        y = Y_ALPHA + Y_BETA * rm
        y.iloc[EVENT] += Y_JUMP
        self.days = days
        self.returns = pd.DataFrame({"MKT": rm, "X": x, "Y": y})

    def score_one(self, day, ticker="X") -> pd.Series:
        events = pd.DataFrame({"ticker": [ticker], "event_date": [day]})
        return score(events, self.returns, "MKT").iloc[0]

    def growth(self, column, first, last) -> float:
        return (1 + self.returns[column].iloc[first:last + 1]).prod()

    def test_market_model_columns(self):
        got = self.score_one(self.days[EVENT])
        for days in (1, 3, 5, 21):
            self.assertAlmostEqual(got[f"car_{days}"], JUMP, msg=days)
        self.assertAlmostEqual(got["car_63"], JUMP + SECOND_JUMP)
        self.assertAlmostEqual(got["car_pre5"], RUN_UP)

    def test_beta_adjusted_columns_keep_the_alpha(self):
        got = self.score_one(self.days[EVENT])
        for days in (1, 3, 5, 21):
            self.assertAlmostEqual(got[f"beta_adj_{days}"], JUMP + days * ALPHA, msg=days)
        self.assertAlmostEqual(got["beta_adj_63"], JUMP + SECOND_JUMP + 63 * ALPHA)
        self.assertAlmostEqual(got["beta_adj_pre5"], RUN_UP + 5 * ALPHA)

    def test_buy_and_hold_columns_compound_each_side(self):
        got = self.score_one(self.days[EVENT])
        for days in (1, 3, 5, 21, 63):
            want = self.growth("X", EVENT, EVENT + days - 1) - self.growth("MKT", EVENT, EVENT + days - 1)
            self.assertAlmostEqual(got[f"bhar_{days}"], want, msg=days)
        want = self.growth("X", EVENT - 5, EVENT - 1) - self.growth("MKT", EVENT - 5, EVENT - 1)
        self.assertAlmostEqual(got["bhar_pre5"], want)

    def test_the_days_before_stop_the_day_before(self):
        # scored one day later, the event day's jump is in the days before and no longer in the event window
        got = self.score_one(self.days[EVENT + 1])
        self.assertAlmostEqual(got["car_pre5"], JUMP + RUN_UP)
        self.assertAlmostEqual(got["car_1"], 0)
        # scored on the run-up's own day, the run-up is not yet in the days before
        self.assertAlmostEqual(self.score_one(self.days[BEFORE])["car_pre5"], 0)

    def test_the_days_before_use_the_estimates_of_their_own_first_day(self):
        # On day 223 the estimation window has reached the day-200 jump; five days earlier it had not.
        day = EVENT + 23
        now, then = self.score_one(self.days[day]), self.score_one(self.days[day - 5])
        for measure in ("car", "beta_adj", "bhar"):
            self.assertAlmostEqual(now[f"{measure}_pre5"], then[f"{measure}_5"], msg=measure)
        self.assertNotAlmostEqual(now["car_5"], then["car_5"], places=4)

    def test_each_row_gets_its_own_tickers_numbers_in_the_rows_own_place(self):
        asked = [("Y", EVENT + 50), ("X", EVENT), ("Y", EVENT), ("X", EVENT + 50), ("X", EVENT)]
        events = pd.DataFrame({"ticker": [ticker for ticker, _ in asked],
                               "event_date": [self.days[day] for _, day in asked]})
        got = score(events, self.returns, "MKT")
        for row, (ticker, day) in enumerate(asked):
            alone = self.score_one(self.days[day], ticker)
            np.testing.assert_allclose(got.loc[row, COLUMNS].to_numpy(float), alone[COLUMNS].to_numpy(float),
                                       err_msg=f"row {row}")
        self.assertAlmostEqual(got.loc[2, "car_1"], Y_JUMP)
        self.assertAlmostEqual(got.loc[2, "beta_adj_5"], Y_JUMP + 5 * Y_ALPHA)

    def test_a_window_past_the_last_price_is_missing(self):
        got = self.score_one(self.days[-1])
        self.assertTrue(got[["car_1", "beta_adj_1", "bhar_1", "car_pre5"]].notna().all())
        self.assertTrue(got[["car_3", "beta_adj_5", "bhar_21", "bhar_63"]].isna().all())

    def test_rows_that_cannot_be_scored_are_kept_and_missing(self):
        events = pd.DataFrame({"ticker": ["X", "GONE", "X", None],
                               "event_date": [self.days[EVENT], self.days[EVENT], pd.NaT, self.days[EVENT]],
                               "note": ["a", "b", "c", "d"]},
                              index=[7, 7, 3, 1])
        got = score(events, self.returns, "MKT")
        self.assertEqual(list(got.columns), ["ticker", "event_date", "note"] + COLUMNS)
        self.assertEqual(list(got["note"]), ["a", "b", "c", "d"])
        self.assertAlmostEqual(got["car_1"].iloc[0], JUMP)
        self.assertTrue(got[COLUMNS].iloc[1:].isna().all().all())

    def test_an_event_date_that_is_not_a_trading_day_is_rejected(self):
        saturday = pd.Timestamp("2020-06-06")
        with self.assertRaises(ValueError):
            self.score_one(saturday)

    def test_unknown_market_symbol_is_rejected(self):
        events = pd.DataFrame({"ticker": ["X"], "event_date": [self.days[EVENT]]})
        with self.assertRaises(ValueError):
            score(events, self.returns, "SPY")

    def test_returns_that_are_not_in_date_order_are_rejected(self):
        events = pd.DataFrame({"ticker": ["X"], "event_date": [self.days[EVENT]]})
        with self.assertRaises(ValueError):
            score(events, self.returns.iloc[::-1], "MKT")

    def test_events_that_already_hold_a_measure_column_are_rejected(self):
        events = pd.DataFrame({"ticker": ["X"], "event_date": [self.days[EVENT]], "car_1": ["keep me"]})
        with self.assertRaises(ValueError):
            score(events, self.returns, "MKT")


class MatchesAssignment3(unittest.TestCase):
    """The two well-known events, against Assignment 3's own output for them."""

    def test_boeing_and_lockheed_tweets(self):
        returns = load_returns(FIXTURE, market="^sp500")
        events = pd.DataFrame({"ticker": ["BA", "LMT"],
                               "event_date": pd.to_datetime(["2016-12-06", "2016-12-12"])})
        got = score(events, returns, "^sp500")
        np.testing.assert_allclose(got["car_1"], [-0.0039, -0.0247], atol=0.00005)
        np.testing.assert_allclose(got["car_3"], [-0.0024, -0.0281], atol=0.00005)


if __name__ == "__main__":
    unittest.main()

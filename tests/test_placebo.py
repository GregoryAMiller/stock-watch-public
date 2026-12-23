import unittest

import numpy as np
import pandas as pd

from stockwatch.placebo import PERIOD_STARTS, _period, placebo
from stockwatch.score import _measures

TICKERS = [f"T{i}" for i in range(4)]
FIRST_USABLE = 141      # the estimation window and its gap need this many earlier days
EFFECT = 0.02


def make_returns(seed=1) -> pd.DataFrame:
    """Four stocks that are the market plus noise, from 2019 into 2022, so two periods."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2019-01-01", periods=900)
    rm = rng.normal(0, 0.01, len(days))
    data = {"MKT": rm}
    for ticker in TICKERS:
        data[ticker] = rm + rng.normal(0, 0.015, len(days))
    return pd.DataFrame(data, index=days)


def make_events(returns, n_days, seed=2, per_day=1) -> pd.DataFrame:
    """``per_day`` companies on each of ``n_days`` random first-period days, directions mixed."""
    rng = np.random.default_rng(seed)
    first_period = np.flatnonzero(returns.index < PERIOD_STARTS[1])
    picked = rng.choice(first_period[FIRST_USABLE:-5], size=n_days, replace=False)
    rows = [(ticker, returns.index[at], rng.choice([1, -1]))
            for at in picked for ticker in rng.choice(TICKERS, size=per_day, replace=False)]
    return pd.DataFrame(rows, columns=["ticker", "event_date", "direction"])


def plant(returns, events, effect) -> pd.DataFrame:
    """The returns with ``effect`` added, in each event's direction, on its event date."""
    out = returns.copy()
    for event in events.itertuples():
        out.loc[event.event_date, event.ticker] += event.direction * effect
    return out


class Placebo(unittest.TestCase):
    def setUp(self):
        self.returns = make_returns()

    def test_no_effect_measures_near_zero(self):
        events = make_events(self.returns, 60)
        got = placebo(events, self.returns, "MKT", ["beta_adj_1", "beta_adj_5"])
        for column in ("beta_adj_1", "beta_adj_5"):
            row = got.loc[column]
            self.assertEqual((row["n_events"], row["n_days"]), (60, 60))
            self.assertLess(row["band_low"], row["effect"])
            self.assertLess(row["effect"], row["band_high"])
            self.assertGreater(row["p_value"], 0.05)
        # 60 days of 1.5% noise: the band is about 2 * 1.5% / sqrt(60) either side
        self.assertAlmostEqual(got.loc["beta_adj_1", "band_high"], 0.004, delta=0.001)
        self.assertAlmostEqual(got.loc["beta_adj_1", "band_low"], -0.004, delta=0.001)

    def test_planted_effect_on_40_events_is_found(self):
        events = make_events(self.returns, 40)
        got = placebo(events, plant(self.returns, events, EFFECT), "MKT", ["beta_adj_1"]).iloc[0]
        self.assertLess(got["p_value"], 0.01)
        self.assertAlmostEqual(got["effect"], EFFECT, delta=0.005)
        self.assertAlmostEqual(got["effect"], got["event_mean"] - got["placebo_mean"])

    def test_a_move_against_the_posts_is_found_too(self):
        events = make_events(self.returns, 40)
        got = placebo(events, plant(self.returns, events, -EFFECT), "MKT", ["beta_adj_1"]).iloc[0]
        self.assertAlmostEqual(got["effect"], -EFFECT, delta=0.005)
        self.assertLess(got["p_value"], 0.01)

    def test_the_events_count_as_one_draw(self):
        # no draw comes near a 20% average move, so the p-value is its floor, never zero
        events = make_events(self.returns, 40)
        got = placebo(events, plant(self.returns, events, 0.2), "MKT", ["beta_adj_1"], draws=99).iloc[0]
        self.assertAlmostEqual(got["p_value"], 1 / 100)

    def test_random_dates_that_do_not_average_zero_are_subtracted(self):
        # every stock drifts above the market, so 63 days on any date beat it by about 13%
        returns = self.returns.copy()
        returns[TICKERS] += 0.002
        events = make_events(returns, 40).assign(direction=1)
        got = placebo(events, returns, "MKT", ["bhar_63"]).iloc[0]
        self.assertGreater(got["placebo_mean"], 0.1)
        self.assertGreater(got["event_mean"], 0.08)
        self.assertLess(abs(got["effect"]), 0.04)
        self.assertLess(got["band_low"], 0)
        self.assertGreater(got["band_high"], 0)
        self.assertGreater(got["p_value"], 0.05)
        # with the directions reversed the random dates are reversed too
        down = placebo(events.assign(direction=-1), returns, "MKT", ["bhar_63"]).iloc[0]
        self.assertAlmostEqual(down["placebo_mean"], -got["placebo_mean"])
        self.assertAlmostEqual(down["p_value"], got["p_value"])

    def test_against_plain_loops(self):
        # days with three, one and two companies, mixed directions, and a gap in one stock's prices
        returns = self.returns.copy()
        returns.iloc[250:260, returns.columns.get_loc("T1")] = np.nan
        days = returns.index
        events = pd.DataFrame({"ticker": ["T0", "T1", "T2", "T3", "T0", "T1"],
                               "event_date": [days[200], days[200], days[200], days[330], days[420], days[420]],
                               "direction": [1, -1, 1, -1, 1, 1]})
        draws, seed, column = 40, 3, "beta_adj_5"
        values = {ticker: _measures(returns[ticker], returns["MKT"])[column] for ticker in TICKERS}
        event_values, placebo_values = [], []
        for day, group in events.groupby("event_date"):
            def average(on):
                return np.mean([row.direction * values[row.ticker][on] for row in group.itertuples()])
            candidates = [other for other in days[days < PERIOD_STARTS[1]] if not np.isnan(average(other))]
            uniform = np.random.default_rng([seed, day.toordinal()]).random(draws)
            event_values.append(average(day))
            placebo_values.append([average(candidates[int(u * len(candidates))]) for u in uniform])
        draw_means = np.mean(placebo_values, axis=0)
        effect = np.mean(event_values) - draw_means.mean()
        centred = draw_means - draw_means.mean()
        want = [6, 3, np.mean(event_values), draw_means.mean(), effect, np.quantile(centred, 0.025),
                np.quantile(centred, 0.975), (1 + sum(abs(c) >= abs(effect) for c in centred)) / (1 + draws)]
        got = placebo(events, returns, "MKT", [column], draws=draws, seed=seed).iloc[0]
        np.testing.assert_allclose(got.to_numpy(dtype=float), want, rtol=1e-9)
        # one event far outside the draws on the low side still counts: the test is two-sided
        self.assertGreater(got["p_value"], 1 / (1 + draws))

    def test_direction_signs_the_measure(self):
        events = make_events(self.returns, 40).assign(direction=-1)
        falling = plant(self.returns, events, EFFECT)       # every stock falls 2%, as the posts pointed
        got = placebo(events, falling, "MKT", ["beta_adj_1"]).iloc[0]
        self.assertAlmostEqual(got["effect"], EFFECT, delta=0.005)

    def test_same_seed_same_table(self):
        events = make_events(self.returns, 30)
        columns = ["beta_adj_1", "bhar_21"]
        first = placebo(events, self.returns, "MKT", columns, draws=500, seed=7)
        pd.testing.assert_frame_equal(first, placebo(events, self.returns, "MKT", columns, draws=500, seed=7))
        other = placebo(events, self.returns, "MKT", columns, draws=500, seed=8)
        self.assertNotEqual(first.loc["beta_adj_1", "placebo_mean"], other.loc["beta_adj_1", "placebo_mean"])
        # a column's answer does not depend on which other columns were asked for
        alone = placebo(events, self.returns, "MKT", ["bhar_21"], draws=500, seed=7)
        pd.testing.assert_frame_equal(first.loc[["bhar_21"]], alone)

    def test_one_random_day_is_shared_by_a_days_companies(self):
        # UP and DOWN are mirror images, so on any one day their average against the market is
        # zero; it is far from zero only if each company gets its own random day
        rng = np.random.default_rng(3)
        noise = rng.normal(0, 0.015, len(self.returns))
        returns = self.returns.assign(UP=self.returns["MKT"] + noise, DOWN=self.returns["MKT"] - noise)
        day = returns.index[300]
        events = pd.DataFrame({"ticker": ["UP", "DOWN"], "event_date": [day, day], "direction": [1, 1]})
        got = placebo(events, returns, "MKT", ["beta_adj_1"], draws=500).iloc[0]
        self.assertEqual((got["n_events"], got["n_days"]), (2, 1))
        self.assertAlmostEqual(got["band_high"] - got["band_low"], 0, places=12)

    def test_random_days_come_from_the_events_own_period(self):
        # T0 gains 5% a day against the market throughout the second period; first-period
        # events must not be compared with those days
        returns = self.returns.copy()
        returns.loc[returns.index >= PERIOD_STARTS[1], "T0"] += 0.05
        day = returns.index[300]
        events = pd.DataFrame({"ticker": ["T0"], "event_date": [day], "direction": [1]})
        got = placebo(events, returns, "MKT", ["beta_adj_1"]).iloc[0]
        self.assertLess(abs(got["placebo_mean"]), 0.005)
        later = events.assign(event_date=returns.index[700])
        self.assertAlmostEqual(placebo(later, returns, "MKT", ["beta_adj_1"]).iloc[0]["placebo_mean"],
                               0.05, delta=0.005)

    def test_an_event_with_no_value_is_left_out_and_counted(self):
        events = make_events(self.returns, 20)
        too_early = pd.DataFrame({"ticker": ["T0"], "event_date": [self.returns.index[50]], "direction": [1]})
        unknown = pd.DataFrame({"ticker": ["NOPE"], "event_date": [events["event_date"].iloc[0]], "direction": [1]})
        with_extra = pd.concat([events, too_early, unknown], ignore_index=True)
        got = placebo(with_extra, self.returns, "MKT", ["beta_adj_1"])
        pd.testing.assert_frame_equal(got, placebo(events, self.returns, "MKT", ["beta_adj_1"]))
        self.assertEqual(got.loc["beta_adj_1", "n_events"], 20)

    def test_no_usable_event_gives_an_empty_row(self):
        events = pd.DataFrame({"ticker": ["T0"], "event_date": [self.returns.index[50]], "direction": [1]})
        got = placebo(events, self.returns, "MKT", ["beta_adj_1"]).iloc[0]
        self.assertEqual((got["n_events"], got["n_days"]), (0, 0))
        self.assertTrue(np.isnan(got["effect"]) and np.isnan(got["p_value"]))

    def test_bad_events_raise(self):
        day = self.returns.index[300]
        good = pd.DataFrame({"ticker": ["T0"], "event_date": [day], "direction": [1]})
        bad = {
            "direction": good.assign(direction=0),
            "direction of 1 or -1": good.assign(direction=np.nan),
            "share a ticker": pd.concat([good, good]),
            "not a trading day": good.assign(event_date=pd.Timestamp("2020-02-29")),
            "missing or not": good.assign(event_date=pd.NaT),
        }
        for message, events in bad.items():
            with self.assertRaisesRegex(ValueError, message):
                placebo(events, self.returns, "MKT", ["beta_adj_1"])
        with self.assertRaisesRegex(ValueError, "market symbol"):
            placebo(good, self.returns, "SPY", ["beta_adj_1"])
        with self.assertRaisesRegex(ValueError, "sorted"):
            placebo(good, self.returns.iloc[::-1], "MKT", ["beta_adj_1"])
        with self.assertRaisesRegex(ValueError, "repeated day"):
            placebo(good, self.returns.iloc[[0, 0, 1]], "MKT", ["beta_adj_1"])
        for columns in ("beta_adj_1", ["beta_adj_2"]):
            with self.assertRaisesRegex(ValueError, "score.COLUMNS"):
                placebo(good, self.returns, "MKT", columns)
        with self.assertRaisesRegex(ValueError, "draws"):
            placebo(good, self.returns, "MKT", ["beta_adj_1"], draws=0)

    def test_a_period_starts_on_its_first_day(self):
        days = pd.DatetimeIndex(["2016-11-08", "2016-11-09", "2021-01-20", "2021-01-21", "2025-01-17", "2025-01-21"])
        self.assertEqual(_period(days).tolist(), [-1, 0, 0, 1, 1, 2])

    def test_an_event_before_the_tested_sample_raises(self):
        days = pd.bdate_range("2016-01-01", periods=400)
        rm = np.random.default_rng(4).normal(0, 0.01, len(days))
        returns = pd.DataFrame({"MKT": rm, "T0": rm * 1.1}, index=days)
        events = pd.DataFrame({"ticker": ["T0"], "event_date": [days[200]], "direction": [1]})
        self.assertLess(days[200], PERIOD_STARTS[0])
        with self.assertRaisesRegex(ValueError, "before 2016-11-09"):
            placebo(events, returns, "MKT", ["beta_adj_1"])


if __name__ == "__main__":
    unittest.main()

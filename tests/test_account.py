import unittest

import numpy as np
import pandas as pd

from stockwatch import account

SYMBOLS = [f"S{i:02d}" for i in range(30)]


def make_opens(days=260, seed=1, drift=0.0) -> pd.DataFrame:
    """Thirty stocks and SPY on business days: random walks with no signal in them."""
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2020-01-01", periods=days)
    steps = rng.normal(drift, 0.01, (days, len(SYMBOLS) + 1))
    return pd.DataFrame(100 * np.exp(steps.cumsum(axis=0)), index=index, columns=SYMBOLS + ["SPY"])


def stocks(opens) -> pd.DataFrame:
    return opens[SYMBOLS]


def flat_scores(opens, value=1.0) -> pd.DataFrame:
    return pd.DataFrame(value, index=opens.index, columns=opens.columns)


class PeriodGrowthTest(unittest.TestCase):
    def test_runs_from_the_next_open_to_the_open_hold_days_later(self):
        opens = stocks(make_opens(20))
        growth = account.period_growth(opens, hold=5)
        self.assertAlmostEqual(growth.iloc[3, 0], opens.iloc[9, 0] / opens.iloc[4, 0])

    def test_nothing_after_the_selling_open_matters(self):
        opens = stocks(make_opens(30))
        changed = opens.copy()
        changed.iloc[10:] *= 3.0                      # day 3 buys at open 4 and sells at open 9
        pd.testing.assert_series_equal(account.period_growth(opens).iloc[3],
                                       account.period_growth(changed).iloc[3])

    def test_no_open_on_the_selling_day_takes_the_last_open_before(self):
        opens = stocks(make_opens(20))
        opens.iloc[8:, 0] = np.nan                    # the stock stops trading after open 7
        growth = account.period_growth(opens, hold=5)
        self.assertAlmostEqual(growth.iloc[3, 0], opens.iloc[7, 0] / opens.iloc[4, 0])

    def test_no_open_on_the_buying_day_is_missing(self):
        opens = stocks(make_opens(20))
        opens.iloc[4, 0] = np.nan
        self.assertTrue(np.isnan(account.period_growth(opens).iloc[3, 0]))

    def test_past_the_end_is_valued_at_the_last_open_and_the_last_day_is_missing(self):
        opens = stocks(make_opens(20))
        growth = account.period_growth(opens, hold=5)
        self.assertAlmostEqual(growth.iloc[16, 0], opens.iloc[19, 0] / opens.iloc[17, 0])
        self.assertTrue(growth.iloc[19].isna().all())
        opens.iloc[19, 1] = np.nan                    # no bar on the last day: its last open counts
        self.assertAlmostEqual(account.period_growth(opens, hold=5).iloc[16, 1], opens.iloc[18, 1] / opens.iloc[17, 1])

    def test_terminal_is_what_a_share_is_worth_after_its_last_open(self):
        opens = stocks(make_opens(20))
        opens.iloc[8:, 0] = np.nan                    # a failure: last open on day 7
        opens.iloc[12, 1] = np.nan                    # a gap, not an end
        terminal = pd.Series({"S00": 0.0, "S01": 0.0})
        growth = account.period_growth(opens, hold=5, terminal=terminal)
        self.assertEqual(growth.iloc[3, 0], 0.0)      # bought at open 4, worth nothing at open 9
        self.assertAlmostEqual(growth.iloc[1, 0], opens.iloc[7, 0] / opens.iloc[2, 0])   # sold on its last day
        self.assertAlmostEqual(growth.iloc[6, 1], opens.iloc[11, 1] / opens.iloc[7, 1])  # the gap keeps the last open
        with self.assertRaisesRegex(ValueError, "not negative"):
            account.period_growth(opens, terminal=pd.Series({"S00": -1.0}))
        with self.assertRaisesRegex(ValueError, "symbols of opens"):
            account.period_growth(opens, terminal=pd.Series({"NOPE": 1.0}))


class PicksTest(unittest.TestCase):
    def test_takes_the_highest_scores_that_can_be_bought(self):
        opens = stocks(make_opens(10))
        scores = pd.DataFrame(np.tile(np.arange(30.0), (10, 1)), index=opens.index, columns=opens.columns)
        scores.iloc[2, 29] = np.nan                   # the best has no score on day 2
        opens.iloc[4, 28] = np.nan                    # the second best has no open on day 4
        picks = account.top_picks(scores, opens, top=3)
        self.assertEqual(list(picks[0]), [29, 28, 27])
        self.assertEqual(list(picks[2]), [28, 27, 26])
        self.assertEqual(list(picks[3]), [29, 27, 26])
        self.assertEqual(len(picks[9]), 0)            # no next day to buy on

    def test_equal_scores_are_ordered_by_a_draw_that_repeats(self):
        opens = stocks(make_opens(30))
        first = account.top_picks(flat_scores(opens), opens, top=2)
        again = account.top_picks(flat_scores(opens), opens, top=2)
        for a, b in zip(first, again):
            self.assertEqual(list(a), list(b))
        self.assertGreater(len({tuple(picks) for picks in first[:-1]}), 20)   # not one fixed basket
        other = account.top_picks(flat_scores(opens), opens, top=2, seed=1)
        self.assertNotEqual([tuple(p) for p in first], [tuple(p) for p in other])

    def test_a_draw_only_settles_ties(self):
        opens = stocks(make_opens(6))
        scores = flat_scores(opens)
        scores.iloc[:, 7] = 2.0
        self.assertTrue(all(picks[0] == 7 for picks in account.top_picks(scores, opens, top=3)[:-1]))

    def test_a_stock_with_no_open_on_the_decision_day_can_still_be_bought(self):
        opens = stocks(make_opens(6))
        opens.iloc[2, 4] = np.nan
        self.assertTrue(account.buyable(flat_scores(opens), opens).iloc[2, 4])

    def test_frames_that_do_not_line_up_are_refused(self):
        opens = stocks(make_opens(10))
        with self.assertRaisesRegex(ValueError, "same days and symbols"):
            account.top_picks(flat_scores(opens).iloc[1:], opens)
        with self.assertRaisesRegex(ValueError, "in order"):
            account.top_picks(flat_scores(opens).iloc[::-1], opens.iloc[::-1])
        opens.iloc[3, 3] = 0.0
        with self.assertRaisesRegex(ValueError, "not positive"):
            account.top_picks(flat_scores(opens), opens)
        twice = stocks(make_opens(10)).rename(columns={"S01": "S00"})
        with self.assertRaisesRegex(ValueError, "symbol twice"):
            account.period_growth(twice)


class RunTest(unittest.TestCase):
    def test_one_sleeve_by_hand_with_costs(self):
        index = pd.bdate_range("2020-01-01", periods=4)
        opens = pd.DataFrame({"A": [10.0, 10.0, 12.0, 15.0], "B": [20.0, 20.0, 20.0, 10.0]}, index=index)
        picks = [np.array([0, 1]), np.array([0]), np.array([], dtype=int), np.array([], dtype=int)]
        value = account.run(picks, opens, hold=1, cost=0.01, start=100.0)
        self.assertAlmostEqual(value.iloc[0], 100.0)
        bought = 100.0 / 1.01                         # day 1: half in A at 10, half in B at 20
        self.assertAlmostEqual(value.iloc[1], bought)
        sold = (bought / 2 * 1.2 + bought / 2) * 0.99   # day 2: A is 12, B still 20
        again = sold / 1.01                           # all of it into A at 12
        self.assertAlmostEqual(value.iloc[2], again)
        self.assertAlmostEqual(value.iloc[3], again * 15 / 12 * 0.99)   # sold, nothing bought

    def test_sleeves_take_turns_and_never_share_money(self):
        opens = stocks(make_opens(12))
        opens.iloc[:, 0] = 100.0
        opens.iloc[6:, 0] = 200.0                     # doubles between open 5 and open 6
        picks = [np.array([0]) if day == 0 else np.array([], dtype=int) for day in range(12)]
        value = account.run(picks, opens, hold=5, cost=0.0, start=500.0)
        self.assertAlmostEqual(value.iloc[5], 500.0)
        self.assertAlmostEqual(value.iloc[6], 600.0)  # one sleeve of 100 doubled, then sold at 200
        self.assertAlmostEqual(value.iloc[11], 600.0)

    def test_a_pick_with_no_open_is_refused(self):
        opens = stocks(make_opens(6))
        opens.iloc[1, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "no open price"):
            account.run([np.array([0])] * 6, opens)
        with self.assertRaisesRegex(ValueError, "one entry per day"):
            account.run([np.array([0])] * 5, stocks(make_opens(6)))
        for cost in (-0.01, 1.0):
            with self.assertRaisesRegex(ValueError, "share of the traded value"):
                account.run([np.array([], dtype=int)] * 6, stocks(make_opens(6)), cost=cost)

    def test_a_held_stock_with_no_open_keeps_its_last_open_and_a_failure_its_terminal_value(self):
        index = pd.bdate_range("2020-01-01", periods=9)
        opens = pd.DataFrame({"A": 10.0, "B": 10.0}, index=index)
        opens.loc[index[2], "A"] = 12.0
        opens.loc[index[3]:, "A"] = np.nan            # A's last open is day 2
        picks = [np.array([0])] + [np.array([], dtype=int)] * 8
        value = account.run(picks, opens, hold=5, cost=0.0, start=500.0)
        self.assertAlmostEqual(value.iloc[4], 520.0)  # 100 of A at 10, marked at 12
        self.assertAlmostEqual(value.iloc[8], 520.0)  # sold at open 6 at the carried 12
        failed = account.run(picks, opens, hold=5, cost=0.0, start=500.0, terminal=pd.Series({"A": 0.0}))
        self.assertAlmostEqual(failed.iloc[2], 520.0)
        self.assertAlmostEqual(failed.iloc[3], 400.0)
        self.assertAlmostEqual(failed.iloc[8], 400.0)
        self.assertEqual(account.carried_sales(picks, opens, hold=5), (1, 1))
        self.assertEqual(account.carried_sales(picks, opens.assign(A=10.0), hold=5), (1, 0))
        back = opens.copy()
        back.loc[index[5], "A"] = 12.0             # an open the day before the selling day changes nothing
        self.assertEqual(account.carried_sales(picks, back, hold=5), (1, 1))
        self.assertEqual(account.carried_sales(picks, opens, hold=20), (1, 1))   # still held, and stopped, at the end
        with self.assertRaisesRegex(ValueError, "one entry per day"):
            account.carried_sales(picks[:-1], opens)

    def test_the_account_finds_a_planted_winner_and_luck_does_not(self):
        opens = stocks(make_opens(260, seed=3))
        growth = account.period_growth(opens)
        scores = growth.rank(axis=1)                  # a model that knows what follows
        can = account.buyable(scores, opens)
        final = account.account(scores, opens).iloc[-1]
        luck = account.pickers(can, opens, n=300)
        self.assertGreater(final, luck.max())

    def test_with_no_signal_the_account_sits_inside_the_band_of_luck(self):
        opens = stocks(make_opens(260, seed=4))
        rng = np.random.default_rng(5)
        scores = pd.DataFrame(rng.normal(size=opens.shape), index=opens.index, columns=opens.columns)
        final = account.account(scores, opens).iloc[-1]
        luck = account.pickers(account.buyable(scores, opens), opens, n=300)
        low, high = np.percentile(luck, [0.5, 99.5])
        self.assertTrue(low < final < high)


class PickersTest(unittest.TestCase):
    def test_agrees_with_the_day_by_day_account_when_there_is_no_choice(self):
        # ten stocks a day can be bought, so every picker holds exactly what top_picks holds
        opens = stocks(make_opens(40, seed=6)).iloc[:, :10]
        opens.iloc[30:, 2] = np.nan                   # one stops trading: nine remain to buy
        scores = flat_scores(opens)
        final = account.account(scores, opens, cost=0.001).iloc[-1]
        luck = account.pickers(account.buyable(scores, opens), opens, cost=0.001, n=3)
        np.testing.assert_allclose(luck, final)

    def test_matches_run_on_the_same_random_picks(self):
        opens = stocks(make_opens(60, seed=7))
        can = account.buyable(flat_scores(opens), opens)
        luck = account.pickers(can, opens, top=10, n=4, seed=11)
        rng = np.random.default_rng(11)               # the same draws, replayed through run
        picks = [[] for _ in range(4)]
        for row in range(len(opens)):
            columns = np.flatnonzero(can.to_numpy()[row])
            if row == len(opens) - 1 or not len(columns):
                for person in picks:
                    person.append(np.array([], dtype=int))
                continue
            chosen = np.argpartition(rng.random((4, len(columns))), 9, axis=1)[:, :10]
            for person, mine in zip(picks, chosen):
                person.append(columns[mine])
        for person, final in zip(picks, luck):
            self.assertAlmostEqual(account.run(person, opens).iloc[-1], final)

    def test_a_frame_of_allowed_stocks_must_be_yes_or_no_and_buyable(self):
        opens = stocks(make_opens(20))
        members = pd.DataFrame(True, index=opens.index, columns=opens.columns)
        with self.assertRaisesRegex(ValueError, "no open the next day"):
            account.pickers(members, opens, n=2)       # the last day has no next day
        holes = members.astype(object)
        holes.iloc[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "only True and False"):
            account.pickers(holes, opens, n=2)
        with self.assertRaisesRegex(ValueError, "only True and False"):
            account.tradable(holes, opens)
        can = account.tradable(members, opens)
        self.assertFalse(can.iloc[-1].any())
        self.assertTrue(can.iloc[:-1].all().all())

    def test_a_failed_stock_costs_the_pickers_too(self):
        opens = stocks(make_opens(30)).iloc[:, :10]
        opens.iloc[20:, 0] = np.nan
        can = account.tradable(pd.DataFrame(True, index=opens.index, columns=opens.columns), opens)
        kept = account.pickers(can, opens, n=3)
        lost = account.pickers(can, opens, n=3, terminal=pd.Series({"S00": 0.0}))
        self.assertTrue((lost < kept).all())
        final = account.account(flat_scores(opens), opens, terminal=pd.Series({"S00": 0.0})).iloc[-1]
        np.testing.assert_allclose(lost, final)

    def test_same_seed_same_pickers(self):
        opens = stocks(make_opens(40))
        can = account.buyable(flat_scores(opens), opens)
        np.testing.assert_array_equal(account.pickers(can, opens, n=5), account.pickers(can, opens, n=5))
        self.assertFalse(np.array_equal(account.pickers(can, opens, n=5), account.pickers(can, opens, n=5, seed=1)))


class BenchmarksTest(unittest.TestCase):
    def test_hold_one_buys_at_the_second_open_and_pays_once(self):
        opens = make_opens(10)
        value = account.hold_one(opens, "SPY", cost=0.01, start=500.0)
        self.assertAlmostEqual(value.iloc[0], 500.0)
        self.assertAlmostEqual(value.iloc[1], 500.0 / 1.01)
        self.assertAlmostEqual(value.iloc[9], 500.0 / 1.01 * opens["SPY"].iloc[9] / opens["SPY"].iloc[1])
        free = account.hold_one(opens, "SPY")          # the plan charges the index fund nothing
        self.assertAlmostEqual(free.iloc[9], 500.0 * opens["SPY"].iloc[9] / opens["SPY"].iloc[1])
        opens.iloc[4, -1] = np.nan
        with self.assertRaisesRegex(ValueError, "every day"):
            account.hold_one(opens, "SPY")
        with self.assertRaisesRegex(ValueError, "at least two days"):
            account.hold_one(make_opens(1), "SPY")

    def test_equal_weight_reset_with_a_cost_by_hand(self):
        index = pd.bdate_range("2020-01-27", periods=8)       # February starts at row 5
        opens = pd.DataFrame({"A": 10.0, "B": 10.0}, index=index)
        opens.loc[index[3]:, "A"] = 20.0
        members = pd.DataFrame(True, index=index, columns=["A", "B"])
        value = account.equal_weight(members, opens, cost=0.01, start=100.0)
        self.assertAlmostEqual(value.iloc[1], 99.0)           # 1% of the 100 bought
        self.assertAlmostEqual(value.iloc[4], 148.5)          # 49.5 doubled, 49.5 flat
        # the reset moves 24.75 out of A and 24.75 into B: a fee of 1% of 49.5
        self.assertAlmostEqual(value.iloc[5], 148.5 - 0.495)
        self.assertAlmostEqual(value.iloc[7], 148.5 - 0.495)

    def test_equal_weight_does_not_hold_a_member_with_no_open_on_the_trade_day(self):
        index = pd.bdate_range("2020-01-06", periods=6)
        opens = pd.DataFrame({"A": 10.0, "B": 10.0}, index=index)
        opens.loc[index[1], "A"] = np.nan             # no open on the day everything is bought
        opens.loc[index[3]:, "A"] = 50.0
        members = pd.DataFrame(True, index=index, columns=["A", "B"])
        value = account.equal_weight(members, opens, cost=0.0, start=100.0)
        self.assertAlmostEqual(value.iloc[5], 100.0)  # all of it went into B

    def test_equal_weight_without_costs_is_the_average_stock_within_a_month(self):
        opens = stocks(make_opens(15))                # 2020-01-01 to 2020-01-21: one month
        members = pd.DataFrame(True, index=opens.index, columns=opens.columns)
        value = account.equal_weight(members, opens, cost=0.0, start=500.0)
        expected = 500.0 * (opens.iloc[14] / opens.iloc[1]).mean()
        self.assertAlmostEqual(value.iloc[14], expected)

    def test_equal_weight_resets_at_the_first_open_of_a_month_and_drops_a_leaver(self):
        index = pd.bdate_range("2020-01-27", periods=10)      # February starts at row 5
        opens = pd.DataFrame({"A": 10.0, "B": 10.0}, index=index)
        opens.loc[index[3]:, "A"] = 20.0
        members = pd.DataFrame(True, index=index, columns=["A", "B"])
        members.loc[index[4]:, "A"] = False           # A leaves the index before February
        value = account.equal_weight(members, opens, cost=0.0, start=100.0)
        self.assertAlmostEqual(value.iloc[4], 150.0)  # 50 in A doubled, 50 in B flat
        opens.loc[index[6]:, "B"] = 30.0
        value = account.equal_weight(members, opens, cost=0.0, start=100.0)
        self.assertAlmostEqual(value.iloc[9], 450.0)  # all 150 went into B at 10 on the reset

    def test_equal_weight_uses_the_members_known_the_day_before_the_reset(self):
        index = pd.bdate_range("2020-01-27", periods=10)      # February starts at row 5
        opens = pd.DataFrame({"A": 10.0, "B": 10.0}, index=index)
        opens.loc[index[6]:, "B"] = 30.0
        members = pd.DataFrame({"A": True, "B": False}, index=index)
        members.loc[index[5]:, "B"] = True            # B joins on the reset day itself: too late
        value = account.equal_weight(members, opens, cost=0.0, start=100.0)
        self.assertAlmostEqual(value.iloc[9], 100.0)

    def test_equal_weight_values_a_stock_that_stops_trading_at_its_last_open(self):
        index = pd.bdate_range("2020-01-06", periods=8)       # one month
        opens = pd.DataFrame({"A": 10.0, "B": 10.0}, index=index)
        opens.loc[index[3], "A"] = 14.0
        opens.loc[index[4]:, "A"] = np.nan
        members = pd.DataFrame(True, index=index, columns=["A", "B"])
        value = account.equal_weight(members, opens, cost=0.0, start=100.0)
        self.assertAlmostEqual(value.iloc[7], 120.0)

    def test_equal_weight_charges_only_what_is_traded(self):
        index = pd.bdate_range("2020-01-27", periods=8)
        opens = pd.DataFrame({"A": 10.0, "B": 10.0}, index=index)
        members = pd.DataFrame(True, index=index, columns=["A", "B"])
        value = account.equal_weight(members, opens, cost=0.01, start=100.0)
        self.assertAlmostEqual(value.iloc[1], 99.0)   # the first purchase: 1% of 100
        self.assertAlmostEqual(value.iloc[7], 99.0)   # February's reset has nothing to trade


class RankingTest(unittest.TestCase):
    def test_a_perfect_ranking_scores_one_and_its_reverse_minus_one(self):
        opens = stocks(make_opens(40))
        growth = account.period_growth(opens)
        daily = account.rank_correlation(growth, opens)
        self.assertTrue(np.allclose(daily.dropna(), 1.0))
        self.assertTrue(np.allclose(account.rank_correlation(-growth, opens).dropna(), -1.0))
        self.assertEqual(daily.notna().sum(), 40 - 6)         # days whose selling day is in the data

    def test_matches_a_rank_correlation_worked_out_by_hand(self):
        opens = stocks(make_opens(40, seed=8))
        rng = np.random.default_rng(9)
        scores = pd.DataFrame(rng.normal(size=opens.shape), index=opens.index, columns=opens.columns)
        scores.iloc[7, :5] = np.nan
        opens.iloc[8, 5] = np.nan                     # scored, but cannot be bought the next day
        daily = account.rank_correlation(scores, opens)
        kept = scores.iloc[7].dropna().index[1:]
        growth = opens.iloc[13][kept] / opens.iloc[8][kept]
        expected = np.corrcoef(scores.iloc[7][kept].rank(), growth.rank())[0, 1]
        self.assertAlmostEqual(daily.iloc[7], expected)

    def test_a_day_with_too_few_names_or_no_spread_counts_as_zero(self):
        opens = stocks(make_opens(40))
        scores = account.period_growth(opens)
        scores.iloc[5, 9:] = np.nan                   # nine names left
        scores.iloc[6, 10:] = np.nan                  # ten: enough
        scores.iloc[7] = 3.0                          # every score equal
        daily = account.rank_correlation(scores, opens)
        self.assertEqual(daily.iloc[5], 0.0)
        self.assertAlmostEqual(daily.iloc[6], 1.0)
        self.assertEqual(daily.iloc[7], 0.0)
        self.assertTrue(daily.iloc[-6:].isna().all())         # selling day past the data: no value

    def test_a_model_that_speaks_on_few_days_is_judged_on_all_of_them(self):
        opens = stocks(make_opens(250))
        scores = flat_scores(opens)
        scores.iloc[:12] = account.period_growth(opens).iloc[:12]     # right on 12 days, silent after
        mean, low, high = account.block_interval(account.rank_correlation(scores, opens))
        self.assertAlmostEqual(mean, 12 / 244)

    def test_no_signal_gives_an_interval_around_zero_and_a_signal_one_above_it(self):
        opens = stocks(make_opens(400, seed=10))
        rng = np.random.default_rng(11)
        noise = pd.DataFrame(rng.normal(size=opens.shape), index=opens.index, columns=opens.columns)
        mean, low, high = account.block_interval(account.rank_correlation(noise, opens))
        self.assertTrue(low < 0 < high)
        self.assertTrue(low <= mean <= high)
        hint = account.period_growth(opens).rank(axis=1) + 40 * noise   # mostly noise, some truth
        mean, low, high = account.block_interval(account.rank_correlation(hint, opens))
        self.assertGreater(low, 0)

    def test_block_interval_draws_whole_blocks(self):
        # every block is all 1 or all -1, so a resampled mean moves in steps of whole blocks
        daily = pd.Series(np.repeat([1.0, -1.0, 1.0, -1.0], 10))
        mean, low, high = account.block_interval(daily, block=10, draws=2000)
        self.assertAlmostEqual(mean, 0.0)
        self.assertAlmostEqual(low, -1.0)
        self.assertAlmostEqual(high, 1.0)
        with self.assertRaisesRegex(ValueError, "no day has a value"):
            account.block_interval(pd.Series([np.nan, np.nan]))

    def test_block_interval_weights_days_not_blocks_and_takes_a_level(self):
        rng = np.random.default_rng(12)
        daily = pd.Series(rng.normal(0.02, 0.1, 205))         # the last block has 5 days
        daily.iloc[40:48] = np.nan
        mean, low, high = account.block_interval(daily)
        self.assertAlmostEqual(mean, np.nanmean(daily.to_numpy()))
        _, low_90, high_90 = account.block_interval(daily, level=0.90)
        _, low_99, high_99 = account.block_interval(daily, level=0.99)
        self.assertTrue(low_99 < low < low_90 < mean < high_90 < high < high_99)
        # the spread of the mean of 205 independent days is close to sd / sqrt(205)
        self.assertAlmostEqual((high - low) / 2, 1.96 * np.nanstd(daily.to_numpy()) / np.sqrt(197), delta=0.004)
        # ten blocks of one day at 1 and one long run at 0: blocks weigh by their days
        lumpy = pd.Series([1.0] + [np.nan] * 9 + [0.0] * 90)
        mean, low, high = account.block_interval(lumpy)
        self.assertAlmostEqual(mean, 1 / 91)
        self.assertLess(high, 0.1)                    # a mean of block means would reach 0.3
        for wrong in (95, 0.05, 1.0):
            with self.assertRaisesRegex(ValueError, "from 0.5 up to 1"):
                account.block_interval(daily, level=wrong)


class PlanNumbersTest(unittest.TestCase):
    def test_the_numbers_fixed_in_the_model_plan(self):
        self.assertEqual((account.START, account.TOP, account.HOLD, account.COST), (500.0, 10, 5, 0.0005))
        self.assertEqual((account.PICKERS, account.BLOCK, account.SEED, account.MIN_NAMES), (1000, 10, 2016, 10))


if __name__ == "__main__":
    unittest.main()

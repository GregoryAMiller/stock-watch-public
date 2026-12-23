import unittest

import numpy as np
import pandas as pd

from stockwatch import account, linear

COMPANIES = [f"C{i:02d}" for i in range(40)]


def make_table(days=300, seed=5, weight=0.02) -> tuple:
    """Opens whose 5-day growth follows input "a" (and not "b"), every company a member."""
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2017-01-02", periods=days)
    a = pd.DataFrame(rng.normal(size=(days, 40)), index=index, columns=COMPANIES)
    b = pd.DataFrame(rng.normal(size=(days, 40)), index=index, columns=COMPANIES)
    # the move from the open of row i+1 to the open of row i+2 follows a's row i
    step = (weight * a + rng.normal(0, 0.01, (days, 40))).shift(2).fillna(0.0)
    opens = 50 * np.exp(step.cumsum())
    table = {"opens": opens, "closes": opens * 1.001, "terminal_table": None,
             "members": pd.DataFrame(True, index=index, columns=COMPANIES)}
    return table, {"a": a, "b": b}


def rough_table(days=260, seed=11) -> tuple:
    """A table with everything that can go wrong in it: gaps, non-members, a failure with a
    tracked value, a company that just stops, one that pauses across row 199, missing inputs."""
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2017-01-02", periods=days)
    inputs = {name: pd.DataFrame(rng.normal(size=(days, 40)), index=index, columns=COMPANIES) for name in "abc"}
    step = (0.01 * inputs["a"] - 0.005 * inputs["b"] + rng.normal(0, 0.01, (days, 40))).shift(2).fillna(0.0)
    opens = 50 * np.exp(step.cumsum())
    closes = opens * np.exp(rng.normal(0, 0.01, (days, 40)))
    gone = pd.DataFrame(rng.random((days, 40)) < 0.03, index=index, columns=COMPANIES)       # days without a bar
    gone.iloc[121:, 0] = True               # C00 fails after row 120: the tracked table says it was worth nothing
    gone.iloc[151:, 1] = True               # C01 stops after row 150: worth its last close
    gone.iloc[195:206, 2] = True            # C02 pauses across the end of the fit and trades again
    gone.iloc[120, 0] = gone.iloc[150, 1] = False
    opens, closes = opens.mask(gone), closes.mask(gone)
    members = pd.DataFrame(np.tile(rng.random(40) < 0.8, (days, 1)), index=index, columns=COMPANIES)
    members.iloc[:, :3] = True
    members.iloc[60:, 5] = False
    for name, frame in inputs.items():
        frame[rng.random((days, 40)) < 0.05] = np.nan
    for frame in inputs.values():
        frame.iloc[30:40, 7] = np.nan       # C07 has no input at all on these days
    inputs["c"].iloc[100, 10:20] = 3.0      # ties
    terminal = pd.DataFrame({"last_bar": [index[120]], "value": [0.0]}, index=pd.Index(["C00"], name="company"))
    return {"opens": opens, "closes": closes, "members": members, "terminal_table": terminal}, inputs


def place(values: pd.Series) -> pd.Series:
    return (values.rank() - 0.5) / len(values) - 0.5


def slow_fit(table, inputs, first, last, hold) -> np.ndarray:
    """The plan's fit written one day and one stock at a time."""
    opens, closes = table["opens"].iloc[first:last + 1], table["closes"].iloc[first:last + 1]
    members = table["members"].iloc[first:last + 1]
    cut = {name: frame.iloc[first:last + 1] for name, frame in inputs.items()}
    rows, wanted = [], []
    for i in range(len(opens)):
        if i + 1 + hold > len(opens) - 1:           # sold after the end: not used
            continue
        inside = [c for c in COMPANIES if members[c].iloc[i]]
        places = {name: place(frame.iloc[i][inside].dropna()) for name, frame in cut.items()}
        growth = {}
        for c in inside:
            if np.isnan(opens[c].iloc[i + 1]) or not any(c in found.index for found in places.values()):
                continue
            series, sell = opens[c], i + 1 + hold
            price = series.iloc[:sell + 1].dropna().iloc[-1]                  # the last open so far
            if series.iloc[sell:].isna().all():                               # it never opens again
                last_close = closes[c].dropna()
                if last_close.index[-1] < closes.index[-1]:
                    price = last_close.iloc[-1]
                    tracked = table["terminal_table"]
                    if c in tracked.index and tracked.at[c, "last_bar"] == last_close.index[-1]:
                        price = tracked.at[c, "value"]
            growth[c] = price / series.iloc[i + 1]
        ranks = place(pd.Series(growth))
        for c in ranks.index:
            rows.append([places[name].get(c, 0.0) for name in cut])
            wanted.append(ranks[c])
    return np.linalg.lstsq(np.array(rows), np.array(wanted), rcond=None)[0]


class AgainstTheSlowFitTest(unittest.TestCase):
    def setUp(self):
        self.table, self.inputs = rough_table()
        self.index = self.table["opens"].index

    def fit(self, first, last, hold, table=None, inputs=None):
        return linear.fit(table or self.table, inputs or self.inputs, f"{self.index[first]:%Y-%m-%d}",
                          f"{self.index[last]:%Y-%m-%d}", hold)

    def test_the_weights_equal_the_plan_s_fit_done_by_hand(self):
        for first, last, hold in ((0, 199, 5), (20, 199, 3), (0, 140, 5)):
            np.testing.assert_allclose(self.fit(first, last, hold), slow_fit(self.table, self.inputs, first, last, hold),
                                       rtol=0, atol=1e-10)

    def test_the_failure_s_tracked_value_and_the_stopped_company_s_last_close_both_count(self):
        table = dict(self.table, terminal_table=self.table["terminal_table"].iloc[:0])
        self.assertFalse(np.allclose(self.fit(0, 199, 5, table), self.fit(0, 199, 5)))
        closes = self.table["closes"].copy()
        closes.iloc[150, 1] *= 3
        self.assertFalse(np.allclose(self.fit(0, 199, 5, dict(self.table, closes=closes)), self.fit(0, 199, 5)))

    def test_nothing_after_the_end_or_before_the_start_reaches_the_weights(self):
        before = self.fit(20, 199, 5)
        rng = np.random.default_rng(1)
        table = {name: self.table[name].copy() for name in ("opens", "closes", "members")}
        table["terminal_table"] = self.table["terminal_table"]
        inputs = {name: frame.copy() for name, frame in self.inputs.items()}
        outside = np.r_[0:20, 200:len(self.index)]
        for frame in (table["opens"], table["closes"]):
            frame.iloc[outside] = frame.iloc[outside] * rng.uniform(0.2, 5, (len(outside), 40))
        table["members"].iloc[outside] = rng.random((len(outside), 40)) < 0.5
        for frame in inputs.values():
            frame.iloc[outside] = rng.normal(size=(len(outside), 40))
        pd.testing.assert_series_equal(self.fit(20, 199, 5, table, inputs), before)

    def test_a_stock_changes_nothing_while_it_is_not_a_member(self):
        before = self.fit(0, 199, 5)
        out = ~self.table["members"]
        inputs = {name: frame.where(~out, -frame) for name, frame in self.inputs.items()}
        # prices only for a stock that is never a member: one bought as a member is still sold after it leaves
        never = [c for c in COMPANIES if not self.table["members"][c].any()]
        self.assertGreater(len(never), 2)
        table = dict(self.table, opens=self.table["opens"].copy(), closes=self.table["closes"].copy())
        for name in ("opens", "closes"):
            table[name][never] = table[name][never] * np.linspace(1, 30, len(self.index))[:, None]
        pd.testing.assert_series_equal(self.fit(0, 199, 5, table, inputs), before)

    def test_inputs_with_other_days_or_companies_are_refused_not_lined_up_by_position(self):
        inputs = dict(self.inputs, a=self.inputs["a"][COMPANIES[::-1]])
        with self.assertRaisesRegex(ValueError, "input a does not have the days and companies"):
            self.fit(0, 199, 5, inputs=inputs)
        with self.assertRaisesRegex(ValueError, "input a does not have the days and companies"):
            linear.predict(inputs, self.table["members"], pd.Series({"a": 1.0, "b": 1.0, "c": 1.0}))
        inputs = dict(self.inputs, b=self.inputs["b"].iloc[1:])
        with self.assertRaisesRegex(ValueError, "input b does not have the days and companies"):
            self.fit(0, 199, 5, inputs=inputs)


class RankedTest(unittest.TestCase):
    def test_places_run_from_low_to_high_around_zero_over_members_only(self):
        index = pd.bdate_range("2020-01-01", periods=2)
        frame = pd.DataFrame([[3.0, 1.0, 2.0, 100.0], [np.nan, 5.0, 4.0, 1.0]], index=index, columns=list("wxyz"))
        members = pd.DataFrame([[True, True, True, False], [True, True, True, True]], index=index, columns=list("wxyz"))
        places = linear.ranked(frame, members)
        np.testing.assert_allclose(places.iloc[0, :3], [1 / 3, -1 / 3, 0.0])
        self.assertTrue(np.isnan(places.iloc[0, 3]))                    # not a member: no place
        self.assertTrue(np.isnan(places.iloc[1, 0]))                    # no value: no place
        np.testing.assert_allclose(places.iloc[1, 1:], [1 / 3, 0.0, -1 / 3])
        np.testing.assert_allclose(places.mean(axis=1), 0.0, atol=1e-12)

    def test_a_wild_value_and_a_day_with_no_member_do_no_harm(self):
        index = pd.bdate_range("2020-01-01", periods=2)
        frame = pd.DataFrame([[1.0, 2.0, 1e9], [1.0, 2.0, 3.0]], index=index, columns=list("xyz"))
        members = pd.DataFrame([[True] * 3, [False] * 3], index=index, columns=list("xyz"))
        places = linear.ranked(frame, members)
        np.testing.assert_allclose(places.iloc[0], [-1 / 3, 0.0, 1 / 3])
        self.assertTrue(places.iloc[1].isna().all())

    def test_equal_values_share_the_middle_of_their_places(self):
        index = pd.bdate_range("2020-01-01", periods=1)
        frame = pd.DataFrame([[1.0, 5.0, 5.0, 9.0]], index=index, columns=list("wxyz"))
        places = linear.ranked(frame, pd.DataFrame(True, index=index, columns=list("wxyz")))
        np.testing.assert_allclose(places.iloc[0], [-0.375, 0.0, 0.0, 0.375])


class FitTest(unittest.TestCase):
    def setUp(self):
        self.table, self.inputs = make_table()
        index = self.table["opens"].index
        self.start, self.end = f"{index[0]:%Y-%m-%d}", f"{index[199]:%Y-%m-%d}"

    def test_the_input_that_drives_growth_gets_the_weight(self):
        weights = linear.fit(self.table, self.inputs, self.start, self.end)
        self.assertEqual(list(weights.index), ["a", "b"])
        self.assertGreater(weights["a"], 0.3)
        self.assertLess(abs(weights["b"]), 0.05)

    def test_scores_from_the_weights_rank_the_days_that_follow(self):
        weights = linear.fit(self.table, self.inputs, self.start, self.end)
        scores = linear.predict(self.inputs, self.table["members"], weights)
        later = self.table["opens"].iloc[200:]
        daily = account.rank_correlation(scores.iloc[200:], later)
        self.assertGreater(daily.mean(), 0.3)

    def test_nothing_after_the_end_reaches_the_weights(self):
        before = linear.fit(self.table, self.inputs, self.start, self.end)
        table = dict(self.table)
        opens = table["opens"].copy()
        opens.iloc[200:] *= np.linspace(1, 9, 40)
        table["opens"], table["closes"] = opens, opens * 1.001
        inputs = {name: frame.copy() for name, frame in self.inputs.items()}
        for frame in inputs.values():
            frame.iloc[200:] = 7.0
        pd.testing.assert_series_equal(linear.fit(table, inputs, self.start, self.end), before)

    def test_a_purchase_sold_after_the_end_is_not_fitted_on(self):
        # rows 194 to 199 are bought before the end and sold after it: their inputs must not count
        before = linear.fit(self.table, self.inputs, self.start, self.end)
        inputs = {name: frame.copy() for name, frame in self.inputs.items()}
        rng = np.random.default_rng(9)
        for frame in inputs.values():
            frame.iloc[194:200] = rng.normal(size=(6, 40))
        pd.testing.assert_series_equal(linear.fit(table := self.table, inputs, self.start, self.end), before)
        inputs["a"].iloc[193] = rng.normal(size=40)                     # the last purchase sold in time does count
        self.assertFalse(linear.fit(table, inputs, self.start, self.end).equals(before))

    def test_a_missing_input_counts_as_the_middle_and_an_empty_one_is_refused(self):
        inputs = {name: frame.copy() for name, frame in self.inputs.items()}
        inputs["b"].iloc[:, :5] = np.nan
        weights = linear.fit(self.table, inputs, self.start, self.end)
        self.assertGreater(weights["a"], 0.3)
        inputs["b"].iloc[:] = np.nan
        with self.assertRaisesRegex(ValueError, "missing, or the same for every stock"):
            linear.fit(self.table, inputs, self.start, self.end)

    def test_too_short_a_span_is_refused(self):
        index = self.table["opens"].index
        with self.assertRaisesRegex(ValueError, "no purchase"):
            linear.fit(self.table, self.inputs, self.start, f"{index[5]:%Y-%m-%d}")

    def test_only_members_are_fitted_on(self):
        members = self.table["members"].copy()
        members.iloc[:, 20:] = False
        table = dict(self.table, members=members)
        inputs = {name: frame.copy() for name, frame in self.inputs.items()}
        before = linear.fit(table, inputs, self.start, self.end)
        inputs["a"].iloc[:, 20:] = -inputs["a"].iloc[:, 20:]            # non-members' inputs turned upside down
        pd.testing.assert_series_equal(linear.fit(table, inputs, self.start, self.end), before)


class PlainTest(unittest.TestCase):
    def test_a_plain_input_keeps_its_size_where_a_ranked_one_keeps_only_its_order(self):
        index = pd.bdate_range("2020-01-01", periods=1)
        frame = pd.DataFrame([[0.0, 0.0, 0.0, 1e-9, 0.2, 9.0]], index=index, columns=list("uvwxyz"))
        members = pd.DataFrame([[True, True, True, True, True, False]], index=index, columns=list("uvwxyz"))
        kept = linear.centred(frame, members)
        np.testing.assert_allclose(kept.iloc[0, :5], np.array([0, 0, 0, 1e-9, 0.2]) - (0.2 + 1e-9) / 5)
        self.assertTrue(np.isnan(kept.iloc[0, 5]))
        places, known = linear.design({"a": frame, "b": frame}, members, plain=("b",))
        self.assertAlmostEqual(places["a"].iloc[0, 3], 0.2)                    # a tiny score ranks second highest
        self.assertAlmostEqual(places["b"].iloc[0, 3], 1e-9 - (0.2 + 1e-9) / 5)   # and as a plain input it is tiny
        self.assertFalse(known.iloc[0, 5])
        with self.assertRaisesRegex(ValueError, "plain and level each name inputs that are there"):
            linear.design({"a": frame}, members, plain=("b",))

    def test_a_level_input_is_passed_on_as_it_is_and_makes_no_stock_known(self):
        index = pd.bdate_range("2020-01-01", periods=2)
        own = pd.DataFrame([[1.0, 2.0, np.nan, 4.0], [3.0, 1.0, 2.0, 9.0]], index=index, columns=list("wxyz"))
        day = pd.DataFrame([[0.9] * 4, [0.2] * 4], index=index, columns=list("wxyz"))
        members = pd.DataFrame([[True, True, True, False], [True, True, True, True]], index=index, columns=list("wxyz"))
        places, known = linear.design({"own": own, "day": day}, members, level=("day",))
        np.testing.assert_allclose(places["day"].to_numpy(), [[0.9, 0.9, 0.9, 0.0], [0.2, 0.2, 0.2, 0.2]])    # not ranked, not centred
        self.assertEqual(known.to_numpy().tolist(), [[True, True, False, False], [True, True, True, True]])   # y has only the day's
        for wrong in ({"level": ("missing",)}, {"level": ("own",), "plain": ("own",)}):
            with self.assertRaisesRegex(ValueError, "plain and level each name inputs that are there"):
                linear.design({"own": own, "day": day}, members, **wrong)
        scores = linear.predict({"own": own, "day": day}, members, pd.Series({"own": 1.0, "day": 10.0}), level=("day",))
        self.assertAlmostEqual(scores.iloc[0, 0], -0.25 + 9.0)
        self.assertTrue(np.isnan(scores.iloc[0, 2]))

    def test_fit_and_predict_use_the_plain_form_alike(self):
        table, inputs = make_table()
        index = table["opens"].index
        start, end = f"{index[0]:%Y-%m-%d}", f"{index[199]:%Y-%m-%d}"
        ranked = linear.fit(table, inputs, start, end)
        plain = linear.fit(table, inputs, start, end, plain=("a",))
        self.assertGreater(plain["a"], 0)
        self.assertNotAlmostEqual(plain["a"], ranked["a"], places=3)           # another scale, so another weight
        scores = linear.predict(inputs, table["members"], plain, plain=("a",))
        expected = (linear.centred(inputs["a"], table["members"]) * plain["a"]
                    + linear.ranked(inputs["b"], table["members"]) * plain["b"])
        pd.testing.assert_frame_equal(scores, expected)
        daily = account.rank_correlation(scores.iloc[200:], table["opens"].iloc[200:])
        self.assertGreater(daily.mean(), 0.3)
        inputs["a"] = inputs["a"] * 1000                                       # the size matters to a plain input
        self.assertAlmostEqual(linear.fit(table, inputs, start, end, plain=("a",))["a"] * 1000, plain["a"], places=9)


class GroupsTest(unittest.TestCase):
    def setUp(self):
        self.index = pd.bdate_range("2020-01-01", periods=2)
        self.frame = pd.DataFrame([[1.0, 2.0, 3.0, 10.0, 30.0, 20.0, 7.0], [3.0, 2.0, 1.0, np.nan, 5.0, 6.0, 7.0]],
                                  index=self.index, columns=list("abcdefg"))
        self.members = pd.DataFrame(True, index=self.index, columns=list("abcdefg"))
        self.members.at[self.index[0], "c"] = False
        self.groups = pd.Series({"a": "x", "d": "y", "b": "x", "e": "y", "c": "x", "f": "y", "g": "alone"})

    def test_a_place_is_among_the_members_of_the_stock_s_own_group(self):
        places = linear.ranked(self.frame, self.members, self.groups)
        self.assertEqual(list(places.columns), list("abcdefg"))
        np.testing.assert_allclose(places.iloc[0][list("ab")], [-0.25, 0.25])          # c is not a member that day
        self.assertTrue(np.isnan(places.iloc[0]["c"]))
        np.testing.assert_allclose(places.iloc[0][list("def")], [-1 / 3, 1 / 3, 0.0])
        np.testing.assert_allclose(places.iloc[1][list("abc")], [1 / 3, 0.0, -1 / 3])
        np.testing.assert_allclose(places.iloc[1][list("ef")], [-0.25, 0.25])           # d has no value
        self.assertEqual(places["g"].tolist(), [0.0, 0.0])                               # alone in its group: the middle
        across = linear.ranked(self.frame, self.members)
        self.assertGreater(across.iloc[0]["d"], across.iloc[0]["b"])                     # across all, d is above b
        self.assertLess(places.iloc[0]["d"], places.iloc[0]["b"])

    def test_a_company_without_a_group_is_refused(self):
        with self.assertRaisesRegex(ValueError, "no group"):
            linear.ranked(self.frame, self.members, self.groups.drop("g"))

    def test_fit_and_predict_rank_inputs_within_groups_and_growth_across_all(self):
        table, inputs = make_table()
        index = table["opens"].index
        start, end = f"{index[0]:%Y-%m-%d}", f"{index[199]:%Y-%m-%d}"
        groups = pd.Series({company: f"g{number % 4}" for number, company in enumerate(COMPANIES)})
        weights = linear.fit(table, inputs, start, end, groups=groups)
        self.assertGreater(weights["a"], 0.2)
        self.assertFalse(np.allclose(weights, linear.fit(table, inputs, start, end)))
        scores = linear.predict(inputs, table["members"], weights, groups=groups)
        expected = sum(linear.ranked(inputs[name], table["members"], groups) * weights[name] for name in inputs)
        pd.testing.assert_frame_equal(scores, expected)
        # the growth is still ranked across all: the fit by hand, with only the inputs ranked within groups
        opens, members = table["opens"].loc[start:end], table["members"].loc[start:end]
        sold = np.arange(len(opens)) + 6 <= len(opens) - 1
        growth = linear.ranked(account.period_growth(opens), account.tradable(members, opens))[sold].to_numpy().ravel()
        columns = [linear.ranked(inputs[name].loc[start:end], members, groups)[sold].to_numpy().ravel() for name in inputs]
        use = ~np.isnan(growth)
        by_hand = np.linalg.lstsq(np.column_stack(columns)[use], growth[use], rcond=None)[0]
        np.testing.assert_allclose(weights, by_hand, atol=1e-12)
        # shifting one whole group's input moves nobody's place within it, so no score
        moved = dict(inputs, a=inputs["a"] + pd.Series({company: 50.0 * (groups[company] == "g1") for company in COMPANIES}))
        pd.testing.assert_frame_equal(linear.predict(moved, table["members"], weights, groups=groups), scores)
        pd.testing.assert_series_equal(linear.fit(table, moved, start, end, groups=groups), weights)


class PredictTest(unittest.TestCase):
    def test_the_score_is_the_weighted_sum_of_places_for_members_with_any_input(self):
        index = pd.bdate_range("2020-01-01", periods=1)
        a = pd.DataFrame([[1.0, 2.0, 3.0, np.nan, 9.0]], index=index, columns=list("vwxyz"))
        b = pd.DataFrame([[3.0, np.nan, 1.0, np.nan, 9.0]], index=index, columns=list("vwxyz"))
        members = pd.DataFrame([[True, True, True, True, False]], index=index, columns=list("vwxyz"))
        scores = linear.predict({"a": a, "b": b}, members, pd.Series({"a": 2.0, "b": -1.0}))
        # a's places: -1/3, 0, 1/3; b's places over v and x: 1/4, -1/4; w's missing b counts as 0
        np.testing.assert_allclose(scores.iloc[0, :3], [2 * -1 / 3 - 0.25, 0.0, 2 / 3 + 0.25])
        self.assertTrue(np.isnan(scores.iloc[0, 3]))                    # a member with no input at all
        self.assertTrue(np.isnan(scores.iloc[0, 4]))                    # not a member

    def test_weights_for_other_inputs_are_refused(self):
        index = pd.bdate_range("2020-01-01", periods=1)
        frame = pd.DataFrame([[1.0, 2.0]], index=index, columns=list("xy"))
        members = pd.DataFrame([[True, True]], index=index, columns=list("xy"))
        with self.assertRaisesRegex(ValueError, "same things"):
            linear.predict({"a": frame, "b": frame}, members, pd.Series({"b": 1.0, "a": 1.0}))


if __name__ == "__main__":
    unittest.main()

import unittest

import numpy as np
import pandas as pd

from stockwatch import account, linear, trees
from tests.test_linear import COMPANIES, make_table


def crossed(days=320, seed=8) -> tuple:
    """Opens whose next move follows input "a" only where input "b" is high: nothing a single
    weight on "a" can say."""
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2017-01-02", periods=days)
    a = pd.DataFrame(rng.normal(size=(days, 40)), index=index, columns=COMPANIES)
    b = pd.DataFrame(rng.normal(size=(days, 40)), index=index, columns=COMPANIES)
    push = 0.03 * a * np.sign(b)
    step = (push + rng.normal(0, 0.01, (days, 40))).shift(2).fillna(0.0)
    opens = 50 * np.exp(step.cumsum())
    table = {"opens": opens, "closes": opens * 1.001, "terminal_table": None,
             "members": pd.DataFrame(True, index=index, columns=COMPANIES)}
    return table, {"a": a, "b": b}


class TreesTest(unittest.TestCase):
    def test_trees_find_what_one_weight_per_input_cannot(self):
        table, inputs = crossed()
        index = table["opens"].index
        start, end = f"{index[0]:%Y-%m-%d}", f"{index[219]:%Y-%m-%d}"
        model = trees.fit(table, inputs, start, end)
        later = table["opens"].iloc[220:]
        by_trees = account.rank_correlation(trees.predict(inputs, table["members"], model).iloc[220:], later).mean()
        weights = linear.fit(table, inputs, start, end)
        by_line = account.rank_correlation(linear.predict(inputs, table["members"], weights).iloc[220:], later).mean()
        self.assertGreater(by_trees, 0.15)
        self.assertLess(abs(by_line), 0.05)

    def test_the_fit_is_on_linear_s_rows_and_nothing_after_the_end_reaches_it(self):
        table, inputs = make_table()
        index = table["opens"].index
        start, end = f"{index[0]:%Y-%m-%d}", f"{index[199]:%Y-%m-%d}"
        made, growth = linear.rows(table, inputs, start, end)
        self.assertEqual(made.shape, (194 * 40, 2))                     # rows 0 to 193 are sold by row 199
        np.testing.assert_allclose(np.linalg.lstsq(made, growth, rcond=None)[0], linear.fit(table, inputs, start, end))
        before = trees.predict(inputs, table["members"], trees.fit(table, inputs, start, end))
        changed = dict(table, opens=table["opens"].copy())
        changed["opens"].iloc[200:] *= np.linspace(1, 9, 40)
        changed["closes"] = changed["opens"] * 1.001
        later = {name: frame.copy() for name, frame in inputs.items()}
        for frame in later.values():
            frame.iloc[200:] = 7.0
        again = trees.predict(inputs, table["members"], trees.fit(changed, later, start, end))
        pd.testing.assert_frame_equal(again, before)                    # the same trees, so the same scores on the same inputs

    def test_scores_keep_the_table_s_shape_and_leave_out_who_linear_leaves_out(self):
        table, inputs = make_table()
        index = table["opens"].index
        members = table["members"].copy()
        members.iloc[:, 5] = False
        members.iloc[100:, 6] = False
        inputs = {name: frame.copy() for name, frame in inputs.items()}
        for frame in inputs.values():
            frame.iloc[150:160, 7] = np.nan
        table = dict(table, members=members)
        model = trees.fit(table, inputs, f"{index[0]:%Y-%m-%d}", f"{index[199]:%Y-%m-%d}")
        scores = trees.predict(inputs, members, model)
        self.assertTrue(scores.index.equals(members.index) and scores.columns.equals(members.columns))
        self.assertTrue(scores.iloc[:, 5].isna().all() and scores.iloc[100:, 6].isna().all() and scores.iloc[150:160, 7].isna().all())
        self.assertEqual(scores.notna().sum().sum(), members.sum().sum() - 10)
        # a row's score is the trees' answer to that row's own places
        places, _ = linear.design(inputs, members)
        row = np.array([[places["a"].iloc[42, 3], places["b"].iloc[42, 3]]])
        self.assertAlmostEqual(scores.iloc[42, 3], float(model.predict(row)[0]))
        self.assertEqual(trees.SETTINGS, {"max_depth": 3, "learning_rate": 0.05, "max_iter": 300, "min_samples_leaf": 500,
                                          "early_stopping": False, "random_state": account.SEED})
        with self.assertRaisesRegex(ValueError, "same things in the same order"):
            trees.predict({"b": inputs["b"], "a": inputs["a"]}, members, model)
        twice = trees.predict(inputs, members, trees.fit(table, inputs, f"{index[0]:%Y-%m-%d}", f"{index[199]:%Y-%m-%d}"))
        pd.testing.assert_frame_equal(twice, scores)                    # fitted twice, the same trees


class LevelTest(unittest.TestCase):
    def test_a_day_s_level_reaches_the_trees_at_the_fit_and_at_the_scoring(self):
        # input "a" pushes the stock up on days whose level is high and down on days whose level is low
        rng = np.random.default_rng(5)
        days = 320
        index = pd.bdate_range("2017-01-02", periods=days)
        a = pd.DataFrame(rng.normal(size=(days, 40)), index=index, columns=COMPANIES)
        high = pd.Series(rng.random(days) < 0.5, index=index)
        level = pd.DataFrame({company: np.where(high, 0.9, 0.1) for company in COMPANIES}, index=index)
        step = (0.03 * a.mul(np.where(high, 1.0, -1.0), axis=0) + rng.normal(0, 0.01, (days, 40))).shift(2).fillna(0.0)
        opens = 50 * np.exp(step.cumsum())
        members = pd.DataFrame(True, index=index, columns=COMPANIES)
        table = {"opens": opens, "closes": opens * 1.001, "terminal_table": None, "members": members}
        inputs = {"a": a, "level": level}
        start, end = f"{index[0]:%Y-%m-%d}", f"{index[219]:%Y-%m-%d}"
        model = trees.fit(table, inputs, start, end, level=("level",))
        scores = trees.predict(inputs, members, model, level=("level",))
        later = opens.iloc[220:]
        self.assertGreater(account.rank_correlation(scores.iloc[220:], later).mean(), 0.15)
        blind = trees.predict(inputs, members, model)                      # the level ranked away: every day looks the same
        self.assertLess(abs(account.rank_correlation(blind.iloc[220:], later).mean()), 0.08)
        with self.assertRaisesRegex(ValueError, "the same for every stock"):
            trees.fit(table, inputs, start, end)                            # ranked within the day, a level is nothing


if __name__ == "__main__":
    unittest.main()

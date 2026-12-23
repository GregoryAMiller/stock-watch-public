import unittest
from collections import Counter

import numpy as np
import pandas as pd

from stockwatch import account, linear, releases

COMPANIES = [f"C{i:02d}" for i in range(30)]
FILLER = [f"filler{chr(97 + i)}{chr(97 + j)}" for i in range(5) for j in range(8)]


def make_world(days=420, seed=7) -> tuple:
    """A table and its releases: a release that says "record" is followed by a rising week,
    one that says "impairment" by a falling one."""
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2017-01-02", periods=days)
    step = pd.DataFrame(rng.normal(0, 0.01, (days, 30)), index=index, columns=COMPANIES)
    rows = []
    for number, company in enumerate(COMPANIES):
        for at in range(5 + number % 20, days - 8, 20):
            good = bool(rng.integers(2))
            text = " ".join(rng.choice(FILLER, size=30)) + (" record record" if good else " impairment impairment")
            when = pd.Timestamp(f"{index[at]:%Y-%m-%d} 07:00:00", tz="America/New_York").tz_convert("UTC")
            rows.append((company, f"{company}-{at}", when, text))
            step.iloc[at + 2:at + 7, number] += 0.02 if good else -0.02       # from the buying open on
    opens = 50 * np.exp(step.cumsum())
    table = {"opens": opens, "closes": opens * np.exp(rng.normal(0, 0.003, opens.shape)), "terminal_table": None,
             "members": pd.DataFrame(True, index=index, columns=COMPANIES)}
    frame = pd.DataFrame(rows, columns=["company", "accession", "accepted_utc", "text"])
    frame["accepted_utc"] = frame["accepted_utc"].astype("datetime64[us, UTC]")
    return table, frame


class DecidedTest(unittest.TestCase):
    def test_each_release_gets_its_decision_day_and_word_counts(self):
        table, frame = make_world()
        index = table["opens"].index
        extra = pd.DataFrame({"company": ["C00", "ZZZ", "C01"], "accession": ["late", "other", "old"],
                              "accepted_utc": pd.to_datetime([f"{index[50]:%Y-%m-%d} 21:30:00+00:00", f"{index[50]:%Y-%m-%d} 12:00:00+00:00",
                                                              "2010-01-05 12:00:00+00:00"]).astype("datetime64[us, UTC]"),
                              "text": ["Record record sales 2017", "x", "y"]})
        made = releases.decided(table, pd.concat([frame, extra], ignore_index=True))
        self.assertEqual(len(made), len(frame) + 1)                         # the unknown company and the old one are out
        late = made[made["accession"] == "late"].iloc[0]
        self.assertEqual(late["day"], index[51])                           # accepted after the close in New York
        self.assertEqual(dict(late["words"]), {"record": 2, "sales": 1})
        self.assertNotIn("text", made.columns)
        self.assertTrue(made["day"].is_monotonic_increasing)


class OutcomesTest(unittest.TestCase):
    def setUp(self):
        self.table, frame = make_world()
        self.made = releases.decided(self.table, frame)
        self.index = self.table["opens"].index

    def test_the_outcome_is_the_place_of_the_growth_that_followed_among_the_day_s_members(self):
        end = self.index[299]
        found = releases.outcomes(self.table, self.made, end)
        opens = self.table["opens"].loc[:end]
        places = linear.ranked(account.period_growth(opens), self.table["members"].loc[:end] & opens.shift(-1).notna())
        row = self.made[self.made["day"] == self.index[105]].iloc[0]
        self.assertAlmostEqual(found[row.name], places.at[row["day"], row["company"]])
        good = np.array(["record" in counted for counted in self.made["words"]])
        known = found.notna().to_numpy()
        self.assertGreater(found[known & good].mean(), 0.15)
        self.assertLess(found[known & ~good].mean(), -0.15)

    def test_a_purchase_sold_after_the_end_has_no_outcome_and_later_prices_change_none(self):
        end = self.index[299]
        found = releases.outcomes(self.table, self.made, end)
        self.assertTrue(found[self.made["day"] > self.index[293]].isna().all())          # 294 + 1 + 5 is past 299
        self.assertTrue(found[self.made["day"] <= self.index[293]].notna().all())
        table = dict(self.table, opens=self.table["opens"].copy(), closes=self.table["closes"].copy())
        table["opens"].iloc[300:] *= 3
        table["closes"].iloc[300:] *= 3
        pd.testing.assert_series_equal(releases.outcomes(table, self.made, end), found)

    def test_the_growth_runs_from_the_next_open_to_the_open_five_days_on(self):
        end = self.index[299]
        found = releases.outcomes(self.table, self.made, end)
        opens = self.table["opens"]
        for position in (40, 105, 250):
            day = self.index[position]
            growth = opens.iloc[position + 6] / opens.iloc[position + 1]
            place = (growth.rank() - 0.5) / len(growth) - 0.5
            for row in self.made[self.made["day"] == day].itertuples():
                self.assertAlmostEqual(found[row.Index], place[row.company])
        three = releases.outcomes(self.table, self.made, end, hold=3)
        growth = opens.iloc[105 + 4] / opens.iloc[105 + 1]
        row = self.made[self.made["day"] == self.index[105]].iloc[0]
        self.assertAlmostEqual(three[row.name], ((growth.rank() - 0.5) / len(growth) - 0.5)[row["company"]])

    def test_a_stock_halted_at_the_end_is_valued_by_what_was_known_then(self):
        # C02 has no bar from row 291 to 305 and none after 349; C04 is a member only until row 280
        table = {name: self.table[name].copy() for name in ("opens", "closes", "members")}
        table["terminal_table"] = None
        for name in ("opens", "closes"):
            table[name].iloc[291:306, 2] = np.nan
            table[name].iloc[350:, 2] = np.nan
        table["members"].iloc[281:, 4] = False
        table["closes"].iloc[290, 2] *= 1.5             # its last close is far from its last open
        end = self.index[299]
        found = releases.outcomes(table, self.made, end)
        # its release of row 287 is bought at the open of 288 and sold on 293, in the halt: worth its last close
        mine = self.made[(self.made["company"] == "C02") & (self.made["day"] == self.index[287])]
        self.assertEqual(len(mine), 1)
        growth = table["opens"].iloc[293] / table["opens"].iloc[288]
        growth["C02"] = table["closes"].iloc[290, 2] / table["opens"].iloc[288, 2]
        growth = growth[table["members"].iloc[287]]
        self.assertAlmostEqual(found[mine.index[0]], ((growth.rank() - 0.5) / len(growth) - 0.5)["C02"])
        later = {name: table[name].copy() for name in ("opens", "closes", "members")}
        later["terminal_table"] = None
        for name in ("opens", "closes"):
            later[name].iloc[300:] *= 4
        later["members"].iloc[300:] = False
        pd.testing.assert_series_equal(releases.outcomes(later, self.made, end), found)
        gone = self.made[(self.made["company"] == "C04") & (self.made["day"] > self.index[280])]
        self.assertTrue(len(gone) > 0 and found[gone.index].isna().all())

    def test_a_non_member_has_no_outcome(self):
        members = self.table["members"].copy()
        members["C03"] = False
        found = releases.outcomes(dict(self.table, members=members), self.made, self.index[299])
        self.assertTrue(found[self.made["company"] == "C03"].isna().all())


class ReadTest(unittest.TestCase):
    def setUp(self):
        self.table, frame = make_world()
        self.made = releases.decided(self.table, frame)
        self.index = self.table["opens"].index
        self.cuts = [self.index[199], self.index[299]]

    def read(self, table=None, made=None, cuts=None, enough=200, **choice):
        choice = {"least": 0.05, "most": 0.9, **choice}
        return releases.read(table or self.table, self.made if made is None else made, cuts or self.cuts,
                             0.001, enough, **choice)

    def test_releases_after_the_first_cut_are_scored_and_the_good_ones_higher(self):
        scores, started = self.read()
        self.assertEqual(started, self.index[199])
        self.assertTrue(scores[self.made["day"] <= self.index[199]].isna().all())
        self.assertTrue(scores[self.made["day"] > self.index[199]].notna().all())
        good = np.array(["record" in counted for counted in self.made["words"]])
        late = (self.made["day"] > self.index[199]).to_numpy()
        self.assertGreater(scores[late & good].min(), scores[late & ~good].max())

    def test_a_score_holds_nothing_from_after_its_reader_s_cut(self):
        before, _ = self.read()
        table = dict(self.table, opens=self.table["opens"].copy(), closes=self.table["closes"].copy())
        rng = np.random.default_rng(1)
        table["opens"].iloc[200:] *= rng.uniform(0.5, 2.0, (len(self.index) - 200, 30))
        table["closes"].iloc[200:] *= 1.7
        made = self.made.copy()
        second = (made["day"] > self.index[299]).to_numpy()
        made.loc[second, "words"] = [{"impairment": 5, "newword": 3}] * int(second.sum())
        after, _ = self.read(table, made)
        first = ((self.made["day"] > self.index[199]) & (self.made["day"] <= self.index[299])).to_numpy()
        pd.testing.assert_series_equal(after[first], before[first])
        self.assertFalse(np.allclose(after[second], before[second]))        # their own words did change

    def test_the_words_are_chosen_from_the_releases_a_reader_is_fitted_on_and_no_others(self):
        # every release up to the second cut says "common", none after: to each reader it is in all
        # of its documents, so it is too common to be a word. Chosen over all releases it would not be.
        made = self.made.copy()
        early = (made["day"] <= self.index[299]).to_numpy()
        made.loc[early, "words"] = [counted + Counter({"common": 9}) for counted in made.loc[early, "words"]]
        with_word, _ = self.read(made=made)
        without, _ = self.read()
        pd.testing.assert_series_equal(with_word, without)
        # and a word only later releases use cannot be in an earlier reader: its scores do not move
        late = (made["day"] > self.index[299]).to_numpy()
        made.loc[late, "words"] = [counted + Counter({"lateword": 9}) for counted in made.loc[late, "words"]]
        again, _ = self.read(made=made, top=40)
        base, _ = self.read(top=40)
        first = ((made["day"] > self.index[199]) & ~late).to_numpy()
        pd.testing.assert_series_equal(again[first], base[first])

    def test_the_second_reader_takes_over_after_its_cut_and_learns_from_what_came_between(self):
        one, _ = self.read(cuts=[self.index[199]])
        two, _ = self.read()
        first = ((self.made["day"] > self.index[199]) & (self.made["day"] <= self.index[299])).to_numpy()
        second = (self.made["day"] > self.index[299]).to_numpy()
        pd.testing.assert_series_equal(one[first], two[first])
        self.assertFalse(np.allclose(one[second], two[second]))
        on_cut = (self.made["day"] == self.index[299]).to_numpy()       # decided on the cut day: the earlier reader's
        self.assertTrue(on_cut.any())
        pd.testing.assert_series_equal(one[on_cut], two[on_cut])

    def test_too_few_earlier_releases_give_no_score_and_say_where_scoring_starts(self):
        scores, started = self.read(cuts=[self.index[20], self.index[299]])
        self.assertEqual(started, self.index[299])                          # the first cut had too few
        self.assertTrue(scores[self.made["day"] <= self.index[299]].isna().all())
        self.assertTrue(scores[self.made["day"] > self.index[299]].notna().all())
        few, started = self.read(cuts=[self.index[20]], enough=10 ** 6)
        self.assertIsNone(started)
        self.assertTrue(few.isna().all())
        scores, started = self.read(cuts=[self.index[40], self.index[299]], enough=3)
        self.assertEqual(started, self.index[40])
        self.assertTrue(scores[self.made["day"] > self.index[40]].notna().all())

    def test_a_release_with_no_words_has_no_score_and_teaches_nothing(self):
        made = self.made.copy()
        blank = made.index[(made["day"] > self.index[150]) & (made["company"] == "C03")]
        made.loc[blank, "words"] = [Counter()] * len(blank)
        scores, _ = self.read(made=made)
        self.assertTrue(scores[blank].isna().all())
        self.assertEqual(scores.notna().sum(), (self.made["day"] > self.index[199]).sum() - (made.loc[blank, "day"] > self.index[199]).sum())
        dropped, _ = self.read(made=made.drop(index=blank))
        pd.testing.assert_series_equal(scores.drop(index=blank), dropped)

    def test_bad_cuts_are_refused(self):
        with self.assertRaisesRegex(ValueError, "in order"):
            self.read(cuts=[self.index[299], self.index[199]])
        with self.assertRaisesRegex(ValueError, "before the table's first day"):
            self.read(cuts=[pd.Timestamp("2010-01-04"), self.index[199]])


class InputsTest(unittest.TestCase):
    def setUp(self):
        self.table, _ = make_world(days=120)
        self.index = self.table["opens"].index
        days = [self.index[i] for i in (30, 30, 33, 60, 10, 70)]
        self.made = pd.DataFrame({"day": days, "company": ["C00", "C00", "C00", "C01", "C02", "C04"],
                                  "accession": list("abcdef")})
        self.scores = pd.Series([0.2, 0.4, -0.5, 0.7, 0.9, np.nan])
        self.covered = pd.DataFrame(True, index=self.index, columns=COMPANIES)
        self.covered["C05"] = False
        self.covered.iloc[:50, 1] = False                # C01 is covered from row 50

    def test_the_latest_score_is_carried_for_the_window_and_is_zero_otherwise(self):
        made = releases.inputs(self.table, self.made, self.scores, self.covered, self.index[19], windows=(5, 21))
        self.assertEqual(list(made), ["text_earn_5", "text_earn_21"])
        five, long = made["text_earn_5"], made["text_earn_21"]
        self.assertAlmostEqual(five.at[self.index[30], "C00"], 0.3)                  # two that day: their mean
        np.testing.assert_allclose(five["C00"].iloc[31:33], [0.3, 0.3])
        self.assertEqual(five["C00"].iloc[33:38].tolist(), [-0.5] * 5)               # the later release takes over
        self.assertEqual(five.at[self.index[38], "C00"], 0.0)
        self.assertEqual(long["C00"].first_valid_index(), self.index[40])            # its first whole window
        self.assertEqual(long["C00"].iloc[40:54].tolist(), [-0.5] * 14)
        self.assertEqual(long.at[self.index[54], "C00"], 0.0)
        self.assertEqual(five.at[self.index[29], "C00"], 0.0)
        self.assertEqual(five["C04"].iloc[70:75].tolist(), [0.0] * 5)                # a release with no score is no release

    def test_missing_outside_the_covered_days_and_until_a_release_could_have_a_score(self):
        made = releases.inputs(self.table, self.made, self.scores, self.covered, self.index[19], windows=(5,))["text_earn_5"]
        self.assertTrue(made["C05"].isna().all())
        self.assertTrue(made["C00"].iloc[:24].isna().all())                         # rows 20 to 24 are the first window
        self.assertEqual(made.at[self.index[24], "C00"], 0.0)
        self.assertEqual(made["C01"].first_valid_index(), self.index[54])
        self.assertAlmostEqual(made.at[self.index[60], "C01"], 0.7)
        self.assertTrue(made["C02"].iloc[10:15].isna().all())                       # scored, but before the first day


class ReadIntoInputsTest(unittest.TestCase):
    def test_days_before_scoring_really_starts_are_missing_not_zero(self):
        table, frame = make_world()
        made = releases.decided(table, frame)
        index = table["opens"].index
        scores, started = releases.read(table, made, [index[20], index[299]], 0.001, least=0.05, most=0.9)
        covered = pd.DataFrame(True, index=index, columns=COMPANIES)
        five = releases.inputs(table, made, scores, covered, started, windows=(5,))["text_earn_5"]
        self.assertEqual(five.first_valid_index(), index[304])              # the first whole window after row 299
        self.assertTrue(five.iloc[:304].isna().all().all())
        self.assertGreater((five.iloc[304:] != 0).sum().sum(), 50)


if __name__ == "__main__":
    unittest.main()

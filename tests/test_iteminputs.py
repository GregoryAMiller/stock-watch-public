import unittest

import numpy as np
import pandas as pd

from stockwatch import iteminputs, items as items_module

CALENDAR = pd.bdate_range("2024-01-01", periods=60)        # Mondays to Fridays from Monday 2024-01-01
LIKE = pd.DataFrame(0.0, index=CALENDAR, columns=["AAA", "BBB", "CCC"])
FIRST, LAST = "2024-01-01", "2024-03-22"


def new_york(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz="America/New_York").tz_convert("UTC")


def make_items(rows) -> pd.DataFrame:
    """Rows of (item_id, symbol, New York time, first seen in New York time or None)."""
    frame = pd.DataFrame({
        "source": "test", "item_id": [row[0] for row in rows], "symbol": [row[1] for row in rows],
        "published_utc": pd.Series([new_york(row[2]) for row in rows]).astype("datetime64[us, UTC]"),
        "time_known": True,
        "first_seen_utc": pd.to_datetime(pd.Series([None if row[3] is None else new_york(row[3]) for row in rows], dtype=object),
                                         utc=True).astype("datetime64[us, UTC]"),
        "kind": "headline", "text": "words", "extra": "{}"})
    frame = frame.astype({column: "str" for column in ("source", "item_id", "symbol", "kind", "text", "extra")})
    items_module.validate(frame)
    return frame


def span(first, last, like=LIKE) -> pd.DataFrame:
    """Covered from the trading day ``first`` to ``last`` for every company, as the old first/last gave."""
    days = (like.index >= pd.Timestamp(first)) & (like.index <= pd.Timestamp(last))
    return pd.DataFrame(np.repeat(days[:, None], like.shape[1], axis=1), index=like.index, columns=like.columns)


def counts(frame, first=FIRST, last=LAST, like=LIKE) -> dict:
    return iteminputs.item_counts(frame, frame["symbol"], like, "test", span(first, last, like))


def random_items(seed=4, n=400) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    minutes = rng.integers(0, 80 * 24 * 60, n)
    return make_items([(f"i{k}", "ABC"[rng.integers(3)] * 3, f"{pd.Timestamp('2024-01-01') + pd.Timedelta(minutes=int(m))}", None)
                       for k, m in enumerate(minutes)])


class DecisionDayTest(unittest.TestCase):
    def test_the_close_splits_the_day_and_closed_days_roll_forward(self):
        frame = make_items([("a", "AAA", "2024-01-03 15:59:59", None), ("b", "AAA", "2024-01-03 16:00:00", None),
                            ("c", "AAA", "2024-01-03 16:00:01", None), ("d", "AAA", "2024-01-06 10:00:00", None),
                            ("e", "AAA", "2024-01-05 23:59:59", None)])
        days = iteminputs.decision_days(frame, CALENDAR)
        self.assertEqual([f"{day:%m-%d}" for day in days], ["01-03", "01-04", "01-04", "01-08", "01-08"])

    def test_an_item_waits_until_it_was_first_seen(self):
        frame = make_items([("a", "AAA", "2024-01-03 10:00:00", "2024-01-03 15:00:00"),
                            ("b", "AAA", "2024-01-03 10:00:00", "2024-01-03 16:30:00"),
                            ("c", "AAA", "2024-01-03 10:00:00", "2024-01-09 09:00:00"),
                            ("d", "AAA", "2024-01-10 10:00:00", "2024-01-03 09:00:00"),
                            ("e", "AAA", "2024-01-03 10:00:00", "2030-01-01 09:00:00"),
                            ("f", "AAA", "2024-01-03 10:00:00", None)])
        days = iteminputs.decision_days(frame, CALENDAR)
        self.assertEqual([f"{day:%m-%d}" for day in days[:4]], ["01-03", "01-04", "01-09", "01-10"])
        self.assertTrue(pd.isna(days[4]))                   # seen after the calendar ends: never usable in it
        self.assertEqual(days[5], pd.Timestamp("2024-01-03"))

    def test_a_first_seen_time_never_gives_a_day_to_an_item_published_outside_the_calendar(self):
        last = f"{CALENDAR[-1]:%Y-%m-%d}"
        frame = make_items([("a", "AAA", "2030-01-01 10:00:00", "2024-01-08 10:00:00"),     # dated after the calendar
                            ("b", "AAA", f"{last} 23:59:59", f"{last} 10:00:00"),            # date-only on its last day
                            ("c", "AAA", "2023-12-20 10:00:00", "2024-01-08 10:00:00")])     # dated before it
        self.assertTrue(iteminputs.decision_days(frame, CALENDAR).isna().all())

    def test_an_item_outside_the_calendar_has_no_day(self):
        frame = make_items([("a", "AAA", "2023-12-20 10:00:00", None), ("b", "AAA", "2025-01-01 10:00:00", None)])
        self.assertTrue(iteminputs.decision_days(frame, CALENDAR).isna().all())


class ItemCountsTest(unittest.TestCase):
    def test_counts_by_window_with_zero_on_quiet_days(self):
        frame = make_items([("a", "AAA", "2024-01-08 09:00:00", None), ("b", "AAA", "2024-01-08 12:00:00", None),
                            ("c", "AAA", "2024-01-10 12:00:00", None), ("d", "BBB", "2024-01-10 12:00:00", None)])
        made = counts(frame)
        self.assertEqual(sorted(made), ["n_test_1", "n_test_21", "n_test_5"])
        one, five = made["n_test_1"], made["n_test_5"]
        self.assertEqual(list(one.loc["2024-01-08":"2024-01-11", "AAA"]), [2.0, 0.0, 1.0, 0.0])
        self.assertEqual(one.at[pd.Timestamp("2024-01-10"), "BBB"], 1.0)
        self.assertEqual(one["CCC"].sum(), 0.0)
        self.assertEqual(list(five.loc["2024-01-08":"2024-01-17", "AAA"]), [2.0, 2.0, 3.0, 3.0, 3.0, 1.0, 1.0, 0.0])

    def test_a_count_is_missing_until_its_window_fits_inside_the_source(self):
        frame = make_items([("a", "AAA", "2024-01-09 09:00:00", None)])
        made = counts(frame, first="2024-01-03", last="2024-02-09")
        one, five, long = made["n_test_1"]["AAA"], made["n_test_5"]["AAA"], made["n_test_21"]["AAA"]
        self.assertTrue(one.loc[:"2024-01-02"].isna().all() and one.loc["2024-02-12":].isna().all())
        self.assertEqual(one.loc["2024-01-03":"2024-02-09"].isna().sum(), 0)
        self.assertEqual(five.first_valid_index(), pd.Timestamp("2024-01-09"))         # the fifth day of the source
        self.assertEqual(long.first_valid_index(), pd.Timestamp("2024-01-31"))         # the twenty-first
        self.assertEqual(five.last_valid_index(), pd.Timestamp("2024-02-09"))

    def test_an_item_one_second_after_the_close_changes_tomorrow_not_today(self):
        base = make_items([("a", "AAA", "2024-01-08 09:00:00", None)])
        planted = make_items([("a", "AAA", "2024-01-08 09:00:00", None), ("z", "AAA", "2024-01-10 16:00:01", None)])
        for name in ("n_test_1", "n_test_5", "n_test_21"):
            before, after = counts(base)[name], counts(planted)[name]
            pd.testing.assert_frame_equal(before.loc[:"2024-01-10"], after.loc[:"2024-01-10"])
        self.assertEqual(counts(planted)["n_test_1"].at[pd.Timestamp("2024-01-11"), "AAA"], 1.0)

    def test_a_date_only_item_first_counts_the_next_trading_day(self):
        frame = make_items([("a", "AAA", "2024-01-08 23:59:59", None)])
        frame["time_known"] = False
        items_module.validate(frame)
        one = counts(frame)["n_test_1"]["AAA"]
        self.assertEqual(one.at[pd.Timestamp("2024-01-08")], 0.0)
        self.assertEqual(one.at[pd.Timestamp("2024-01-09")], 1.0)

    def test_cutting_off_the_future_changes_no_row(self):
        frame = random_items()
        full = counts(frame)
        rng = np.random.default_rng(8)
        for position in rng.choice(np.arange(25, 58), 12, replace=False):
            day = CALENDAR[position]
            close = pd.Timestamp(f"{day:%Y-%m-%d} 16:00:00", tz="America/New_York")
            known = frame[frame["published_utc"] < close].reset_index(drop=True)
            cut = iteminputs.item_counts(known, known["symbol"], LIKE.loc[:day], "test", span(FIRST, day, LIKE.loc[:day]))
            for name, values in full.items():
                pd.testing.assert_series_equal(cut[name].loc[day], values.loc[day], check_names=False)

    def test_one_item_counts_once_for_a_company_and_rows_without_a_company_are_left_out(self):
        frame = make_items([("a", "AAA", "2024-01-08 09:00:00", None), ("a", "AAX", "2024-01-08 09:00:00", None),
                            ("b", "ZZZ", "2024-01-08 09:00:00", None), ("c", "QQQ", "2024-01-08 09:00:00", None)])
        company = pd.Series(["AAA", "AAA", "ZZZ", None])
        one = iteminputs.item_counts(frame, company, LIKE, "test", span(FIRST, LAST))["n_test_1"]
        self.assertEqual(one.loc["2024-01-08"].tolist(), [1.0, 0.0, 0.0])
        self.assertEqual(list(one.columns), list(LIKE.columns))


class CoveredDaysTest(unittest.TestCase):
    def test_a_day_counts_when_the_trading_day_before_it_is_inside_the_span(self):
        spans = pd.DataFrame([("AAA", "2024-01-03", "2024-01-12"), ("AAA", "2024-02-03", "2024-02-07"),
                              ("BBB", "2023-06-01", "2030-01-01"), ("ZZZ", "2024-01-03", "2024-01-12")],
                             columns=["company", "from", "to"])
        for column in ("from", "to"):
            spans[column] = pd.to_datetime(spans[column])
        covered = iteminputs.covered_days(LIKE, spans)
        # from Wednesday the 3rd: Thursday's decision reads from Wednesday's close on. Saturday 02-03: Tuesday the 6th
        self.assertEqual([f"{day:%m-%d}" for day in covered.index[covered["AAA"]]],
                         ["01-04", "01-05", "01-08", "01-09", "01-10", "01-11", "01-12", "02-06", "02-07"])
        self.assertFalse(covered["BBB"].iloc[0])        # nothing says what came before the calendar's first day
        self.assertTrue(covered["BBB"].iloc[1:].all())
        self.assertFalse(covered["CCC"].any())
        self.assertEqual(list(covered.columns), list(LIKE.columns))

    def test_counts_are_missing_for_a_company_outside_its_own_span(self):
        frame = make_items([("a", "AAA", "2024-01-08 09:00:00", None), ("b", "BBB", "2024-01-08 09:00:00", None)])
        spans = pd.DataFrame({"company": ["AAA", "BBB"], "from": pd.to_datetime(["2024-01-01", "2024-01-15"]),
                              "to": pd.to_datetime(["2024-03-22", "2024-03-22"])})
        made = iteminputs.item_counts(frame, frame["symbol"], LIKE, "test", iteminputs.covered_days(LIKE, spans))
        self.assertEqual(made["n_test_1"].at[pd.Timestamp("2024-01-08"), "AAA"], 1.0)
        self.assertTrue(made["n_test_1"]["BBB"].loc[:"2024-01-15"].isna().all())        # its item is before its span
        self.assertEqual(made["n_test_1"].at[pd.Timestamp("2024-01-16"), "BBB"], 0.0)
        self.assertEqual(made["n_test_5"]["BBB"].first_valid_index(), pd.Timestamp("2024-01-22"))
        self.assertTrue(made["n_test_1"]["CCC"].isna().all())
        with self.assertRaisesRegex(ValueError, "covered must have the days and companies"):
            iteminputs.item_counts(frame, frame["symbol"], LIKE, "test", iteminputs.covered_days(LIKE, spans).iloc[1:])


class ReactionsTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.ret = pd.DataFrame(rng.normal(0, 0.02, LIKE.shape), index=CALENDAR, columns=LIKE.columns)
        self.members = pd.DataFrame(True, index=CALENDAR, columns=LIKE.columns)
        self.members["CCC"] = False
        frame = make_items([("a", "AAA", "2024-01-08 07:00:00", None), ("b", "AAA", "2024-01-16 16:30:00", None),
                            ("c", "BBB", "2024-01-10 12:00:00", None), ("d", "BBB", "2024-01-10 13:00:00", None)])
        self.count = counts(frame, first="2024-01-03")["n_test_1"]

    def test_the_item_days_return_less_the_members_average_is_carried_for_the_window(self):
        made = iteminputs.reactions(self.count, self.ret, self.members, "test", windows=(1, 5))
        self.assertEqual(sorted(made), ["react_test_1", "react_test_5"])
        day = pd.Timestamp("2024-01-08")
        first = self.ret.at[day, "AAA"] - self.ret.loc[day, ["AAA", "BBB"]].mean()      # CCC is not a member
        later = pd.Timestamp("2024-01-17")              # filed after the close of the 16th: the 17th's return answers it
        second = self.ret.at[later, "AAA"] - self.ret.loc[later, ["AAA", "BBB"]].mean()
        one, five = made["react_test_1"]["AAA"], made["react_test_5"]["AAA"]
        self.assertAlmostEqual(one.at[day], first)
        self.assertEqual(one.at[pd.Timestamp("2024-01-09")], 0.0)
        self.assertEqual(one.at[pd.Timestamp("2024-01-16")], 0.0)
        self.assertAlmostEqual(one.at[later], second)
        np.testing.assert_allclose(five.loc["2024-01-09":"2024-01-12"], first)
        self.assertEqual(five.at[pd.Timestamp("2024-01-15")], 0.0)                       # five days on, it has left
        self.assertEqual(made["react_test_5"]["CCC"].loc["2024-01-09":].abs().sum(), 0.0)
        day = pd.Timestamp("2024-01-10")                # two items on one day move the stock once
        self.assertAlmostEqual(made["react_test_1"].at[day, "BBB"], self.ret.at[day, "BBB"] - self.ret.loc[day, ["AAA", "BBB"]].mean())

    def test_missing_where_the_source_is_and_zero_where_the_return_is(self):
        made = iteminputs.reactions(self.count, self.ret, self.members, "test", windows=(1, 5))
        self.assertTrue(made["react_test_1"].loc[:"2024-01-02"].isna().all().all())
        self.assertEqual(made["react_test_5"]["AAA"].first_valid_index(), pd.Timestamp("2024-01-09"))
        ret = self.ret.copy()
        ret.at[pd.Timestamp("2024-01-08"), "AAA"] = np.nan
        blank = iteminputs.reactions(self.count, ret, self.members, "test", windows=(1,))["react_test_1"]["AAA"]
        self.assertEqual(blank.at[pd.Timestamp("2024-01-08")], 0.0)

    def test_a_later_return_changes_no_earlier_row(self):
        before = iteminputs.reactions(self.count, self.ret, self.members, "test")
        ret = self.ret.copy()
        ret.loc["2024-01-18":] += 0.5
        after = iteminputs.reactions(self.count, ret, self.members, "test")
        for name in before:
            pd.testing.assert_frame_equal(before[name].loc[:"2024-01-17"], after[name].loc[:"2024-01-17"])


class ItemCompaniesTest(unittest.TestCase):
    def setUp(self):
        self.companies = pd.DataFrame(
            [("META", "FB", "2016-01-04", "2022-06-08"), ("META", "META", "2022-06-09", "2026-12-18"),
             ("DD_2017", "DD", "2016-01-04", "2017-08-31"), ("DD", "DD", "2019-06-03", "2026-12-18"),
             ("AAL", "AAL", "2016-01-04", "2024-09-22")], columns=["company", "ticker", "from", "to"])
        for column in ("from", "to"):
            self.companies[column] = pd.to_datetime(self.companies[column])

    def test_a_ticker_of_one_company_maps_on_any_date_and_a_shared_one_by_date(self):
        frame = make_items([("a", "META", "2018-05-01 10:00:00", None),       # the later ticker, carried back
                            ("b", "FB", "2018-05-01 10:00:00", None),
                            ("c", "AAL", "2025-03-03 10:00:00", None),        # after it left the index
                            ("d", "DD", "2017-08-31 23:59:59", None),         # the old company's last day, New York time
                            ("e", "DD", "2018-05-01 10:00:00", None),         # between the two: nobody's
                            ("f", "DD", "2019-06-03 00:00:00", None),
                            ("g", "NOPE", "2018-05-01 10:00:00", None)])
        found = iteminputs.item_companies(frame, self.companies)
        self.assertEqual(found.iloc[:4].tolist(), ["META", "META", "AAL", "DD_2017"])
        self.assertTrue(pd.isna(found.iloc[4]))
        self.assertEqual(found.iloc[5], "DD")
        self.assertTrue(pd.isna(found.iloc[6]))


if __name__ == "__main__":
    unittest.main()

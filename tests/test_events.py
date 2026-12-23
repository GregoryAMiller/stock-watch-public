"""V1's events table on made-up calls and made-up calendars (docs/runbooks/stage2_daily.md, V1)."""
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from stockwatch import events
from stockwatch.calls import DTYPES

NY = "America/New_York"


def calls_of(*rows) -> pd.DataFrame:
    """Calls from (ticker, New York time, topic, direction, sample[, source_id]) rows."""
    table = pd.DataFrame({
        "source": "trump_truth",
        "source_id": [row[5] if len(row) > 5 else str(100 + i) for i, row in enumerate(rows)],
        "ticker": [row[0] for row in rows],
        "person": "donald_trump",
        "time_utc": pd.to_datetime([row[1] for row in rows]).tz_localize(NY).tz_convert("UTC"),
        "direction": [row[3] for row in rows],
        "topic": [row[2] for row in rows],
        "text": "words", "matched": "Words", "is_deleted": False,
    }).astype(DTYPES)
    return table.assign(sample=pd.Series([row[4] for row in rows], dtype="str"))


WEEKDAYS = pd.bdate_range("2017-01-02", "2017-12-29")


def build(calls, calendar=WEEKDAYS):
    got, left = events.build_events(calls, calendar)
    # every test: one event per ticker and day, and every call accounted for
    assert not got.duplicated(["ticker", "event_date"]).any()
    assert got["n_calls"].sum() + len(left) == len(calls)
    return got, left


class Collapse(unittest.TestCase):
    def test_three_calls_one_event_from_the_first(self):
        calls = calls_of(("X", "2017-01-09 20:30", "business", 1, "own", "1"),
                         ("X", "2017-01-10 10:00", "business", 1, "own", "2"),
                         ("X", "2017-01-10 11:00", "business", 1, "own", "3"))
        got, _ = build(calls.iloc[[2, 0, 1]])       # not in time order
        self.assertEqual(len(got), 1)
        row = got.iloc[0]
        self.assertEqual((row["event_date"], row["n_calls"], row["first_source_id"]),
                         (pd.Timestamp("2017-01-10"), 3, "1"))
        self.assertEqual(row["time_utc"], calls["time_utc"][0])
        self.assertEqual(row["deciding_time_utc"], calls["time_utc"][0])
        self.assertFalse(row["earlier_post"])
        self.assertFalse(row["regular_hours"])

        calls.loc[0, "topic"] = "media_feud"
        row = build(calls)[0].iloc[0]
        self.assertEqual(row["time_utc"], calls["time_utc"][0])
        self.assertEqual(row["deciding_time_utc"], calls["time_utc"][1])
        self.assertTrue(row["earlier_post"])
        self.assertTrue(row["regular_hours"])
        self.assertEqual((row["topic"], row["topics"]), ("business", "business|media_feud"))

    def test_ties_go_to_source_then_id(self):
        calls = calls_of(("X", "2017-01-10 10:00", "business", 1, "own", "9"),
                         ("X", "2017-01-10 10:00", "business", 1, "own", "10"))
        calls.loc[1, "source"] = "trump_twitter"
        self.assertEqual(build(calls)[0]["first_source"].tolist(), ["trump_truth"])
        calls.loc[1, "source"] = "trump_truth"
        self.assertEqual(build(calls)[0]["first_source_id"].tolist(), ["10"])

    def test_one_post_naming_two_tickers_gives_two_events_at_one_time(self):
        calls = calls_of(("BA", "2017-01-10 10:00", "business", 1, "own", "7"),
                         ("LMT", "2017-01-10 10:00", "business", -1, "own", "7"))
        got, _ = build(calls)
        self.assertEqual(got["ticker"].tolist(), ["BA", "LMT"])
        self.assertEqual(got["time_utc"].nunique(), 1)
        self.assertEqual(got["direction"].tolist(), [1, -1])


class RepeatedCall(unittest.TestCase):
    def test_a_call_in_both_samples_is_refused(self):
        calls = calls_of(("X", "2017-01-10 10:00", "business", 1, "own", "5"),
                         ("X", "2017-01-10 10:00", "business", 1, "others", "5"))
        with self.assertRaisesRegex(ValueError, "twice"):
            events.build_events(calls, WEEKDAYS)


class Direction(unittest.TestCase):
    def test_directions_of_the_deciding_calls(self):
        cases = {(1, 1): (1, False), (1, None): (1, False), (None,): (None, False), (1, -1): (None, True),
                 (1, -1, None): (None, True), (-1,): (-1, False)}
        for directions, (want, mixed) in cases.items():
            calls = calls_of(*[("X", f"2017-01-10 1{i}:00", "business", d, "own") for i, d in enumerate(directions)])
            row = build(calls)[0].iloc[0]
            with self.subTest(directions):
                self.assertEqual(None if pd.isna(row["direction"]) else int(row["direction"]), want)
                self.assertEqual(bool(row["is_mixed"]), mixed)


class TheHour(unittest.TestCase):
    """The hour is measured from the first deciding call with a direction and signed only by calls up to then."""

    def event(self, *rows):
        return build(calls_of(*[("X", r[0], r[1], r[2], r[3]) for r in rows]))[0].iloc[0]

    def hour(self, row):
        return (None if pd.isna(row["hour_direction"]) else int(row["hour_direction"]), bool(row["hour_is_mixed"]))

    def test_a_later_direction_moves_the_start_of_the_hour(self):
        row = self.event(("2017-01-10 10:00", "business", None, "own"), ("2017-01-10 14:00", "business", -1, "own"))
        self.assertEqual(row["deciding_time_utc"], pd.Timestamp("2017-01-10 19:00", tz="UTC"))
        self.assertEqual((int(row["direction"]), self.hour(row)), (-1, (-1, False)))
        self.assertTrue(row["earlier_post"])
        self.assertTrue(row["regular_hours"])

    def test_a_later_opposite_call_makes_the_day_mixed_but_not_the_hour(self):
        row = self.event(("2017-01-10 10:00", "business", 1, "own"), ("2017-01-10 14:00", "business", -1, "own"))
        self.assertEqual(row["deciding_time_utc"], pd.Timestamp("2017-01-10 15:00", tz="UTC"))
        self.assertEqual((bool(row["is_mixed"]), self.hour(row)), (True, (1, False)))
        self.assertFalse(row["earlier_post"])

    def test_calls_at_the_same_moment_count_and_no_direction_means_the_earliest(self):
        row = self.event(("2017-01-10 10:00", "business", 1, "own"), ("2017-01-10 10:00", "business", -1, "own"))
        self.assertEqual(self.hour(row), (None, True))
        row = self.event(("2017-01-10 17:00", "business", None, "own"), ("2017-01-10 18:00", "business", None, "own"))
        self.assertEqual((row["deciding_time_utc"], self.hour(row)), (pd.Timestamp("2017-01-10 22:00", tz="UTC"), (None, False)))

    def test_others_words_do_not_sign_the_hour_when_his_own_decide(self):
        row = self.event(("2017-01-10 10:00", "business", 1, "own"), ("2017-01-10 10:00", "business", -1, "others"))
        self.assertEqual(self.hour(row), (1, False))

    def test_an_hour_sign_other_than_1_or_minus_1_is_refused(self):
        table = build(calls_of(("X", "2017-01-10 10:00", "business", 1, "own")))[0]
        table = table.assign(calls_sha256="a", prices_sha256="b", others_sha256="",
                             hour_direction=pd.array([0], dtype="Int8"))
        with self.assertRaisesRegex(ValueError, "hour_direction"):
            events.validate(table)

    def test_only_deciding_calls_of_the_events_topic_count(self):
        row = self.event(("2017-01-10 10:00", "media_feud", 1, "own"), ("2017-01-10 11:00", "business", None, "others"),
                         ("2017-01-10 12:00", "business", -1, "own"))
        self.assertEqual((row["topic"], row["deciding_time_utc"], self.hour(row)),
                         ("business", pd.Timestamp("2017-01-10 17:00", tz="UTC"), (-1, False)))


class Precedence(unittest.TestCase):
    def event(self, *rows):
        return build(calls_of(*[(r[0], f"2017-01-10 1{i}:00", *r[1:]) for i, r in enumerate(rows)]))[0].iloc[0]

    def test_own_words_then_business_then_media_feud(self):
        row = self.event(("X", "business", None, "own"), ("X", "media_feud", None, "own"))
        self.assertEqual((row["topic"], row["topics"]), ("business", "business|media_feud"))
        row = self.event(("X", "business", 1, "own"), ("X", "media_feud", -1, "own"))
        self.assertEqual((row["topic"], int(row["direction"]), bool(row["is_mixed"])), ("business", 1, False))
        row = self.event(("X", "media_feud", -1, "own"), ("X", "business", 1, "others"))
        self.assertEqual((row["sample"], row["topic"], row["topics"], int(row["direction"])),
                         ("own", "media_feud", "media_feud", -1))
        row = self.event(("X", "other", None, "others"), ("X", "media_feud", 1, "others"))
        self.assertEqual((row["sample"], row["topic"], int(row["direction"])), ("others", "media_feud", 1))
        row = self.event(("X", "business", 1, "others"), ("X", "business", -1, "own"))
        self.assertEqual((row["sample"], int(row["direction"]), bool(row["is_mixed"])), ("own", -1, False))
        row = self.event(("X", "other", None, "own"))
        self.assertEqual(row["topic"], "other")

    def test_deciding_time_is_the_first_deciding_call_with_the_events_topic(self):
        # an others' business call at 10:00, his own business call at 12:00: the hour starts at 12:00
        row = self.event(("X", "business", 1, "others"), ("X", "media_feud", 1, "own"), ("X", "business", 1, "own"))
        self.assertEqual(row["deciding_time_utc"], pd.Timestamp("2017-01-10 12:00", tz=NY).tz_convert("UTC"))
        self.assertEqual(row["time_utc"], pd.Timestamp("2017-01-10 10:00", tz=NY).tz_convert("UTC"))
        self.assertTrue(row["earlier_post"])


class RegularHours(unittest.TestCase):
    def test_new_york_clock_in_winter_and_summer(self):
        calendar = WEEKDAYS.drop([pd.Timestamp("2017-01-16"), pd.Timestamp("2017-07-04")])
        for day in ("2017-01-10", "2017-07-11"):
            for clock, regular, next_day in (("09:29:59", False, False), ("09:30:00", True, False),
                                             ("15:59:59", True, False), ("16:00:00", False, True)):
                row = build(calls_of(("X", f"{day} {clock}", "business", 1, "own")), calendar)[0].iloc[0]
                with self.subTest(day=day, clock=clock):
                    self.assertEqual(bool(row["regular_hours"]), regular)
                    self.assertEqual(row["event_date"] > pd.Timestamp(day), next_day)
        for when in ("2017-01-14 11:00", "2017-01-16 11:00", "2017-07-04 11:00", "2017-07-08 11:00"):
            row = build(calls_of(("X", when, "business", 1, "own")), calendar)[0].iloc[0]
            with self.subTest(when=when):
                self.assertFalse(row["regular_hours"])


class Prior(unittest.TestCase):
    def test_a_gap_of_h_trading_days_is_flagged_and_h_plus_one_is_not(self):
        calendar = pd.bdate_range("2017-01-02", periods=500)
        at = lambda p: (calendar[p] + pd.Timedelta(hours=11)).strftime("%Y-%m-%d %H:%M")
        rows = [("X", at(p), "business", 1, "own") for p in (150, 151, 156, 177, 317, 458)]
        rows += [("Y", at(151), "business", 1, "own"), ("Z", at(10), "business", 1, "own"),
                 ("Z", at(12), "business", 1, "own")]
        got, _ = build(calls_of(*rows), calendar)
        flags = ["prior_1", "prior_5", "prior_21", "prior_63", "prior_140"]
        T, F = True, False
        want = {("X", 150): [F] * 5, ("X", 151): [T] * 5, ("X", 156): [F, T, T, T, T],
                ("X", 177): [F, F, T, T, T], ("X", 317): [F, F, F, F, T], ("X", 458): [F] * 5,
                ("Y", 151): [F] * 5, ("Z", 12): [F, T, T, T, T], ("Z", 10): [F] * 5}
        position = {day: p for p, day in enumerate(calendar)}
        for _, row in got.iterrows():
            key = (row["ticker"], position[row["event_date"]])
            with self.subTest(key=key):
                self.assertEqual(row[flags].tolist(), want[key])
        self.assertEqual(len(got), len(want))


class LeftOut(unittest.TestCase):
    def test_calls_outside_the_calendar_or_before_the_sample(self):
        calls = calls_of(("X", "2018-01-03 10:00", "business", 1, "own", "1"),
                         ("X", "2017-01-10 10:00", "business", 1, "own", "2"),
                         ("X", "2016-11-08 23:00", "business", 1, "own", "3"),    # 2016-11-09 by UTC day
                         ("X", "2016-11-09 00:30", "business", 1, "others", "4"),
                         ("X", "2016-06-01 10:00", "business", 1, "own", "5"))
        calendar = pd.bdate_range("2016-11-01", "2017-12-29")
        got, left = build(calls, calendar)
        self.assertEqual(list(left.columns), ["source", "source_id", "ticker", "sample", "time_utc", "reason"])
        self.assertEqual(dict(zip(left["source_id"], left["reason"])),
                         {"1": "after the price calendar ends", "3": "before the tested sample",
                          "5": "before the price calendar starts"})
        self.assertEqual(got["first_source_id"].tolist(), ["4", "2"])


class Periods(unittest.TestCase):
    def test_the_period_of_the_event_date(self):
        calendar = pd.bdate_range("2021-01-04", "2025-02-28").drop(pd.Timestamp("2025-01-20"))
        calls = calls_of(("A", "2021-01-20 10:00", "business", 1, "own"), ("B", "2021-01-21 10:00", "business", 1, "own"),
                         ("C", "2025-01-17 10:00", "business", 1, "own"), ("D", "2025-01-21 10:00", "business", 1, "own"),
                         ("E", "2025-01-18 08:45", "business", 1, "own"))
        got, _ = build(calls, calendar)
        self.assertEqual(dict(zip(got["ticker"], got["period"])),
                         {"A": "first_term", "B": "out_of_office", "C": "out_of_office", "D": "second_term",
                          "E": "second_term"})
        self.assertEqual(got.loc[got["ticker"] == "E", "event_date"].item(), pd.Timestamp("2025-01-21"))


class TheTweet(unittest.TestCase):
    def test_tweet_812061677160202240_reacts_on_the_23rd(self):
        calendar = pd.bdate_range("2016-11-01", "2017-01-31").drop(
            pd.to_datetime(["2016-11-24", "2016-12-26", "2017-01-02"]))
        calls = calls_of(("LMT", "2016-12-22 17:26:05.868", "business", -1, "own", "812061677160202240"),
                         ("BA", "2016-12-22 17:26:05.868", "business", 1, "own", "812061677160202240"))
        self.assertEqual(calls["time_utc"][0], pd.Timestamp("2016-12-22 22:26:05.868", tz="UTC"))
        got, _ = build(calls, calendar)
        self.assertEqual(got["event_date"].unique().tolist(), [pd.Timestamp("2016-12-23")])
        self.assertFalse(got["regular_hours"].any())


class File(unittest.TestCase):
    def test_written_events_read_back_identical(self):
        calls = calls_of(("NA", "2017-01-09 20:30", "business", 1, "own"), ("X", "2017-01-10 10:00", "media_feud", None, "own"),
                         ("X", "2017-01-10 11:00", "media_feud", -1, "others"), ("X", "2017-02-10 11:00", "other", 1, "own"))
        got, _ = build(calls)
        got = got.assign(calls_sha256="a" * 64, prices_sha256="b" * 64, others_sha256="")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "events.csv"
            events.write_events(got, path)
            back = events.read_events(path)
        pd.testing.assert_frame_equal(back, got)
        self.assertEqual(list(got.columns), events.COLUMNS)
        self.assertTrue(got["event_date"].is_monotonic_increasing)

    def test_a_bad_table_is_refused(self):
        got = build(calls_of(("X", "2017-01-10 10:00", "business", 1, "own")))[0]
        good = got.assign(calls_sha256="a" * 64, prices_sha256="b" * 64, others_sha256="")
        events.validate(good)
        for name, bad in (("repeat", pd.concat([good, good], ignore_index=True)),
                          ("column", good.drop(columns="period")),
                          ("type", good.astype({"n_calls": "float64"})),
                          ("direction", good.assign(direction=pd.array([0], dtype="Int8")))):
            with self.subTest(name), self.assertRaises(ValueError):
                events.validate(bad)


def filings_of(*rows) -> pd.DataFrame:
    """Filings as sec.filings gives them, from (cik, form, New York acceptance time) rows."""
    return pd.DataFrame({
        "cik": [row[0] for row in rows], "form": [row[1] for row in rows],
        "accepted_utc": pd.to_datetime([row[2] for row in rows]).tz_localize(NY).tz_convert("UTC").astype("datetime64[us, UTC]"),
        "filing_date": pd.to_datetime([row[2][:10] for row in rows]),
        "accession": [f"0000000001-17-{i:06d}" for i in range(len(rows))], "items": "",
    }).astype({"cik": "str", "form": "str", "accession": "str", "items": "str"})


CIKS = pd.DataFrame({"ticker": ["X", "Y", "F"], "cik": ["0000000001", "0000000002", "0000000003"],
                     "company": ["Ex", "Why", "Foreign"], "from": "", "to": "", "note": ""}).astype("str")
# X files 8-Ks, and its downloaded filings reach back to here
OLDEST = ("0000000001", "8-K", "2017-01-10 08:00")


class FilingFlags(unittest.TestCase):
    def flags(self, filings, days, ticker="X"):
        table = pd.DataFrame({"ticker": ticker, "event_date": pd.to_datetime(days)})
        return events.filing_flags(table, filings, CIKS, WEEKDAYS)

    def flagged(self, *filings) -> list:
        days = ["2017-02-13", "2017-02-14", "2017-02-15", "2017-02-16", "2017-02-17", "2017-02-20", "2017-02-21",
                "2017-02-22"]
        got = self.flags(filings_of(OLDEST, *filings), days)
        return [day[5:] for day, flag in zip(days, got["k8"]) if flag]

    def test_an_earnings_8k_flags_its_day_and_one_either_side(self):
        # shortcut: made-up filing; replace with rows of a real submissions file after the first download
        self.assertEqual(self.flagged(("0000000001", "8-K", "2017-02-15 07:30")), ["02-14", "02-15", "02-16"])
        self.assertEqual(self.flagged(("0000000001", "10-Q", "2017-02-15 07:30")), [])

    def test_a_filing_after_the_close_belongs_to_the_next_trading_day(self):
        self.assertEqual(self.flagged(("0000000001", "8-K", "2017-02-15 15:55")), ["02-14", "02-15", "02-16"])
        self.assertEqual(self.flagged(("0000000001", "8-K", "2017-02-15 16:05")), ["02-15", "02-16", "02-17"])
        self.assertEqual(self.flagged(("0000000001", "8-K", "2017-02-17 17:00")), ["02-17", "02-20", "02-21"])

    def test_forms(self):
        self.assertEqual(self.flagged(("0000000001", "8-K/A", "2017-02-15 07:30")), ["02-14", "02-15", "02-16"])
        self.assertEqual(self.flagged(("0000000001", "6-K", "2017-02-15 07:30")), [])

    def test_the_filings_in_the_window_are_listed(self):
        got = self.flags(filings_of(OLDEST, ("0000000001", "8-K", "2017-02-15 07:30"),
                                    ("0000000001", "8-K/A", "2017-02-16 08:00")), ["2017-02-15", "2017-02-21"])
        self.assertEqual(got["k8_filings"].tolist(), ["8-K 0000000001-17-000001 | 8-K/A 0000000001-17-000002", ""])
        self.assertEqual(got["cik"].tolist(), ["0000000001", "0000000001"])
        self.assertEqual(got["k8_reason"].tolist(), ["", ""])

    def test_reasons_when_the_flag_cannot_be_set(self):
        filings = filings_of(OLDEST, ("0000000003", "6-K", "2017-01-05 08:00"))
        for ticker, day, reason in (("Z", "2017-02-15", "no CIK"), ("F", "2017-02-15", "files 6-K, not 8-K"),
                                    # the window starts on 01-10, the day of the oldest filing: not surely whole
                                    ("X", "2017-01-11", "filings do not cover the date"),
                                    ("Y", "2017-02-15", "filings do not cover the date"),
                                    # the calendar's last day is D: the day after it is not in the files
                                    ("X", "2017-12-29", "window runs past the calendar")):
            got = self.flags(filings, [day], ticker).iloc[0]
            with self.subTest(ticker=ticker):
                self.assertTrue(pd.isna(got["k8"]))
                self.assertEqual(got["k8_reason"], reason)
        self.assertEqual(self.flags(filings, ["2017-02-15"], "Z")["cik"].tolist(), [""])
        self.assertEqual(self.flags(filings, ["2017-01-12"], "X")["k8"].tolist(), [False])

    def test_a_ticker_whose_cik_changed_takes_the_cik_of_the_event_date(self):
        # D took CIK 1's place on 2017-02-16: the old company to 02-15, the new one from 02-16
        ciks = pd.concat([CIKS, pd.DataFrame({"ticker": ["D", "D"], "cik": ["0000000004", "0000000001"],
                                              "company": ["Old D", "New D"], "from": ["", "2017-02-16"],
                                              "to": ["2017-02-15", ""], "note": ""})], ignore_index=True)
        filings = filings_of(OLDEST, ("0000000004", "8-K", "2017-01-03 08:00"), ("0000000004", "8-K", "2017-02-14 08:00"),
                             ("0000000001", "8-K", "2017-02-17 08:00"))
        days = ["2017-02-14", "2017-02-15", "2017-02-16", "2017-02-21"]
        got = events.filing_flags(pd.DataFrame({"ticker": "D", "event_date": pd.to_datetime(days)}), filings, ciks, WEEKDAYS)
        self.assertEqual(got["cik"].tolist(), ["0000000004", "0000000004", "0000000001", "0000000001"])
        # 02-15 sees the old company's 8-K of 02-14; 02-16 sees the new one's of 02-17, not the old one's
        self.assertEqual(got["k8"].tolist(), [True, True, True, False])

    def test_an_event_date_outside_every_span_is_reported(self):
        ciks = pd.concat([CIKS, pd.DataFrame({"ticker": ["D"], "cik": ["0000000001"], "company": ["D"],
                                              "from": ["2017-02-16"], "to": ["2017-02-20"], "note": ""})], ignore_index=True)
        days = ["2017-02-15", "2017-02-21"]
        got = events.filing_flags(pd.DataFrame({"ticker": "D", "event_date": pd.to_datetime(days)}),
                                  filings_of(OLDEST), ciks, WEEKDAYS)
        self.assertEqual(got["k8_reason"].tolist(), ["no CIK row's span holds the date"] * 2)
        self.assertEqual(got["cik"].tolist(), ["", ""])
        self.assertTrue(got["k8"].isna().all())

    def test_filings_older_than_the_calendar_cover_its_first_days(self):
        filings = filings_of(("0000000002", "8-K", "2015-06-01 08:00"), ("0000000002", "8-K", "2017-01-03 08:00"))
        got = self.flags(filings, ["2017-01-03", "2017-01-09"], "Y")
        self.assertEqual(got["k8"].tolist(), [True, False])

    def test_6k_years_are_judged_inside_the_calendar(self):
        # 8-Ks before the calendar starts do not make a company that now files 6-Ks an 8-K filer
        filings = filings_of(("0000000003", "8-K", "2015-06-01 08:00"), ("0000000003", "6-K", "2017-01-05 08:00"))
        self.assertEqual(self.flags(filings, ["2017-02-15"], "F")["k8_reason"].tolist(), ["files 6-K, not 8-K"])


class MarketMove(unittest.TestCase):
    def test_two_standard_deviations_of_the_120_days_before(self):
        calendar = pd.bdate_range("2017-01-02", periods=130)
        spy = pd.Series([0.01 if i % 2 else -0.01 for i in range(130)], index=calendar)
        sd = spy.iloc[1:121].std()     # the first return is missing, as load_returns gives it
        spy.iloc[0] = float("nan")
        spy.iloc[121] = 2.1 * sd
        spy.iloc[122] = 50.0           # huge, yet judged against the 120 days before it
        returns = pd.DataFrame({"SPY": spy})
        days = [calendar[120], calendar[121], calendar[122], calendar[129]]
        got = events.market_move(pd.DataFrame({"ticker": "X", "event_date": days}), returns, "SPY")
        self.assertEqual(got["market_move"].tolist()[1:3], [True, True])
        self.assertTrue(pd.isna(got["market_move"][0]))
        self.assertIn("120", got["market_reason"][0])
        self.assertAlmostEqual(got["market_z"][1], 2.1)
        self.assertAlmostEqual(got["market_z"][2], 50.0 / spy.iloc[2:122].std())
        for size, flagged in ((1.99, False), (-1.99, False), (-2.1, True)):
            spy.iloc[121] = size * sd
            got = events.market_move(pd.DataFrame({"ticker": "X", "event_date": [calendar[121]]}), returns.assign(SPY=spy), "SPY")
            with self.subTest(size):
                self.assertEqual((got["market_move"][0], got["market_reason"][0]), (flagged, ""))


if __name__ == "__main__":
    unittest.main()

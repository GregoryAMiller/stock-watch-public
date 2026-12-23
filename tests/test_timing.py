import unittest

import pandas as pd

from stockwatch.timing import event_dates

# January 2024 trading days: weekdays without New Year's Day and MLK Day (Mon Jan 15)
CALENDAR = pd.bdate_range("2024-01-02", "2024-01-31").drop(pd.Timestamp("2024-01-15"))


def event_date(utc):
    return event_dates(pd.Series(pd.to_datetime([utc], utc=True)), CALENDAR)[0]


class EventDates(unittest.TestCase):
    def test_before_close_is_same_day(self):
        self.assertEqual(event_date("2024-01-10 20:59"), pd.Timestamp("2024-01-10"))   # 15:59 EST

    def test_at_close_is_next_day(self):
        self.assertEqual(event_date("2024-01-10 21:00"), pd.Timestamp("2024-01-11"))   # 16:00 EST

    def test_utc_evening_is_still_the_new_york_day(self):
        self.assertEqual(event_date("2024-01-10 02:00"), pd.Timestamp("2024-01-10"))   # 21:00 EST Jan 9

    def test_friday_after_close_skips_weekend_and_holiday(self):
        self.assertEqual(event_date("2024-01-12 22:00"), pd.Timestamp("2024-01-16"))

    def test_weekend_rolls_forward(self):
        self.assertEqual(event_date("2024-01-06 15:00"), pd.Timestamp("2024-01-08"))

    def test_daylight_saving_time_moves_the_cutoff(self):
        july = pd.bdate_range("2024-07-08", "2024-07-12")
        times = pd.Series(pd.to_datetime(["2024-07-09 19:59", "2024-07-09 20:00"], utc=True))   # 15:59, 16:00 EDT
        self.assertEqual(list(event_dates(times, july)),
                         [pd.Timestamp("2024-07-09"), pd.Timestamp("2024-07-10")])

    def test_past_the_calendar_is_missing(self):
        self.assertTrue(pd.isna(event_date("2024-02-05 15:00")))

    def test_first_calendar_day_is_kept(self):
        self.assertEqual(event_date("2024-01-02 15:00"), pd.Timestamp("2024-01-02"))

    def test_empty_calendar_gives_missing(self):
        times = pd.Series(pd.to_datetime(["2024-01-10 15:00"], utc=True))
        self.assertTrue(event_dates(times, CALENDAR[:0]).isna().all())

    def test_before_the_calendar_is_missing(self):
        self.assertTrue(pd.isna(event_date("2019-06-03 15:00")))
        # Also the weekend just before it starts: the calendar cannot rule out an earlier trading day.
        self.assertTrue(pd.isna(event_date("2023-12-30 15:00")))

    def test_unsorted_calendar_is_rejected(self):
        times = pd.Series(pd.to_datetime(["2024-01-10 15:00"], utc=True))
        with self.assertRaises(ValueError):
            event_dates(times, CALENDAR[::-1])

    def test_naive_time_is_rejected(self):
        with self.assertRaises(ValueError):
            event_dates(pd.Series(pd.to_datetime(["2024-01-10 12:00"])), CALENDAR)


if __name__ == "__main__":
    unittest.main()

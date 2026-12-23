import unittest
from unittest import mock

import pandas as pd

from stockwatch import daily, forward
from tests.test_forward import FIRST_ROW, ForwardCase, upto


class PreviousWeekdayTest(unittest.TestCase):
    def test_the_last_weekday_before_today(self):
        for today, expected in (("2026-12-22", "2026-12-21"), ("2026-12-21", "2026-12-18"), ("2026-12-20", "2026-12-18"),
                                ("2026-12-19", "2026-12-18"), ("2026-12-22 03:30:00", "2026-12-21")):
            self.assertEqual(daily.previous_weekday(pd.Timestamp(today)), expected)


class RunTest(ForwardCase):
    def setUp(self):
        super().setUp()
        self.frozen = self.freeze()
        self.collected = []
        self.file = self.folder / "prices.csv.gz"
        self.file.write_bytes(b"")

    def morning(self, row, models=None, file=None):
        """The job run on the morning after trading day ``row`` (a weekday in the made-up calendar)."""
        day = self.index[row]
        today = day + pd.Timedelta(days=3 if day.dayofweek == 4 else 1)
        loads = []

        def load(look, run, last):
            loads.append((look, run, last))
            return upto(self.table, self.index.get_loc(pd.Timestamp(last)))

        self.stand_ins = dict(collect_day=self.collected.append, load_table=load,
                              models=[self.frozen] if models is None else models,
                              price_file=lambda last: file or self.file, ledger_path=self.ledger)
        fields = daily.run(today, **self.stand_ins)
        return fields, loads

    def test_the_collector_runs_for_yesterday_and_the_ledger_gets_its_line(self):
        fields, loads = self.morning(FIRST_ROW)
        self.assertEqual(self.collected, [self.day(FIRST_ROW)])
        self.assertEqual(loads, [("forward-paper", "paper", self.day(FIRST_ROW))])      # through the run's own forward look
        self.assertEqual(fields, {"D": self.day(FIRST_ROW), "ledgers": f"paper: {self.day(FIRST_ROW)}"})
        self.assertEqual(forward.read_ledger(self.ledger)["account"].tolist(), ["500.00"])
        again, _ = self.morning(FIRST_ROW)
        self.assertEqual(again["ledgers"], "paper: up to date")
        self.assertEqual(len(forward.read_ledger(self.ledger)), 1)

    def test_days_missed_are_caught_up_in_order_from_the_latest_file(self):
        self.morning(FIRST_ROW)
        fields, _ = self.morning(FIRST_ROW + 3)                         # two mornings were missed
        self.assertEqual(fields["ledgers"], "paper: " + " ".join(self.day(FIRST_ROW + k) for k in (1, 2, 3)))
        ledger = forward.read_ledger(self.ledger)
        self.assertEqual([f"{day:%Y-%m-%d}" for day in ledger["day"]], [self.day(FIRST_ROW + k) for k in range(4)])
        self.assertEqual(ledger["file_day"].tolist(), [self.day(FIRST_ROW)] + [self.day(FIRST_ROW + 3)] * 3)

    def test_a_day_with_no_price_file_a_ledger_not_yet_started_and_no_ledger_at_all(self):
        fields, loads = self.morning(FIRST_ROW, file=self.folder / "absent.csv.gz")
        self.assertEqual((fields["ledgers"], loads), ("no trading day", []))
        self.assertEqual(self.collected, [self.day(FIRST_ROW)])         # the collector still ran: it is what finds out
        fields, loads = self.morning(FIRST_ROW - 1)
        self.assertEqual((fields["ledgers"], loads), ("paper: not started", []))
        self.assertEqual(self.morning(FIRST_ROW, models=[])[0]["ledgers"], "none frozen")
        self.assertFalse(self.ledger.exists())

    def test_a_failed_collector_stops_the_morning_before_any_ledger_is_touched(self):
        def broken(day):
            raise SystemExit("the collector failed")

        with self.assertRaises(SystemExit):
            daily.run(self.index[FIRST_ROW] + pd.Timedelta(days=1), collect_day=broken, load_table=mock.Mock(),
                      models=[self.frozen], price_file=lambda last: self.file, ledger_path=self.ledger)
        self.assertFalse(self.ledger.exists())

    def test_two_models_each_read_through_their_own_look_and_one_s_failure_does_not_stop_the_other(self):
        other = self.freeze(run="other", path=self.folder / "forward_other.json")
        fields, loads = self.morning(FIRST_ROW, models=[self.frozen, other])
        day = self.day(FIRST_ROW)
        self.assertEqual(loads, [("forward-paper", "paper", day), ("forward-other", "other", day)])
        self.assertEqual(fields["ledgers"], f"paper: {day}; other: {day}")
        ledger = forward.read_ledger(self.ledger)
        self.assertEqual(ledger["run"].tolist(), ["paper", "other"])
        # the first model's old line no longer fits: it fails, the second still gets its line, and the morning fails
        text = self.ledger.read_text(encoding="utf-8").replace("paper," + day + ",", "paper," + day + ",", 1)
        lines = text.splitlines()
        cells = lines[1].split(",")
        cells[forward.LEDGER_COLUMNS.index("account")] = "700.00"
        self.ledger.write_text("\n".join([lines[0], ",".join(cells), lines[2]]) + "\n", encoding="utf-8")
        fields = {}
        with self.assertRaisesRegex(RuntimeError, "paper: ValueError: an old account line"):
            self.morning(FIRST_ROW + 1, models=[self.frozen, other])
            daily.run(self.index[FIRST_ROW + 1] + pd.Timedelta(days=1), fields, **self.stand_ins)
        ledger = forward.read_ledger(self.ledger)
        self.assertEqual(ledger["run"].tolist(), ["paper", "other", "other"])
        self.assertEqual(f"{ledger['day'].iloc[-1]:%Y-%m-%d}", self.day(FIRST_ROW + 1))

    def test_the_log_line_of_a_failed_morning_says_how_far_it_got_and_the_failure_is_raised(self):
        log = self.folder / "daily.log"
        self.morning(FIRST_ROW)                                         # sets the stand-ins
        daily.main(self.index[FIRST_ROW + 1] + pd.Timedelta(days=1), log, **self.stand_ins)
        self.assertIn(f'D="{self.day(FIRST_ROW + 1)}" ledgers="paper: {self.day(FIRST_ROW + 1)}" status="ok"', log.read_text(encoding="utf-8"))

        def broken(day):
            raise ValueError("the collector\nfailed")

        with self.assertRaises(ValueError):
            daily.main(self.index[FIRST_ROW + 2] + pd.Timedelta(days=1), log, **{**self.stand_ins, "collect_day": broken})
        last = log.read_text(encoding="utf-8").splitlines()[-1]
        self.assertIn(f'D="{self.day(FIRST_ROW + 2)}"', last)
        self.assertIn('status="failed" error="ValueError: the collector failed"', last)
        self.assertEqual(len(log.read_text(encoding="utf-8").splitlines()), 2)

    def test_frozen_models_are_read_from_their_files(self):
        other = self.folder / "forward_other.json"
        self.freeze(run="other", path=other)
        self.frozen_file.rename(self.folder / "forward_paper.json")
        self.assertEqual([model["run"] for model in daily.frozen_models(self.folder)], ["other", "paper"])


if __name__ == "__main__":
    unittest.main()

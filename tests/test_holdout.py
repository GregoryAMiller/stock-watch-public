import tempfile
import unittest
from pathlib import Path

import pandas as pd

from stockwatch import holdout


def frame() -> pd.DataFrame:
    days = pd.bdate_range("2025-01-13", "2025-01-27")
    return pd.DataFrame({"A": range(len(days))}, index=days)


class LookTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.looks = Path(folder.name) / "looks.csv"

    def test_the_plan_s_numbers(self):
        self.assertEqual(holdout.HOLDOUT_START, pd.Timestamp("2025-01-21"))
        self.assertEqual(holdout.MAX_LOOKS, 5)

    def test_without_a_look_the_prices_end_the_day_before_the_holdout(self):
        seen = holdout.release(frame(), path=self.looks)
        self.assertEqual(seen.index.max(), pd.Timestamp("2025-01-20"))
        self.assertLess(seen.index.max(), holdout.HOLDOUT_START)

    def test_a_look_that_is_not_logged_is_refused(self):
        with self.assertRaisesRegex(PermissionError, "log it before"):
            holdout.release(frame(), look="first", run="run-7", path=self.looks)

    def test_a_logged_look_sees_everything_for_its_own_run_only(self):
        self.assertEqual(holdout.log_look("first", "run-7", "lead", "the chosen model", path=self.looks), 1)
        self.assertEqual(holdout.log_look("second", "run-9", "lead", "after a fix", path=self.looks), 2)
        self.assertEqual(len(holdout.release(frame(), look="second", run="run-9", path=self.looks)), len(frame()))
        with self.assertRaisesRegex(PermissionError, "logged for the run 'run-9'"):
            holdout.release(frame(), look="second", run="run-10", path=self.looks)
        with self.assertRaisesRegex(PermissionError, "logged for the run 'run-9'"):
            holdout.release(frame(), look="second", path=self.looks)
        self.assertEqual(self.looks.read_text(encoding="utf-8").splitlines()[0], ",".join(holdout.LOOK_COLUMNS))
        self.assertRegex(holdout.looks(self.looks)[0]["when_utc"], r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$")
        logged = pd.Timestamp(holdout.looks(self.looks)[0]["when_utc"])
        self.assertLess(abs(pd.Timestamp.now(tz="UTC") - logged), pd.Timedelta(minutes=5))

    def test_a_look_cannot_be_logged_twice_left_blank_or_padded(self):
        holdout.log_look("first", "run-7", "lead", "why", path=self.looks)
        with self.assertRaisesRegex(ValueError, "already in the log"):
            holdout.log_look("first", "run-8", "lead", "why", path=self.looks)
        for bad in (("", "run", "lead", "why"), ("x", "", "lead", "why"), ("x", "run", "", "why"),
                    ("x", "run", "lead", ""), (" x", "run", "lead", "why")):
            with self.assertRaisesRegex(ValueError, "needs a name"):
                holdout.log_look(*bad, path=self.looks)
        with self.assertRaisesRegex(ValueError, "kind is one of"):
            holdout.log_look("x", "run", "lead", "why", kind="peek", path=self.looks)
        self.assertEqual(len(holdout.looks(self.looks)), 1)

    def test_the_sixth_holdout_look_is_refused_but_the_forward_ledger_is_not_one_of_them(self):
        self.assertEqual(holdout.log_look("ledger", "run", "lead", "daily", kind="forward", path=self.looks), 0)
        with self.assertRaisesRegex(PermissionError, "logged once"):
            holdout.log_look("ledger-2", "run", "lead", "daily", kind="forward", path=self.looks)
        # another frozen model may have a ledger of its own (plan, "Changes" 24)
        self.assertEqual(holdout.log_look("ledger-3", "other-run", "lead", "daily", kind="forward", path=self.looks), 0)
        for number in range(holdout.MAX_LEDGERS - 2):
            holdout.log_look(f"more-{number}", f"run-{number}", "lead", "daily", kind="forward", path=self.looks)
        with self.assertRaisesRegex(PermissionError, "forward ledgers and all are started"):
            holdout.log_look("one-too-many", "run-x", "lead", "daily", kind="forward", path=self.looks)
        self.assertEqual(holdout.holdout_number is not None, True)
        for number in range(holdout.MAX_LOOKS):
            self.assertEqual(holdout.log_look(f"look-{number}", "run", "lead", "why", path=self.looks), number + 1)
        with self.assertRaisesRegex(PermissionError, "all are used"):
            holdout.log_look("one-more", "run", "lead", "why", path=self.looks)

    def test_prices_with_a_time_of_day_a_zone_or_no_dates_are_refused(self):
        for bad in (frame().tz_localize("UTC"), frame().set_axis(frame().index + pd.Timedelta(hours=16)),
                    frame().reset_index(drop=True)):
            with self.assertRaisesRegex(ValueError, "no time of day and no time zone"):
                holdout.release(bad, path=self.looks)

    def test_a_damaged_log_is_refused(self):
        self.looks.write_text("look,run\nfirst,run-7\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "exactly the columns"):
            holdout.release(frame(), look="first", run="run-7", path=self.looks)
        header = ",".join(holdout.LOOK_COLUMNS) + "\n"
        for body in ("first\n", ",,,,,\n", "first,holdout,2026-01-01T00:00:00Z,run-7,lead,why,extra\n"):
            self.looks.write_text(header + body, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "line 2 is not a whole row"):
                holdout.looks(self.looks)
        row = "first,holdout,2026-01-01T00:00:00Z,run-7,lead,why\n"
        for body in (row.replace("holdout", "Holdout"), row + row):
            self.looks.write_text(header + body, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unknown kind, or one name twice"):
                holdout.release(frame(), look="first", run="run-7", path=self.looks)
        self.looks.write_text(header + "first,holdout,2026-01-01T00:00:00Z,run-7,lead,why", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "does not end with a new line"):
            holdout.log_look("second", "run-8", "lead", "why", path=self.looks)


class RunLogTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.looks = Path(folder.name) / "looks.csv"
        self.runs = Path(folder.name) / "runs.csv"
        self.row = {column: "" for column in holdout.RUN_COLUMNS if column != "when_utc"}
        self.row["period"] = "validation"

    def log(self, **changes):
        holdout.log_run({**self.row, **changes}, path=self.runs, looks_path=self.looks)

    def test_runs_are_counted_and_a_name_is_used_once(self):
        self.log(run="r1")
        self.log(run="r2", period="development")
        self.assertEqual(holdout.attempts(path=self.runs), 2)
        with self.assertRaisesRegex(ValueError, "already in the log"):
            self.log(run="r2")
        with self.assertRaisesRegex(ValueError, "needs exactly"):
            holdout.log_run({"run": "r3", "period": "validation"}, path=self.runs, looks_path=self.looks)
        for bad in ("", " r4"):
            with self.assertRaisesRegex(ValueError, "needs a name"):
                self.log(run=bad)
        with self.assertRaisesRegex(ValueError, "period is one of"):
            self.log(run="r5", period="all")
        self.assertEqual(holdout.attempts(path=self.runs), 2)

    def test_a_holdout_run_needs_its_own_look_and_other_runs_name_none(self):
        with self.assertRaisesRegex(PermissionError, "needs a look logged for it first"):
            self.log(run="r1", period="holdout", look="first")
        holdout.log_look("first", "r1", "lead", "why", path=self.looks)
        with self.assertRaisesRegex(PermissionError, "needs a look"):
            self.log(run="r2", period="holdout", look="first")        # the look is r1's
        with self.assertRaisesRegex(PermissionError, "needs a look"):
            self.log(run="r1", period="forward", look="first")        # and of the holdout kind
        self.log(run="r1", period="holdout", look="first")
        with self.assertRaisesRegex(ValueError, "only a run on the holdout or forward"):
            self.log(run="r3", look="first")
        self.assertEqual(holdout.attempts(path=self.runs), 1)


if __name__ == "__main__":
    unittest.main()

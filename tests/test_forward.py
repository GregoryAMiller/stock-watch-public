import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from stockwatch import account, forward, holdout, linear, modelrun

COMPANIES = [f"C{i:02d}" for i in range(30)]
FIT_ROW, HOLDOUT_ROW, FIRST_ROW = 199, 249, 260


def make_table(days=300, seed=5) -> dict:
    """A whole table as modeltable.build gives it, every company a member, with two price inputs."""
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2023-01-02", periods=days)
    opens = pd.DataFrame(50 * np.exp(rng.normal(0, 0.015, (days, 30)).cumsum(axis=0)), index=index, columns=COMPANIES)
    closes = opens * np.exp(rng.normal(0, 0.004, (days, 30)))
    market = pd.DataFrame({"SPY": 400 * np.exp(rng.normal(0, 0.01, days).cumsum())}, index=index)
    return {"opens": opens, "closes": closes, "volume": opens * 0 + 1000.0, "market": market,
            "members": pd.DataFrame(True, index=index, columns=COMPANIES), "terminal_table": None,
            "inputs": {"ret_1": closes / closes.shift(1) - 1, "ret_5": closes / closes.shift(5) - 1}}


def upto(table: dict, row: int) -> dict:
    cut = {name: table[name].iloc[:row + 1] for name in ("opens", "closes", "volume", "market", "members")}
    return {**cut, "terminal_table": None, "inputs": {name: frame.iloc[:row + 1] for name, frame in table["inputs"].items()}}


class ForwardCase(unittest.TestCase):
    def setUp(self):
        self.table = make_table()
        self.index = self.table["opens"].index
        day = lambda row: f"{self.index[row]:%Y-%m-%d}"
        self.day = day
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.looks, self.ledger, self.frozen_file = (self.folder / name for name in ("looks.csv", "ledger.csv", "frozen.json"))
        periods = {"development": (day(20), day(150)), "validation": (day(151), day(FIT_ROW)),
                   "holdout": (day(FIT_ROW + 1), day(HOLDOUT_ROW))}
        for patch in (mock.patch.dict(modelrun.PERIODS, periods), mock.patch.object(forward, "FIT_END", day(FIT_ROW))):
            patch.start()
            self.addCleanup(patch.stop)

    def freeze(self, run="paper", first=FIRST_ROW, table=None, recipe="prices", path=None, today=FIRST_ROW - 2):
        return forward.freeze(run, recipe, self.day(first), table or upto(self.table, FIT_ROW), path=path or self.frozen_file,
                              looks_path=self.looks, today=self.index[today])

    def step(self, row, frozen, run="paper", table_row=None, table=None):
        table = table or upto(self.table, row if table_row is None else table_row)
        return forward.step(run, self.day(row), table, frozen, path=self.ledger)


class FreezeTest(ForwardCase):
    def test_the_weights_are_fitted_to_the_end_of_validation_and_the_look_is_logged(self):
        frozen = self.freeze()
        cut = upto(self.table, FIT_ROW)
        expected = linear.fit(cut, cut["inputs"], self.day(20), self.day(FIT_ROW))
        self.assertEqual(list(frozen["weights"]), ["ret_1", "ret_5"])
        np.testing.assert_allclose(list(frozen["weights"].values()), expected.to_numpy())
        self.assertEqual((frozen["fitted_to"], frozen["first_day"], frozen["recipe"]), (self.day(FIT_ROW), self.day(FIRST_ROW), "prices"))
        self.assertEqual(json.loads(self.frozen_file.read_text(encoding="utf-8")), frozen)
        logged = holdout.looks(self.looks)
        self.assertEqual([(row["look"], row["kind"], row["run"]) for row in logged], [("forward-paper", "forward", "paper")])

    def test_a_model_is_frozen_once_and_only_from_the_table_cut_before_the_holdout(self):
        self.freeze()
        with self.assertRaisesRegex(FileExistsError, "never written twice"):
            self.freeze()
        other = self.folder / "other.json"
        with self.assertRaisesRegex(ValueError, "already in the log"):
            self.freeze(path=other)                                     # the same run under another file name
        self.assertFalse(other.exists())
        for wrong, message in (({"table": upto(self.table, FIT_ROW + 5)}, "cut before the holdout"),
                               ({"table": upto(self.table, FIT_ROW - 5)}, "cut before the holdout"),
                               ({"recipe": "magic"}, "recipe is one of"),
                               ({"first": HOLDOUT_ROW, "today": HOLDOUT_ROW - 1}, "after the holdout"),
                               ({"first": FIRST_ROW, "today": FIRST_ROW + 1}, "before its first forward day")):
            with self.assertRaisesRegex(ValueError, message):
                self.freeze(run="second", path=other, **wrong)
        self.assertFalse(other.exists())
        self.assertEqual(len(holdout.looks(self.looks)), 1)
        self.freeze(run="second", path=other, today=FIRST_ROW)          # another model may have its own ledger, from today
        self.assertEqual(len(holdout.looks(self.looks)), 2)

    def test_a_freeze_that_cannot_log_its_look_leaves_no_file_and_the_name_free(self):
        with mock.patch.object(holdout, "log_look", side_effect=OSError("disk")), self.assertRaises(OSError):
            self.freeze()
        self.assertFalse(self.frozen_file.exists())
        self.assertEqual(self.freeze()["run"], "paper")
        self.assertEqual(len(holdout.looks(self.looks)), 1)


class StepTest(ForwardCase):
    def setUp(self):
        super().setUp()
        self.frozen = self.freeze()
        self.weights = pd.Series(self.frozen["weights"])

    def scores(self, row):
        table = upto(self.table, row)
        return linear.predict(table["inputs"], table["members"], self.weights).iloc[-1]

    def test_the_first_day_holds_500_everywhere_and_names_the_twenty_highest_scores(self):
        line = self.step(FIRST_ROW, self.frozen)
        self.assertEqual((line["account"], line["spy"], line["equal_weight"]), ("500.00", "500.00", "500.00"))
        self.assertEqual(line["ranked"].split(), list(self.scores(FIRST_ROW).sort_values(ascending=False).index[:20]))
        self.assertEqual((line["day"], line["file_day"]), (self.day(FIRST_ROW), self.day(FIRST_ROW)))
        self.assertIsNone(self.step(FIRST_ROW, self.frozen))            # a second run of the day adds nothing
        self.assertEqual(len(forward.read_ledger(self.ledger)), 1)

    def test_later_days_follow_the_engine_with_the_names_written_on_each_day(self):
        lines = [self.step(row, self.frozen) for row in range(FIRST_ROW, FIRST_ROW + 9)]
        days = self.index[FIRST_ROW:FIRST_ROW + 9]
        opens = self.table["opens"].loc[days]
        picks = [opens.columns.get_indexer(line["ranked"].split()[:10]) for line in lines]
        curve = account.run(picks, opens)
        np.testing.assert_allclose([float(line["account"]) for line in lines], curve.round(2))
        fund = account.hold_one(self.table["market"].loc[days], "SPY")
        np.testing.assert_allclose([float(line["spy"]) for line in lines], fund.round(2))
        equal = account.equal_weight(self.table["members"].loc[days], opens)
        np.testing.assert_allclose([float(line["equal_weight"]) for line in lines], equal.round(2))
        self.assertNotEqual(lines[-1]["account"], "500.00")
        for row, line in zip(range(FIRST_ROW, FIRST_ROW + 9), lines):  # each day's names come from that day's inputs
            self.assertEqual(line["ranked"].split()[:3], list(self.scores(row).sort_values(ascending=False).index[:3]))
        written = self.ledger.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(written), 10)
        self.assertEqual(written[0], ",".join(forward.LEDGER_COLUMNS))

    def test_an_order_for_a_stock_that_does_not_open_passes_to_the_next_name(self):
        first = self.step(FIRST_ROW, self.frozen)
        names = first["ranked"].split()
        table = make_table()
        for name in ("opens", "closes"):
            table[name].loc[self.index[FIRST_ROW + 1], names[0]] = np.nan          # the best name has no bar the next day
        table["inputs"] = self.table["inputs"]
        for row in (FIRST_ROW + 1, FIRST_ROW + 2):
            self.step(row, self.frozen, table=upto(table, row))
        ledger = forward.read_ledger(self.ledger)
        days = self.index[FIRST_ROW:FIRST_ROW + 3]
        opens = table["opens"].loc[days]
        second = ledger["ranked"].iloc[1].split()
        self.assertNotIn(names[0], second)                              # and it is not ranked on the day it has no bar
        bought = [opens.columns.get_indexer(names[1:11]), opens.columns.get_indexer(second[:10]), []]
        self.assertAlmostEqual(float(ledger["account"].iloc[2]), round(float(account.run(bought, opens).iloc[2]), 2))

    def test_days_are_taken_in_order_and_a_missed_one_is_caught_up_from_a_later_file(self):
        with self.assertRaisesRegex(ValueError, "run the missing days in order"):
            self.step(FIRST_ROW + 1, self.frozen)
        with self.assertRaisesRegex(ValueError, "before the ledger's first day"):
            self.step(FIRST_ROW - 1, self.frozen)
        with self.assertRaisesRegex(ValueError, "not a trading day of the table"):
            self.step(FIRST_ROW, self.frozen, table_row=FIRST_ROW - 1)
        self.assertFalse(self.ledger.exists())
        on_time = [self.step(row, self.frozen) for row in range(FIRST_ROW, FIRST_ROW + 4)]
        self.ledger.unlink()
        late = [self.step(row, self.frozen, table_row=FIRST_ROW + 8) for row in range(FIRST_ROW, FIRST_ROW + 4)]
        strip = lambda lines: [{key: value for key, value in line.items() if key not in ("written_utc", "file_day")} for line in lines]
        self.assertEqual(strip(late), strip(on_time))                   # nothing after the day reached its line
        self.assertEqual({line["file_day"] for line in late}, {self.day(FIRST_ROW + 8)})        # and it says it came late

    def test_an_old_line_that_no_longer_fits_the_prices_stops_the_step_and_nothing_is_rewritten(self):
        for row in range(FIRST_ROW, FIRST_ROW + 4):
            self.step(row, self.frozen)
        text = self.ledger.read_text(encoding="utf-8")
        table = make_table()
        table["opens"].iloc[FIRST_ROW + 2] *= 1.2                        # the history of one day has changed
        with self.assertRaisesRegex(ValueError, "the price history changed"):
            self.step(FIRST_ROW + 4, self.frozen, table=upto(table, FIRST_ROW + 4))
        self.assertEqual(self.ledger.read_text(encoding="utf-8"), text)
        self.step(FIRST_ROW + 4, self.frozen)
        self.assertTrue(self.ledger.read_text(encoding="utf-8").startswith(text))

    def test_each_model_keeps_its_own_lines_and_a_wrong_model_is_refused(self):
        other_file = self.folder / "other.json"
        other = self.freeze(run="other", first=FIRST_ROW + 1, path=other_file)
        self.step(FIRST_ROW, self.frozen)
        self.step(FIRST_ROW + 1, self.frozen)
        line = self.step(FIRST_ROW + 1, other, run="other")
        self.assertEqual(line["account"], "500.00")                     # its own first day
        self.step(FIRST_ROW + 2, other, run="other")
        self.step(FIRST_ROW + 2, self.frozen)
        ledger = forward.read_ledger(self.ledger)
        self.assertEqual(ledger["run"].tolist(), ["paper", "paper", "other", "other", "paper"])
        with self.assertRaisesRegex(ValueError, "the frozen model is 'other'"):
            self.step(FIRST_ROW + 3, other)
        renamed = dict(self.frozen, weights={"ret_5": 1.0, "ret_1": 1.0})
        with self.assertRaisesRegex(ValueError, "do not name the same things"):
            self.step(FIRST_ROW + 3, renamed)
        edited = dict(self.frozen, first_day=self.day(HOLDOUT_ROW - 3))     # a tracked file can be edited: checked again
        with self.assertRaisesRegex(ValueError, "after the holdout"):
            forward.step("paper", self.day(HOLDOUT_ROW - 3), upto(self.table, HOLDOUT_ROW - 3), edited, path=self.folder / "x.csv")
        self.assertFalse((self.folder / "x.csv").exists())

    def test_each_of_the_three_values_is_held_to_one_percent_either_way(self):
        for row in range(FIRST_ROW, FIRST_ROW + 4):
            self.step(row, self.frozen)
        good = self.ledger.read_text(encoding="utf-8")
        lines = good.splitlines()
        for column in ("account", "spy", "equal_weight"):
            for factor, stops in ((1.011, True), (0.989, True), (1.009, False), (0.991, False), (float("nan"), True)):
                cells = lines[3].split(",")
                at = forward.LEDGER_COLUMNS.index(column)
                cells[at] = f"{float(cells[at]) * factor:.2f}"
                self.ledger.write_text("\n".join(lines[:3] + [",".join(cells)] + lines[4:]) + "\n", encoding="utf-8")
                if stops:
                    with self.assertRaisesRegex(ValueError, f"an old {column} line"):
                        self.step(FIRST_ROW + 4, self.frozen)
                else:
                    self.assertIsNotNone(self.step(FIRST_ROW + 4, self.frozen))
        self.ledger.write_text(good, encoding="utf-8")

    def test_only_members_are_ranked_and_held_and_a_stock_with_no_bar_keeps_its_last_open(self):
        table = make_table()
        table["members"]["C07"] = False
        best = self.scores(FIRST_ROW).idxmax()
        for name in ("opens", "closes"):
            table[name].loc[self.index[FIRST_ROW + 3], best] = np.nan      # held, and with no bar for one day
        lines = [self.step(row, self.frozen, table=upto(table, row)) for row in range(FIRST_ROW, FIRST_ROW + 6)]
        self.assertTrue(all("C07" not in line["ranked"].split() for line in lines))
        days = self.index[FIRST_ROW:FIRST_ROW + 6]
        opens, members = table["opens"].loc[days], table["members"].loc[days]
        np.testing.assert_allclose([float(line["equal_weight"]) for line in lines], account.equal_weight(members, opens).round(2))
        self.assertIn(best, lines[0]["ranked"].split()[:10])
        picks = [opens.columns.get_indexer([n for n in line["ranked"].split() if not np.isnan(opens[n].iloc[min(i + 1, 5)])][:10])
                 for i, line in enumerate(lines)]
        np.testing.assert_allclose([float(line["account"]) for line in lines], account.run(picks, opens).round(2))
        # the day it had no bar was written at its last open, and still fits once it trades again
        self.assertIsNotNone(self.step(FIRST_ROW + 6, self.frozen, table=upto(table, FIRST_ROW + 6)))

    def test_a_ledger_with_only_its_heading_is_an_empty_one(self):
        self.ledger.write_text(",".join(forward.LEDGER_COLUMNS) + "\n", encoding="utf-8")
        self.assertEqual(self.step(FIRST_ROW, self.frozen)["account"], "500.00")

    def test_a_broken_ledger_is_refused(self):
        self.step(FIRST_ROW, self.frozen)
        line = self.ledger.read_text(encoding="utf-8").splitlines()[1]
        with open(self.ledger, "a", encoding="utf-8", newline="\n") as file:
            file.write(line + "\n")
        with self.assertRaisesRegex(ValueError, "a day twice or out of order"):
            self.step(FIRST_ROW + 1, self.frozen)


class RankedNamesTest(unittest.TestCase):
    def test_the_highest_first_and_ties_drawn_by_the_day(self):
        day = pd.Timestamp("2026-12-21")
        scores = pd.Series({"a": 1.0, "b": 3.0, "c": np.nan, "d": 2.0})
        self.assertEqual(forward.ranked_names(scores, day), ["b", "d", "a"])
        self.assertEqual(forward.ranked_names(scores, day, count=2), ["b", "d"])
        level = pd.Series(0.0, index=[f"s{i:02d}" for i in range(40)])
        first, again, other = (forward.ranked_names(level, moment) for moment in (day, day, pd.Timestamp("2026-12-22")))
        self.assertEqual(first, again)
        self.assertNotEqual(first, other)
        self.assertNotEqual(first, sorted(first))                       # not the first names of the alphabet


class CommandTest(unittest.TestCase):
    def test_the_command_reads_the_day_s_file_through_the_run_s_forward_look(self):
        frozen = {"run": "paper"}
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(forward, "frozen_path", return_value=Path(folder) / "f.json"), \
                mock.patch.object(modelrun, "load_table", return_value="table") as load, \
                mock.patch.object(forward, "step", return_value=None) as step, \
                mock.patch.object(forward, "freeze", return_value={"run": "paper", "recipe": "prices", "fitted_to": "x", "first_day": "y"}) as freeze:
            (Path(folder) / "f.json").write_text(json.dumps(frozen), encoding="utf-8")
            self.assertIn("already in the ledger", forward.main(["step", "paper", "2026-12-21"]))
            load.assert_called_with("forward-paper", "paper", "2026-12-21")
            step.assert_called_with("paper", "2026-12-21", "table", frozen)
            forward.main(["step", "paper", "2026-12-21", "2026-12-23"])
            load.assert_called_with("forward-paper", "paper", "2026-12-23")
            step.assert_called_with("paper", "2026-12-21", "table", frozen)
            self.assertIn("frozen paper", forward.main(["freeze", "paper", "prices", "2026-12-21"]))
            load.assert_called_with()                                   # frozen on the table cut before the holdout
            freeze.assert_called_once_with("paper", "prices", "2026-12-21", "table")
            for words in ([], ["step"], ["freeze", "paper"], ["look", "paper", "2026-12-21"]):
                with self.assertRaises(SystemExit):
                    forward.main(words)


if __name__ == "__main__":
    unittest.main()

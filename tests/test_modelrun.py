import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from stockwatch import account, holdout, modelrun

COMPANIES = [f"C{i:02d}" for i in range(30)]


def make_table(days=200, seed=1) -> dict:
    """A table as modeltable.build gives it, from random walks, every company a member."""
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2023-01-02", periods=days)
    opens = pd.DataFrame(50 * np.exp(rng.normal(0, 0.015, (days, 30)).cumsum(axis=0)), index=index, columns=COMPANIES)
    market = pd.DataFrame({"SPY": 400 * np.exp(rng.normal(0, 0.01, days).cumsum())}, index=index)
    return {"opens": opens, "closes": opens * 1.001, "volume": opens * 0 + 1000.0, "market": market,
            "members": pd.DataFrame(True, index=index, columns=COMPANIES), "terminal_table": None}


class EvaluateTest(unittest.TestCase):
    def setUp(self):
        self.table = make_table()
        index = self.table["opens"].index
        self.days = (f"{index[20]:%Y-%m-%d}", f"{index[179]:%Y-%m-%d}")
        patch = mock.patch.dict(modelrun.PERIODS, {"validation": self.days, "holdout": self.days})
        patch.start()
        self.addCleanup(patch.stop)

    def test_a_model_that_knows_what_follows_beats_everything_and_noise_does_not(self):
        opens = self.table["opens"]
        knows = account.period_growth(opens).rank(axis=1)
        result = modelrun.evaluate(self.table, knows, "validation", n=200)
        self.assertEqual(result["days"], 160)
        self.assertEqual(result["beats_pickers"], 1.0)
        self.assertGreater(result["account"], result["pickers_bar"])
        self.assertGreater(result["rank_low"], 0.5)
        self.assertEqual(list(result["curves"].columns), ["account", "spy", "equal_weight"])
        self.assertEqual(result["curves"].index[0], pd.Timestamp(self.days[0]))
        rng = np.random.default_rng(2)
        noise = pd.DataFrame(rng.normal(size=opens.shape), index=opens.index, columns=opens.columns)
        blind = modelrun.evaluate(self.table, noise, "validation", n=200)
        self.assertTrue(blind["rank_low"] < 0 < blind["rank_high"])
        self.assertTrue(0.01 < blind["beats_pickers"] < 0.99)

    def test_the_period_is_scored_alone_and_matches_the_engine_called_directly(self):
        opens = self.table["opens"]
        rng = np.random.default_rng(3)
        scores = pd.DataFrame(rng.normal(size=opens.shape), index=opens.index, columns=opens.columns)
        result = modelrun.evaluate(self.table, scores, "validation", n=50)
        cut = opens.loc[self.days[0]:self.days[1]]
        direct = account.account(scores.loc[cut.index], cut)
        self.assertAlmostEqual(result["account"], direct.iloc[-1])
        spy = self.table["market"].loc[cut.index, "SPY"]
        self.assertAlmostEqual(result["spy"], 500.0 * spy.iloc[-1] / spy.iloc[1])     # the fund pays no cost
        self.assertAlmostEqual(result["pickers_bar"], np.percentile(result["pickers"], 95))

    def test_a_later_look_asks_for_more_and_only_a_logged_holdout_look_scores_the_holdout(self):
        opens = self.table["opens"]
        rng = np.random.default_rng(4)
        scores = pd.DataFrame(rng.normal(size=opens.shape), index=opens.index, columns=opens.columns)
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "looks.csv"
            for name, kind in (("one", "holdout"), ("ledger", "forward"), ("two", "holdout"), ("three", "holdout")):
                holdout.log_look(name, "run", "lead", "why", kind=kind, path=log)
            first = modelrun.evaluate(dict(self.table, look="one"), scores, "holdout", n=200, looks_path=log)
            third = modelrun.evaluate(dict(self.table, look="three"), scores, "holdout", n=200, looks_path=log)
            for look, message in (("ledger", "a forward ledger's"), (None, "is not in"), ("nine", "is not in")):
                with self.assertRaisesRegex(PermissionError, message):
                    modelrun.evaluate(dict(self.table, look=look), scores, "holdout", n=10, looks_path=log)
            with self.assertRaisesRegex(PermissionError, "is not in"):
                modelrun.evaluate(self.table, scores, "holdout", n=10, looks_path=log)       # a table with no look at all
            self.assertEqual(modelrun.evaluate(dict(self.table, look="ledger"), scores, "validation", n=10, looks_path=log)["level"], 0.95)
        self.assertEqual((first["level"], third["level"]), (0.95, 0.983))
        self.assertGreater(third["pickers_bar"], first["pickers_bar"])
        self.assertLess(third["rank_low"], first["rank_low"])

    def test_a_table_that_stops_short_of_the_period_is_refused(self):
        short = {name: (frame.iloc[:100] if name != "terminal_table" else frame) for name, frame in self.table.items()}
        with self.assertRaisesRegex(ValueError, "does not reach the end"):
            modelrun.evaluate(short, short["opens"], "validation", n=10)

    def test_only_members_are_bought_and_a_terminal_value_is_judged_on_the_period(self):
        table = dict(self.table)
        index = table["opens"].index
        table["members"] = table["members"].copy()
        table["members"].iloc[:, :20] = False                  # ten members: everything a model may hold
        scores = pd.DataFrame(1.0, index=index, columns=COMPANIES)
        scores.iloc[:, :20] = 99.0                             # the model loves the non-members
        result = modelrun.evaluate(table, scores, "validation", n=20)
        np.testing.assert_allclose(result["pickers"], result["account"])      # no choice: all hold the ten
        # C29 stops trading inside the period at its table day; C28 only pauses at the period's end
        table["opens"], table["closes"] = table["opens"].copy(), table["closes"].copy()
        table["opens"].loc[index[100]:, "C29"] = np.nan
        table["closes"].loc[index[100]:, "C29"] = np.nan
        table["opens"].loc[index[178]:index[185], "C28"] = np.nan
        table["closes"].loc[index[178]:index[185], "C28"] = np.nan
        table["terminal_table"] = pd.DataFrame({"last_bar": [index[99], index[190]], "value": [0.0, 0.0]},
                                               index=["C29", "C28"])
        cut = modelrun.window(table, "validation")
        self.assertEqual(cut["terminal"]["C29"], 0.0)
        self.assertGreater(cut["terminal"]["C28"], 1.0)        # its last close, not the failure's zero

    def test_the_plan_s_periods_and_levels(self):
        self.assertEqual(modelrun.LOOK_LEVELS, {0: 0.95, 1: 0.95, 2: 0.975, 3: 0.983, 4: 0.9875, 5: 0.99})

    def test_record_writes_one_line_of_the_run_log(self):
        result = modelrun.evaluate(self.table, self.table["opens"], "validation", n=20)
        with tempfile.TemporaryDirectory() as folder:
            runs = Path(folder) / "runs.csv"
            modelrun.record("r1", result, "prices", "none", "a rule", path=runs, looks_path=Path(folder) / "looks.csv")
            self.assertEqual(holdout.attempts(runs), 1)
            line = runs.read_text(encoding="utf-8").splitlines()[1]
            self.assertIn("r1,", line)
            self.assertIn("validation", line)
            self.assertIn(f"{result['account']:.2f}", line)
            self.assertIn("sales at a carried price", line)


class PeriodsTest(unittest.TestCase):
    def test_the_periods_are_the_plan_s(self):
        self.assertEqual(modelrun.PERIODS["validation"], ("2023-01-03", "2025-01-17"))
        self.assertEqual(modelrun.PERIODS["holdout"], ("2025-01-21", "2026-12-18"))
        self.assertEqual(modelrun.PERIODS["development"], ("2017-01-03", "2022-12-30"))
        self.assertLess(pd.Timestamp(modelrun.PERIODS["validation"][1]), holdout.HOLDOUT_START)
        self.assertEqual(pd.Timestamp(modelrun.PERIODS["holdout"][0]), holdout.HOLDOUT_START)


class RoundsTest(unittest.TestCase):
    def setUp(self):
        self.table = make_table()
        index = self.table["opens"].index
        days = (f"{index[20]:%Y-%m-%d}", f"{index[179]:%Y-%m-%d}")
        patch = mock.patch.dict(modelrun.PERIODS, {"development": days, "validation": days})
        patch.start()
        self.addCleanup(patch.stop)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.log = self.folder / "runs.csv"
        self.log.write_text("run\nold-validation\n", encoding="utf-8")
        rng = np.random.default_rng(6)
        opens = self.table["opens"]
        self.rules = {"Reversal": pd.DataFrame(rng.normal(size=opens.shape), index=opens.index, columns=opens.columns),
                      "Momentum": pd.DataFrame(rng.normal(size=opens.shape), index=opens.index, columns=opens.columns)}

    def test_each_period_gets_two_charts_and_only_the_named_rules_are_logged(self):
        logged = {"Momentum": {"run": "new", "inputs": "prices", "reader": "none", "model": "m",
                               "notes": {"development": "in sample"}}}
        from stockwatch import charts
        with mock.patch.object(modelrun, "record") as record, mock.patch.object(charts, "luck", wraps=charts.luck) as luck:
            lines = modelrun._rounds(self.table, self.rules, logged, "roundx", self.folder / "img", runs_path=self.log)
        self.assertEqual(list(luck.call_args.args[1]), ["S&P 500 fund", "Equal weight", "Momentum"])
        self.assertEqual(sorted(path.name for path in (self.folder / "img").iterdir()),
                         ["roundx_development_curves.png", "roundx_development_luck.png",
                          "roundx_validation_curves.png", "roundx_validation_luck.png"])
        self.assertEqual([call.args[0] for call in record.call_args_list], ["new-development", "new-validation"])
        self.assertEqual([call.kwargs["note"] for call in record.call_args_list], ["in sample", ""])
        self.assertEqual(record.call_args_list[0].kwargs["model"], "m")
        self.assertEqual(len(lines), 4)
        self.assertTrue(lines[0].startswith("development Reversal: rank "))

    def test_a_name_already_in_the_log_is_refused_before_anything_is_drawn(self):
        logged = {"Momentum": {"run": "old", "inputs": "prices", "reader": "none", "model": "m"}}
        with mock.patch.object(modelrun, "record") as record, self.assertRaisesRegex(ValueError, "already in the run log"):
            modelrun._rounds(self.table, self.rules, logged, "roundx", self.folder / "img", runs_path=self.log)
        self.assertFalse((self.folder / "img").exists())
        record.assert_not_called()


def make_filings(rows) -> pd.DataFrame:
    """Rows of (accession, company, New York time, item codes), as sp500_filings gives them."""
    when = pd.Series([pd.Timestamp(row[2], tz="America/New_York").tz_convert("UTC") for row in rows])
    return pd.DataFrame({"company": [row[1] for row in rows], "accession": [row[0] for row in rows], "form": "8-K",
                         "items": [row[3] for row in rows], "accepted_utc": when.astype("datetime64[us, UTC]")})


def whole(index, companies=COMPANIES) -> pd.DataFrame:
    """Coverage of every company over all of ``index``."""
    return pd.DataFrame({"company": companies, "from": index[0], "to": index[-1]})


class FilingInputsTest(unittest.TestCase):
    def setUp(self):
        self.table = make_table()
        closes = self.table["closes"]
        self.table["inputs"] = {"ret_1": closes / closes.shift(1) - 1}
        self.index = closes.index

    def test_counts_of_all_filings_and_of_earnings_and_the_move_on_earnings_days(self):
        day = self.index[100]
        frame = make_filings([("f1", "C00", f"{day:%Y-%m-%d} 07:00:00", "2.02,9.01"),
                              ("f2", "C00", f"{day:%Y-%m-%d} 12:00:00", "5.02"),
                              ("f3", "C01", f"{day:%Y-%m-%d} 16:05:00", "9.01, 2.02"),  # after the close: the next day's
                              ("f4", "C02", f"{day:%Y-%m-%d} 09:00:00", "12.02"),       # not the earnings item
                              ("f6", "C03", f"{day:%Y-%m-%d} 07:00:00", "2.02"),
                              ("f7", "C03", f"{day:%Y-%m-%d} 08:00:00", "2.02"),        # two releases on one day
                              ("f5", "C29", f"{self.index[-1]:%Y-%m-%d} 09:00:00", "8.01")])
        coverage = whole(self.index, [name for name in COMPANIES if name != "C05"])
        counts, moves = modelrun.filing_inputs(self.table, frame, coverage)
        self.assertEqual(sorted(counts), ["n_8k_1", "n_8k_21", "n_8k_5", "n_earn_1", "n_earn_21", "n_earn_5"])
        self.assertEqual(sorted(moves), ["react_earn_21", "react_earn_5", "react_earn_63"])
        self.assertEqual(counts["n_8k_1"].loc[day, ["C00", "C01", "C02", "C03"]].tolist(), [2.0, 0.0, 1.0, 2.0])
        self.assertEqual(counts["n_earn_1"].loc[day, ["C00", "C01", "C02", "C03"]].tolist(), [1.0, 0.0, 0.0, 2.0])
        self.assertEqual(counts["n_earn_1"].at[self.index[101], "C01"], 1.0)
        self.assertEqual(counts["n_earn_5"].at[self.index[104], "C00"], 1.0)
        self.assertEqual(counts["n_earn_5"].at[self.index[105], "C00"], 0.0)
        ret = self.table["inputs"]["ret_1"]
        for company in ("C00", "C03"):
            self.assertAlmostEqual(moves["react_earn_5"].at[self.index[103], company], ret.at[day, company] - ret.loc[day].mean())
        self.assertEqual(moves["react_earn_5"].at[self.index[103], "C02"], 0.0)
        for made in (*counts.values(), *moves.values()):
            self.assertTrue(made["C05"].isna().all())                   # nobody looked for its filings
        self.assertTrue(np.isnan(counts["n_8k_1"].at[self.index[0], "C00"]))
        self.assertEqual(counts["n_8k_1"].at[self.index[-1], "C29"], 1.0)

    def test_the_filing_s_own_company_is_used_and_each_company_has_its_own_covered_days(self):
        day = self.index[100]
        frame = make_filings([("f1", "C00", f"{day:%Y-%m-%d} 07:00:00", "2.02"), ("f2", "C07", f"{day:%Y-%m-%d} 07:00:00", "2.02")])
        coverage = pd.DataFrame({"company": ["C00", "C07"], "from": [self.index[0], self.index[120]], "to": [self.index[150]] * 2})
        counts, moves = modelrun.filing_inputs(self.table, frame, coverage)
        self.assertEqual(counts["n_8k_1"].at[day, "C00"], 1.0)
        self.assertEqual(counts["n_8k_1"]["C00"].last_valid_index(), self.index[150])
        self.assertEqual(counts["n_8k_1"]["C07"].first_valid_index(), self.index[121])     # its filing of day 100 is before
        self.assertEqual(counts["n_8k_21"]["C07"].first_valid_index(), self.index[141])
        self.assertEqual(moves["react_earn_5"]["C07"].first_valid_index(), self.index[125])
        self.assertEqual(counts["n_8k_21"]["C07"].loc[self.index[141]:self.index[150]].sum(), 0.0)


class FilingCodesTest(unittest.TestCase):
    def setUp(self):
        self.table = make_table()
        self.index = self.table["opens"].index
        day = lambda i, clock="07:00:00": f"{self.index[i]:%Y-%m-%d} {clock}"
        self.frame = make_filings([("f1", "C00", day(50), "2.02,9.01"), ("f2", "C00", day(60), "9.01"),
                                   ("f3", "C01", day(60), "5.02, 9.01"), ("f4", "C01", day(100, "15:59:59"), "5.02"),
                                   ("f7", "C01", day(100, "16:00:00"), "7.01,7.01"),
                                   ("f5", "C02", day(101), "5.02,1.01"), ("f6", "C02", day(102), "")])

    def test_the_codes_are_counted_up_to_the_close_of_the_end_day_and_ordered_by_how_often(self):
        end = f"{self.index[100]:%Y-%m-%d}"
        self.assertEqual(modelrun.filing_codes(self.frame, end, least=2), ["9.01", "5.02"])      # f4 is before the close
        self.assertEqual(modelrun.filing_codes(self.frame, end, least=1), ["9.01", "5.02", "2.02"])      # f7 is not
        self.assertEqual(modelrun.filing_codes(self.frame, f"{self.index[99]:%Y-%m-%d}", least=2), ["9.01"])
        self.assertEqual(modelrun.filing_codes(self.frame, f"{self.index[101]:%Y-%m-%d}", least=2)[-1], "7.01")
        self.assertEqual(modelrun.filing_codes(self.frame, f"{self.index[101]:%Y-%m-%d}", least=3), ["5.02", "9.01"])   # equal: by code

    def test_each_code_gets_its_own_counts_over_5_and_21_days(self):
        made = modelrun.code_inputs(self.table, self.frame, whole(self.index), ["5.02", "9.01", "7.01"])
        self.assertEqual(list(made), ["n_item5.02_5", "n_item5.02_21", "n_item9.01_5", "n_item9.01_21",
                                      "n_item7.01_5", "n_item7.01_21"])
        self.assertEqual(made["n_item5.02_5"].at[self.index[60], "C01"], 1.0)
        self.assertEqual(made["n_item5.02_5"].at[self.index[60], "C00"], 0.0)
        self.assertEqual(made["n_item9.01_21"].at[self.index[62], "C00"], 2.0)
        self.assertEqual(made["n_item5.02_5"].at[self.index[100], "C01"], 1.0)      # a second before the close
        self.assertEqual(made["n_item7.01_5"].at[self.index[100], "C01"], 0.0)      # at the close: the next day's
        self.assertEqual(made["n_item7.01_5"].at[self.index[101], "C01"], 1.0)      # and the code twice is one filing
        self.assertEqual(made["n_item5.02_21"].at[self.index[65], "C01"], 1.0)
        self.assertEqual(made["n_item5.02_5"].at[self.index[65], "C01"], 0.0)


class Round1bTest(unittest.TestCase):
    def setUp(self):
        self.table = make_table(days=320)
        closes, index = self.table["closes"], self.table["closes"].index
        self.table["inputs"] = {"ret_1": closes / closes.shift(1) - 1, "ret_5": closes / closes.shift(5) - 1}
        self.periods = {"development": (f"{index[70]:%Y-%m-%d}", f"{index[199]:%Y-%m-%d}"),
                        "validation": (f"{index[200]:%Y-%m-%d}", f"{index[319]:%Y-%m-%d}")}
        rng = np.random.default_rng(12)
        rows = [(f"f{k}", COMPANIES[rng.integers(30)], f"{index[rng.integers(1, 320)]:%Y-%m-%d} 07:00:00",
                 "2.02" if k % 2 else "8.01") for k in range(900)]
        self.coverage = whole(index, COMPANIES[:-1])                    # nobody looked for the last company's filings
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        log = self.folder / "runs.csv"
        log.write_text("run\n", encoding="utf-8")
        from stockwatch import linear
        self.fit = mock.patch.object(linear, "fit", wraps=linear.fit)
        self.record = mock.patch.object(modelrun, "record")
        for patch in (mock.patch.dict(modelrun.PERIODS, self.periods), mock.patch.object(holdout, "RUNS_PATH", log),
                      mock.patch.object(modelrun, "load_table", return_value=self.table),
                      mock.patch.object(modelrun, "load_filings", return_value=(make_filings(rows), self.coverage))):
            patch.start()
            self.addCleanup(patch.stop)

    def test_three_models_fitted_on_development_two_logged_each_beside_the_price_model(self):
        with self.fit as fit, self.record as record:
            lines = modelrun.round1b(self.folder / "img")
        self.assertEqual([call.args[2:4] for call in fit.call_args_list], [self.periods["development"]] * 3)
        price, counts, moves = (list(call.args[1]) for call in fit.call_args_list)
        self.assertEqual(price, ["ret_1", "ret_5"])
        self.assertEqual(counts, price + ["n_8k_1", "n_8k_5", "n_8k_21", "n_earn_1", "n_earn_5", "n_earn_21"])
        self.assertEqual(moves, counts + ["react_earn_5", "react_earn_21", "react_earn_63"])
        self.assertTrue(fit.call_args_list[1].args[1]["n_8k_1"][COMPANIES[-1]].isna().all())
        self.assertEqual([call.args[0] for call in record.call_args_list],
                         ["round1b-filing-counts-development", "round1b-earnings-move-development",
                          "round1b-filing-counts-validation", "round1b-earnings-move-validation"])
        self.assertEqual(sum(line.startswith("validation ") for line in lines), 3)
        # the note's difference is the model's daily rank correlation less the price model's, on validation's days
        from stockwatch import linear
        table, (start, end) = self.table, self.periods["development"]
        filing_counts, _ = modelrun.filing_inputs(table, *modelrun.load_filings())
        scores = {}
        for name, inputs in (("price", table["inputs"]), ("counts", {**table["inputs"], **filing_counts})):
            scores[name] = linear.predict(inputs, table["members"], linear.fit(table, inputs, start, end))
        daily = {name: modelrun.evaluate(table, frame, "validation", n=1)["daily"] for name, frame in scores.items()}
        mean = (daily["counts"] - daily["price"]).mean()
        self.assertNotAlmostEqual(mean, 0.0, places=6)
        note = record.call_args_list[2].kwargs["note"]
        self.assertIn(f"less Price model, daily rank correlation: {mean:+.5f} [", note)
        self.assertIn("not a prediction", record.call_args_list[0].kwargs["note"])
        self.assertNotIn("not a prediction", note)


class LaterRoundsTest(unittest.TestCase):
    """round1c, round2a and round2b on a made-up world, with the files and the log stood in for."""

    def setUp(self):
        from tests.test_releases import make_world
        table, self.frame = make_world()
        index = table["opens"].index
        closes = table["closes"]
        rng = np.random.default_rng(4)
        table.update(volume=closes * 0 + 1000.0, market=pd.DataFrame({"SPY": 400 * np.exp(rng.normal(0, 0.01, len(index)).cumsum())}, index=index),
                     inputs={"ret_1": closes / closes.shift(1) - 1, "ret_5": closes / closes.shift(5) - 1})
        self.table, self.index = table, index
        self.periods = {"development": (f"{index[70]:%Y-%m-%d}", f"{index[299]:%Y-%m-%d}"),
                        "validation": (f"{index[300]:%Y-%m-%d}", f"{index[419]:%Y-%m-%d}")}
        self.companies = list(table["opens"].columns)
        self.coverage = pd.DataFrame({"company": self.companies, "from": index[0], "to": index[-1]})
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        log = self.folder / "runs.csv"
        log.write_text("run\n", encoding="utf-8")
        from stockwatch import linear
        self.fit = mock.patch.object(linear, "fit", wraps=linear.fit)
        self.record = mock.patch.object(modelrun, "record")
        for patch in (mock.patch.dict(modelrun.PERIODS, self.periods), mock.patch.object(holdout, "RUNS_PATH", log),
                      mock.patch.object(modelrun, "load_table", return_value=self.table)):
            patch.start()
            self.addCleanup(patch.stop)

    def test_round1c_fits_the_same_inputs_ranked_within_industry_and_logs_that_one(self):
        groups = pd.Series({company: f"g{number % 3}" for number, company in enumerate(self.companies)})
        from stockwatch import linear
        with self.fit as fit, self.record as record, mock.patch.object(modelrun, "load_groups", return_value=groups), \
                mock.patch.object(linear, "predict", wraps=linear.predict) as predict:
            lines = modelrun.round1c(self.folder / "img")
        self.assertNotIn("groups", predict.call_args_list[0].kwargs)
        pd.testing.assert_series_equal(predict.call_args_list[1].kwargs["groups"], groups)
        with_groups = linear.fit(self.table, self.table["inputs"], *self.periods["development"], groups=groups)
        pd.testing.assert_series_equal(predict.call_args_list[1].args[2], with_groups)
        self.assertEqual([call.args[2:4] for call in fit.call_args_list], [self.periods["development"]] * 2)
        self.assertNotIn("groups", fit.call_args_list[0].kwargs)
        pd.testing.assert_series_equal(fit.call_args_list[1].kwargs["groups"], groups)
        self.assertEqual([call.args[0] for call in record.call_args_list],
                         ["round1c-industry-prices-development", "round1c-industry-prices-validation"])
        self.assertIn("less Price model, daily rank correlation", record.call_args_list[1].kwargs["note"])
        self.assertEqual(record.call_args_list[0].kwargs["note"].split(";")[0], modelrun.FITTED)
        self.assertTrue((self.folder / "img" / "round1c_validation_curves.png").exists())
        self.assertTrue(lines[1].startswith("Industry price model weights: "))

    def test_round1d_fits_trees_on_the_same_inputs_and_its_screen_stops_at_the_screen_s_fit(self):
        from stockwatch import trees
        periods, fit_end = self.screened()
        for screen, end, names in ((False, self.periods["development"][1], ["round1d-tree-prices-development", "round1d-tree-prices-validation"]),
                                   (True, f"{self.index[199]:%Y-%m-%d}", ["round1d-tree-prices-screen"])):
            fitted, real_fit = [], trees.fit

            def keep(*args, **kwargs):
                fitted.append(real_fit(*args, **kwargs))
                return fitted[-1]

            with periods, fit_end, mock.patch.object(modelrun, "record") as record, \
                    mock.patch.object(trees, "fit", side_effect=keep) as fit, mock.patch.object(trees, "predict", wraps=trees.predict) as predict:
                lines = modelrun.round1d(self.folder / f"img{screen}", screen=screen)
            self.assertEqual(fit.call_args.args[2:4], (self.periods["development"][0], end))
            self.assertEqual(list(fit.call_args.args[1]), ["ret_1", "ret_5"])
            self.assertEqual(len(fitted), 1)
            self.assertIs(predict.call_args.args[2], fitted[0])          # the scores come from the model fitted to that span
            self.assertEqual([call.args[0] for call in record.call_args_list], names)
            self.assertIn("max_depth=3", record.call_args_list[0].kwargs["settings"])
            self.assertIn("boosted trees", record.call_args_list[0].kwargs["model"])
            self.assertIn("less Price model", record.call_args_list[-1].kwargs["note"])
            self.assertTrue(lines[1].startswith("Tree price model weights: max_depth=3"))

    def test_round1e_adds_each_idea_to_the_price_inputs_and_the_trees_get_the_day_s_level(self):
        from stockwatch import charts, linear, modeltable, trees
        closes, opens = self.table["closes"], self.table["opens"]
        self.table["more_inputs"] = modeltable.more_price_inputs(opens, closes, opens * 0)
        self.table["more_inputs"]["high_252"] = closes / closes.rolling(60, min_periods=60).max()      # a short world
        level = pd.DataFrame({company: np.linspace(0.1, 1.0, len(opens)) for company in opens.columns}, index=opens.index)
        periods, fit_end = self.screened()
        with periods, fit_end, self.fit as fit, self.record as record, mock.patch.object(modelrun, "load_stress", return_value=level), \
                mock.patch.object(trees, "fit", wraps=trees.fit) as tree_fit, mock.patch.object(trees, "predict", wraps=trees.predict) as tree_predict:
            modelrun.round1e(self.folder / "img", screen=True)
        self.assertEqual([list(call.args[1]) for call in fit.call_args_list],
                         [["ret_1", "ret_5"], ["ret_1", "ret_5", "night_1", "day_1", "night_21", "day_21"], ["ret_1", "ret_5", "high_252"]])
        self.assertEqual(list(tree_fit.call_args.args[1]), ["ret_1", "ret_5", "stress"])
        self.assertEqual((tree_fit.call_args.kwargs, tree_predict.call_args.kwargs), ({"level": ("stress",)}, {"level": ("stress",)}))
        self.assertEqual({call.args[3] for call in fit.call_args_list} | {tree_fit.call_args.args[3]}, {f"{self.index[199]:%Y-%m-%d}"})
        self.assertEqual([call.args[0] for call in record.call_args_list],
                         ["round1e-night-day-screen", "round1e-year-high-screen", "round1e-stress-trees-screen"])
        self.assertTrue(all("less Price model" in call.kwargs["note"] for call in record.call_args_list))
        charts._apart(["S&P 500 fund", "Equal weight", "Price model", "Night and day model", "Year-high model", "Stress tree model"])
        del linear

    def test_the_stress_level_is_one_column_of_the_vix_s_standing_for_every_company(self):
        from stockwatch import context, modeltable
        days = pd.bdate_range(self.index[0] - pd.Timedelta(days=500), self.index[-1])       # a year and more before the table
        vix = pd.Series(np.linspace(10, 40, len(days)), index=days, name="vix")
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(context, "RAW_DIR", Path(folder)), \
                mock.patch.object(context, "load_vix", return_value=vix) as load:
            with self.assertRaisesRegex(FileNotFoundError, "no saved VIX file"):
                modelrun.load_stress(self.table)
            (Path(folder) / "cboe").mkdir()
            for name in ("VIX_History_2026-12-19.csv", "VIX_History_2026-12-22.csv"):
                (Path(folder) / "cboe" / name).write_text("", encoding="utf-8")
            made = modelrun.load_stress(self.table)
            load.return_value = vix.loc[self.index[40]:]                    # too little history for the fitted days
            with self.assertRaisesRegex(ValueError, "missing on a day a model is fitted or scored on"):
                modelrun.load_stress(self.table)
            load.return_value = vix
        self.assertEqual(load.call_args.args[0].name, "VIX_History_2026-12-22.csv")        # the newest file
        self.assertTrue(made.index.equals(self.index) and list(made.columns) == self.companies)
        expected = modeltable.stress(self.index, vix)
        for company in (self.companies[0], self.companies[-1]):
            pd.testing.assert_series_equal(made[company], expected, check_names=False)

    def test_round1r_logs_the_price_model_alone_as_a_revision(self):
        self.table["overnight_zeroed"] = 143
        with self.fit as fit, self.record as record:
            modelrun.round1r(self.folder / "img")
        self.assertEqual(len(fit.call_args_list), 1)
        self.assertEqual([call.args[0] for call in record.call_args_list], ["round1r-prices-development", "round1r-prices-validation"])
        self.assertTrue(record.call_args_list[1].kwargs["settings"].startswith("revision of round1-prices: 143 overnight moves"))
        self.assertEqual(record.call_args_list[1].kwargs["note"], "")       # set beside nothing: it is the price model

    def test_round2a_takes_its_codes_from_development_alone(self):
        rng = np.random.default_rng(2)
        rows = [(f"f{k}", self.companies[rng.integers(30)], f"{self.index[rng.integers(1, 300)]:%Y-%m-%d} 07:00:00",
                 "2.02,9.01" if k % 3 else "8.01") for k in range(1800)]
        rows += [(f"late{k}", self.companies[k % 30], f"{self.index[300 + k % 100]:%Y-%m-%d} 07:00:00", "1.05") for k in range(900)]
        filings = make_filings(rows)
        with self.fit as fit, self.record as record, mock.patch.object(modelrun, "load_filings", return_value=(filings, self.coverage)):
            lines = modelrun.round2a(self.folder / "img")
        self.assertEqual(lines[0], "codes: ['2.02', '9.01', '8.01']")           # 1.05 is filed only after development
        self.assertEqual(list(fit.call_args_list[1].args[1]),
                         ["ret_1", "ret_5", "n_item2.02_5", "n_item2.02_21", "n_item9.01_5", "n_item9.01_21",
                          "n_item8.01_5", "n_item8.01_21"])
        self.assertEqual([call.args[0] for call in record.call_args_list],
                         ["round2a-filing-items-development", "round2a-filing-items-validation"])
        self.assertTrue(record.call_args_list[0].kwargs["settings"].startswith("codes 2.02,9.01,8.01; ret_1="))

    def run_round2b(self, frame=None):
        cuts = tuple(f"{self.index[i]:%Y-%m-%d}" for i in (99, 199, 299))
        from stockwatch import linear, releases
        loaded = (self.frame if frame is None else frame, self.coverage[self.coverage["company"] != "C05"])
        self.cuts, self.vocabulary = cuts, {"least": 0.05, "most": 0.9, "top": 100}
        with self.fit as fit, self.record as record, mock.patch.object(modelrun, "load_releases", return_value=loaded) as self.load, \
                mock.patch.object(modelrun, "CUTS", cuts), mock.patch.object(modelrun, "PENALTIES", (0.001, 1000.0)), \
                mock.patch.object(modelrun, "VOCABULARY", self.vocabulary), \
                mock.patch.object(releases, "read", wraps=releases.read) as self.read, \
                mock.patch.object(linear, "predict", wraps=linear.predict) as self.predict:
            lines = modelrun.round2b(self.folder / "img")
        return lines, fit, record

    def test_round2b_reads_the_releases_and_adds_their_scores_as_plain_inputs(self):
        lines, fit, record = self.run_round2b()
        self.assertTrue(lines[0].startswith("penalty 0.001: rank correlation of score and outcome +0."))
        found = {line.split(":")[0].split(" ")[1]: float(line.split("outcome ")[1].split(" ")[0]) for line in lines[:2]}
        chosen = max(found, key=found.get)
        # the cut at row 99 has fewer than 200 releases with an outcome, so scoring starts at the next
        self.assertIn(f"scoring starts after {self.index[199]:%Y-%m-%d}, penalty {chosen}", lines[2])
        inputs = fit.call_args_list[1].args[1]
        self.assertEqual(list(inputs), ["ret_1", "ret_5", "text_earn_5", "text_earn_21", "text_earn_63"])
        self.assertEqual(fit.call_args_list[1].kwargs["plain"], ("text_earn_5", "text_earn_21", "text_earn_63"))
        self.assertTrue(inputs["text_earn_5"].iloc[:204].isna().all().all())
        self.assertGreater((inputs["text_earn_5"].iloc[204:] != 0).sum().sum(), 500)
        self.assertEqual([call.args[0] for call in record.call_args_list],
                         ["round2b-release-words-development", "round2b-release-words-validation"])
        self.assertIn(f"penalty {chosen}; vocabulary", record.call_args_list[0].kwargs["settings"])
        # the scores that become inputs come from every cut, the chosen penalty and the fixed vocabulary
        self.assertEqual([call.kwargs for call in self.read.call_args_list], [self.vocabulary] * 3)
        self.load.assert_called_once_with(self.index[-1])                    # the text must reach the table's last day
        last = self.read.call_args_list[-1]
        self.assertEqual((last.args[2], str(last.args[3]), last.kwargs), (self.cuts, chosen, self.vocabulary))
        self.assertEqual(self.predict.call_args_list[1].kwargs["plain"], ("text_earn_5", "text_earn_21", "text_earn_63"))
        self.assertTrue(inputs["text_earn_21"]["C05"].isna().all())            # nobody looked for its filings
        # in this world the words say what follows, so the text model must rank far better than prices alone
        note = record.call_args_list[1].kwargs["note"]
        self.assertGreater(float(note.split("daily rank correlation: ")[1].split(" ")[0]), 0.05)

    def test_round2b_uses_no_cut_after_development_and_needs_one_at_its_end(self):
        from stockwatch import releases
        cuts = tuple(f"{self.index[i]:%Y-%m-%d}" for i in (99, 199, 299, 400))
        with self.record, mock.patch.object(modelrun, "CUTS", cuts), mock.patch.object(modelrun, "PENALTIES", (0.001,)), \
                mock.patch.object(modelrun, "VOCABULARY", {"least": 0.05, "most": 0.9, "top": 100}), \
                mock.patch.object(modelrun, "load_releases", return_value=(self.frame, self.coverage)), \
                mock.patch.object(releases, "read", wraps=releases.read) as read:
            modelrun.round2b(self.folder / "img")
        self.assertEqual([call.args[2] for call in read.call_args_list], [cuts[:2], cuts[:3]])       # row 400 is never a cut
        with self.record as record, mock.patch.object(modelrun, "CUTS", cuts[:2] + cuts[3:]), \
                mock.patch.object(modelrun, "load_releases", return_value=(self.frame, self.coverage)), \
                self.assertRaisesRegex(ValueError, "the last cut must be"):
            modelrun.round2b(self.folder / "img2")
        record.assert_not_called()

    def screened(self, last=199):
        """The screen's days in this world: fitted to row ``last``, scored on the rows after it up to 299."""
        return (mock.patch.dict(modelrun.PERIODS, {"screen": (f"{self.index[last + 1]:%Y-%m-%d}", f"{self.index[299]:%Y-%m-%d}")}),
                mock.patch.object(modelrun, "SCREEN_FIT_END", f"{self.index[last]:%Y-%m-%d}"))

    def test_the_screen_fits_to_its_own_end_and_scores_the_rest_of_development_only(self):
        rng = np.random.default_rng(2)
        rows = [(f"f{k}", self.companies[rng.integers(30)], f"{self.index[rng.integers(1, 200)]:%Y-%m-%d} 07:00:00",
                 "2.02,9.01" if k % 3 else "8.01") for k in range(1800)]
        rows += [(f"late{k}", self.companies[k % 30], f"{self.index[200 + k % 100]:%Y-%m-%d} 07:00:00", "1.05") for k in range(900)]
        groups = pd.Series({company: f"g{number % 3}" for number, company in enumerate(self.companies)})
        periods, fit_end = self.screened()
        with periods, fit_end, self.fit as fit, mock.patch.object(holdout, "log_run") as log, \
                mock.patch.object(modelrun, "evaluate", wraps=modelrun.evaluate) as evaluate, \
                mock.patch.object(modelrun, "load_groups", return_value=groups), \
                mock.patch.object(modelrun, "load_filings", return_value=(make_filings(rows), self.coverage)):
            lines = modelrun.screen(self.folder / "img")
        self.assertEqual(lines[0], "codes: ['2.02', '9.01', '8.01']")           # 1.05 is filed only after the screen's fit
        self.assertEqual({call.args[2:4] for call in fit.call_args_list}, {(self.periods["development"][0], f"{self.index[199]:%Y-%m-%d}")})
        self.assertEqual([list(call.args[1])[-1] for call in fit.call_args_list],
                         ["ret_5", "n_earn_21", "react_earn_63", "ret_5", "n_item8.01_21"])
        self.assertEqual(["groups" in call.kwargs for call in fit.call_args_list], [False, False, False, True, False])
        self.assertEqual({call.args[2] for call in evaluate.call_args_list}, {"screen"})        # validation is not touched
        logged = [call.args[0] for call in log.call_args_list]
        self.assertEqual([row["run"] for row in logged],
                         ["round1-prices-screen", "round1b-filing-counts-screen", "round1b-earnings-move-screen",
                          "round1c-industry-prices-screen", "round2a-filing-items-screen"])
        self.assertEqual({row["period"] for row in logged}, {"development"})
        self.assertTrue(all(row["note"].startswith(f"screen: fitted to {self.index[199]:%Y-%m-%d}, scored ") for row in logged))
        self.assertNotIn("less Price model", logged[0]["note"])
        self.assertFalse(any("not a prediction" in row["note"] for row in logged))      # a screen run is a prediction
        self.assertTrue(all(f"fitted to {self.index[199]:%Y-%m-%d}" in row["model"] for row in logged))
        self.assertIn(f"by {self.index[199]:%Y-%m-%d}", logged[4]["reader"])
        self.assertIn("less Price model, daily rank correlation", logged[1]["note"])
        self.assertEqual(logged[0]["days"], "100")
        self.assertEqual(sorted(path.name for path in (self.folder / "img").iterdir()),
                         ["round1_screen_screen_curves.png", "round1_screen_screen_luck.png"])

    def test_a_screen_already_in_the_log_is_refused_and_one_outside_development_too(self):
        periods, fit_end = self.screened()
        models = {"Price model": {"inputs": self.table["inputs"], "run": "old", "said": "prices", "reader": "none", "model": "m"}}
        holdout.RUNS_PATH.write_text("run\nold-screen\n", encoding="utf-8")
        with periods, fit_end, self.record as record, self.assertRaisesRegex(ValueError, "already in the run log"):
            modelrun._fit_round(self.table, models, "roundx", self.folder / "img", screen=True)
        self.assertFalse((self.folder / "img").exists())
        holdout.RUNS_PATH.write_text("run\n", encoding="utf-8")
        day = lambda row: f"{self.index[row]:%Y-%m-%d}"
        for fit_to, scored in ((250, (200, 299)), (199, (200, 350)), (199, (150, 299)), (60, (200, 299))):
            with mock.patch.dict(modelrun.PERIODS, {"screen": (day(scored[0]), day(scored[1]))}), \
                    mock.patch.object(modelrun, "SCREEN_FIT_END", day(fit_to)), \
                    self.assertRaisesRegex(ValueError, "inside development, in that order"):
                modelrun._fit_round(self.table, models, "roundx", self.folder / "img", screen=True)
        record.assert_not_called()

    def test_round2b_s_screen_stops_everything_at_the_screen_s_fit(self):
        from stockwatch import releases
        # scoring starts after row 199 here, and the 63-day input needs that long again before the fit ends
        cuts = tuple(f"{self.index[i]:%Y-%m-%d}" for i in (99, 199, 279, 299))
        periods, fit_end = self.screened(279)
        with periods, fit_end, self.fit as fit, self.record as record, mock.patch.object(modelrun, "CUTS", cuts), \
                mock.patch.object(modelrun, "PENALTIES", (0.001,)), mock.patch.object(modelrun, "VOCABULARY", {"least": 0.05, "most": 0.9, "top": 100}), \
                mock.patch.object(modelrun, "load_releases", return_value=(self.frame, self.coverage)) as load, \
                mock.patch.object(releases, "read", wraps=releases.read) as read, \
                mock.patch.object(releases, "outcomes", wraps=releases.outcomes) as outcomes, \
                mock.patch.object(modelrun, "evaluate", wraps=modelrun.evaluate) as evaluate:
            modelrun.round2b(self.folder / "img", screen=True)
        load.assert_called_once_with(self.periods["development"][1])        # no text after development is asked for
        self.assertEqual([call.args[2] for call in read.call_args_list], [cuts[:2], cuts[:3]])
        self.assertLessEqual(max(pd.Timestamp(call.args[2]) for call in outcomes.call_args_list), self.index[279])
        self.assertEqual({call.args[3] for call in fit.call_args_list}, {f"{self.index[279]:%Y-%m-%d}"})
        self.assertEqual({call.args[2] for call in evaluate.call_args_list}, {"screen"})
        self.assertEqual([call.args[0] for call in record.call_args_list], ["round2b-release-words-screen"])
        self.assertIn(f"fitted to {self.index[279]:%Y-%m-%d}", record.call_args_list[0].kwargs["model"])

    def test_a_penalty_that_tells_no_release_apart_is_refused(self):
        from stockwatch import releases
        decided = releases.decided(self.table, self.frame)
        cuts = tuple(self.index[i] for i in (99, 199, 299))
        with mock.patch.object(releases, "read", return_value=(pd.Series(0.0, index=decided.index), cuts[0])), \
                self.assertRaisesRegex(ValueError, "the same score"):
            modelrun.choose_penalty(self.table, decided, cuts, (0.001,))

    def test_the_penalty_is_chosen_without_anything_after_development(self):
        from stockwatch import releases
        decided = releases.decided(self.table, self.frame)
        cuts = tuple(self.index[i] for i in (99, 199, 299))
        choice = {"least": 0.05, "most": 0.9, "top": 100}
        best, lines = modelrun.choose_penalty(self.table, decided, cuts, (1000.0, 0.001), **choice)
        found = [float(line.split("outcome ")[1].split(" ")[0]) for line in lines]
        self.assertEqual(best, (1000.0, 0.001)[int(np.argmax(found))])
        self.assertGreater(max(found), 0.5)                                 # in this world the words do say what follows
        with mock.patch.object(releases, "read", wraps=releases.read) as read:
            modelrun.choose_penalty(self.table, decided, cuts, (0.001, 7.0), **choice)
        self.assertEqual(read.call_args.args[2], cuts[:-1])                 # no reader is fitted at the last cut
        self.assertEqual([call.args[3] for call in read.call_args_list], [0.001, 7.0])     # each penalty is tried itself
        self.assertEqual([call.kwargs for call in read.call_args_list], [choice, choice])
        table = dict(self.table, opens=self.table["opens"].copy(), closes=self.table["closes"].copy())
        table["opens"].iloc[300:] *= np.linspace(1, 5, 30)
        table["closes"].iloc[300:] *= 2
        later = decided.copy()
        after = (later["day"] > self.index[299]).to_numpy()
        later.loc[after, "words"] = [{"impairment": 9}] * int(after.sum())
        self.assertEqual(modelrun.choose_penalty(table, later, cuts, (1000.0, 0.001), **choice), (best, lines))
        with self.assertRaisesRegex(ValueError, "no release has both"):
            modelrun.choose_penalty(self.table, decided, (self.index[2], self.index[5]), (0.001,), **choice)


class LoadersTest(unittest.TestCase):
    def setUp(self):
        from stockwatch import sp500
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        day = "2024-03-05 07:00:00"
        self.filings = make_filings([("a1", "C00", day, "2.02,9.01"), ("a1", "C01", day, "2.02,9.01"),      # two share classes
                                     ("a2", "C02", day, "8.01"), ("a3", "C03", day, "2.02"), ("a4", "C04", day, "2.02")])
        self.filings.loc[3, "form"] = "8-K/A"
        coverage = pd.DataFrame({"company": ["C00"], "from": [pd.Timestamp("2016-01-04")], "to": [pd.Timestamp("2026-12-18")]})
        for patch in (mock.patch.object(sp500, "MODEL_DIR", self.folder),
                      mock.patch.object(modelrun, "load_filings", return_value=(self.filings, coverage))):
            patch.start()
            self.addCleanup(patch.stop)

    def write(self, text_rows, state_rows, download_rows=None):
        pd.DataFrame(text_rows, columns=["accession", "document", "type", "chars", "text"]).to_parquet(
            self.folder / f"earnings_text_{modelrun.D}.parquet", index=False)
        pd.DataFrame(state_rows, columns=["accession", "status"]).to_csv(self.folder / f"q4_status_{modelrun.D}.csv", index=False)
        done = self.folder / f"q4_downloads_{modelrun.D}.csv"
        done.unlink(missing_ok=True)
        if download_rows is not None:
            pd.DataFrame(download_rows, columns=["accession", "document", "type", "seq", "size_listed", "status"]).to_csv(done, index=False)

    def test_each_earnings_8k_with_text_is_a_row_per_company_and_others_are_left_out(self):
        self.write([("a1", "d.htm", "EX-99.1", 5, "words"), ("a2", "d.htm", "EX-99.1", 5, "not earnings"),
                    ("a3", "d.htm", "EX-99.1", 5, "an amendment")],
                   [("a1", "saved"), ("a2", "saved"), ("a3", "saved"), ("a4", "no_exhibit")])
        frame, coverage = modelrun.load_releases("2024-03-05")
        self.assertEqual(list(frame.columns), ["company", "accession", "accepted_utc", "text"])
        self.assertEqual(frame[["company", "accession", "text"]].values.tolist(), [["C00", "a1", "words"], ["C01", "a1", "words"]])
        self.assertEqual(list(coverage["company"]), ["C00"])

    def test_a_release_with_neither_text_nor_a_reason_stops_the_load(self):
        text = [("a1", "d.htm", "EX-99.1", 5, "words")]
        for state in ([("a1", "saved"), ("a4", "pending")], [("a1", "saved")], [("a1", "saved"), ("a4", "saved")]):
            self.write(text, state)
            with self.assertRaisesRegex(ValueError, "1 earnings releases up to 2024-03-05 have neither text nor a recorded reason"):
                modelrun.load_releases("2024-03-05")
        # a page the SEC no longer has is known only to the finished download's list
        self.write(text, [("a1", "saved"), ("a4", "pending")], [("a4", "", "", "", "", "missing")])
        self.assertEqual(len(modelrun.load_releases("2024-03-05")[0]), 2)
        self.write(text, [("a1", "saved"), ("a4", "pending")], [("a4", "d.htm", "EX-99.1", 2, 10, "saved")])
        with self.assertRaisesRegex(ValueError, "1 earnings releases"):
            modelrun.load_releases("2024-03-05")

    def test_only_releases_up_to_the_day_asked_for_are_needed_and_returned(self):
        self.filings.loc[len(self.filings)] = self.filings.loc[4].to_dict() | {
            "accession": "a5", "accepted_utc": pd.Timestamp("2024-03-07 12:00:00", tz="UTC")}
        self.filings.loc[len(self.filings)] = self.filings.loc[4].to_dict() | {
            "accession": "a6", "accepted_utc": pd.Timestamp("2024-03-06 04:30:00", tz="UTC")}     # still the 5th in New York
        text = [("a1", "d.htm", "EX-99.1", 5, "words"), ("a4", "d.htm", "EX-99.1", 5, "more"), ("a6", "d.htm", "EX-99.1", 5, "late")]
        self.write(text, [("a1", "saved"), ("a4", "saved"), ("a6", "saved"), ("a5", "pending")])
        frame, _ = modelrun.load_releases("2024-03-05")                     # a5, not downloaded yet, is after the day
        self.assertEqual(sorted(frame["accession"]), ["a1", "a1", "a4", "a6"])
        with self.assertRaisesRegex(ValueError, "up to 2024-03-07"):
            modelrun.load_releases("2024-03-07")
        self.write(text + [("a5", "d.htm", "EX-99.1", 5, "after")], [("a1", "saved"), ("a4", "saved"), ("a6", "saved"), ("a5", "saved")])
        self.assertNotIn("a5", set(modelrun.load_releases("2024-03-06")[0]["accession"]))
        self.assertIn("a5", set(modelrun.load_releases("2024-03-07")[0]["accession"]))

    def test_the_table_takes_the_membership_and_the_company_table_of_the_day_asked_for(self):
        import sys
        import types
        from stockwatch import model_prices, modeltable, sp500
        prices = pd.DataFrame({"company": ["SPY"], "date": [pd.Timestamp("2026-12-22")]})
        collector = types.SimpleNamespace(companies=mock.Mock(return_value="carried"))
        for day, table in (("2026-12-22", "carried"), (modelrun.D, "tracked"), ("2025-01-17", "tracked")):
            with mock.patch.object(modeltable, "load_prices", return_value=prices), \
                    mock.patch.dict(sys.modules, {"stockwatch.collect": collector}), \
                    mock.patch("stockwatch.collect", collector, create=True), \
                    mock.patch.object(model_prices, "load_companies", return_value="tracked"), \
                    mock.patch.object(model_prices, "company_days", side_effect=RuntimeError("far enough")) as days, \
                    mock.patch.object(sp500, "membership", return_value="members") as membership, \
                    self.assertRaises(RuntimeError):
                modelrun.load_table("look", "run", day)
            membership.assert_called_once_with(day)
            self.assertEqual(days.call_args.args[:2], (table, "members"))
        collector.companies.assert_called_once_with("2026-12-22")

    def test_the_table_reads_a_day_s_price_file_plain_or_compressed(self):
        from stockwatch import modeltable
        (self.folder / "prices_daily_2026-12-21.csv.gz").write_bytes(b"")
        (self.folder / "prices_daily_2026-12-22.csv").write_bytes(b"")
        (self.folder / "prices_daily_2026-12-22.csv.gz").write_bytes(b"")
        stop = RuntimeError("read")
        with mock.patch.object(modeltable, "load_prices", side_effect=stop) as load:
            for day, name in (("2026-12-21", "prices_daily_2026-12-21.csv.gz"), ("2026-12-22", "prices_daily_2026-12-22.csv")):
                with self.assertRaises(RuntimeError):
                    modelrun.load_table(day=day)
                self.assertEqual(load.call_args.args[0], self.folder / name)

    def test_the_real_screen_sits_inside_development_after_its_fit(self):
        start, end = (pd.Timestamp(day) for day in modelrun.PERIODS["development"])
        first, last = (pd.Timestamp(day) for day in modelrun.PERIODS[modelrun.SCREEN])
        self.assertTrue(start < pd.Timestamp(modelrun.SCREEN_FIT_END) < first < last == end)
        self.assertEqual((modelrun.SCREEN_FIT_END, modelrun.PERIODS[modelrun.SCREEN]), ("2020-12-31", ("2021-01-04", "2022-12-30")))
        self.assertIn(modelrun.SCREEN_FIT_END, modelrun.CUTS)                # round2b's screen needs a cut on that day

    def test_the_command_line_passes_the_screen_on(self):
        with mock.patch.dict(modelrun.ROUNDS, {"round2b": mock.Mock(return_value=["full"])}), \
                mock.patch.dict(modelrun.SCREENED, {"round2b": mock.Mock(return_value=["screened"])}):
            self.assertEqual(modelrun.main(["round2b"]), ["full"])
            modelrun.ROUNDS["round2b"].assert_called_once_with("docs/standups/img")
            self.assertEqual(modelrun.main(["round2b", "screen"]), ["screened"])
            modelrun.SCREENED["round2b"].assert_called_once_with("docs/standups/img", screen=True)
            for words in ([], ["nothing"], ["round1", "screen"], ["round2b", "screen", "x"], ["round2b", "validation"]):
                with self.assertRaises(SystemExit):
                    modelrun.main(words)

    def test_the_real_cuts_end_with_development(self):
        self.assertEqual(modelrun.CUTS[-1], modelrun.PERIODS["development"][1])
        self.assertEqual(list(modelrun.CUTS), sorted(modelrun.CUTS))

    def test_every_company_has_an_industry_group(self):
        from stockwatch import model_prices
        groups = modelrun.load_groups()
        self.assertTrue(groups.index.is_unique)
        self.assertEqual(set(groups.index), set(model_prices.load_companies()["company"]))
        self.assertFalse((groups == "").any())


if __name__ == "__main__":
    unittest.main()

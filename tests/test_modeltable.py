import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from stockwatch import corporate_actions, modeltable

COMPANIES = ["AAA", "BBB", "CCC", "DDD"]


def make_prices(days=300, start="2020-01-01", seed=1) -> pd.DataFrame:
    """Four companies and SPY on business days, as Q2's long file."""
    rng = np.random.default_rng(seed)
    index = pd.bdate_range(start, periods=days)
    rows = []
    for company in COMPANIES + ["SPY"]:
        close = 50 * np.exp(rng.normal(0, 0.02, days).cumsum())
        open_ = close * np.exp(rng.normal(0, 0.005, days))
        volume = rng.integers(1_000, 9_000, days)
        rows += [(day, company, company, o, c, v) for day, o, c, v in zip(index, open_, close, volume)]
    return pd.DataFrame(rows, columns=modeltable.PRICE_COLUMNS)


def actions(*rows) -> pd.DataFrame:
    """Rows as corporate_actions.load_actions gives them."""
    return pd.DataFrame([(company, company, pd.Timestamp(day), kind, "test", "yes", "") for company, day, kind in rows],
                        columns=corporate_actions.ACTION_COLUMNS).astype({"date": "datetime64[ns]"})


def no_actions() -> pd.DataFrame:
    return actions()


def all_days(prices, companies=COMPANIES) -> pd.DataFrame:
    days = sorted(prices["date"].unique())
    return pd.DataFrame([(day, company) for day in days for company in companies], columns=["date", "company"])


def build(prices, acts=None, days=None, **more):
    return modeltable.build(prices, all_days(prices) if days is None else days,
                            no_actions() if acts is None else acts, **more)


class LoadTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "prices.csv"

    def write(self, prices):
        prices.to_csv(self.path, index=False, lineterminator="\n")

    def test_reads_back_what_q2_writes_and_keeps_a_ticker_spelled_na(self):
        prices = make_prices(5)
        prices.loc[prices["company"] == "AAA", ["company", "ticker"]] = "NA"
        self.write(prices)
        loaded = modeltable.load_prices(self.path)
        self.assertEqual(len(loaded), 25)
        self.assertEqual((loaded["company"] == "NA").sum(), 5)
        self.assertEqual(str(loaded["date"].dtype)[:10], "datetime64")

    def test_refuses_bad_bars(self):
        good = make_prices(5)
        for change, message in ((lambda p: p.drop(columns="volume"), "must have the columns"),
                                (lambda p: p.assign(volume=p["volume"].where(p.index != 3, -1)), "negative volume"),
                                (lambda p: p.assign(adj_open=p["adj_open"].where(p.index != 3, 0.0)), "price of zero"),
                                (lambda p: p.assign(adj_close=p["adj_close"].where(p.index != 3)), "no open, close or volume"),
                                (lambda p: pd.concat([p, p.iloc[[2]]]), "two bars on one day")):
            self.write(change(good))
            with self.assertRaisesRegex(ValueError, message):
                modeltable.load_prices(self.path)

    def test_the_terminal_table_must_be_whole(self):
        table = Path(self.path.parent) / "table.csv"
        header = "company,last_bar,value,reason,source\n"
        table.write_text(header + "AAA,2020-03-02,0,failed,a filing\nBBB,2021-05-04,1.5,deal,a filing\n", encoding="utf-8")
        loaded = modeltable.load_terminal(table)
        self.assertEqual(loaded["value"].to_dict(), {"AAA": 0.0, "BBB": 1.5})
        self.assertEqual(loaded.loc["AAA", "last_bar"], pd.Timestamp("2020-03-02"))
        for body, message in (("AAA,2020-03-02,0,,a filing\n", "nothing left empty"), ("AAA,2020-03-02,0,failed,\n", "nothing left empty"),
                              ("AAA,2020-03-02,,failed,x\n", "nothing left empty"), ("AAA,2020-03-02,-1,failed,a filing\n", "negative"),
                              ("AAA,2020-03-02,0,failed,x\nAAA,2020-03-02,1,deal,y\n", "one row per company")):
            table.write_text(header + body, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, message):
                modeltable.load_terminal(table)

    def test_the_tracked_terminal_table_loads(self):
        values = modeltable.load_terminal()
        self.assertEqual(values.loc["SIVB", "value"], 0.0)
        self.assertEqual(values.loc["SIVB", "last_bar"], pd.Timestamp("2023-03-09"))
        self.assertEqual(values.loc["FRC", "value"], 0.0)


class FramesTest(unittest.TestCase):
    def test_one_row_per_market_day_and_nothing_filled_forward(self):
        prices = make_prices(30)
        gap = (prices["company"] == "BBB") & prices["date"].isin(prices["date"].unique()[10:13])
        weekend = prices[prices["company"] == "CCC"].iloc[[0]].assign(date=pd.Timestamp("2020-01-04"))
        frames = modeltable.wide(pd.concat([prices[~gap], weekend]))
        self.assertEqual(len(frames["opens"]), 30)                    # the Saturday bar is not a trading day
        self.assertTrue(frames["closes"]["BBB"].iloc[10:13].isna().all())
        self.assertEqual(frames["closes"]["BBB"].notna().sum(), 27)
        self.assertEqual(list(frames["opens"].columns), ["AAA", "BBB", "CCC", "DDD", "SPY"])
        with self.assertRaisesRegex(ValueError, "no bar of SPY"):
            modeltable.wide(prices[prices["company"] != "SPY"])

    def test_a_company_is_a_member_only_on_its_member_days(self):
        prices = make_prices(30)
        index = sorted(prices["date"].unique())
        days = pd.DataFrame([(day, "AAA") for day in index[:10]] + [(day, "BBB") for day in index]
                            + [(index[0], "GONE")], columns=["date", "company"])
        table = build(prices, days=days)
        self.assertEqual(table["members"]["AAA"].sum(), 10)
        self.assertTrue(table["members"]["AAA"].iloc[:10].all())
        self.assertTrue(table["members"]["BBB"].all())
        self.assertFalse(table["members"]["CCC"].any())
        self.assertTrue(all(dtype == bool for dtype in table["members"].dtypes))
        self.assertNotIn("SPY", table["opens"].columns)
        self.assertEqual(list(table["market"].columns), ["SPY"])
        self.assertTrue(table["inputs"]["ret_1"]["AAA"].iloc[15:].notna().all())     # inputs exist off member days
        self.assertTrue(modeltable.reversal(table)["AAA"].iloc[10:].isna().all())    # but are never scored there

    def test_a_series_negative_on_every_bar_has_its_sign_turned_and_a_mixed_one_is_refused(self):
        prices = make_prices(300)
        flipped = prices.copy()
        flipped.loc[flipped["company"] == "BBB", ["adj_open", "adj_close"]] *= -1
        plain, table = build(prices), build(flipped)
        self.assertEqual((plain["sign_turned"], table["sign_turned"]), ([], ["BBB"]))
        pd.testing.assert_frame_equal(table["opens"], plain["opens"])
        for name in plain["inputs"]:
            pd.testing.assert_frame_equal(table["inputs"][name], plain["inputs"][name])
        self.assertEqual(table["members"]["BBB"].sum(), 300)          # still in the universe on every day
        early = build(flipped[flipped["date"] <= sorted(flipped["date"].unique())[50]])
        self.assertEqual(early["sign_turned"], ["BBB"])               # the same answer on any cut of the days
        mixed = prices.copy()
        mixed.loc[(mixed["company"] == "DDD") & (mixed["date"] == sorted(mixed["date"].unique())[200]), "adj_close"] *= -1
        with self.assertRaisesRegex(ValueError, "negative on some bars"):
            build(mixed)

    def test_a_series_negative_only_before_a_listed_spin_off_is_turned_and_any_other_mix_is_refused(self):
        prices = make_prices(300)
        index = sorted(prices["date"].unique())
        before = (prices["company"] == "BBB") & (prices["date"] < index[200])
        wrong = prices.copy()
        wrong.loc[before, ["adj_open", "adj_close"]] *= -0.37          # the adjustment went wrong at the action of day 200
        spin = actions(("BBB", index[200], "spin_off"))
        plain, table = build(prices, spin), build(wrong, spin)
        self.assertEqual((plain["sign_turned"], table["sign_turned"]), ([], ["BBB"]))
        for name in ("opens", "closes"):
            pd.testing.assert_frame_equal(table[name], plain[name])
        for name in plain["inputs"]:
            pd.testing.assert_frame_equal(table["inputs"][name], plain["inputs"][name])
        # cut before the action the series is negative throughout: the same inputs for the same days
        early = build(wrong[wrong["date"] < index[200]], spin)
        self.assertEqual(early["sign_turned"], ["BBB"])
        for name in plain["inputs"]:
            pd.testing.assert_frame_equal(early["inputs"][name], table["inputs"][name].iloc[:200])
        # with a gap before the action and a late start the rule is the same
        holes = wrong[~((wrong["company"] == "BBB") & (wrong["date"].isin(index[:30] + index[195:200])))]
        clean = prices[~((prices["company"] == "BBB") & (prices["date"].isin(index[:30] + index[195:200])))]
        gapped, expected = build(holes, spin), build(clean, spin)
        self.assertEqual(gapped["sign_turned"], ["BBB"])
        pd.testing.assert_frame_equal(gapped["closes"], expected["closes"])
        pd.testing.assert_frame_equal(gapped["inputs"]["ret_5"], expected["inputs"]["ret_5"])
        other_way = wrong.copy()                                        # one bar with a positive open and a negative close
        other_way.loc[(other_way["company"] == "BBB") & (other_way["date"] == index[100]), "adj_open"] *= -1
        with self.assertRaisesRegex(ValueError, "BBB is negative on some bars and not on others"):
            build(other_way, spin)
        after = wrong.copy()                                            # negative after the day, not before it
        after.loc[(after["company"] == "BBB"), ["adj_open", "adj_close"]] *= -1
        one_bar = wrong.copy()                                          # one bar with a negative open and a positive close
        one_bar.loc[(one_bar["company"] == "BBB") & (one_bar["date"] == index[100]), "adj_close"] *= -1
        late = wrong.copy()                                             # a negative bar after the action as well
        late.loc[(late["company"] == "BBB") & (late["date"] == index[250]), ["adj_open", "adj_close"]] *= -1
        for frame, acts in ((wrong, None), (wrong, actions(("BBB", index[201], "spin_off"))),
                            (wrong, actions(("BBB", index[200], "new_series"))), (wrong, actions(("AAA", index[200], "spin_off"))),
                            (after, spin), (one_bar, spin), (late, spin)):
            with self.assertRaisesRegex(ValueError, "BBB is negative on some bars and not on others"):
                build(frame, acts, all_days(frame, ["AAA", "CCC", "DDD"]) if acts is not None and acts["kind"].eq("new_series").any() else None)

    def test_a_constant_taken_off_is_not_a_wrong_sign_and_is_refused(self):
        # a stock that moves with the market; taking a constant off its prices and turning the sign makes it move against it
        prices = make_prices(300)
        market = prices.loc[prices["company"] == "SPY"].set_index("date")
        rng = np.random.default_rng(2)
        own = prices["company"] == "BBB"
        for column in ("adj_open", "adj_close"):
            prices.loc[own, column] = (market[column] * 0.5 * np.exp(rng.normal(0, 0.002, len(market)))).to_numpy()
        factor, constant = prices.copy(), prices.copy()
        factor.loc[own, ["adj_open", "adj_close"]] *= -0.4
        constant.loc[own, ["adj_open", "adj_close"]] -= 2.0 * prices.loc[own, "adj_close"].max()
        self.assertEqual(build(factor)["sign_turned"], ["BBB"])
        with self.assertRaisesRegex(ValueError, "BBB's turned prices move against the market"):
            build(constant)
        short = constant[constant["date"] <= sorted(constant["date"].unique())[modeltable.TURN_DAYS - 2]]
        self.assertEqual(build(short)["sign_turned"], ["BBB"])           # too few days to judge: let through, as before

    def test_prices_from_the_holdout_on_are_cut_before_anything_is_worked_out(self):
        prices = make_prices(40, start="2025-01-01")
        table = build(prices)
        frames = [table[name] for name in ("opens", "closes", "volume", "market", "members")] + list(table["inputs"].values())
        self.assertEqual(len(frames), 11)
        for frame in frames:                                          # every frame a model can reach
            self.assertEqual(frame.index.max(), pd.Timestamp("2025-01-20"))
            self.assertEqual(len(frame), 14)
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(PermissionError):
                build(prices, look="first", run="r1", looks_path=Path(folder) / "looks.csv")


class InputsTest(unittest.TestCase):
    def test_inputs_match_hand_calculations(self):
        prices = make_prices(300)
        table = build(prices)
        closes = prices[prices["company"] == "CCC"].set_index("date")["adj_close"]
        volume = prices[prices["company"] == "CCC"].set_index("date")["volume"]
        at = 280
        inputs = table["inputs"]
        self.assertAlmostEqual(inputs["ret_1"]["CCC"].iloc[at], closes.iloc[at] / closes.iloc[at - 1] - 1)
        self.assertAlmostEqual(inputs["ret_5"]["CCC"].iloc[at], closes.iloc[at] / closes.iloc[at - 5] - 1)
        self.assertAlmostEqual(inputs["ret_21"]["CCC"].iloc[at], closes.iloc[at] / closes.iloc[at - 21] - 1)
        self.assertAlmostEqual(inputs["mom_12_1"]["CCC"].iloc[at], closes.iloc[at - 21] / closes.iloc[at - 252] - 1)
        daily = closes.pct_change()
        self.assertAlmostEqual(inputs["vol_21"]["CCC"].iloc[at], daily.iloc[at - 20:at + 1].std())
        self.assertAlmostEqual(inputs["volume_21"]["CCC"].iloc[at], volume.iloc[at] / volume.iloc[at - 21:at].mean())
        self.assertTrue(inputs["mom_12_1"]["CCC"].iloc[:252].isna().all())
        self.assertTrue(inputs["vol_21"]["CCC"].iloc[:21].isna().all())
        self.assertAlmostEqual(modeltable.reversal(table)["CCC"].iloc[at], -inputs["ret_5"]["CCC"].iloc[at])
        self.assertAlmostEqual(modeltable.momentum(table)["CCC"].iloc[at], inputs["mom_12_1"]["CCC"].iloc[at])
        index = sorted(prices["date"].unique())
        early = build(prices, days=pd.DataFrame([(day, "CCC") for day in index[:270]], columns=["date", "company"]))
        self.assertFalse(np.isnan(modeltable.momentum(early)["CCC"].iloc[269]))
        self.assertTrue(modeltable.momentum(early)["CCC"].iloc[270:].isna().all())   # not a member: not scored
        self.assertTrue(modeltable.momentum(early)["AAA"].isna().all())

    def test_the_further_price_inputs_match_hand_calculations(self):
        prices = make_prices(320)
        index = sorted(prices["date"].unique())
        table = build(prices, actions(("BBB", index[300], "new_series")), all_days(prices, ["AAA", "CCC", "DDD"]))
        more, opens, closes = table["more_inputs"], table["opens"], table["closes"]
        self.assertEqual(sorted(more), ["day_1", "day_21", "high_252", "night_1", "night_21"])
        at = 280
        night = np.log(opens["CCC"] / closes["CCC"].shift(1))
        day = np.log(closes["CCC"] / opens["CCC"])
        self.assertAlmostEqual(more["night_1"]["CCC"].iloc[at], np.log(opens["CCC"].iloc[at] / closes["CCC"].iloc[at - 1]))
        self.assertAlmostEqual(more["day_1"]["CCC"].iloc[at], np.log(closes["CCC"].iloc[at] / opens["CCC"].iloc[at]))
        self.assertAlmostEqual(more["night_1"]["CCC"].iloc[at] + more["day_1"]["CCC"].iloc[at], np.log(closes["CCC"].iloc[at] / closes["CCC"].iloc[at - 1]))
        self.assertAlmostEqual(more["night_21"]["CCC"].iloc[at], night.iloc[at - 20:at + 1].sum())
        self.assertAlmostEqual(more["day_21"]["CCC"].iloc[at], day.iloc[at - 20:at + 1].sum())
        self.assertAlmostEqual(more["high_252"]["CCC"].iloc[at], closes["CCC"].iloc[at] / closes["CCC"].iloc[at - 251:at + 1].max())
        self.assertLessEqual(more["high_252"].max().max(), 1.0)
        # not enough history, and nothing across a new share series
        self.assertTrue(np.isnan(more["night_1"]["CCC"].iloc[0]) and not np.isnan(more["day_1"]["CCC"].iloc[0]))
        self.assertEqual(more["night_21"]["CCC"].first_valid_index(), index[21])
        self.assertEqual(more["day_21"]["CCC"].first_valid_index(), index[20])
        self.assertEqual(more["high_252"]["CCC"].first_valid_index(), index[251])
        self.assertTrue(np.isnan(more["night_1"]["BBB"].iloc[300]) and not np.isnan(more["day_1"]["BBB"].iloc[300]))
        self.assertTrue(more["night_21"]["BBB"].iloc[300:321].isna().all() and more["day_21"]["BBB"].iloc[300:320].isna().all())
        self.assertFalse(np.isnan(more["day_21"]["BBB"].iloc[299]))
        self.assertTrue(more["high_252"]["BBB"].iloc[300:].isna().all() and not np.isnan(more["high_252"]["BBB"].iloc[299]))
        # a missing bar inside a window leaves the input missing
        holed = build(prices[~((prices["company"] == "DDD") & (prices["date"] == index[270]))])["more_inputs"]
        self.assertTrue(holed["day_21"]["DDD"].iloc[270:291].isna().all() and not np.isnan(holed["day_21"]["DDD"].iloc[291]))
        self.assertTrue(np.isnan(holed["night_1"]["DDD"].iloc[271]))

    def test_cutting_off_the_future_changes_no_further_input_either(self):
        prices = make_prices(320)
        index = sorted(prices["date"].unique())
        acts = actions(("AAA", index[150], "spin_off"), ("AAA", index[310], "spin_off"))
        full = build(prices, acts)["more_inputs"]
        for position in (260, 280, 305):
            cut = build(prices[prices["date"] <= index[position]], acts)["more_inputs"]
            for name in full:
                pd.testing.assert_series_equal(cut[name].iloc[-1], full[name].iloc[position], check_names=False)
        # the whole history times a constant changes none of them
        scaled = prices.copy()
        scaled.loc[scaled["company"] == "CCC", ["adj_open", "adj_close"]] *= 3.7
        for name, frame in build(scaled, acts)["more_inputs"].items():
            pd.testing.assert_frame_equal(frame, full[name])

    def test_stress_ranks_the_vix_s_last_close_before_the_day_among_its_last_closes(self):
        days = pd.bdate_range("2019-06-03", periods=460)                    # the VIX's own days, from before the table's
        rng = np.random.default_rng(3)
        vix = pd.Series(20 * np.exp(rng.normal(0, 0.05, 460).cumsum()), index=days)
        index = days[150:450]
        made = modeltable.stress(index, vix, window=50)
        self.assertEqual(made.isna().sum(), 0)                              # history before the table's first day counts
        at = 200
        window = vix.iloc[150 + at - 50:150 + at]
        self.assertAlmostEqual(made.iloc[at], (window <= window.iloc[-1]).mean())
        changed = vix.copy()
        changed.iloc[150 + at:] = 999.0                                     # today's and later closes change nothing today
        self.assertAlmostEqual(modeltable.stress(index, changed, window=50).iloc[at], made.iloc[at])
        self.assertEqual(modeltable.stress(index, changed, window=50).iloc[at + 1], 1.0)
        self.assertTrue(((made > 0) & (made <= 1)).all())
        self.assertEqual(modeltable.stress(days[:120], vix, window=50).first_valid_index(), days[50])
        # a day the VIX did not close: the day after reads the close before it, and the window is the VIX's own 50 closes
        holed = vix.drop(days[150 + at - 1])
        window = holed.loc[:days[150 + at - 2]].iloc[-50:]
        self.assertAlmostEqual(modeltable.stress(index, holed, window=50).iloc[at], (window <= window.iloc[-1]).mean())
        self.assertEqual(modeltable.stress(index, holed, window=50).isna().sum(), 0)
        # a file that ends early is refused, not read as calm
        first_stale = next(day for day in index if (day - index[204]).days > modeltable.STRESS_STALE)
        with self.assertRaisesRegex(ValueError, f"no close in the 5 days before {first_stale:%Y-%m-%d}"):
            modeltable.stress(index, vix.loc[:index[204]], window=50)
        self.assertEqual(modeltable.stress(index[:206], vix.loc[:index[204]], window=50).isna().sum(), 0)   # a day or two is not stale

    def test_the_further_inputs_are_made_after_the_overnight_fix_and_pin_their_windows(self):
        prices = make_prices(320)
        index = sorted(prices["date"].unique())
        after = (prices["company"] == "AAA") & (prices["date"] >= index[200])
        prices.loc[after, ["adj_open", "adj_close"]] *= 0.6                 # the bars show a spin-off as a fall
        table = build(prices, actions(("AAA", index[200], "spin_off"), ("BBB", index[20], "new_series")),
                      all_days(prices, ["AAA", "CCC", "DDD"]))
        more = table["more_inputs"]
        self.assertAlmostEqual(more["night_1"]["AAA"].iloc[200], 0.0)       # the move into the day is taken out first
        self.assertAlmostEqual(np.exp(more["day_1"]["AAA"].iloc[200]) - 1, table["inputs"]["ret_1"]["AAA"].iloc[200])
        self.assertEqual(more["high_252"]["BBB"].first_valid_index(), index[20 + 251])
        closes = table["closes"]["BBB"]
        self.assertAlmostEqual(more["high_252"]["BBB"].iloc[271], closes.iloc[271] / closes.iloc[20:272].max())
        self.assertAlmostEqual(more["high_252"]["CCC"].iloc[300], table["closes"]["CCC"].iloc[300] / table["closes"]["CCC"].iloc[49:301].max())
        holed = build(prices[~((prices["company"] == "DDD") & (prices["date"] == index[270]))])["more_inputs"]
        self.assertTrue(holed["night_21"]["DDD"].iloc[270:292].isna().all() and not np.isnan(holed["night_21"]["DDD"].iloc[292]))

    def test_cutting_off_the_future_changes_nothing(self):
        prices = make_prices(300, seed=3)
        index = sorted(prices["date"].unique())
        acts = actions(("AAA", index[150], "spin_off"), ("BBB", index[200], "new_series"),
                       ("CCC", index[290], "split_or_spin"))
        days = all_days(prices, ["AAA", "CCC", "DDD"])                # BBB's new series: not a member
        full = build(prices, acts, days)
        rng = np.random.default_rng(4)
        for at in rng.choice(np.arange(30, 299), size=20, replace=False):
            day = index[at]
            cut = build(prices[prices["date"] <= day], acts, days[days["date"] <= day])
            for name, frame in full["inputs"].items():
                pd.testing.assert_series_equal(frame.loc[day], cut["inputs"][name].loc[day], check_names=False,
                                               obj=f"{name} on {day:%Y-%m-%d}")
            pd.testing.assert_series_equal(full["members"].loc[day], cut["members"].loc[day])

    def test_scaling_a_company_s_whole_history_changes_no_input(self):
        prices = make_prices(300)
        scaled = prices.copy()
        scaled.loc[scaled["company"] == "DDD", ["adj_open", "adj_close"]] *= 7.5
        a, b = build(prices)["inputs"], build(scaled)["inputs"]
        for name in a:
            pd.testing.assert_frame_equal(a[name], b[name], check_exact=False, rtol=1e-9)

    def test_a_missing_bar_at_either_end_gives_no_value(self):
        prices = make_prices(60)
        index = sorted(prices["date"].unique())
        table = build(prices[~((prices["company"] == "AAA") & (prices["date"] == index[40]))])
        ret_5 = table["inputs"]["ret_5"]["AAA"]
        self.assertTrue(np.isnan(ret_5.iloc[40]))
        self.assertTrue(np.isnan(ret_5.iloc[45]))
        self.assertFalse(np.isnan(ret_5.iloc[44]))


class ActionsTest(unittest.TestCase):
    def test_a_spin_off_day_loses_its_overnight_move_and_nothing_else(self):
        prices = make_prices(60)
        index = sorted(prices["date"].unique())
        after = (prices["company"] == "AAA") & (prices["date"] >= index[30])
        prices.loc[after, ["adj_open", "adj_close"]] *= 0.6          # 40% of the value handed to holders
        plain, fixed = build(prices), build(prices, actions(("AAA", index[30], "spin_off")))
        self.assertEqual((plain["overnight_zeroed"], fixed["overnight_zeroed"]), (0, 1))
        self.assertLess(plain["inputs"]["ret_1"]["AAA"].iloc[30], -0.3)
        raw = prices[prices["company"] == "AAA"].set_index("date")
        self.assertAlmostEqual(fixed["inputs"]["ret_1"]["AAA"].iloc[30],
                               raw["adj_close"].iloc[30] / raw["adj_open"].iloc[30] - 1)    # only the day's own move
        self.assertAlmostEqual(fixed["opens"]["AAA"].iloc[30] / fixed["closes"]["AAA"].iloc[29], 1.0)
        for other in (29, 31, 45):
            self.assertAlmostEqual(fixed["inputs"]["ret_1"]["AAA"].iloc[other], plain["inputs"]["ret_1"]["AAA"].iloc[other])
        pd.testing.assert_series_equal(fixed["inputs"]["ret_5"]["BBB"], plain["inputs"]["ret_5"]["BBB"])
        self.assertEqual(fixed["opens"]["AAA"].iloc[40], plain["opens"]["AAA"].iloc[40])    # later prices untouched

    def test_the_volume_input_is_missing_while_its_window_crosses_a_spin_off_day(self):
        prices = make_prices(200)
        index = sorted(prices["date"].unique())
        for kind in modeltable.OVERNIGHT_ZERO:
            volume = build(prices, actions(("AAA", index[150], kind)))["inputs"]["volume_21"]
            self.assertFalse(np.isnan(volume["AAA"].iloc[149]))
            self.assertTrue(volume["AAA"].iloc[150:171].isna().all())
            self.assertFalse(np.isnan(volume["AAA"].iloc[171]))
            self.assertEqual(volume["BBB"].iloc[150:171].isna().sum(), 0)

    def test_rows_that_cannot_apply_are_skipped_and_counted(self):
        prices = make_prices(40)
        index = sorted(prices["date"].unique())
        acts = actions(("NOPE", index[10], "spin_off"), ("AAA", pd.Timestamp("2020-01-04"), "spin_off"),
                       ("AAA", index[0], "split_or_spin"), ("BBB", index[20], "split_or_spin"))
        self.assertEqual(build(prices, acts)["overnight_zeroed"], 1)
        gap = prices[~((prices["company"] == "CCC") & (prices["date"] == index[20]))]
        table = build(gap, actions(("CCC", index[20], "spin_off")))       # no bar on the day itself
        self.assertEqual(table["overnight_zeroed"], 0)
        self.assertEqual(table["closes"]["CCC"].notna().sum(), 39)        # and no price was wiped

    def test_no_ratio_crosses_a_new_series_day(self):
        prices = make_prices(300)
        index = sorted(prices["date"].unique())
        others = all_days(prices, ["BBB", "CCC", "DDD"])
        table = build(prices, actions(("AAA", index[270], "new_series")), others)
        inputs = table["inputs"]
        self.assertTrue(inputs["volume_21"]["AAA"].iloc[270:291].isna().all())
        self.assertFalse(np.isnan(inputs["volume_21"]["AAA"].iloc[291]))
        twice = build(prices, actions(("AAA", index[270], "new_series"), ("AAA", index[275], "new_series")), others)
        self.assertTrue(np.isnan(twice["inputs"]["ret_5"]["AAA"].iloc[279]))      # two series, not one
        with self.assertRaisesRegex(ValueError, "would cross into unrelated shares"):
            build(prices, actions(("AAA", index[270], "new_series")))            # AAA is a member: refuse
        days = all_days(prices)
        left = lambda before: days[(days["company"] != "AAA") | (days["date"] < index[270 - before])]
        with self.assertRaisesRegex(ValueError, "would cross into unrelated shares"):
            build(prices, actions(("AAA", index[270], "new_series")), left(modeltable.NEW_SERIES_CLEAR - 1))
        build(prices, actions(("AAA", index[270], "new_series")), left(modeltable.NEW_SERIES_CLEAR))     # clear of it: allowed
        self.assertTrue(np.isnan(inputs["ret_1"]["AAA"].iloc[270]))
        self.assertFalse(np.isnan(inputs["ret_1"]["AAA"].iloc[271]))
        self.assertTrue(inputs["ret_5"]["AAA"].iloc[270:275].isna().all())
        self.assertFalse(np.isnan(inputs["ret_5"]["AAA"].iloc[275]))
        self.assertTrue(inputs["mom_12_1"]["AAA"].iloc[270:].isna().all())
        self.assertTrue(inputs["vol_21"]["AAA"].iloc[270:291].isna().all())
        self.assertFalse(np.isnan(inputs["vol_21"]["AAA"].iloc[291]))
        self.assertFalse(inputs["ret_5"]["BBB"].iloc[270:].isna().any())


class TerminalTest(unittest.TestCase):
    def test_a_company_whose_bars_end_early_gets_its_last_close_or_the_table_s_value(self):
        prices = make_prices(40)
        index = sorted(prices["date"].unique())
        ended = prices[~((prices["company"].isin(["AAA", "BBB"])) & (prices["date"] > index[25]))]
        table = pd.DataFrame({"last_bar": [index[25], index[25], index[30]], "value": [0.0, 3.0, 0.0]},
                             index=["BBB", "ZZZ", "CCC"])
        closes = build(ended)["closes"]
        values = modeltable.terminal_values(closes, table)
        last = ended[(ended["company"] == "AAA") & (ended["date"] == index[25])]["adj_close"].iloc[0]
        self.assertEqual(sorted(values.index), ["AAA", "BBB"])
        self.assertAlmostEqual(values["AAA"], last)
        self.assertEqual(values["BBB"], 0.0)
        self.assertEqual(len(modeltable.terminal_values(build(prices)["closes"], table)), 0)
        self.assertEqual(build(ended, terminal=table)["terminal_table"].index.tolist(), ["BBB", "ZZZ", "CCC"])

    def test_a_pause_at_the_end_of_the_frame_never_takes_a_failure_s_value(self):
        prices = make_prices(40)
        index = sorted(prices["date"].unique())
        table = pd.DataFrame({"last_bar": [index[35]], "value": [0.0]}, index=["DDD"])
        paused = prices[~((prices["company"] == "DDD") & (prices["date"] > index[30]))]    # stops on day 30, not 35
        values = modeltable.terminal_values(build(paused)["closes"], table)
        self.assertGreater(values["DDD"], 1.0)
        through = prices[~((prices["company"] == "DDD") & (prices["date"] > index[35]))]
        self.assertEqual(modeltable.terminal_values(build(through)["closes"], table)["DDD"], 0.0)
        second_last = prices[~((prices["company"] == "DDD") & (prices["date"] > index[38]))]
        self.assertIn("DDD", modeltable.terminal_values(build(second_last)["closes"]).index)
        self.assertNotIn("DDD", modeltable.terminal_values(build(prices)["closes"]).index)


class GuardsTest(unittest.TestCase):
    def test_the_overnight_fix_moves_opens_as_well_as_closes_and_survives_a_gap(self):
        prices = make_prices(60)
        index = sorted(prices["date"].unique())
        after = (prices["company"] == "AAA") & (prices["date"] >= index[30])
        prices.loc[after, ["adj_open", "adj_close"]] *= 0.6
        gap = prices[~((prices["company"] == "AAA") & prices["date"].isin(index[27:30]))]     # no bar for three days before
        plain, fixed = build(gap), build(gap, actions(("AAA", index[30], "spin_off"), ("AAA", index[30], "split_or_spin")))
        self.assertEqual(fixed["overnight_zeroed"], 1)                                        # one day, listed twice
        self.assertAlmostEqual(fixed["opens"]["AAA"].iloc[30] / fixed["closes"]["AAA"].iloc[26], 1.0)
        self.assertAlmostEqual(fixed["opens"]["AAA"].iloc[10] / plain["opens"]["AAA"].iloc[10],
                               fixed["closes"]["AAA"].iloc[10] / plain["closes"]["AAA"].iloc[10])
        self.assertEqual(fixed["closes"]["AAA"].notna().sum(), 57)
        self.assertTrue(fixed["inputs"]["volume_21"]["AAA"].iloc[30:51].isna().all())         # volume across the day
        self.assertFalse(np.isnan(fixed["inputs"]["volume_21"]["AAA"].iloc[51]))
        unrelated = build(gap, actions(("AAA", index[30], "new_series")), all_days(gap, ["BBB"]))
        self.assertEqual(unrelated["overnight_zeroed"], 0)                                    # a new series is not a spin-off

    def test_membership_ignores_days_and_companies_it_has_no_place_for(self):
        prices = make_prices(20)
        index = sorted(prices["date"].unique())
        days = pd.DataFrame([(index[3], "AAA"), (pd.Timestamp("2019-06-03"), "BBB"), (index[4], "NOPE")],
                            columns=["date", "company"])
        members = build(prices, days=days)["members"]
        self.assertEqual(int(members.sum().sum()), 1)
        self.assertTrue(members.loc[index[3], "AAA"])
        with self.assertRaisesRegex(ValueError, "real dates"):
            build(prices, days=days.assign(date=days["date"].dt.strftime("%Y-%m-%d")))

    def test_the_market_frame_is_the_fund_s_opens_and_a_short_volume_window_gives_nothing(self):
        prices = make_prices(40)
        table = build(prices)
        spy = prices[prices["company"] == "SPY"].set_index("date")["adj_open"]
        pd.testing.assert_series_equal(table["market"]["SPY"], spy, check_names=False, check_freq=False)
        self.assertTrue(table["inputs"]["volume_21"]["AAA"].iloc[:21].isna().all())
        self.assertFalse(np.isnan(table["inputs"]["volume_21"]["AAA"].iloc[21]))


if __name__ == "__main__":
    unittest.main()

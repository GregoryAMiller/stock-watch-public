"""gdelt_inputs.py on made-up articles: no network, no day files from data/."""
import gzip
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from stockwatch import gdelt_gkg, gdelt_inputs, iteminputs

CALENDAR = pd.bdate_range("2024-01-01", periods=90)        # Mondays to Fridays from Monday 2024-01-01
LIKE = pd.DataFrame(0.0, index=CALENDAR, columns=["AAA", "BBB"])
ALL_DAYS = [f"{d:%Y-%m-%d}" for d in pd.date_range("2023-12-29", "2024-06-30")]


def rows_of(spec) -> pd.DataFrame:
    """Rows of (record_id, company, New York time, tone, mentions, platform, url_names)."""
    frame = pd.DataFrame(spec, columns=["record_id", "company", "time", "tone", "mentions", "platform", "url_names"])
    frame["seen_utc"] = pd.to_datetime(frame.pop("time")).dt.tz_localize("America/New_York").dt.tz_convert("UTC")
    frame["pub_utc"] = ""
    return frame


def covered(days=ALL_DAYS, like=LIKE) -> pd.DataFrame:
    return iteminputs.covered_days(like, gdelt_inputs.coverage_spans(days, like.columns))


def made(frame, days=ALL_DAYS, like=LIKE) -> dict:
    return gdelt_inputs.inputs(frame, like, covered(days, like))


def day(position: int) -> str:
    return f"{CALENDAR[position]:%Y-%m-%d}"


class Timing(unittest.TestCase):
    def test_the_close_splits_the_day(self):
        frame = rows_of([("a", "AAA", "2024-01-10 15:59:59", 1.0, 1, False, False),
                         ("b", "AAA", "2024-01-10 16:00:00", 1.0, 1, False, False)])
        one = made(frame)["count_all_1"]["AAA"]
        self.assertEqual(list(one.loc["2024-01-10":"2024-01-11"]), [1.0, 1.0])
        self.assertEqual(one.loc["2024-01-09"], 0.0)

    def test_a_weekend_article_counts_on_monday(self):
        frame = rows_of([("a", "AAA", "2024-01-13 11:00:00", 1.0, 1, False, False)])
        one = made(frame)["count_all_1"]["AAA"]
        self.assertEqual(list(one.loc["2024-01-12":"2024-01-15"]), [0.0, 1.0])

    def test_only_seen_utc_times_an_article(self):
        frame = rows_of([("a", "AAA", "2024-01-10 12:00:00", 1.0, 1, False, False)])
        late = frame.assign(pub_utc="2024-02-20T12:00:00Z")
        early = frame.assign(pub_utc="2023-01-01T00:00:00Z")
        for other in (late, early, frame.drop(columns="pub_utc")):
            for name, values in made(frame).items():
                pd.testing.assert_frame_equal(made(other)[name], values)

    def test_cutting_off_the_future_changes_no_row(self):
        rng = np.random.default_rng(3)
        minutes = rng.integers(0, 120 * 24 * 60, 600)
        frame = rows_of([(f"r{k}", "AB"[k % 2] * 3, pd.Timestamp("2024-01-01") + pd.Timedelta(minutes=int(m)),
                          float(rng.normal()), int(rng.integers(1, 4)), bool(rng.integers(2)), bool(rng.integers(2)))
                         for k, m in enumerate(minutes)])
        full = made(frame)
        for position in (70, 75, 84):
            close = pd.Timestamp(f"{day(position)} 16:00", tz="America/New_York")
            like = LIKE.iloc[:position + 1]
            cut = gdelt_inputs.inputs(frame[frame["seen_utc"] < close], like, covered(ALL_DAYS, like))
            for name, values in full.items():
                pd.testing.assert_series_equal(cut[name].iloc[-1], values.iloc[position], check_names=False)


class Coverage(unittest.TestCase):
    def test_spans_are_runs_of_complete_days(self):
        spans = gdelt_inputs.coverage_spans(["2024-01-03", "2024-01-01", "2024-01-02", "2024-01-05"], ["AAA"])
        self.assertEqual([(f"{s:%m-%d}", f"{e:%m-%d}") for s, e in zip(spans["from"], spans["to"])],
                         [("01-01", "01-03"), ("01-05", "01-05")])
        self.assertTrue(gdelt_inputs.coverage_spans([], ["AAA"]).empty)

    def test_days_before_a_company_joined_are_missing_not_quiet(self):
        members = pd.DataFrame(True, index=LIKE.index, columns=LIKE.columns)
        members.loc[:"2024-01-16", "BBB"] = False                                    # BBB joins on the 17th
        cover = gdelt_inputs.covered(LIKE, ALL_DAYS, members)
        # its first decision reads from the 16th's close, when it was not yet a member, so is not covered
        self.assertFalse(cover.at[pd.Timestamp("2024-01-17"), "BBB"])
        self.assertTrue(cover.at[pd.Timestamp("2024-01-18"), "BBB"])
        self.assertTrue(cover.at[pd.Timestamp("2024-01-17"), "AAA"])
        out = gdelt_inputs.inputs(rows_of([]), LIKE, cover)
        self.assertTrue(out["count_all_1"]["BBB"].loc[:"2024-01-17"].isna().all())
        self.assertEqual(out["count_all_1"].at[pd.Timestamp("2024-01-18"), "BBB"], 0.0)
        # surprise waits for 68 member days, so a join never looks like a burst of news
        self.assertEqual(out["surprise_all"]["BBB"].first_valid_index(), LIKE.index[LIKE.index.get_loc("2024-01-18") + 67])
        with self.assertRaisesRegex(ValueError, "members must have"):
            gdelt_inputs.covered(LIKE, ALL_DAYS, members.iloc[1:])
        with self.assertRaisesRegex(ValueError, "True or False"):
            gdelt_inputs.covered(LIKE, ALL_DAYS, members.astype(float).where(members))

    def test_a_day_missing_a_file_is_missing_and_a_quiet_covered_day_is_zero(self):
        frame = rows_of([("a", "AAA", "2024-01-16 12:00:00", 1.0, 1, False, False)])
        gap = [d for d in ALL_DAYS if d != "2024-01-17"]
        out = made(frame, gap)
        one = out["count_all_1"]["AAA"]
        # Wednesday the 17th reads from Tuesday 16:00 and Thursday the 18th from Wednesday 16:00: both need the 17th
        self.assertTrue(one.loc["2024-01-17":"2024-01-18"].isna().all())
        self.assertEqual((one.loc["2024-01-16"], one.loc["2024-01-19"], one.loc["2024-01-22"]), (1.0, 0.0, 0.0))
        # a five-day window over the gap is missing too, and so is a tone with no article
        self.assertTrue(np.isnan(out["tone_all_5"].at[pd.Timestamp("2024-01-19"), "AAA"]))
        self.assertTrue(np.isnan(out["tone_all_5"].at[pd.Timestamp("2024-01-31"), "AAA"]))
        self.assertTrue(one.iloc[:1].isna().all())      # nothing says what came before the first day


class Weights(unittest.TestCase):
    def test_all_news_and_about(self):
        frame = rows_of([("p", "AAA", "2024-01-10 12:00:00", 1.0, 3, True, True),       # a platform only
                         ("n", "AAA", "2024-01-10 12:00:00", 1.0, 1, False, False),     # news, a passing mention
                         ("m", "AAA", "2024-01-10 12:00:00", 1.0, 2, False, False),     # named twice
                         ("u", "AAA", "2024-01-10 12:00:00", 1.0, 1, False, True)])     # named in the URL
        out = made(frame)
        at = pd.Timestamp("2024-01-10")
        self.assertEqual([out[f"count_{w}_1"].at[at, "AAA"] for w in gdelt_inputs.WEIGHTS], [4.0, 3.0, 2.0])
        self.assertEqual(sorted(out), sorted(k for w in gdelt_inputs.WEIGHTS
                                             for k in (f"count_{w}_1", f"surprise_{w}", f"tone_{w}_5", f"tone_change_{w}")))

    def test_an_article_counts_once_for_a_company(self):
        frame = rows_of([("a", "AAA", "2024-01-10 12:00:00", 1.0, 1, False, False),
                         ("a", "AAA", "2024-01-10 12:00:00", 1.0, 1, False, False),
                         ("b", "AAA", "2024-01-10 12:00:00", 4.0, 1, False, False),
                         ("a", "BBB", "2024-01-10 12:00:00", 1.0, 1, False, False)])
        out = made(frame)
        self.assertEqual(out["count_all_1"].loc["2024-01-10"].tolist(), [2.0, 1.0])
        # and once in its tone: (1 + 4) / 2, not (1 + 1 + 4) / 3
        self.assertAlmostEqual(out["tone_all_5"].at[pd.Timestamp("2024-01-10"), "AAA"], 2.5)


class Arithmetic(unittest.TestCase):
    def test_surprise_and_tone_on_a_hand_example(self):
        t = 70
        frame = rows_of([("b1", "AAA", f"{day(10)} 12:00", 1.0, 1, False, False),       # in the 63 days before
                         ("b2", "AAA", f"{day(20)} 12:00", 3.0, 1, False, False),
                         ("r1", "AAA", f"{day(68)} 12:00", -2.0, 1, False, False),      # in the last 5 days
                         ("r2", "AAA", f"{day(70)} 12:00", 0.0, 1, False, False),
                         ("r3", "AAA", f"{day(70)} 13:00", 4.0, 1, False, False),
                         ("x", "AAA", f"{day(67)} 12:00", float("nan"), 1, False, False),   # no tone: counted, not toned
                         ("y", "AAA", f"{day(30)} 12:00", float("nan"), 1, False, False)])
        out = made(frame)
        at = CALENDAR[t]
        # last 5 days (66 to 70): 4 articles, one without a tone; the 63 before (3 to 65): 3, one without
        self.assertAlmostEqual(out["surprise_all"].at[at, "AAA"], math.log1p(4 / 5) - math.log1p(3 / 63))
        self.assertAlmostEqual(out["tone_all_5"].at[at, "AAA"], 2 / 3)
        self.assertAlmostEqual(out["tone_change_all"].at[at, "AAA"], 2 / 3 - 2.0)
        self.assertEqual(out["count_all_1"].at[at, "AAA"], 2.0)
        # 68 days are needed: the first covered day is the second of the calendar
        surprise = out["surprise_all"]["BBB"]
        self.assertEqual(surprise.first_valid_index(), CALENDAR[68])
        self.assertEqual(surprise.loc[CALENDAR[68]], 0.0)
        self.assertTrue(np.isnan(out["tone_change_all"].at[at, "BBB"]))

    def test_covered_must_match_like(self):
        with self.assertRaisesRegex(ValueError, "covered must have the days and companies"):
            gdelt_inputs.inputs(rows_of([]), LIKE, covered().iloc[1:])


class ReadDays(unittest.TestCase):
    def test_only_complete_day_files_are_read(self):
        frame = rows_of([("a", "AAA", "2024-01-10 12:00:00", 1.5, 2, False, True)])
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            out = frame.assign(seen_utc=frame["seen_utc"].dt.strftime("%Y-%m-%dT%H:%M:%SZ"))
            for col in gdelt_gkg.OUT_COLUMNS:
                if col not in out:
                    out[col] = ""
            for name in ("2024-01-10", "2024-01-11"):
                with gzip.open(folder / f"{name}.csv.gz", "wt", encoding="utf-8", newline="") as handle:
                    out[gdelt_gkg.OUT_COLUMNS].to_csv(handle, index=False, lineterminator="\n")
            stamps = ",".join(f"20240110{h:02d}{m:02d}00" for h in range(24) for m in (0, 15, 30, 45))
            (folder / "2024-01-10.tables").write_text(f"h\n{stamps}\n", encoding="utf-8")   # the 11th never completed
            (folder / "2024-01-12.tables").write_text(f"h\n{stamps}\n", encoding="utf-8")   # a note with no day file
            rows, days = gdelt_inputs.read_days(folder)
            self.assertEqual(days, ["2024-01-10"])
            # a day joined from too few files (GDELT's own gap) is read but not covered
            short = ",".join(stamps.split(",")[:gdelt_inputs.MIN_FILES - 1])
            (folder / "2024-01-11.tables").write_text(f"h\n{short}\n", encoding="utf-8")
            rows2, days2 = gdelt_inputs.read_days(folder)
            self.assertEqual((days2, len(rows2)), (["2024-01-10"], 2))
            # day files from two match versions are refused
            (folder / "2024-01-11.tables").write_text(f"other\n{stamps}\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "match versions"):
                gdelt_inputs.read_days(folder)
        self.assertEqual(len(rows), 1)
        self.assertEqual((rows.at[0, "tone"], rows.at[0, "mentions"], rows.at[0, "platform"], rows.at[0, "url_names"]),
                         (1.5, 2, False, True))
        self.assertEqual(str(rows["seen_utc"].dt.tz), "UTC")


if __name__ == "__main__":
    unittest.main()

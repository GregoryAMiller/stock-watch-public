"""sp500_filings.py on made-up companies and filings. No request reaches the SEC."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

from stockwatch import sp500_filings as sf

COMPANIES = pd.DataFrame({
    "company": ["GOOG", "GOOGL", "UA_2016", "UA", "OLD"],
    "ticker": ["GOOG", "GOOGL", "UA", "UA", "OLD"],
    "from": pd.to_datetime(["2016-01-04", "2016-01-04", "2016-01-04", "2016-04-08", "2016-01-04"]),
    "to": pd.to_datetime(["2026-12-18", "2026-12-18", "2016-04-07", "2022-06-20", "2018-06-30"]),
})
CIKS = pd.DataFrame({"company": ["GOOG", "GOOGL", "UA_2016", "UA", "OLD"],
                     "cik": ["0000000001", "0000000001", "0000000002", "0000000002", ""],
                     "cik_from": [""] * 5, "cik_to": [""] * 5,
                     "sec_name": ["Alpha", "Alpha", "Under", "Under", ""],
                     "how": ["ticker list", "ticker list", "ticker list", "by hand", ""],
                     "note": ["", "", "", "", "acquired; no filer found"]})


def filings(*rows):
    """sec.filings rows: (cik, form, accepted UTC, accession, items)."""
    frame = pd.DataFrame(rows, columns=["cik", "form", "accepted_utc", "accession", "items"])
    frame["accepted_utc"] = pd.to_datetime(frame["accepted_utc"], utc=True).astype("datetime64[us, UTC]")
    frame["filing_date"] = frame["accepted_utc"].dt.tz_localize(None).dt.normalize()
    return frame


class LoadCiks(unittest.TestCase):
    def load(self, table):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "ciks.csv"
            table.to_csv(path, index=False)
            return sf.load_ciks(COMPANIES, path)

    def test_good_table(self):
        self.assertEqual(self.load(CIKS)["cik"].tolist(), CIKS["cik"].tolist())

    def test_a_company_with_two_ciks(self):
        table = pd.concat([CIKS, CIKS.iloc[[0]].assign(cik="0000000007")], ignore_index=True)
        self.assertEqual(self.load(table)["company"].tolist().count("GOOG"), 2)

    def test_bad_tables_raise(self):
        cases = [("twice", CIKS.iloc[[0, 0, 1, 2, 3, 4]]),
                 ("no other row", pd.concat([CIKS, CIKS.iloc[[0]].assign(company="OLD")])),
                 ("missing", CIKS.iloc[:4]),
                 ("10 digits", CIKS.assign(cik=["1", *CIKS["cik"][1:]])),
                 ("how", CIKS.assign(how=["guess", *CIKS["how"][1:]])),
                 ("name", CIKS.assign(sec_name=["", *CIKS["sec_name"][1:]])),
                 ("reason", CIKS.assign(note=[*CIKS["note"][:4], ""])),
                 ("reason", CIKS.assign(how=[*CIKS["how"][:4], "name"])),
                 ("cik_from", CIKS.assign(cik_from=["2016-1-04", *CIKS["cik_from"][1:]])),
                 ("cik_to", CIKS.assign(cik_to=[*CIKS["cik_to"][:4], "2016-01-04"])),
                 ("after", CIKS.assign(cik_from=["2017-01-02", *CIKS["cik_from"][1:]],
                                       cik_to=["2017-01-01", *CIKS["cik_to"][1:]]))]
        for message, table in cases:
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                self.load(table)

    def test_unknown_company_raises(self):
        with self.assertRaisesRegex(ValueError, "unknown"):
            self.load(pd.concat([CIKS, CIKS.iloc[[0]].assign(company="NEW")]))


class EightKs(unittest.TestCase):
    def test_forms_window_and_shared_ciks(self):
        got = sf.eight_ks(filings(
            ("0000000001", "8-K", "2020-05-01T12:00:00Z", "a1", "2.02,9.01"),
            ("0000000001", "10-K", "2020-05-01T12:00:00Z", "a2", ""),
            ("0000000001", "8-K/A", "2015-12-31T12:00:00Z", "a3", "5.02"),
            ("0000000001", "8-K", "2016-01-01T05:00:00Z", "a4", "8.01"),      # 00:00 New York: in
            ("0000000001", "8-K", "2016-01-01T04:59:59Z", "a5", "8.01"),      # 2015 in New York: out
            ("0000000002", "8-K", "2016-04-08T02:00:00Z", "b1", "2.01"),      # 04-07 New York: UA_2016
            ("0000000002", "8-K/A", "2016-04-08T13:00:00Z", "b2", "2.01"),    # UA
            ("0000000002", "8-K", "2024-01-01T13:00:00Z", "b3", "1.01"),      # after both: nearest, UA
            ("0000000002", "8-K", "2026-12-19T04:59:59Z", "b4", "7.01"),      # 12-18 New York: in
            ("0000000002", "8-K", "2026-12-19T05:00:00Z", "b5", "7.01"),      # 12-19 New York: out
            ("0000000009", "8-K", "2020-05-01T12:00:00Z", "c1", "1.01"),      # no company
        ), CIKS, COMPANIES, "2026-12-18")
        self.assertEqual(list(got.columns), sf.TABLE_COLUMNS)
        pairs = list(zip(got["accession"], got["company"], got["ticker"]))
        self.assertEqual(pairs, [("a4", "GOOG", "GOOG"), ("a4", "GOOGL", "GOOGL"), ("b1", "UA_2016", "UA"),
                                 ("b2", "UA", "UA"), ("a1", "GOOG", "GOOG"), ("a1", "GOOGL", "GOOGL"),
                                 ("b3", "UA", "UA"), ("b4", "UA", "UA")])
        # a4 is before the rows start (2016-01-04); b3 and b4 after UA's rows end
        self.assertEqual(got["member"].tolist(), [False, False, True, True, True, True, False, False])

    def test_a_cik_counts_only_inside_its_range(self):
        # JCI's CIK was Tyco's until the merger; the old JCI's CIK ends there
        companies = pd.DataFrame({"company": ["JCI"], "ticker": ["JCI"], "from": pd.to_datetime(["2016-01-04"]),
                                  "to": pd.to_datetime(["2026-12-18"])})
        ciks = pd.DataFrame({"company": ["JCI", "JCI"], "cik": ["0000000010", "0000000011"],
                             "cik_from": ["", "2016-09-07"], "cik_to": ["2016-09-06", ""],
                             "sec_name": ["Old", "New"], "how": ["by hand", "ticker list"], "note": ["x", "x"]})
        got = sf.eight_ks(filings(("0000000010", "8-K", "2016-09-07T03:59:59Z", "o1", ""),     # 09-06 New York: in
                                  ("0000000010", "8-K", "2016-09-07T04:00:00Z", "o2", ""),     # 09-07: out
                                  ("0000000011", "8-K", "2016-09-07T03:59:59Z", "n1", ""),     # 09-06: out
                                  ("0000000011", "8-K", "2016-09-07T04:00:00Z", "n2", "")),    # 09-07: in
                          ciks, companies, "2026-12-18")
        self.assertEqual(got["accession"].tolist(), ["o1", "n2"])

    def test_nearest_row_before_the_first(self):
        companies = pd.DataFrame({"company": ["X", "X_2016"], "ticker": ["X", "X"],
                                  "from": pd.to_datetime(["2019-01-01", "2016-01-04"]),
                                  "to": pd.to_datetime(["2020-01-01", "2016-12-31"])})
        ciks = pd.DataFrame({"company": ["X", "X_2016"], "cik": ["0000000003"] * 2, "cik_from": [""] * 2,
                             "cik_to": [""] * 2, "sec_name": ["X"] * 2,
                             "how": ["by hand"] * 2, "note": ["", ""]})
        got = sf.eight_ks(filings(("0000000003", "8-K", "2018-10-01T12:00:00Z", "x1", ""),
                                  ("0000000003", "8-K", "2017-02-01T12:00:00Z", "x2", "")),
                          ciks, companies, "2026-12-18")
        self.assertEqual(list(zip(got["accession"], got["company"])), [("x2", "X_2016"), ("x1", "X")])


    def test_a_joint_filing_of_two_parents_is_one_row(self):
        ciks = pd.concat([CIKS, CIKS.iloc[[3]].assign(cik="0000000008")], ignore_index=True)
        got = sf.eight_ks(filings(("0000000002", "8-K", "2020-05-01T12:00:00Z", "j1", "8.01"),
                                  ("0000000008", "8-K", "2020-05-01T12:00:00Z", "j1", "8.01"),
                                  ("0000000008", "8-K", "2020-06-01T12:00:00Z", "j2", "8.01")),
                          ciks, COMPANIES, "2026-12-18")
        self.assertEqual(list(zip(got["accession"], got["company"])), [("j1", "UA"), ("j2", "UA")])


    def test_a_joint_filing_of_two_companies_goes_to_the_member(self):
        companies = pd.DataFrame({"company": ["DOW", "DOW_2017"], "ticker": ["DOW", "DOW"],
                                  "from": pd.to_datetime(["2019-04-02", "2016-01-04"]),
                                  "to": pd.to_datetime(["2026-12-18", "2017-08-31"])})
        ciks = pd.DataFrame({"company": ["DOW", "DOW_2017"], "cik": ["0000000005", "0000000006"],
                             "cik_from": [""] * 2, "cik_to": [""] * 2,
                             "sec_name": ["Dow Inc", "Dow Chemical"], "how": ["ticker list", "by hand"],
                             "note": ["", ""]})
        got = sf.eight_ks(filings(("0000000005", "8-K", "2020-05-01T12:00:00Z", "d1", "8.01"),
                                  ("0000000006", "8-K", "2020-05-01T12:00:00Z", "d1", "8.01"),
                                  ("0000000006", "8-K", "2018-05-01T12:00:00Z", "d2", "8.01")),
                          ciks, companies, "2026-12-18")
        self.assertEqual(list(zip(got["accession"], got["company"])), [("d2", "DOW_2017"), ("d1", "DOW")])


class AsItems(unittest.TestCase):
    def test_only_member_days(self):
        # OLD has no CIK; UA's 2024 filing is after its rows end, under a ticker it no longer holds
        table = sf.eight_ks(filings(("0000000002", "8-K", "2024-01-01T13:00:00Z", "b3", "1.01"),
                                    ("0000000002", "8-K", "2020-01-02T13:00:00Z", "b6", "1.01")),
                            CIKS, COMPANIES, "2026-12-18")
        self.assertEqual(len(table), 2)
        self.assertEqual(sf.as_items(table)["item_id"].tolist(), ["b6"])

    def test_items(self):
        table = sf.eight_ks(filings(("0000000002", "8-K/A", "2016-04-08T13:00:00Z", "b2", "2.01,9.01")),
                            CIKS, COMPANIES, "2026-12-18")
        items = sf.as_items(table)
        self.assertEqual(len(items), 1)
        row = items.iloc[0]
        self.assertEqual((row["source"], row["item_id"], row["symbol"], row["kind"], row["text"]),
                         ("sec_8k", "b2", "UA", "filing", "2.01,9.01"))
        self.assertTrue(row["time_known"])
        self.assertTrue(pd.isna(row["first_seen_utc"]))
        self.assertEqual(row["published_utc"], pd.Timestamp("2016-04-08T13:00:00Z"))
        self.assertEqual(json.loads(row["extra"]), {"cik": "0000000002", "company": "UA", "filing_date": "2016-04-08",
                                                    "form": "8-K/A", "items": "2.01,9.01"})


ACTIONS = pd.DataFrame({"company": ["UA", "UA", "GOOG", "GOOGL"], "ticker": ["UA", "UA", "GOOG", "GOOGL"],
                        "date": ["2020-03-10", "2021-01-10", "2020-06-01", "2022-07-18"],
                        "kind": ["split_or_spin", "new_series", "spin_off", "split_or_spin"],
                        "source": ["x"] * 4, "confirmed": ["no", "no", "no", "yes"], "note": [""] * 4})


class CheckActions(unittest.TestCase):
    def test_window_and_item(self):
        table = sf.eight_ks(filings(
            ("0000000002", "8-K", "2020-03-05T15:00:00Z", "u1", "2.01,9.01"),    # 5 days before: in
            ("0000000002", "8-K", "2020-03-04T15:00:00Z", "u0", "2.01"),         # 6 days before: out
            ("0000000002", "8-K", "2020-03-17T15:00:00Z", "u2", "8.01,2.01"),    # 7 days after: in
            ("0000000002", "8-K", "2020-03-18T15:00:00Z", "u3", "2.01"),         # 8 days after: out
            ("0000000002", "8-K", "2020-03-10T15:00:00Z", "u4", "2.010"),        # not 2.01
            ("0000000002", "8-K", "2021-01-11T15:00:00Z", "u5", "2.01"),         # new_series needs 1.03
            ("0000000001", "8-K", "2020-06-01T15:00:00Z", "g1", "2.01"),         # GOOGL's 2.01 too
        ), CIKS, COMPANIES, "2026-12-18")
        got = sf.check_actions(ACTIONS, table)
        self.assertEqual(got["company"].tolist(), ["UA", "UA", "GOOG"])
        self.assertEqual(got["accessions"].tolist(), ["u1;u2", "", "g1"])
        self.assertEqual(got["filed"].tolist(), ["2020-03-05;2020-03-17", "", "2020-06-01"])
        self.assertEqual(got["item"].tolist(), ["2.01", "1.03", "2.01"])

    def test_one_point_zero_three(self):
        table = sf.eight_ks(filings(("0000000002", "8-K", "2021-01-08T15:00:00Z", "u6", "1.03")),
                            CIKS, COMPANIES, "2026-12-18")
        self.assertEqual(sf.check_actions(ACTIONS, table)["accessions"].tolist(), ["", "u6", ""])


class Unlisted(unittest.TestCase):
    def test_member_days_without_an_action(self):
        table = sf.eight_ks(filings(
            ("0000000002", "8-K", "2020-03-12T15:00:00Z", "u1", "2.01"),     # 2 days after the action: listed
            ("0000000002", "8-K", "2020-03-04T15:00:00Z", "u2", "2.01"),     # 6 days before: unlisted
            ("0000000002", "8-K", "2020-03-05T15:00:00Z", "u3", "2.01"),     # 5 days before: listed
            ("0000000002", "8-K", "2020-03-18T15:00:00Z", "u4", "2.01"),     # 8 days after: unlisted
            ("0000000002", "8-K", "2020-03-17T15:00:00Z", "u5", "2.01"),     # 7 days after: listed
            ("0000000002", "8-K", "2023-01-05T15:00:00Z", "u6", "2.01"),     # not a member day
            ("0000000002", "8-K", "2020-07-01T15:00:00Z", "u7", "1.01"),     # no 2.01
        ), CIKS, COMPANIES, "2026-12-18")
        got = sf.unlisted_201(table, ACTIONS, COMPANIES)
        self.assertEqual(sorted(got["accession"]), ["u2", "u4"])


def windows_of(rows, companies, first=None):
    ciks = pd.DataFrame(rows, columns=["company", "cik", "cik_from", "cik_to"]).assign(sec_name="x", how="by hand", note="")
    # every CIK filed its first 8-K long before 2016 unless ``first`` says otherwise
    filed = pd.Series(pd.Timestamp("2000-01-03"), index=sorted(set(ciks["cik"])))
    for cik, day in (first or {}).items():
        filed[cik] = pd.Timestamp(day) if day else pd.NaT
    return sf.cik_windows(ciks, companies, "2026-12-18", filed)


def days(*pairs):
    return [(c, pd.Timestamp(f), pd.Timestamp(t)) for c, f, t in pairs]


class Windows(unittest.TestCase):
    def test_keys_one_after_the_other_and_at_once(self):
        companies = pd.DataFrame({"company": ["CHK", "EXE", "UA_2016", "UA", "UAA"],
                                  "ticker": ["CHK", "EXE", "UA", "UA", "UAA"],
                                  "from": pd.to_datetime(["2016-01-04", "2025-03-24", "2016-01-04", "2016-04-08", "2016-04-08"]),
                                  "to": pd.to_datetime(["2018-03-18", "2026-12-18", "2016-04-07", "2022-06-20", "2022-06-20"])})
        got = windows_of([("CHK", "0000000001", "", ""), ("EXE", "0000000001", "", ""),
                          ("UA_2016", "0000000002", "", ""), ("UA", "0000000002", "", ""),
                          ("UAA", "0000000002", "", "")], companies)
        self.assertEqual(list(zip(got["company"], got["from"], got["to"])),
                         days(("CHK", "2016-01-04", "2018-03-18"), ("EXE", "2018-03-19", "2026-12-18"),
                              ("UA_2016", "2016-01-04", "2016-04-07"), ("UA", "2016-04-08", "2026-12-18"),
                              ("UAA", "2016-04-08", "2026-12-18")))

    def test_a_share_class_added_later_gets_the_whole_window(self):
        companies = pd.DataFrame({"company": ["A", "A2"], "ticker": ["A", "A2"],
                                  "from": pd.to_datetime(["2016-01-04", "2018-01-01"]),
                                  "to": pd.to_datetime(["2026-12-18", "2026-12-18"])})
        got = windows_of([("A", "0000000001", "", ""), ("A2", "0000000001", "", "")], companies)
        self.assertEqual(list(zip(got["company"], got["from"], got["to"])),
                         days(("A", "2016-01-04", "2026-12-18"), ("A2", "2016-01-04", "2026-12-18")))

    def test_a_window_starts_at_the_first_8k(self):
        companies = pd.DataFrame({"company": ["CARR", "NONE", "OLD"], "ticker": ["CARR", "NONE", "OLD"],
                                  "from": pd.to_datetime(["2020-04-03", "2016-01-04", "2016-01-04"]),
                                  "to": pd.to_datetime(["2026-12-18"] * 3)})
        got = windows_of([("CARR", "0000000001", "", ""), ("NONE", "0000000002", "", ""), ("OLD", "0000000003", "", "")],
                         companies, {"0000000001": "2020-03-16", "0000000002": None})
        self.assertEqual(list(zip(got["company"], got["from"], got["to"])),
                         days(("CARR", "2020-03-16", "2026-12-18"), ("OLD", "2016-01-04", "2026-12-18")))

    def test_first_filed(self):
        rows = filings(("1", "10-K", "2016-02-01T15:00:00Z", "a", ""),
                       ("1", "8-K12B", "2016-03-02T04:00:00Z", "b", "8.01"),     # 03-01 New York
                       ("1", "8-K", "2016-04-01T15:00:00Z", "c", "8.01"),
                       ("2", "10-Q", "2016-04-01T15:00:00Z", "d", ""),
                       ("3", "8-K", "2016-02-01T15:00:00Z", "e", "8.01"))
        # CIK 3's saved files start after its first filings: it reported before 2016
        got = sf.first_filed(rows, {"1", "2"})
        self.assertEqual(got.to_dict(), {"1": pd.Timestamp("2016-03-01"), "3": pd.Timestamp("2016-01-04")})

    def test_whole_histories(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            listing = lambda *names: json.dumps({"filings": {"recent": {}, "files": [{"name": n} for n in names]}})
            files = {"CIK0000000001_2026-12-19.json": listing(),
                     "CIK0000000002_2026-12-19.json": listing("CIK0000000002-submissions-001.json"),
                     "CIK0000000002-submissions-001_2026-12-19.json": "{}",
                     "CIK0000000003_2026-12-19.json": listing("CIK0000000003-submissions-001.json"),
                     # saved on another day: not the one this main file lists
                     "CIK0000000003-submissions-001_2026-12-10.json": "{}"}
            for name, text in files.items():
                (folder / name).write_text(text)
            self.assertEqual(sf.whole_histories([folder / n for n in files]), {"0000000001", "0000000002"})

    def test_cik_from_to_and_last_day(self):
        companies = pd.DataFrame({"company": ["JCI"], "ticker": ["JCI"], "from": pd.to_datetime(["2016-01-04"]),
                                  "to": pd.to_datetime(["2026-12-18"])})
        got = windows_of([("JCI", "0000000010", "", "2016-09-06"), ("JCI", "0000000011", "2016-09-07", ""),
                          ("JCI", "0000000012", "", "2027-05-01"), ("JCI", "0000000013", "2027-01-01", "")], companies)
        self.assertEqual(list(zip(got["cik"], got["from"], got["to"])),
                         [("0000000010", pd.Timestamp("2016-01-04"), pd.Timestamp("2016-09-06")),
                          ("0000000011", pd.Timestamp("2016-09-07"), pd.Timestamp("2026-12-18")),
                          ("0000000012", pd.Timestamp("2016-01-04"), pd.Timestamp("2026-12-18"))])

    def test_coverage_joins_touching_and_keeps_gaps(self):
        windows = pd.DataFrame({"company": ["A", "A", "A", "B"], "cik": ["1", "2", "3", "4"],
                                "from": pd.to_datetime(["2016-01-04", "2016-09-07", "2020-01-01", "2016-01-04"]),
                                "to": pd.to_datetime(["2016-09-06", "2018-01-01", "2026-12-18", "2017-01-01"])})
        got = sf.coverage(windows)
        self.assertEqual(list(zip(got["company"], got["from"], got["to"])),
                         days(("A", "2016-01-04", "2018-01-01"), ("A", "2020-01-01", "2026-12-18"),
                              ("B", "2016-01-04", "2017-01-01")))

    def test_overlapping_windows_join(self):
        windows = pd.DataFrame({"company": ["A", "A"], "cik": ["1", "2"],
                                "from": pd.to_datetime(["2016-01-04", "2017-01-01"]),
                                "to": pd.to_datetime(["2026-12-18", "2018-01-01"])})
        got = sf.coverage(windows)
        self.assertEqual(list(zip(got["company"], got["from"], got["to"])), days(("A", "2016-01-04", "2026-12-18")))


class CompanyFilings(unittest.TestCase):
    def test_windows_forms_and_shared_keys(self):
        windows = pd.DataFrame({"company": ["GOOG", "GOOGL", "OLD", "NEW"], "cik": ["1", "1", "2", "2"],
                                "from": pd.to_datetime(["2016-01-04", "2016-01-04", "2016-01-04", "2018-01-01"]),
                                "to": pd.to_datetime(["2026-12-18", "2026-12-18", "2017-12-31", "2026-12-18"])})
        got = sf.company_filings(filings(
            ("1", "8-K", "2016-01-04T05:00:00Z", "g1", "2.02, 9.01"),     # 01-04 New York: in
            ("1", "8-K", "2016-01-04T04:59:59Z", "g0", "2.02"),           # 01-03 New York: out
            ("1", "10-Q", "2017-01-04T15:00:00Z", "g2", ""),
            ("1", "8-K/A", "2026-12-19T04:59:59Z", "g3", "5.02"),         # 12-18 New York: in
            ("1", "8-K", "2026-12-19T05:00:00Z", "g4", "5.02"),           # 12-19: out
            ("2", "8-K", "2018-01-01T04:59:59Z", "o1", "8.01"),           # 2017-12-31: OLD
            ("2", "8-K", "2018-01-01T05:00:00Z", "n1", "8.01"),           # 2018-01-01: NEW
            ("3", "8-K", "2020-01-01T15:00:00Z", "x1", "8.01")), windows)
        self.assertEqual(list(got.columns), ["company", "accession", "form", "items", "accepted_utc"])
        self.assertEqual(list(zip(got["company"], got["accession"])),
                         [("GOOG", "g1"), ("GOOG", "g3"), ("GOOGL", "g1"), ("GOOGL", "g3"), ("NEW", "n1"), ("OLD", "o1")])
        self.assertEqual(got["items"].iloc[0], "2.02,9.01")
        self.assertEqual(str(got["accepted_utc"].dtype), "datetime64[us, UTC]")

    def test_a_joint_filing_is_one_row_per_company(self):
        windows = pd.DataFrame({"company": ["APA", "APA"], "cik": ["1", "2"],
                                "from": pd.to_datetime(["2016-01-04"] * 2), "to": pd.to_datetime(["2026-12-18"] * 2)})
        got = sf.company_filings(filings(("1", "8-K", "2021-03-01T15:00:00Z", "j1", "8.01"),
                                         ("2", "8-K", "2021-03-01T15:00:00Z", "j1", "8.01")), windows)
        self.assertEqual(got["accession"].tolist(), ["j1"])


    def test_succession_8k(self):
        windows = pd.DataFrame({"company": ["PSKY"], "cik": ["1"], "from": pd.to_datetime(["2016-01-04"]),
                                "to": pd.to_datetime(["2026-12-18"])})
        got = sf.company_filings(filings(("1", "8-K12B", "2025-08-07T15:00:00Z", "k1", "2.01,5.01"),
                                         ("1", "8-K12G3/A", "2025-08-08T15:00:00Z", "k2", "9.01")), windows)
        self.assertEqual(got["form"].tolist(), ["8-K12B", "8-K12G3/A"])


class SavedPaths(unittest.TestCase):
    def test_newest_day_and_its_older_files(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            listing = json.dumps({"filings": {"recent": {}, "files": [
                {"name": "CIK0000000001-submissions-001.json", "filingTo": "2017-01-01"},
                {"name": "CIK0000000001-submissions-002.json", "filingTo": "2015-06-01"}]}})
            for name in ("CIK0000000001_2026-12-10.json", "CIK0000000001-submissions-001_2026-12-10.json",
                         "CIK0000000001_2026-12-19.json", "CIK0000000001-submissions-001_2026-12-19.json",
                         "CIK0000000011_2026-12-19.json",
                         "CIK0000000003_2026-12-19.json", "CIK0000000003-submissions-002_2026-12-19.json"):
                (folder / name).write_text(listing.replace("CIK0000000001", name[:13]) if "-" not in name[:14] else "{}")
            got = [p.name for p in sf.saved_paths(["0000000001"], "2026-12-18", folder)]
            # its submissions-002 ends in 2015: not needed, not saved
            self.assertEqual(got, ["CIK0000000001_2026-12-19.json", "CIK0000000001-submissions-001_2026-12-19.json"])
            with self.assertRaisesRegex(ValueError, "not after"):
                sf.saved_paths(["0000000001"], "2026-12-19", folder)
            with self.assertRaises(FileNotFoundError):
                sf.saved_paths(["0000000002"], "2026-12-18", folder)
            # CIK 3's listing names an older file reaching 2016 that was not saved; the one ending 2015 is not needed
            with self.assertRaisesRegex(FileNotFoundError, "submissions-001"):
                sf.saved_paths(["0000000003"], "2026-12-18", folder)


def feed_page(*entries):
    """A page of the latest-filings feed: entries of (cik, accession, form, updated)."""
    body = "".join(f"""<entry><title>{form} - CO ({cik}) (Filer)</title>
<summary type="html">x</summary><updated>{updated}</updated>
<category scheme="https://www.sec.gov/" label="form type" term="{form}"/>
<id>urn:tag:sec.gov,2008:accession-number={accession}</id></entry>""" for cik, accession, form, updated in entries)
    return (f"""<?xml version="1.0" encoding="ISO-8859-1" ?><feed xmlns="http://www.w3.org/2005/Atom">
<title>Latest Filings</title><updated>2026-12-22T06:00:00-05:00</updated>{body}</feed>""").encode("latin-1")


class Feed(unittest.TestCase):
    def test_entries_are_read_in_utc(self):
        got = sf.feed_entries(feed_page(("0000000001", "0000000001-26-000001", "8-K", "2026-12-18T17:45:00-05:00"),
                                        ("0000000002", "0000000002-26-000002", "8-K/A", "2026-12-18T09:00:00-05:00")))
        self.assertEqual(got["cik"].tolist(), ["0000000001", "0000000002"])
        self.assertEqual(got["form"].tolist(), ["8-K", "8-K/A"])
        self.assertEqual(got["accepted_utc"].dt.strftime("%Y-%m-%dT%H:%MZ").tolist(), ["2026-12-18T22:45Z", "2026-12-18T14:00Z"])

    def test_an_entry_without_its_cik_or_a_page_that_is_not_the_feed_raises(self):
        with self.assertRaisesRegex(ValueError, "lacks"):
            sf.feed_entries(feed_page(("123", "0000000001-26-000001", "8-K", "2026-12-18T17:45:00-05:00")))
        with self.assertRaisesRegex(ValueError, "no offset"):
            sf.feed_entries(feed_page(("0000000001", "0000000001-26-000001", "8-K", "2026-12-18T17:45:00")))
        with self.assertRaises(ValueError):
            sf._check_feed(b"<html><body>error</body></html>")

    def test_seen_whole_joins_stretches_that_meet(self):
        t = lambda s: pd.Timestamp(s, tz="UTC")
        runs = [(t("2026-12-01"), t("2026-12-03")), (t("2026-12-03"), t("2026-12-05")), (t("2026-12-07"), t("2026-12-09"))]
        self.assertTrue(sf.seen_whole(runs, t("2026-12-02"), t("2026-12-05")))
        # a stretch wholly before the start still lets a later one carry on from it
        self.assertTrue(sf.seen_whole(runs, t("2026-12-04"), t("2026-12-05")))
        self.assertFalse(sf.seen_whole(runs, t("2026-12-02"), t("2026-12-08")))     # the gap 12-05 to 12-07
        self.assertFalse(sf.seen_whole(runs, t("2026-11-30"), t("2026-12-02")))     # before the first
        self.assertFalse(sf.seen_whole([], t("2026-12-02"), t("2026-12-03")))

    def test_a_run_vouches_only_for_what_the_feed_is_sure_to_list(self):
        ny = lambda s: pd.Timestamp(s, tz="America/New_York").tz_convert("UTC")
        cases = {"2026-12-22 06:30": "2026-12-22 06:30",      # a weekday morning: everything before it
                 "2026-12-22 17:29": "2026-12-22 17:29",
                 "2026-12-22 18:00": "2026-12-22 17:30",      # after 17:30 an 8-K is dated the next day
                 "2026-12-22 05:00": "2026-12-21 17:30",      # before 06:00: the evening before is not sure
                 "2026-12-19 10:00": "2026-12-18 17:30",      # Saturday: Friday's evening is dated Monday
                 "2026-12-21 05:59": "2026-12-18 17:30",      # Monday before 06:00
                 "2026-12-21 06:00": "2026-12-21 06:00",
                 # the clocks went back on 2026-11-01: still Friday's 17:30 by the New York clock
                 "2026-11-02 03:00": "2026-10-30 17:30",
                 "2026-03-09 03:00": "2026-03-06 17:30",
                 # Columbus Day: markets open, EDGAR shut, so Friday's evening is dated Tuesday
                 "2026-10-12 12:00": "2026-10-09 17:30",
                 "2026-10-12 20:00": "2026-10-09 17:30",
                 "2026-10-13 05:00": "2026-10-09 17:30",
                 "2026-10-13 07:00": "2026-10-13 07:00"}
        for moment, until in cases.items():
            with self.subTest(moment):
                self.assertEqual(sf.visible_until(ny(moment)), ny(until))

    def test_read_feed_gives_each_run_its_stretch(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            (folder / "getcurrent_8-K_20261222T110000Z_s0000.xml").write_bytes(feed_page(
                ("0000000001", "0000000001-26-000001", "8-K", "2026-12-21T16:00:00-05:00")))
            (folder / "getcurrent_8-K_20261222T110000Z_s0100.xml").write_bytes(feed_page(
                ("0000000002", "0000000002-26-000002", "8-K", "2026-12-18T09:00:00-05:00")))
            entries, intervals = sf.read_feed(folder)
            self.assertEqual(len(entries), 2)
            self.assertEqual(intervals, [(pd.Timestamp("2026-12-18T14:00Z"), pd.Timestamp("2026-12-22T11:00Z"))])
            # a run on a Saturday vouches only up to Friday 17:30 New York
            (folder / "getcurrent_8-K_20261219T150000Z_s0000.xml").write_bytes(feed_page(
                ("0000000003", "0000000003-26-000003", "8-K", "2026-12-17T09:00:00-05:00")))
            self.assertEqual(sf.read_feed(folder)[1][0], (pd.Timestamp("2026-12-17T14:00Z"), pd.Timestamp("2026-12-18T22:30Z")))
            (folder / "getcurrent_8-K_bad.xml").write_bytes(b"")
            with self.assertRaisesRegex(ValueError, "not named"):
                sf.read_feed(folder)

    def test_download_feed_stops_once_it_reaches_back_far_enough(self):
        pages = [feed_page(("0000000001", "0000000001-26-000001", "8-K", "2026-12-21T16:00:00-05:00")),
                 feed_page(("0000000002", "0000000002-26-000002", "8-K", "2026-12-18T09:00:00-05:00")),
                 feed_page(("0000000003", "0000000003-26-000003", "8-K", "2026-12-17T09:00:00-05:00"))]
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch("stockwatch.sp500_filings.fetch", side_effect=lambda url, *a, **k: pages.pop(0)) as fetch:
            got = sf.download_feed(Path(folder), {}, pd.Timestamp("2026-12-19T05:00Z"),
                                   now=pd.Timestamp("2026-12-22T11:00Z"), sleep=lambda s: None)
        self.assertEqual([p.name for p in got], ["getcurrent_8-K_20261222T110000Z_s0000.xml",
                                                 "getcurrent_8-K_20261222T110000Z_s0100.xml"])
        self.assertIn("start=100&", fetch.call_args.args[0])

    def test_an_older_submissions_file_counts_where_the_feed_shows_no_8k_since(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            for cik in ("0000000001", "0000000002"):
                (folder / f"CIK{cik}_2026-12-19.json").write_text(json.dumps({"filings": {"recent": {}, "files": []}}))
            t = lambda s: pd.Timestamp(s, tz="UTC")
            entries = pd.DataFrame({"cik": ["0000000002", "0000000001"], "accession": ["a", "b"], "form": ["8-K", "8-K"],
                                    "accepted_utc": [t("2026-12-21T22:45Z"), t("2026-12-22T15:00Z")]})
            seen = [(t("2026-12-18T14:00Z"), t("2026-12-22T11:00Z"))]
            # CIK 1 filed only after the end of 12-21 (New York), so its 12-19 file holds all it made by then
            got = sf.saved_paths(["0000000001"], "2026-12-21", folder, feed=(entries, seen))
            self.assertEqual([p.name for p in got], ["CIK0000000001_2026-12-19.json"])
            # CIK 2 filed at 17:45 New York on 12-21: its file may lack that 8-K
            with self.assertRaisesRegex(ValueError, "not after"):
                sf.saved_paths(["0000000002"], "2026-12-21", folder, feed=(entries, seen))
            # the feed must cover from the start of the file's own New York day
            late = [(t("2026-12-19T06:00Z"), t("2026-12-22T11:00Z"))]
            with self.assertRaisesRegex(ValueError, "not after"):
                sf.saved_paths(["0000000001"], "2026-12-21", folder, feed=(entries, late))
            self.assertTrue(sf.unseen("0000000001", "2026-12-19", "2026-12-22", (entries, seen)))
            # an 8-K accepted Friday 17:45 is dated Monday and may be listed only then: a file saved
            # that Saturday may lack it
            friday = pd.DataFrame({"cik": ["0000000001"], "accession": ["c"], "form": ["8-K"],
                                   "accepted_utc": [t("2026-12-18T22:45Z")]})
            self.assertTrue(sf.unseen("0000000001", "2026-12-19", "2026-12-21", (friday, seen)))
            self.assertEqual(sf.saved_from("2026-12-19"), t("2026-12-18T22:30Z"))
            self.assertEqual(sf.saved_from("2026-12-22"), t("2026-12-21T22:30Z"))
            self.assertFalse(sf.unseen("0000000001", "2026-12-19", "2026-12-21", (entries, seen)))


if __name__ == "__main__":
    unittest.main()

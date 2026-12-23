"""corporate_actions.py on made-up answers in Alpaca's shape (docs/apis.md 1.9). The network is always a mock."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from urllib.parse import parse_qs, urlparse

import pandas as pd

from stockwatch import corporate_actions as ca
from tests.test_download import SECRET_HEADERS, answer
from tests.test_model_prices import companies


def page(groups: dict, token=None) -> bytes:
    return json.dumps({"corporate_actions": groups, "next_page_token": token}).encode()


SPIN = {"id": "s1", "source_symbol": "AAA", "new_symbol": "NEW", "source_cusip": "1", "new_cusip": "2",
        "ex_date": "2016-06-01", "process_date": "2016-06-01", "rate": 0.5}
FAKE_SPLIT = {"id": "r1", "symbol": "CCC", "old_cusip": "", "new_cusip": "", "old_rate": 1, "new_rate": 0.86,
              "ex_date": "2016-07-01", "process_date": "2016-07-01"}
FORWARD = {"id": "f1", "symbol": "AAA", "cusip": "9", "old_rate": 1, "new_rate": 2, "ex_date": "2016-09-01", "process_date": "2016-09-01"}
REAL_SPLIT = {"id": "r2", "symbol": "AAA", "old_cusip": "3", "new_cusip": "4", "old_rate": 8, "new_rate": 1,
              "ex_date": "2016-08-01", "process_date": "2016-08-01"}
RENAME = {"id": "n1", "old_symbol": "BBB", "new_symbol": "CCC", "old_cusip": "5", "new_cusip": "5", "process_date": "2016-03-21"}
MERGER = {"id": "m1", "acquiree_symbol": "DDD", "acquirer_symbol": "AAA", "effective_date": "2016-10-03", "process_date": "2016-10-04"}


class Folder(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)


class Download(Folder):
    def test_chunks_and_pages_saved_apart_and_read_again_without_a_request(self):
        symbols = [f"S{i:03d}" for i in range(ca.CHUNK + 1)]
        bodies = [page({"spin_offs": [SPIN]}, token="t"), page({"name_changes": [RENAME]}), page({})]
        waits = []
        with mock.patch("stockwatch.download.urlopen", side_effect=[answer(b) for b in bodies]) as urlopen:
            paths = ca.download(symbols[::-1], "2016-01-01", "2016-12-30", self.folder, SECRET_HEADERS, sleep=waits.append)
        names = [p.name for p in paths]
        self.assertEqual([n.split("_")[:2] + n.split("_")[3:] for n in names],
                         [["S000-S049", "50", "2016-01-01", "2016-12-30", "p01.json"],
                          ["S000-S049", "50", "2016-01-01", "2016-12-30", "p02.json"],
                          ["S050-S050", "1", "2016-01-01", "2016-12-30", "p01.json"]])
        queries = [parse_qs(urlparse(call.args[0].full_url).query) for call in urlopen.call_args_list]
        self.assertEqual(queries[0]["symbols"], [",".join(symbols[:ca.CHUNK])])
        self.assertNotIn("cash_dividend", queries[0]["types"][0].split(","))
        self.assertEqual(queries[1]["page_token"], ["t"])
        self.assertEqual((queries[2]["start"], queries[2]["end"]), (["2016-01-01"], ["2016-12-30"]))
        with mock.patch("stockwatch.download.urlopen", side_effect=AssertionError("network used")):
            self.assertEqual(ca.download(symbols, "2016-01-01", "2016-12-30", self.folder, SECRET_HEADERS), paths)
        # one symbol swapped inside a chunk, same neighbours: a new file, so a new request
        swapped = symbols[:1] + ["S0005"] + symbols[2:]
        with mock.patch("stockwatch.download.urlopen", side_effect=[answer(page({})), answer(page({}))]) as urlopen:
            again = ca.download(swapped, "2016-01-01", "2016-12-30", self.folder, SECRET_HEADERS, sleep=waits.append)
        self.assertNotEqual(again[0].name, names[0])
        self.assertEqual(urlopen.call_count, 1)


class Actions(Folder):
    def test_each_kind_read_into_one_shape_and_kept_once(self):
        a, b = self.folder / "a.json", self.folder / "b.json"
        a.write_bytes(page({"spin_offs": [SPIN], "reverse_splits": [FAKE_SPLIT, REAL_SPLIT], "forward_splits": [FORWARD]}))
        b.write_bytes(page({"name_changes": [RENAME], "stock_and_cash_mergers": [MERGER], "spin_offs": [SPIN]}))
        got = ca.actions([a, b])
        self.assertEqual(list(got.columns), ca.COLUMNS)
        rows = {r.id: (r.type, r.symbol, r.date, r.other_symbol, r.old_cusip, r.new_cusip, r.whole_ratio) for r in got.itertuples()}
        self.assertEqual(len(got), 6)
        # a forward split carries one cusip field
        self.assertEqual(rows["f1"], ("forward_split", "AAA", "2016-09-01", "", "9", "9", True))
        self.assertEqual(rows["s1"], ("spin_off", "AAA", "2016-06-01", "NEW", "1", "2", None))
        # 1 to 0.86 is no whole ratio; 8 to 1 is
        self.assertEqual(rows["r1"], ("reverse_split", "CCC", "2016-07-01", "", "", "", False))
        self.assertEqual(rows["r2"], ("reverse_split", "AAA", "2016-08-01", "", "3", "4", True))
        self.assertEqual(rows["n1"], ("name_change", "BBB", "2016-03-21", "CCC", "5", "5", None))
        # a merger is dated by its effective date, and is about the company acquired
        self.assertEqual(rows["m1"], ("stock_and_cash_merger", "DDD", "2016-10-03", "AAA", "", "", None))

    def test_the_company_holding_the_symbol_that_day(self):
        found = pd.DataFrame({"symbol": ["AAA", "BBB", "BBB", "ZZZ", "CCC", "CCC", "BBB", "CCC", "CCC"],
                              "date": ["2016-06-01", "2016-03-18", "2016-09-01", "2016-06-01", "2016-09-02", "2016-09-07",
                                       "2016-03-22", "2016-09-05", "2016-09-06"]})
        got = ca.with_company(found, companies())
        # BBB is BBB_2016 to 2016-03-20, and company CCC's ticker from 2016-09-01. CCC's own row ends
        # 2016-08-31: an action under CCC two days later is the company's (a rename day), seven days
        # later is not. BBB_2016 has no row on 2016-03-22, so an action then is nobody's.
        # the grace ends at exactly five days: 2016-09-05 is in, 2016-09-06 is out
        self.assertEqual(got["company"].tolist(), ["AAA", "BBB_2016", "CCC", "", "CCC", "", "", "CCC", ""])
        self.assertEqual(got["ticker"].tolist(), ["AAA", "BBB", "BBB", "", "BBB", "", "", "BBB", ""])


class Drafted(unittest.TestCase):
    def test_spin_offs_forward_splits_and_blank_cusip_reverse_splits(self):
        found = pd.DataFrame([
            ("spin_off", "AAA", "2016-06-01", "NEW", "1", "2", None, "s1", "AAA", "AAA"),
            ("reverse_split", "CCC", "2016-07-01", "", "", "", False, "r1", "CCC", "CCC"),
            ("forward_split", "AAA", "2016-07-05", "", "9", "9", True, "r2", "AAA", "AAA"),   # a forward split, whatever its CUSIP: kept
            ("reverse_split", "AAA", "2016-08-01", "", "3", "4", False, "r3", "AAA", "AAA"),  # a CUSIP change
            ("name_change", "BBB", "2016-09-01", "CCC", "5", "5", None, "n1", "CCC", "BBB"),
            ("spin_off", "DDD", "2016-07-01", "D2", "", "", None, "s2", "", ""),       # DDD's one company, bars cover it
            ("spin_off", "AAA", "2017-03-01", "A2", "", "", None, "s3", "", ""),       # past AAA's bars
            ("spin_off", "AAA", "2016-06-01", "NEW", "1", "2", None, "s4", "AAA", "AAA"),  # filed twice
            ("spin_off", "BBB", "2016-07-01", "B2", "", "", None, "s5", "", ""),       # BBB names two companies with bars then: nobody's
            ("spin_off", "BBB", "2017-01-02", "B3", "", "", None, "s6", "", ""),       # only CCC's bars reach 2017: CCC's
        ], columns=ca.COLUMNS + ["company", "ticker"])
        bars = pd.DataFrame({"date": ["2016-01-04", "2016-12-30"] * 3 + ["2016-01-04", "2017-01-03"],
                             "company": ["AAA", "AAA", "DDD", "DDD", "BBB_2016", "BBB_2016", "CCC", "CCC"]})
        got = ca.drafted(found, companies(), bars)
        self.assertEqual(list(got.columns), ca.ACTION_COLUMNS)
        self.assertEqual(got[["company", "ticker", "date", "kind", "confirmed"]].values.tolist(), [
            ["AAA", "AAA", "2016-06-01", "spin_off", "yes"], ["CCC", "CCC", "2016-07-01", "split_or_spin", "no"],
            ["DDD", "DDD", "2016-07-01", "spin_off", "yes"], ["AAA", "AAA", "2016-07-05", "split_or_spin", "no"],
            ["CCC", "BBB", "2017-01-02", "spin_off", "yes"]])
        # the event filed twice keeps both ids
        self.assertEqual(got["source"].tolist(), ["Alpaca spin_off s1; Alpaca spin_off s4", "Alpaca reverse_split r1",
                                                  "Alpaca spin_off s2", "Alpaca forward_split r2", "Alpaca spin_off s6"])
        self.assertTrue(got["note"].iloc[1].endswith("reverse split record, blank CUSIPs, fractional ratio"))
        self.assertTrue(got["note"].iloc[3].endswith("forward split record, whole ratio"))


ACTIONS = """company,ticker,date,kind,source,confirmed,note
AAA,AAA,2016-06-01,spin_off,Alpaca s1,yes,x
CCC,BBB,2016-09-01,new_series,Alpaca r9,no,x
"""


class LoadActions(Folder):
    def load(self, text):
        path = self.folder / "a.csv"
        path.write_text(text, encoding="utf-8")
        return ca.load_actions(companies(), path)

    def test_a_good_table(self):
        got = self.load(ACTIONS)
        self.assertEqual(got["date"].dt.strftime("%Y-%m-%d").tolist(), ["2016-06-01", "2016-09-01"])

    def test_bad_rows_raise(self):
        for old, new, message in (("spin_off,Alpaca s1", "split,Alpaca s1", "kind"),
                                  ("spin_off,Alpaca s1", "spin_off,", "source"),
                                  ("Alpaca s1,yes", "Alpaca s1,maybe", "confirmed"),
                                  ("AAA,AAA,2016-06-01", "AAA,AAA,", "date"),
                                  ("AAA,AAA,2016-06-01", "AAA,AAA,2016-6-1", "date"),
                                  ("CCC,BBB,2016-09-01", "CCC,AAA,2016-09-01", "not a company"),
                                  ("CCC,BBB,2016-09-01", "EEE,EEE,2016-09-01", "not a company"),
                                  ("CCC,BBB,2016-09-01,new_series,Alpaca r9,no,x\n", "CCC,BBB,2016-09-01,new_series,Alpaca r9,no,x\nCCC,BBB,2016-09-01,new_series,y,no,z\n", "twice")):
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                self.load(ACTIONS.replace(old, new))


if __name__ == "__main__":
    unittest.main()

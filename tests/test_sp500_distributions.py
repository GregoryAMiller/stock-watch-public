"""sp500_distributions.py on made-up filing texts and index tables. No request reaches the SEC."""
import unittest

import pandas as pd

from stockwatch import sp500_distributions as sd


class Item201(unittest.TestCase):
    def test_the_section_runs_to_the_next_item(self):
        text = ("Item 1.01 Entry into an agreement. words. ITEM 2.01. Completion of Acquisition or Disposition of Assets. "
                "On May 1 the company completed the spin-off. See Item 2.01 above. Item 9.01 Financial Statements.")
        self.assertEqual(sd.item_201(text), "ITEM 2.01. Completion of Acquisition or Disposition of Assets. "
                                             "On May 1 the company completed the spin-off. See Item 2.01 above.")

    def test_spacing_inside_the_heading_and_a_missing_heading(self):
        self.assertEqual(sd.item_201("Item 2 . 01 Done. Item 7.01 x"), "Item 2 . 01 Done.")
        self.assertIsNone(sd.item_201("Item 2.02 Results. Item 9.01 x"))
        self.assertEqual(sd.item_201("Item 2.01 Last section"), "Item 2.01 Last section")


class Screen(unittest.TestCase):
    def test_distribution_words_once_each(self):
        got = sd.screen("The Spin-Off was effected by a pro rata distribution; the distribution was paid to holders "
                        "of record on the record date. spin off")
        self.assertEqual(got, ["spin-off", "pro rata", "distribut", "holders of record", "record date", "spin off"])

    def test_an_acquisition_has_none(self):
        self.assertEqual(sd.screen("completed its acquisition of Target Inc. for $12.00 per share in cash"), [])


class MainDocument(unittest.TestCase):
    def test_the_lowest_text_document_of_the_form(self):
        table = pd.DataFrame({"seq": [3, 1, 2, 4], "document": ["b.htm", "a.pdf", "a.htm", "c.htm"],
                              "type": ["8-K", "8-K", "8-K", "EX-99.1"], "description": "", "href": "", "size": 1})
        self.assertEqual(sd.main_document(table, "8-K")["document"], "a.htm")
        self.assertIsNone(sd.main_document(table, "8-K/A"))
        tagged = table.assign(document=["b.htm", "a.pdf", "a.htm \xa0\xa0iXBRL", "c.htm"])
        self.assertEqual(sd.main_document(tagged, "8-K")["document"], "a.htm")


class TextRows(unittest.TestCase):
    def test_the_screen_reads_the_whole_document_not_only_the_section(self):
        import gzip
        import tempfile
        from pathlib import Path
        from unittest import mock

        index = ('<table summary="Document Format Files"><tr><th>Seq</th><th>Description</th><th>Document</th>'
                 '<th>Type</th><th>Size</th></tr><tr><td>1</td><td>8-K</td><td><a href="/Archives/x/a.htm">a.htm</a></td>'
                 '<td>8-K</td><td>10</td></tr></table>')
        body = ("<p>Introductory Note. Parent distributed all the shares of SpinCo to its holders on a pro rata basis.</p>"
                "<p>Item 2.01 Completion of Acquisition or Disposition of Assets. The information in the Introductory "
                "Note and Item 1.01 is incorporated herein.</p><p>Item 9.01 Exhibits.</p>")
        with tempfile.TemporaryDirectory() as folder:
            index_dir, main_dir = Path(folder, "i"), Path(folder, "m")
            index_dir.mkdir(), main_dir.mkdir()
            (index_dir / "0001-index.htm.gz").write_bytes(gzip.compress(index.encode()))
            (main_dir / "0001_a.htm.gz").write_bytes(gzip.compress(body.encode()))
            with mock.patch.object(sd, "INDEX_DIR", index_dir), mock.patch.object(sd, "MAIN_DIR", main_dir):
                row = sd.text_rows(pd.DataFrame({"accession": ["0001"], "form": ["8-K"]})).iloc[0]
        self.assertEqual(row["status"], "item_201")
        self.assertEqual(row["section"], "Item 2.01 Completion of Acquisition or Disposition of Assets. The information "
                                         "in the Introductory Note and")
        self.assertTrue(row["flagged"])
        self.assertEqual(row["words"], "distribut, pro rata")


class FirstSentence(unittest.TestCase):
    def test_after_the_heading_past_abbreviations(self):
        section = ("Item 2.01. Completion of Acquisition or Disposition of Assets. On May 2, 2016, Acme Inc. (the \u201cCompany\u201d) "
                   "completed its acquisition of Target Corp. (\u201cTarget\u201d) from Seller Inc. (\u201cSeller\u201d) for cash. The price was paid.")
        self.assertEqual(sd.first_sentence(section), "On May 2, 2016, Acme Inc. (the \u201cCompany\u201d) completed its acquisition "
                                                     "of Target Corp. (\u201cTarget\u201d) from Seller Inc. (\u201cSeller\u201d) for cash.")

    def test_a_short_opening_runs_on_and_a_long_one_is_cut(self):
        self.assertEqual(sd.first_sentence("Item 2.01 Done. See the note. The rest", least=10), "Done. See the note.")
        self.assertEqual(len(sd.first_sentence("Item 2.01 " + "x" * 500)), 300)


class Reads(unittest.TestCase):
    def reads(self, **changes):
        row = {"accession": "A", "verdict": "distribution", "distribution_day": "2016-10-31",
               "action_day": "2016-11-01", "date_basis": "rule", "deciding": "holders received shares", "note": ""}
        row.update(changes)
        return pd.DataFrame([row], columns=sd.READ_COLUMNS)

    def check(self, table):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "reads.csv")
            table.to_csv(path, index=False)
            return sd.load_reads(path)

    def test_a_good_table_loads(self):
        self.assertEqual(len(self.check(self.reads())), 1)
        self.assertEqual(len(self.check(self.reads(date_basis="before_open"))), 1)

    def test_bad_tables_stop(self):
        for bad in [self.reads(verdict="maybe"), self.reads(action_day=""), self.reads(distribution_day="31/10/2016"),
                    self.reads(date_basis="guess"), self.reads(verdict="unclear", note=""),
                    pd.concat([self.reads(), self.reads()]), self.reads().drop(columns="note")]:
            with self.assertRaises(ValueError):
                self.check(bad)

    def candidates(self):
        return pd.DataFrame({"accession": ["A", "B", "C"], "company": ["X", "Y", "Z"], "day": ["d1", "d2", "d3"]})

    def text(self, flagged_b=False):
        return pd.DataFrame({"accession": ["A", "B", "C"], "document": "a.htm",
                             "status": ["item_201", "item_201", "no_item_201_heading"], "chars": 1,
                             "section": ["Item 2.01 x", "Item 2.01 Completion of Acquisition or Disposition of Assets. "
                                         "Acme completed its acquisition of Target Holdings for cash today under the merger agreement of last year. More.", "whole text"],
                             "flagged": [True, flagged_b, False], "words": ""})

    def test_hand_verdicts_and_screen_verdicts(self):
        got = sd.read_rows(self.candidates(), self.text(), self.reads()).set_index("accession")
        self.assertEqual(got.loc["A", "verdict"], "distribution")
        self.assertEqual(got.loc["A", "action_day"], "2016-11-01")
        self.assertEqual(got.loc["B", "verdict"], "not_a_distribution")
        self.assertEqual(got.loc["B", "deciding"], "Acme completed its acquisition of Target Holdings for cash today under "
                                                   "the merger agreement of last year.")
        self.assertEqual(got.loc["B", "note"], "screen: no distribution word in the item 2.01 section")
        self.assertEqual(got.loc["C", "note"], "screen: no item 2.01 heading and no distribution word in the document")
        self.assertEqual(got.loc["C", "action_day"], "")

    def test_a_flagged_or_unscreened_filing_without_a_verdict_stops(self):
        with self.assertRaises(ValueError):
            sd.read_rows(self.candidates(), self.text(flagged_b=True), self.reads())
        with self.assertRaises(ValueError):
            sd.read_rows(self.candidates(), self.text().iloc[1:], self.reads(accession="B"))
        missing = self.text().assign(status=["item_201", "not_saved", "no_item_201_heading"], flagged=[True, False, False])
        with self.assertRaises(ValueError):
            sd.read_rows(self.candidates(), missing, self.reads())
        self.assertEqual(len(sd.read_rows(self.candidates(), missing, pd.concat([self.reads(), self.reads(
            accession="B", verdict="unclear", distribution_day="", action_day="", date_basis="", note="not saved")]))), 3)

    def test_a_verdict_for_another_filing_stops(self):
        with self.assertRaises(ValueError):
            sd.read_rows(self.candidates(), self.text(), pd.concat([self.reads(), self.reads(accession="Q")]))

    def test_the_committed_reads_load(self):
        reads = sd.load_reads()
        self.assertEqual(set(reads["verdict"]), set(sd.VERDICTS))


if __name__ == "__main__":
    unittest.main()

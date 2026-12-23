import unittest

import pandas as pd

from stockwatch.labels import OUTLET_WORDINGS, outlet_only


class OutletOnly(unittest.TestCase):
    def test_true_only_when_every_wording_is_an_outlet(self):
        matched = pd.Series(["Fox", "@FoxNews | CNN", "cnn", "N.Y. Times", "Comcast", "CNN | Comcast",
                             "Concast", "Boeing", "MS NOW | msnbc"], dtype="str")
        self.assertEqual(outlet_only(matched).tolist(), [True, True, True, True, False, False, False, False, True])

    def test_compared_case_folded_as_whole_wordings(self):
        matched = pd.Series(["FOX", "@foxnews", "Fox News", "CN", "Fox|CNN"], dtype="str")
        # "Fox News" is one wording, not in the list; wordings are joined by " | ", spaces included
        self.assertEqual(outlet_only(matched).tolist(), [True, True, False, False, False])

    def test_the_list_is_the_runbooks(self):
        # docs/runbooks/stage1_calls.md, "Media outlets, either way", word for word
        self.assertEqual(OUTLET_WORDINGS, (
            "Fox", "FoxNews", "@FoxNews", "@FoxBusiness", "CNN", "@CNN", "NBC", "@NBC", "@NBCNews", "MSNBC",
            "@MSNBC", "MSDNC", "CNBC", "@CNBC", "MS NOW", "MSNOW", "ABC", "@ABC", "@ABCNews", "CBS", "@CBS",
            "@CBSNews", "New York Times", "NYTimes", "NYT", "N.Y. Times", "Wall Street Journal", "WSJ",
            "New York Post", "NY Post", "@nypost", "@newyorkpost", "Newsmax", "Sinclair", "Nexstar", "Tegna",
            "Reuters"))


if __name__ == "__main__":
    unittest.main()

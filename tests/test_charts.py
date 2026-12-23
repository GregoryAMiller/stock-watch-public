import unittest

from stockwatch import charts


class ColourTest(unittest.TestCase):
    def test_the_first_names_keep_their_own_colour_and_later_ones_borrow_from_past_models(self):
        first = [charts.colour(name) for name in charts.NAMES[:len(charts.PALETTE)]]
        self.assertEqual(first, charts.PALETTE)
        always = {charts.colour(name) for name in charts.ALWAYS}
        for name in charts.NAMES[len(charts.PALETTE):]:
            self.assertNotIn(charts.colour(name), always)
            charts._apart([*charts.ALWAYS, name])
        with self.assertRaisesRegex(ValueError, "no colour yet"):
            charts.colour("Nobody")

    def test_two_things_in_one_colour_may_not_share_a_chart(self):
        late = charts.NAMES[len(charts.PALETTE)]
        twin = next(name for name in charts.NAMES[:len(charts.PALETTE)] if charts.colour(name) == charts.colour(late))
        with self.assertRaisesRegex(ValueError, "share a colour"):
            charts._apart([late, twin])
        with self.assertRaisesRegex(ValueError, "share a colour"):
            charts.curves({late: None, twin: None}, "unused.png", "t", "s")
        with self.assertRaisesRegex(ValueError, "share a colour"):
            charts.luck([1.0, 2.0], {late: 1.0, twin: 2.0}, 0.95, "unused.png", "t", "s")


class ByYearTest(unittest.TestCase):
    def test_a_bar_a_year_is_drawn_to_a_file(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "years.png"
            charts.by_year({2020: 0.05, 2021: -0.02}, {2020: 0.02, 2021: 0.02}, path, "title", "subtitle")
            self.assertGreater(path.stat().st_size, 5000)


if __name__ == "__main__":
    unittest.main()

import unittest

import numpy as np

from stockwatch.fdr import benjamini_hochberg


class BenjaminiHochberg(unittest.TestCase):
    def test_known_answer_in_the_order_given(self):
        # sorted: 0.005, 0.01, 0.03, 0.04 -> times 4/1, 4/2, 4/3, 4/4 = 0.02, 0.02, 0.04, 0.04
        got = benjamini_hochberg([0.01, 0.04, 0.03, 0.005])
        np.testing.assert_allclose(got, [0.02, 0.04, 0.04, 0.02])

    def test_a_larger_p_value_pulls_smaller_ones_down_to_it(self):
        # scaled: 0.03, 0.03, 0.021 -> the first two take the third's lower value
        np.testing.assert_allclose(benjamini_hochberg([0.01, 0.02, 0.021]), [0.021, 0.021, 0.021])

    def test_never_above_one(self):
        np.testing.assert_allclose(benjamini_hochberg([0.5, 0.9]), [0.9, 0.9])
        np.testing.assert_allclose(benjamini_hochberg([0.6, 1.0, 0.01]), [0.9, 1.0, 0.03])

    def test_one_value_is_unchanged_and_none_is_empty(self):
        np.testing.assert_allclose(benjamini_hochberg([0.03]), [0.03])
        self.assertEqual(len(benjamini_hochberg([])), 0)

    def test_bad_values_raise(self):
        for bad in ([0.1, np.nan], [0.1, 1.2], [-0.1], [[0.1, 0.2]]):
            with self.assertRaises(ValueError):
                benjamini_hochberg(bad)


if __name__ == "__main__":
    unittest.main()

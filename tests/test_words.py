import unittest

import numpy as np

from stockwatch import words


def made_up(seed=3, n=400) -> tuple:
    """Documents of filler words where "record" pushes the target up and "impairment" down."""
    rng = np.random.default_rng(seed)
    filler = [f"filler{chr(97 + i)}{chr(97 + j)}" for i in range(6) for j in range(10)]
    documents, target = [], []
    for _ in range(n):
        text = list(rng.choice(filler, size=40))
        good, bad = rng.integers(0, 4), rng.integers(0, 4)
        text += ["record"] * good + ["impairment"] * bad
        documents.append(text)
        target.append(0.1 * (good - bad) + rng.normal(0, 0.05))
    return documents, np.array(target)


class TokensTest(unittest.TestCase):
    def test_words_are_runs_of_letters_in_lower_case_and_figures_are_left_out(self):
        self.assertEqual(words.tokens("Record Q4 revenue of $1,234.5 million; EPS up 12% (non-GAAP)."),
                         ["record", "revenue", "million", "eps", "non", "gaap"])
        self.assertEqual(words.tokens(""), [])


class VocabularyTest(unittest.TestCase):
    def test_keeps_words_between_the_two_shares_most_common_first(self):
        documents = [["every", "half", "rare"]] + [["every", "half"]] * 4 + [["every"]] * 5
        self.assertEqual(words.vocabulary(documents, least=0.2, most=0.9), ["half"])
        self.assertEqual(words.vocabulary(documents, least=0.1, most=1.0), ["every", "half", "rare"])
        self.assertEqual(words.vocabulary(documents, least=0.1, most=1.0, top=2), ["every", "half"])

    def test_a_word_counts_once_per_document_and_ties_are_alphabetical(self):
        documents = [["zeta", "zeta", "zeta", "alpha"], ["alpha", "zeta"], ["other"]]
        self.assertEqual(words.vocabulary(documents, least=0.5, most=1.0), ["alpha", "zeta"])
        with self.assertRaisesRegex(ValueError, "no document"):
            words.vocabulary([])


class MatrixTest(unittest.TestCase):
    def test_rows_are_damped_counts_scaled_to_length_one(self):
        made = words.matrix([["a", "a", "a", "b", "x"], ["x", "y"], ["b"]], ["a", "b"])
        expected = np.array([np.log(4), np.log(2)]) / np.hypot(np.log(4), np.log(2))
        np.testing.assert_allclose(made[0], expected, rtol=1e-6)
        np.testing.assert_allclose(made[1], [0.0, 0.0])                 # none of the words: zeros, not an error
        np.testing.assert_allclose(made[2], [0.0, 1.0])
        self.assertEqual(made.shape, (3, 2))


class FitTest(unittest.TestCase):
    def test_the_words_that_move_the_target_get_the_weights_and_new_documents_are_ranked(self):
        documents, target = made_up()
        reader = words.fit(documents[:300], target[:300], penalty=0.001, least=0.05, most=0.9)
        vocabulary, weights, _ = reader
        weight = dict(zip(vocabulary, weights))
        self.assertGreater(weight["record"], 5 * max(abs(value) for word, value in weight.items() if word.startswith("filler")))
        self.assertLess(weight["impairment"], -weight["record"] / 2)
        scores = words.score(documents[300:], reader)
        self.assertGreater(np.corrcoef(scores, target[300:])[0, 1], 0.8)

    def test_counted_documents_read_the_same_as_lists_of_words(self):
        from collections import Counter
        documents, target = made_up(n=120)
        counted = [Counter(document) for document in documents]
        listed = words.fit(documents, target, penalty=0.01, least=0.05, most=0.9)
        tallied = words.fit(counted, target, penalty=0.01, least=0.05, most=0.9)
        self.assertEqual(listed[0], tallied[0])
        np.testing.assert_allclose(listed[1], tallied[1])
        np.testing.assert_allclose(words.score(counted, listed), words.score(documents, tallied))

    def test_the_weights_are_the_ridge_solution(self):
        documents, target = made_up(n=150)
        vocabulary, weights, middle = words.fit(documents, target, penalty=0.02, least=0.05, most=0.9)
        rows = words.matrix(documents, vocabulary).astype(float)
        np.testing.assert_allclose(middle, rows.mean(axis=0))
        centred, wanted = rows - rows.mean(axis=0), target - target.mean()
        # least squares on the rows with sqrt(penalty * n) * identity stacked under them is the same problem
        stacked = np.vstack([centred, np.sqrt(0.02 * len(documents)) * np.eye(len(vocabulary))])
        expected = np.linalg.lstsq(stacked, np.r_[wanted, np.zeros(len(vocabulary))], rcond=None)[0]
        np.testing.assert_allclose(weights, expected, atol=1e-9)
        np.testing.assert_allclose(words.score(documents, (vocabulary, weights, middle)), centred @ weights, atol=1e-12)

    def test_a_score_of_zero_is_the_average_document_and_the_penalty_pulls_weights_in(self):
        documents, target = made_up()
        loose = words.fit(documents, target, penalty=0.001, least=0.05, most=0.9)
        tight = words.fit(documents, target, penalty=10.0, least=0.05, most=0.9)
        self.assertAlmostEqual(words.score(documents, loose).mean(), 0.0, places=8)
        self.assertLess(np.abs(tight[1]).max(), np.abs(loose[1]).max() / 100)
        twice = words.fit(documents + documents, np.r_[target, target], penalty=0.001, least=0.05, most=0.9)
        np.testing.assert_allclose(twice[1], loose[1], atol=1e-6)           # the penalty is per document

    def test_bad_calls_are_refused(self):
        documents, target = made_up(n=20)
        with self.assertRaisesRegex(ValueError, "one known target"):
            words.fit(documents, target[:-1], penalty=1.0)
        with self.assertRaisesRegex(ValueError, "one known target"):
            words.fit(documents, np.r_[target[:-1], np.nan], penalty=1.0)
        with self.assertRaisesRegex(ValueError, "penalty is positive"):
            words.fit(documents, target, penalty=0.0)
        with self.assertRaisesRegex(ValueError, "no word passes"):
            words.fit([["once"], ["twice"]] * 10, np.zeros(20), penalty=1.0, least=0.9)


if __name__ == "__main__":
    unittest.main()

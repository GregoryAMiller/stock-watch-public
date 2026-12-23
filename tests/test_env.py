import tempfile
import unittest
from pathlib import Path

from stockwatch.env import read_key


class ReadKey(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / ".env"
        self.path.write_text("# a comment\nFIRST=abc123\nQUOTED = \"with spaces\" \nEMPTY=\n"
                             "URL=https://example.com/?a=b\n", encoding="utf-8")

    def test_reads_a_value(self):
        self.assertEqual(read_key("FIRST", self.path), "abc123")

    def test_strips_quotes_and_spaces(self):
        self.assertEqual(read_key("QUOTED", self.path), "with spaces")

    def test_keeps_an_equals_sign_inside_the_value(self):
        self.assertEqual(read_key("URL", self.path), "https://example.com/?a=b")

    def test_missing_key_names_the_key(self):
        with self.assertRaisesRegex(KeyError, "ABSENT"):
            read_key("ABSENT", self.path)

    def test_empty_value_counts_as_missing(self):
        with self.assertRaisesRegex(KeyError, "EMPTY"):
            read_key("EMPTY", self.path)

    def test_errors_never_show_any_value(self):
        for name in ("ABSENT", "EMPTY"):
            with self.assertRaises(KeyError) as caught:
                read_key(name, self.path)
            for value in ("abc123", "with spaces", "example.com"):
                self.assertNotIn(value, repr(caught.exception))

    def test_byte_order_mark_does_not_hide_the_first_key(self):
        self.path.write_text("FIRST=abc123\n", encoding="utf-8-sig")
        self.assertEqual(read_key("FIRST", self.path), "abc123")

    def test_wrong_encoding_is_reported_without_the_contents(self):
        self.path.write_bytes("FIRST=abc123\nNAME=café\n".encode("cp1252"))
        with self.assertRaises(ValueError) as caught:
            read_key("FIRST", self.path)
        self.assertNotIn("abc123", repr(caught.exception))
        # the decode error holds the whole file, so it must not ride along as the cause
        self.assertIsNone(caught.exception.__cause__)
        self.assertTrue(caught.exception.__suppress_context__)

    def test_missing_file_says_what_to_do(self):
        with self.assertRaisesRegex(FileNotFoundError, "copy .env.example"):
            read_key("FIRST", self.path.with_name("nowhere"))


if __name__ == "__main__":
    unittest.main()

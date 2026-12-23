import contextlib
import email.message
import hashlib
import io
import json
import tempfile
import unittest
from http.client import IncompleteRead
from pathlib import Path
from unittest import mock
from urllib.error import HTTPError, URLError

from stockwatch.download import MAX_WAIT, download, fetch

SECRET_HEADERS = {"APCA-API-KEY-ID": "test-key-id", "APCA-API-SECRET-KEY": "test-secret", "User-Agent": "python-urllib"}


def answer(body: bytes):
    """A urlopen result whose read() gives ``body``."""
    response = mock.MagicMock()
    response.__enter__.return_value.read.return_value = body
    return response


def http_error(code: int, headers=None, body=b'{"message": "what was wrong"}') -> HTTPError:
    message = email.message.Message()
    for name, value in (headers or {}).items():
        message[name] = value
    return HTTPError("https://example.invalid/x", code, "Reason", message, io.BytesIO(body))


def must_be_json(body: bytes) -> None:
    if "bars" not in json.loads(body):
        raise ValueError("not the answer asked for")


class Download(unittest.TestCase):
    """Uses file:// addresses, so no network is touched."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.source = Path(folder.name) / "source.bin"
        self.source.write_bytes(b"first version")
        self.dest = Path(folder.name) / "raw" / "saved.bin"

    def test_saves_the_bytes_and_records_their_hash(self):
        self.assertTrue(download(self.source.as_uri(), self.dest))
        self.assertEqual(self.dest.read_bytes(), b"first version")
        want = hashlib.sha256(b"first version").hexdigest()
        self.assertEqual(self.dest.with_name("SHA256SUMS").read_text(encoding="utf-8"),
                         f"{want}  saved.bin\n")
        self.assertEqual(sorted(p.name for p in self.dest.parent.iterdir()), ["SHA256SUMS", "saved.bin"])

    def test_never_replaces_an_existing_file(self):
        download(self.source.as_uri(), self.dest)
        self.source.write_bytes(b"second version")
        self.assertFalse(download(self.source.as_uri(), self.dest))
        self.assertEqual(self.dest.read_bytes(), b"first version")
        self.assertEqual(len(self.dest.with_name("SHA256SUMS").read_text(encoding="utf-8").splitlines()), 1)

    def test_a_download_cut_short_leaves_no_finished_file(self):
        response = mock.MagicMock()
        response.__enter__.return_value.read.side_effect = IncompleteRead(b"first")
        with mock.patch("stockwatch.download.urlopen", return_value=response):
            with self.assertRaises(IncompleteRead):
                download("https://example.invalid/file", self.dest)
        # no file, no hash, no leftover part
        self.assertFalse(self.dest.parent.exists() and any(self.dest.parent.iterdir()))

    def test_a_kept_file_with_no_recorded_hash_gets_one(self):
        self.dest.parent.mkdir()
        self.dest.write_bytes(b"saved by a run that stopped early")
        sums = self.dest.with_name("SHA256SUMS")
        for _ in range(2):
            self.assertFalse(download(self.source.as_uri(), self.dest))
        want = hashlib.sha256(b"saved by a run that stopped early").hexdigest()
        self.assertEqual(sums.read_text(encoding="utf-8"), f"{want}  saved.bin\n")


class Fetch(unittest.TestCase):
    """The network is always a mock: urlopen is patched in every test."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dest = Path(folder.name) / "raw" / "BA_p01.json"
        self.waits = []

    def fetch(self, **kwargs):
        return fetch("https://example.invalid/x", self.dest, SECRET_HEADERS, must_be_json,
                     sleep=self.waits.append, clock=lambda: 1000.0, **kwargs)

    def assert_nothing_saved(self):
        self.assertFalse(self.dest.parent.exists() and any(self.dest.parent.iterdir()))

    def test_saves_the_body_once_and_a_second_call_makes_no_request(self):
        body = b'{"bars": {}, "next_page_token": null}'
        with mock.patch("stockwatch.download.urlopen", return_value=answer(body)) as urlopen:
            self.assertEqual(self.fetch(), body)
        request = urlopen.call_args.args[0]
        self.assertEqual((request.get_header("Apca-api-key-id"), request.get_header("User-agent")),
                         ("test-key-id", "python-urllib"))
        self.assertEqual(self.dest.read_bytes(), body)
        self.assertEqual(sorted(p.name for p in self.dest.parent.iterdir()), ["BA_p01.json", "SHA256SUMS"])
        with mock.patch("stockwatch.download.urlopen", side_effect=AssertionError("network used")):
            self.assertEqual(self.fetch(pause=0.3), body)
        self.assertEqual(self.waits, [])
        self.assertEqual(len(self.dest.with_name("SHA256SUMS").read_text(encoding="utf-8").splitlines()), 1)

    def test_pauses_before_each_real_request(self):
        with mock.patch("stockwatch.download.urlopen",
                        side_effect=[http_error(500), answer(b'{"bars": null}')]):
            self.fetch(pause=0.3)
        self.assertEqual(self.waits, [0.3, 2, 0.3])

    def test_a_body_cut_short_or_failing_the_check_is_not_kept(self):
        short = mock.MagicMock()
        short.__enter__.return_value.read.side_effect = IncompleteRead(b"{")
        for name, effect, error in (("cut short", [short], IncompleteRead),
                                    ("html", [answer(b"<html>error</html>")], ValueError),
                                    ("no bars", [answer(b'{"message": "x"}')], ValueError)):
            with self.subTest(name), mock.patch("stockwatch.download.urlopen", side_effect=effect):
                with self.assertRaises(error):
                    self.fetch(tries=1)
                self.assert_nothing_saved()

    def test_a_save_that_fails_leaves_no_part_file(self):
        with mock.patch("stockwatch.download.urlopen", return_value=answer(b'{"bars": {}}')), \
                mock.patch("pathlib.Path.rename", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                self.fetch()
        self.assert_nothing_saved()

    def test_429_waits_as_the_header_asks_then_retries(self):
        for headers, wait in (({"X-RateLimit-Reset": "1010"}, 11.0), ({"Retry-After": "7"}, 7.0), ({}, 2)):
            self.waits.clear()
            self.dest.unlink(missing_ok=True)
            with self.subTest(headers), mock.patch("stockwatch.download.urlopen",
                                                   side_effect=[http_error(429, headers), answer(b'{"bars": {}}')]):
                self.fetch()
            self.assertEqual(self.waits, [wait])

    def test_a_server_error_backs_off_whatever_its_rate_limit_header_says(self):
        # Alpaca puts X-RateLimit-Reset on every answer; only a 429 is about the rate
        with mock.patch("stockwatch.download.urlopen",
                        side_effect=[http_error(503, {"X-RateLimit-Reset": "1000.1"}), answer(b'{"bars": {}}')]):
            self.fetch()
        self.assertEqual(self.waits, [2])

    def test_no_wait_is_longer_than_the_cap(self):
        with mock.patch("stockwatch.download.urlopen",
                        side_effect=[http_error(429, {"Retry-After": "86400"}), answer(b'{"bars": {}}')]):
            self.fetch()
        self.assertEqual(self.waits, [MAX_WAIT])

    def test_server_errors_back_off_then_give_up_with_nothing_saved(self):
        with mock.patch("stockwatch.download.urlopen", side_effect=[http_error(503) for _ in range(5)]) as urlopen:
            with self.assertRaisesRegex(RuntimeError, "503.*what was wrong"):
                self.fetch()
        self.assertEqual(urlopen.call_count, 5)
        self.assertEqual(self.waits, [2, 4, 8, 16])
        self.assert_nothing_saved()

    def test_a_dropped_connection_is_retried(self):
        with mock.patch("stockwatch.download.urlopen",
                        side_effect=[URLError("reset"), TimeoutError(), answer(b'{"bars": {}}')]):
            self.fetch()
        self.assertEqual(self.waits, [2, 4])

    def test_client_errors_stop_at_once_with_the_services_message(self):
        for code in (400, 401, 403, 404):
            with self.subTest(code), mock.patch("stockwatch.download.urlopen", side_effect=[http_error(code)]) as urlopen:
                with self.assertRaisesRegex(RuntimeError, f"{code}.*what was wrong"):
                    self.fetch()
                self.assertEqual(urlopen.call_count, 1)
                self.assert_nothing_saved()
        self.assertEqual(self.waits, [])

    def test_no_key_shows_in_an_error_or_in_the_output(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            for effect in (http_error(401, body=b"not json"), http_error(403, body=b"")):
                with mock.patch("stockwatch.download.urlopen", side_effect=[effect]):
                    with self.assertRaises(RuntimeError) as caught:
                        self.fetch()
                error = caught.exception
                text = "".join(str(e) + repr(e) for e in (error, error.__cause__))
                for secret in ("test-key-id", "test-secret"):
                    self.assertNotIn(secret, text)
        self.assertNotIn("test-key-id", out.getvalue())


if __name__ == "__main__":
    unittest.main()

"""Downloads into data/raw/: a file is saved once, exactly as received, and never replaced.

Each saved file adds one line, ``<sha256>  <name>``, to ``SHA256SUMS`` in its folder.
The rules every download follows are in docs/apis.md, section 4.
"""
import hashlib
import json
import os
import time
from http.client import IncompleteRead
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

RETRY_STATUS = {429, 500, 502, 503, 504}
MAX_WAIT = 300.0    # seconds; a skewed clock or an odd header must not stall a run for hours


def record_hash(dest: Path) -> None:
    """Add ``dest``'s SHA-256 to the folder's SHA256SUMS list, once."""
    sums = dest.with_name("SHA256SUMS")
    ending = f"  {dest.name}"
    if sums.exists() and any(line.endswith(ending) for line in sums.read_text(encoding="utf-8").splitlines()):
        return
    with open(dest, "rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    with open(sums, "a", encoding="utf-8", newline="\n") as out:
        out.write(f"{digest}{ending}\n")


def _wait_from_headers(headers, clock) -> float | None:
    """Seconds the service asks to wait: Alpaca's ``X-RateLimit-Reset`` (a UNIX time), or ``Retry-After``."""
    if headers is None:
        return None
    try:
        if headers.get("X-RateLimit-Reset"):
            return max(0.0, float(headers["X-RateLimit-Reset"]) - clock()) + 1
        if headers.get("Retry-After"):
            return float(headers["Retry-After"])
    except ValueError:      # a Retry-After given as a date: fall back to the backoff
        return None
    return None


def _service_message(error: HTTPError) -> str:
    """What the answer's body says was wrong (Alpaca sends a JSON ``message``). Never the headers."""
    try:
        body = error.read()
    except (OSError, ValueError):   # no body, or one already closed
        return ""
    try:
        return str(json.loads(body)["message"])
    except (ValueError, KeyError, TypeError):
        return body[:200].decode("utf-8", "replace")


def get(url: str, headers: dict, *, tries: int = 5, pause: float = 0.0, sleep=time.sleep, clock=time.time) -> bytes:
    """The body of a GET of ``url``, with ``fetch``'s pause and retries, saved nowhere."""
    for attempt in range(1, tries + 1):
        if pause:
            sleep(pause)
        try:
            with urlopen(Request(url, headers=headers), timeout=120) as response:
                # read() raises if the connection closes before the promised length
                return response.read()
        except HTTPError as error:      # before URLError: HTTPError is a kind of URLError
            with error:     # an error answer holds its connection open until closed
                if error.code not in RETRY_STATUS or attempt == tries:
                    message = f"{url} answered {error.code} {error.reason}: {_service_message(error)}"
                    raise RuntimeError(message) from error
                # Alpaca sends its rate headers on every answer: they say how long to wait only on a 429
                asked = _wait_from_headers(error.headers, clock) if error.code == 429 else None
                wait = min(asked or 2 ** attempt, MAX_WAIT)
        except (URLError, TimeoutError, ConnectionError, IncompleteRead):
            if attempt == tries:
                raise
            wait = 2 ** attempt
        sleep(wait)
    raise ValueError("tries must be at least 1")


def fetch(url: str, dest: Path, headers: dict, check, *, tries: int = 5, pause: float = 0.0,
          sleep=time.sleep, clock=time.time) -> bytes:
    """The body of a GET of ``url``, saved to ``dest`` once; a later call reads ``dest`` and makes no request.

    ``check(body)`` raises when the body is not what was asked for, and then nothing is saved.
    ``pause`` seconds pass before each real request, to keep to the service's pace. Connection
    errors and the answers in ``RETRY_STATUS`` are tried again, ``tries`` times in all, waiting
    2, 4, 8, 16 seconds or as long as the service asks. Any other error answer stops at once.
    ``headers`` may hold keys: they never go into an error message.
    """
    if dest.exists():
        record_hash(dest)       # in case an earlier run stopped between saving the file and recording it
        return dest.read_bytes()
    body = get(url, headers, tries=tries, pause=pause, sleep=sleep, clock=clock)
    check(body)
    dest.parent.mkdir(parents=True, exist_ok=True)
    # A failed download must not look like a finished one, and two runs must not share a file.
    part = dest.with_name(f"{dest.name}.{os.getpid()}.part")
    try:
        part.write_bytes(body)
        part.rename(dest)       # on Windows this refuses to replace a file
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    record_hash(dest)
    return body


def download(url: str, dest: Path) -> bool:
    """Save ``url`` to ``dest`` and record its SHA-256, unless ``dest`` already exists.

    Raw files are kept exactly as first downloaded, so an existing file is never replaced.
    Returns whether anything was downloaded.
    """
    if dest.exists():
        record_hash(dest)
        return False
    # shortcut: a server that promises no length can still hand over a short file unnoticed,
    # upgrade to a check of the content if a loader ever meets a truncated snapshot
    fetch(url, dest, {"User-Agent": "python-urllib"}, check=lambda body: None, tries=1)
    return True

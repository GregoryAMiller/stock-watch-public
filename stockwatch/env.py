"""Read API keys and contact details from the project's .env file."""
from pathlib import Path

ENV_PATH = Path(__file__).resolve().parents[1] / ".env"


def read_key(name: str, path: Path = ENV_PATH) -> str:
    """Value of ``name`` from a file of ``NAME=value`` lines.

    Raises when the file or the key is missing or the value is empty. The value is returned
    to the caller only: it is never printed, logged or put in an error message.
    """
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; copy .env.example to .env and set {name}")
    try:
        # utf-8-sig: Windows editors and PowerShell put a byte-order mark before the first key
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except UnicodeDecodeError:
        # "from None": the original error carries the file's whole contents
        raise ValueError(f"{path} is not UTF-8 text; save it again as UTF-8") from None
    # shortcut: plain NAME=value lines only, first match wins; no "export", no comment after a value.
    # Upgrade if a key that is in the file is reported missing or is rejected by its service.
    for line in lines:
        key, _, value = line.partition("=")
        if key.strip() == name:
            value = value.strip().strip("'\"")
            if value:
                return value
    raise KeyError(f"{name} is not set in {path}")

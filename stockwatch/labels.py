"""Labels for candidate calls (task A3). So far only the rule for media outlets.

If the owner takes media outlets out of A3 (docs/runbooks/stage1_calls.md, "Media outlets, either
way"), a candidate whose matched words are all outlet wordings gets a rule label, ``reject`` with
reason ``out_of_scope``, and no agent labels it. Rows naming a media company itself or a brand
that is not news (Comcast, Disney, AT&T, HBO) are not outlet-only and stay in.
"""
import pandas as pd

# Every outlet wording in the candidates' matched words on 2026-12-04. An outlet added to the
# alias table must be added here.
OUTLET_WORDINGS = (
    "Fox", "FoxNews", "@FoxNews", "@FoxBusiness", "CNN", "@CNN", "NBC", "@NBC", "@NBCNews", "MSNBC", "@MSNBC",
    "MSDNC", "CNBC", "@CNBC", "MS NOW", "MSNOW", "ABC", "@ABC", "@ABCNews", "CBS", "@CBS", "@CBSNews",
    "New York Times", "NYTimes", "NYT", "N.Y. Times", "Wall Street Journal", "WSJ", "New York Post", "NY Post",
    "@nypost", "@newyorkpost", "Newsmax", "Sinclair", "Nexstar", "Tegna", "Reuters",
)
_OUTLETS = {wording.casefold() for wording in OUTLET_WORDINGS}


def outlet_only(matched: pd.Series) -> pd.Series:
    """True where every wording in ``matched`` (joined by " | ") is an outlet, compared case-folded."""
    return matched.map(lambda words: all(word.casefold() in _OUTLETS for word in words.split(" | ")))

"""Team identity for the strength (Elo) rating: one key per franchise or national side.

Cricsheet and Cricbuzz spell some names differently, and franchises get renamed. Only renames that are
certain are merged here; anything not listed keeps its own name (and its own rating history), which
costs a little accuracy but never invents a link between two different teams.
"""
from __future__ import annotations

import re

_ALIASES = {
    # IPL
    "royal challengers bangalore": "royal challengers bengaluru",
    "delhi daredevils": "delhi capitals",
    "kings xi punjab": "punjab kings",
    "rising pune supergiants": "rising pune supergiant",
    # ILT20, CPL
    "sharjah warriorz": "sharjah warriors",
    "st lucia zouks": "st lucia kings", "st lucia stars": "st lucia kings",
    "barbados tridents": "barbados royals",
    "trinidad & tobago red steel": "trinbago knight riders", "trinidad and tobago red steel": "trinbago knight riders",
    # national sides: Cricbuzz short forms vs Cricsheet full names
    "usa": "united states of america", "united states": "united states of america",
    "uae": "united arab emirates", "png": "papua new guinea",
}


def canon(name: str | None) -> str | None:
    if not name:
        return None
    k = re.sub(r"\s+", " ", name.strip().lower())
    return _ALIASES.get(k, k)

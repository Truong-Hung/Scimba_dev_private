"""``scimba.xp`` names: every name the sources use exists on both backends."""

import pathlib
import re

import scimba

SRC = pathlib.Path(scimba.__file__).resolve().parent.parent


def _used_names() -> set[str]:
    names: set[str] = set()
    for path in SRC.rglob("*.py"):
        names |= set(re.findall(r"\bxp\.([A-Za-z_][A-Za-z0-9_]*)", path.read_text()))
    return names


def test_every_xp_name_used_in_src_exists():
    missing = sorted(n for n in _used_names() if not hasattr(scimba.xp, n))
    assert not missing, f"scimba.xp lacks (backend {scimba.get_backend()}): {missing}"

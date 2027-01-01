import re

from scimba_common.version import __version__


def test_version_is_a_plain_release_string():
    # The version is read back by a regex, both by setuptools
    # (pyproject.toml, dynamic attr) and by scripts/update_spack_recipe.py,
    # so it must stay a bare X.Y.Z with no prefix, suffix or quotes.
    assert re.fullmatch(r"\d+\.\d+\.\d+", __version__)

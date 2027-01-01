"""Keep codemeta.json consistent with the package version and with NumPEx.

``src/scimba_common/version.py`` is the only authored version: the packaging
metadata, the documentation and the release scripts all derive from it. The
``version`` and the dates of ``codemeta.json`` are the one place where the
release number is written twice, so the bump commit updates that file too and
these tests refuse a merge when it was forgotten.

The NumPEx software catalog imports a project from its codemeta file, reading
``name``, ``description`` and a ``numpex-catalog:annotatedLink`` entry per link
role. A wrong role name does not fail there: it silently empties the catalog
field, which is why the expected role names are checked here.
"""

import json
from datetime import date
from pathlib import Path

from scimba_common.version import __version__

CODEMETA_PATH = Path(__file__).parent.parent.parent / "codemeta.json"

NUMPEX_NAMESPACE = "https://numpex.github.io/sw-catalog/terms-1.0/index.jsonld#"

#: The roles the NumPEx catalog reads, per
#: ``documentation/codemeta-mapping.md`` in ``numpex/sw-catalog``.
NUMPEX_ROLES = (
    "numpex-catalog:documentation",
    "numpex-catalog:discussion",
    "numpex-catalog:spack_package",
)


def load_codemeta():
    return json.loads(CODEMETA_PATH.read_text(encoding="utf-8"))


def test_codemeta_version_matches_the_package_version():
    assert load_codemeta()["version"] == __version__


def test_codemeta_dates_are_iso_dates_not_in_the_future():
    codemeta = load_codemeta()
    for key in ("dateCreated", "dateModified", "datePublished"):
        assert date.fromisoformat(codemeta[key]) <= date.today(), key


def test_codemeta_follows_the_numpex_catalog_conventions():
    codemeta = load_codemeta()

    assert isinstance(codemeta["@context"], list)
    namespaces = [entry for entry in codemeta["@context"] if isinstance(entry, dict)]
    assert namespaces[0]["numpex-catalog"] == NUMPEX_NAMESPACE
    assert codemeta["@type"] in ("SoftwareSourceCode", "SoftwareApplication")

    links = codemeta["numpex-catalog:annotatedLink"]
    roles = {link["roleName"] for link in links}
    assert set(NUMPEX_ROLES) <= roles
    for link in links:
        assert link["url"].startswith("https://"), link

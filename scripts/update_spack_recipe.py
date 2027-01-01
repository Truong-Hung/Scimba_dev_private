"""Update the py-scimba Spack recipe on new releases and optionally open a PR."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import tempfile
import urllib.request
from pathlib import Path

SPACK_PACKAGE_RELPATH = Path("repos/spack_repo/builtin/packages/py_scimba/package.py")


def read_project_version(repo_root: Path) -> str:
    """Read the project version from src/scimba_common/version.py.

    Args:
        repo_root: Root directory of the Scimba repository.

    Returns:
        The version string declared in src/scimba_common/version.py.

    Raises:
        RuntimeError: If __version__ cannot be found.
    """
    version_file = repo_root / "src" / "scimba_common" / "version.py"
    content = version_file.read_text(encoding="utf-8")
    match = re.search(r'__version__\s*=\s*["\']([^"\']+)["\']', content)
    if not match:
        raise RuntimeError(f"Could not find __version__ in {version_file}")
    return match.group(1)


def compute_sha256(file_path: Path) -> str:
    """Compute the SHA-256 hex digest of a file.

    Args:
        file_path: Path to the file to hash.

    Returns:
        Lowercase hexadecimal SHA-256 digest.
    """
    digest = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_pypi_sha256(version: str) -> str:
    """Fetch the sdist SHA-256 digest for a published version from the PyPI JSON API.

    Args:
        version: Version string published on PyPI (without leading 'v').

    Returns:
        Lowercase hexadecimal SHA-256 digest recorded by PyPI.

    Raises:
        RuntimeError: If no sdist tarball is found on PyPI for the given version.
    """
    url = f"https://pypi.org/pypi/scimba/{version}/json"
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    for entry in data.get("urls", []):
        if entry.get("packagetype") == "sdist":
            return str(entry["digests"]["sha256"])
    raise RuntimeError(f"No sdist entry found on PyPI for scimba=={version}")


def insert_version_in_recipe(content: str, version: str, sha256: str) -> str:
    """Insert or update a version entry in a Spack package.py file.

    Args:
        content: Current contents of package.py.
        version: Version string to insert (without leading 'v').
        sha256: SHA-256 hex digest of the source tarball.

    Returns:
        Updated contents of package.py.

    Raises:
        RuntimeError: If no existing version() declaration is found in package.py.
    """
    new_line = f'    version("{version}", sha256="{sha256}")'

    existing_pattern = re.compile(
        rf'^(\s*version\(\s*"{re.escape(version)}"\s*,\s*sha256\s*=\s*"[0-9a-fA-F]+"\s*\))',
        re.MULTILINE,
    )
    if existing_pattern.search(content):
        return existing_pattern.sub(new_line, content, count=1)

    first_version_pattern = re.compile(
        r'^[ \t]*version\(\s*"[^"]+"\s*,[^\n]*\)\n',
        re.MULTILINE,
    )
    match = first_version_pattern.search(content)
    if not match:
        raise RuntimeError("Could not find any version(...) line in package.py")

    insert_pos = match.start()
    return content[:insert_pos] + new_line + "\n" + content[insert_pos:]


def open_github_pull_request(
    target_repo: str,
    head_ref: str,
    base_branch: str,
    version: str,
    token: str,
) -> str:
    """Create a Pull Request on GitHub via the REST API.

    Args:
        target_repo: Target repository in 'owner/repo' format.
        head_ref: Head reference in 'fork_owner:branch' format.
        base_branch: Target base branch name (typically 'develop').
        version: Released version string.
        token: GitHub personal access token.

    Returns:
        The URL of the created Pull Request.
    """
    url = f"https://api.github.com/repos/{target_repo}/pulls"
    payload = json.dumps(
        {
            "title": f"py-scimba: add v{version}",
            "head": head_ref,
            "base": base_branch,
            "body": (
                f"Add `py-scimba@{version}` release checksum.\n\n"
                f"Triggered automatically from the Scimba `v{version}` "
                f"release pipeline."
            ),
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        method="POST",
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "X-GitHub-Api-Version": "2022-11-28",
            "Content-Type": "application/json",
            "User-Agent": "scimba-release-bot",
        },
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return str(data["html_url"])


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed CLI namespace.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--version",
        default=None,
        help="Version string (defaults to CI_COMMIT_TAG or version.py).",
    )
    parser.add_argument(
        "--sdist",
        type=Path,
        default=None,
        help="Path to the built sdist tarball (dist/scimba-<version>.tar.gz).",
    )
    parser.add_argument(
        "--sha256",
        default=None,
        help="Explicit SHA-256 hex digest (skips reading the sdist file).",
    )
    parser.add_argument(
        "--spack-packages-dir",
        type=Path,
        default=None,
        help="Use a local clone of spack-packages instead of cloning from GitHub.",
    )
    parser.add_argument(
        "--fork-repo",
        default=os.environ.get("SPACK_FORK_REPO", "boileaum/spack-packages"),
        help="GitHub fork in 'owner/repo' format used to push the PR branch.",
    )
    parser.add_argument(
        "--target-repo",
        default=os.environ.get("SPACK_TARGET_REPO", "spack/spack-packages"),
        help="GitHub upstream repo in 'owner/repo' format where the PR is opened.",
    )
    parser.add_argument(
        "--base-branch",
        default="develop",
        help="Base branch on the target repository (default: develop).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Update the recipe in a temporary checkout and print git diff.",
    )
    return parser.parse_args()


def main() -> None:
    """Entry point for updating py-scimba in spack-packages."""
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]

    raw_version = (
        args.version
        or os.environ.get("CI_COMMIT_TAG")
        or read_project_version(repo_root)
    )
    version = raw_version.lstrip("v")

    if args.sha256:
        sha256 = args.sha256
    else:
        sdist_path = args.sdist or (repo_root / "dist" / f"scimba-{version}.tar.gz")
        if sdist_path.is_file():
            sha256 = compute_sha256(sdist_path)
        else:
            print(f"No local sdist at {sdist_path}, querying PyPI JSON API...")
            sha256 = fetch_pypi_sha256(version)

    print(f"Release version : {version}")
    print(f"Tarball SHA-256 : {sha256}")

    token = os.environ.get("GITHUB_SPACK_TOKEN", "")
    dry_run = args.dry_run or not token

    with tempfile.TemporaryDirectory(prefix="spack-packages-") as tmp_dir:
        if args.spack_packages_dir is not None:
            checkout_dir = args.spack_packages_dir.resolve()
        else:
            checkout_dir = Path(tmp_dir) / "spack-packages"
            upstream_url = f"https://github.com/{args.target_repo}.git"
            print(f"Cloning {upstream_url} (branch: {args.base_branch})...")
            subprocess.run(
                [
                    "git",
                    "clone",
                    "--depth=1",
                    "--branch",
                    args.base_branch,
                    upstream_url,
                    str(checkout_dir),
                ],
                check=True,
            )

        package_py = checkout_dir / SPACK_PACKAGE_RELPATH
        original = package_py.read_text(encoding="utf-8")
        updated = insert_version_in_recipe(original, version, sha256)
        package_py.write_text(updated, encoding="utf-8")

        diff = subprocess.run(
            ["git", "-C", str(checkout_dir), "diff", str(SPACK_PACKAGE_RELPATH)],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        print("\n--- git diff on spack-packages ---")
        print(diff or "(no changes: version and sha256 already present)")

        if dry_run:
            print("Dry-run mode (or GITHUB_SPACK_TOKEN not set): skipping push and PR.")
            return

        if not diff:
            print(f"Version {version} is already up to date in {args.target_repo}.")
            return

        branch_name = f"py-scimba-{version}"
        subprocess.run(
            ["git", "-C", str(checkout_dir), "checkout", "-b", branch_name],
            check=True,
        )
        subprocess.run(
            [
                "git",
                "-C",
                str(checkout_dir),
                "-c",
                "user.name=Scimba Release Bot",
                "-c",
                "user.email=scimba-release-bot@scimba.org",
                "commit",
                "-m",
                f"py-scimba: add v{version}",
                "--",
                str(SPACK_PACKAGE_RELPATH),
            ],
            check=True,
        )

        fork_push_url = (
            f"https://x-access-token:{token}@github.com/{args.fork_repo}.git"
        )
        subprocess.run(
            [
                "git",
                "-C",
                str(checkout_dir),
                "push",
                "--force",
                fork_push_url,
                f"HEAD:refs/heads/{branch_name}",
            ],
            check=True,
        )

        fork_owner = args.fork_repo.split("/")[0]
        head_ref = f"{fork_owner}:{branch_name}"
        pr_url = open_github_pull_request(
            target_repo=args.target_repo,
            head_ref=head_ref,
            base_branch=args.base_branch,
            version=version,
            token=token,
        )
        print(f"Opened Pull Request: {pr_url}")


if __name__ == "__main__":
    main()

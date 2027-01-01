# Contribution Guidelines

Thank you for considering contributing to Scimba project! We appreciate your interest
and support. This guide will help you get started with the contribution process.

## Always start by opening an issue

Before you start working on a pull request, you should always [open an issue](-/issues)
first (consider [this blog article](https://about.gitlab.com/blog/2016/03/03/start-with-an-issue/)).
This allows us to discuss your proposed changes before you invest a lot of time and
effort.
It also allows us to coordinate if multiple people are interested in working on the same
thing.

Please follow these steps:

- Using the search function of this issue page, you can check if someone else has
  already opened an issue for the same topic.
- When you open an issue, provide a clear description of the problem you want to solve
  or the feature you want to add.
- Select the appropriates issue tags.
- Mention the names of people you want to be involved in the discussion by using the
  `@` symbol.

## Create a feature branch

GitLab workflow: [Feature Branch Workflow](https://docs.gitlab.com/ee/topics/gitlab_flow.html#feature-branch-workflow)
We recommend that you create a new branch for each merge request.
The easiest way to do this is to create a MR from the issue you created in the previous
step by clicking on the "Create merge request" button and selecting "Create a new branch
for this merge request".
Choose the `develop` branch as the target branch for your merge request.

## Coding rules

Scimba coding rules are defined in the documentation: follow the
[developer's guide](https://scimba.gitlab.io/scimba/develop/setup.html).
Please make sure to follow them to ensure consistency and maintainability of the
codebase.

## Licensing

Scimba is released under the MIT licence, identified by its SPDX identifier in
`pyproject.toml` (PEP 639: `license = "MIT"`) and in `codemeta.json`.

The copyright and the licence of every file are declared once, in `REUSE.toml`,
and the canonical licence texts live in `LICENSES/`. Do not add a copyright or
`SPDX-License-Identifier` header to a new file, and do not edit `LICENSES/`: add
a pattern to `REUSE.toml` instead. `reuse lint`, run by the pre-commit hooks,
checks that every tracked file is covered.

## Release process

Scimba uses [semantic versioning](https://semver.org/).
The release process is automated using [GitLab CI/CD](https://docs.gitlab.com/ee/ci/).

Releasing steps:

1. Ensure that all tests pass and that the code is properly documented (the pre-commit
   hooks should help you with that).
2. Update the `CHANGELOG.md` file with a summary of the changes made in the new version.
3. Update the version number according to semantic versioning rules: in
   `src/scimba_common/version.py`, which is the only place the package version is
   written, and in `codemeta.json`, where the `version` and `dateModified` fields
   mirror it. `tests/test_common/test_codemeta.py` fails when the two disagree.
4. Commit the changes to the `develop` branch with a message like "Bump version
   to x.y.z".
5. Merge the `develop` branch into the `main` branch using a merge request: the
   documentation site will be automatically updated.
6. Tag the merge commit with the new version number (e.g., `v1.0.0`) using the GitLab
   web interface. The tag message should correspond to the new entry in the `CHANGELOG.md`.
7. The CI/CD pipeline will automatically build and publish the new version to PyPI and
   update the documentation.

### Maintenance hotfixes

While `develop` holds work that is not ready to be published, fixes reach the stable
branch directly: branch the hotfix from `main` and open a merge request targeting `main`.

Merging into `main` publishes nothing; PyPI, Spack and the GitLab release follow the tag
only. A hotfix that changes behaviour takes a patch version (1.5.1), with the bump of
`src/scimba_common/version.py` and of `codemeta.json` and its own `## [x.y.z]` section in
`CHANGELOG.md`; a fix to the documentation or to the metadata needs neither.

A release branch is cut from `develop`, so merge `main` into it before tagging, otherwise
the published tree is missing the hotfixes. That merge is expected to conflict in
`CHANGELOG.md`, where both branches describe their own `## Unreleased` entries: keep the
entries of both.

### Release schedule

There is no fixed calendar: a version is tagged when the changes merged into `develop`
form a consistent release. Recent minors are 1.4.0 (2026-10-09) and 1.5.0 (2026-11-30);
patch releases are tagged as soon as a fix is on `main`, as 1.4.1 did nine days after
1.4.0.

`main` is the stable branch and the source of the published releases; `develop` is the
integration branch, where every change lands first.

### Support for previous releases

Only the latest minor version receives bug fixes. A critical defect in the previous
minor version (wrong numerical result, data corruption, security issue, installation
failure) can be fixed by a patch release on request, at the maintainers' discretion;
earlier minor versions are not maintained.

Breaking changes follow semantic versioning. A public name that is going away is
deprecated in the release that announces it, in a `### Deprecated` section of
`CHANGELOG.md`, and removed no earlier than the next major version. Every change that
may require an edit in user code is listed in the `### Behaviour changes to check when
upgrading` section of the release that introduces it.
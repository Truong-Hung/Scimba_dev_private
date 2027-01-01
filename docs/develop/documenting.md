# Documenting

The documentation is built using [Sphinx](https://www.sphinx-doc.org/en/master/) using
the [Furo](https://github.com/pradyunsg/furo) theme.
The documentation sources are organized as follows:

- `docs/`: main documentation directory containing `.md` files (including this one).
- `docs/tutorials/` and `docs/tutorials_jax/`: see {ref}`tutorials-gallery` and
  {ref}`tutorials-gallery-jax`, in Jupyter notebook format (`.ipynb`): these notebooks
  must be added to `docs/tutorials_gallery.rst` (torch) or
  `docs/tutorials_gallery_jax.rst` (JAX).
- `docs/example_notebooks/`: the example notebooks, listed in `docs/examples_gallery.rst`.
- docstrings in the codebase located in `src/scimba_torch/`: it is automatically
  extracted using the Sphinx `autodoc` extension to generate the [API documentation](available-packages).
  `src/scimba_jax/` has no generated API reference yet: its documentation is made of
  the pages of {doc}`../scimba_jax_documentation`, the `doc_math/` pages and the
  `NOTES.md` files described below.


```{warning}
- Please read carefully this guide in order to ensure consistency and clarity in the
  documentation, otherwise your contributions might be rejected by the pre-commit hooks.
- Do not hesitate to correct existing docstrings that do not follow the recommended
  style 🙏.
```

## Build the documentation

The continuous integration job `doc` builds the documentation with warnings turned
into errors, from a clean state:

```bash
make -C docs clean   # removes the generated example indexes and _autosummary
env PYTORCH_JIT=0 sphinx-build --fail-on-warning -b html docs/ public/docs/
```

The job `website` builds the showcase website (`python website/build.py --out public`).

Build and serve the documentation locally:

```bash
sphinx-autobuild docs/ docs/build/html --watch src/
```

Go to <http://localhost:8000> and see the changes in `docs/` and `src/` directories take
effect immediately.

## Writing docstrings

When writing docstrings, follow the
[Google style guide](https://google.github.io/styleguide/pyguide.html#38-comments-and-docstrings)
for consistency and clarity.

## Recommended Google Style Format

```python
def example_function(param1: str, param2: int = 0) -> bool:
    """Short description of the function in one line.

    More detailed description if necessary, which can extend
    over multiple lines to explain the behavior.

    Args:
        param1: Description of the first parameter.
        param2: Description of the second parameter. Defaults to 0.

    Returns:
        Description of what the function returns.

    Raises:
        ValueError: When param1 is empty.
        TypeError: When param2 is not an integer.

    Example:
        >>> example_function("test", 5)
        True
    """
```

## Common Conversions

### Sphinx Style → Google

**Before (Sphinx):**

```python
"""
Function description.

:param param1: description of parameter 1
:type param1: str
:param param2: description of parameter 2
:type param2: int
:return: description of return value
:rtype: bool
:raises ValueError: when error occurs
"""
```

**After (Google):**

```python
"""Function description.

Args:
    param1: Description of parameter 1.
    param2: Description of parameter 2.

Returns:
    Description of return value.

Raises:
    ValueError: When error occurs.
"""
```

### Mixed Style → Google

**Before (mixed):**

```python
"""
Description

Parameters:
-----------
x : torch.Tensor
    coordinates
labels : torch.Tensor
    labels

Returns:
--------
torch.Tensor
    result
"""
```

**After (Google):**

```python
"""Description.

Args:
    x: Coordinates.
    labels: Labels.

Returns:
    Result.
"""
```

These conversions can be automated using tools like
[`docconvert`](https://github.com/cbillingham/docconvert) and `ruff`, but manual review
is recommended to ensure clarity and correctness.

## Main Style Rules

1. **First line**: Short description that fits on one line
2. **Blank line**: After the short description
3. **Args**: 4-space indentation, name followed by `:`
4. **Returns**: Simple description without type (type hint is sufficient)
5. **Raises**: Exception type followed by `:`
6. **No types**: Type hints in the signature are sufficient, do not repeat types in
   docstrings

## Project-specific Examples

### Classes

```python
class MyTensor:
    """Class for managing tensors with labels.

    Args:
        x: Tensor of coordinates.
        labels: Labels associated with coordinates.

    Attributes:
        x: Tensor of coordinates.
        labels: Labels of coordinates.
        dim: Dimension of the space.

    Raises:
        ValueError: If x has dimension <= 1.
    """
```

### Magic Methods

```python
def __add__(self, other):
    """Overload of the + operator.

    Args:
        other: Value or tensor to add.

    Returns:
        New LabelTensor resulting from the addition.

    Raises:
        ValueError: If labels don't match.
    """
```

### Methods with Optional Parameters
 
```python
def get_components(self, label: int | None = None) -> torch.Tensor | tuple[torch.Tensor]:
    """Retrieve tensor components.

    Args:
        label: Specific label to extract. If None, returns all components.

    Returns:
        If label specified, tensor of the selected dimension.
        If label=None, tuple of tensors for all dimensions.

    Raises:
        ValueError: If no coordinate with this label is found.
    """
```

## Tools

- If required, use [`docconvert`](https://github.com/cbillingham/docconvert) that
  converts docstrings to google style:
```bash
docconvert -o google --in-place path/to/your_file_or_directory
```
- Verification with:

    - `ruff` (and its [VSCode extension](https://marketplace.visualstudio.com/items?itemName=charliermarsh.ruff))
      that will raise errors according to the `[tool.ruff*]` section in
      `pyproject.toml`:
        ```bash
        ruff check
        ```
    - `pydoclint` (and its [VSCode extension](https://marketplace.visualstudio.com/items?itemName=boileaum.pydoclint))
      that will raise errors according to the `[tool.pydoclint]` section in `pyproject.toml`:
        ```bash
        pydoclint path/to/your_file_or_directory
        ```
- Manual review and editing until `ruff` and `pydoclint` pass without errors.
- Documentation generated with Sphinx Napoleon extension (See
    [above](#build-the-documentation)).

## Mathematical documentation (`doc_math/`) and notes

- Each `scimba_jax` module may keep bilingual (English and French) HTML pages in a
  `doc_math/` folder next to its sources: the mathematics of what the code does,
  with the same toggle on every page. A new or changed module comes with its pages
  in both languages. `python docs/scripts/build_doc_math_index.py` builds
  `src/scimba_jax/doc_math_index.html`, which links all of them, and
  `python docs/scripts/update_doc_math_refs.py` reports the references to code lines
  that went stale.
- `NOTES.md` files (and `notes/` folders) hold the design notes, the measurements and
  the plans of a module.
- The pages of the examples folders are built from their `README.md` with
  `python docs/scripts/build_examples_pages.py`.

## Developer documentation (`doc_dev/`)

- Concept maps, decision trees, import graphs and how-to guides for people new to
  scimba are HTML pages in `doc_dev/` (open `doc_dev/index.html` in a browser).
  The import graphs are regenerated with `python doc_dev/tools/import_graph.py`.

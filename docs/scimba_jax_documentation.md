Here is a gallery of tutorials and examples to get you started with
ScimBa.

(tutorials-gallery-jax)=

# Tutorials

```{eval-rst}
.. include:: tutorials_gallery_jax.rst
```

# Examples

A [complete list](_examples_jax_index.md) of JAX script examples is available in the `examples/examples_jax/`
directory of the repository.

```{toctree}
:maxdepth: 1
:hidden: true

_examples_jax_index.md
```

# Documentation

These pages describe the discretisation layer and the data containers of `scimba_jax`.

```{toctree}
:maxdepth: 1

linear_approximation.md
weak_forms.md
neural_operator_data.md
```

## Mathematical documentation, developer guides and notes

The repository holds more documentation than these pages. It is not part of the Sphinx build.

- Most modules keep bilingual (English and French) pages with the mathematics of the
  code in a `doc_math/` folder next to the sources. `src/scimba_jax/doc_math_index.html`
  links all of them.
- `doc_dev/index.html` opens the developer documentation: concept maps of each package,
  decision trees (which solver, smoother or assembly route to use), import graphs and
  how-to guides to add a basis, a preconditioner, a smoother, an optimiser, a time
  scheme, a weak form, a physical model or a Galerkin method.
- The `NOTES.md` file of a module (and its `notes/` folder) records design decisions
  and measurements.
- Where an `examples/examples_jax/` folder has a `README.md`, it describes the examples
  case by case, and an `index.html` page is built from these files.

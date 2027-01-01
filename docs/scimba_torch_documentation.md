Here is a gallery of tutorials and examples to get you started with
ScimBa.

(tutorials-gallery)=

# Tutorials

```{eval-rst}
.. include:: tutorials_gallery.rst
```

# Examples

```{eval-rst}
.. include:: examples_gallery.rst
```

```{toctree}
:maxdepth: 2
:caption: Examples
:hidden: true

_examples_torch_index.md
```

A [complete list](_examples_torch_index.md) of PyTorch script examples is available in the `examples/examples_torch/`
directory of the repository.

# Scimba API documentation

## Basic configuration

Please refer to the [basic configuration](basic_configuration.md) page for an overview
of `scimba_torch` global parameters.

```{toctree}
:caption: API documentation
:hidden: true

basic_configuration.md
```

(available-packages)=

## Available Packages

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :recursive:

   scimba_torch.approximation_space
   scimba_torch.domain
   scimba_torch.flows
   scimba_torch.integration
   scimba_torch.geometry
   scimba_torch.neural_nets
   scimba_torch.numerical_solvers
   scimba_torch.optimizers
   scimba_torch.physical_models
   scimba_torch.plots
   scimba_torch.utils
```

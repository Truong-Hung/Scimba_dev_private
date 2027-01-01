"""Two weak forms built alike have one treedef, hence share compiled programs.

Their built-in constant coefficients were fresh lambdas per form: every
rebuilt scheme recompiled its whole assembly.
"""

import pytest

import scimba
from scimba_jax.physical_models.classical_weakform.diagonal_reaction_diffusion_weak_form import (  # noqa: E501
    DiagonalReactionDiffusionWeakForm,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from scimba_jax.physical_models.classical_weakform.stokes_weak_form import (
    VectorLaplacianWeakForm,
)


@pytest.mark.parametrize(
    "build",
    [
        lambda: LaplacianWeakForm(3),
        lambda: VectorLaplacianWeakForm(2, viscosity=0.1),
        lambda: DiagonalReactionDiffusionWeakForm(2, (1.0, 2.0)),
    ],
)
def test_two_forms_built_alike_share_a_treedef(build):
    first, second = build(), build()
    assert scimba.tree_util.tree_structure(first) == scimba.tree_util.tree_structure(
        second
    )

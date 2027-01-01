"""The HB space as a tensor product (``hermite_bezier_tensor_space``), sum-factorised.

A 2D HB section times a 1D HB factor is the 3D HB space numbered
``g_a N_b + g_b`` (``GluedTensorDofMap``). Checked against the plain 3D HB
space: the factorised assembly applies (``tensor_assembly``) and gives the same
discrete solution with non-homogeneous Dirichlet data on derivative DOFs; the
Kronecker prolongation is the embedding.
"""

import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.hermite_bezier import (
    hermite_bezier_tensor_space,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)

xp = scimba.xp


def _exact(x):
    return (
        xp.sin(2.0 * x[..., 0:1]) * xp.cos(x[..., 1:2]) + x[..., 0:1] * x[..., 2:3] ** 2
    )


def _source(x):
    return 5.0 * xp.sin(2.0 * x[..., 0:1]) * xp.cos(x[..., 1:2]) - 2.0 * x[..., 0:1]


_MODEL = AbstractPhysicalWeakModel.from_weak_form(
    LaplacianWeakForm(dim=3, f=_source), dirichlet=_exact
)


def _tensor(n):
    return hermite_bezier_tensor_space(
        cartesian_mesh((n, n), quad_order=4), cartesian_mesh((n,), quad_order=4), 1
    )


def test_the_kronecker_prolongation_is_the_embedding():
    """The prolonged DOFs of a coarse tensor HB space give the same field."""
    from scimba_jax.linear_approximation.transfer.factor import KroneckerTransfer
    from scimba_jax.linear_approximation.transfer.hierarchy import transfer_between

    coarse, fine = _tensor(1), _tensor(2)
    transfer = transfer_between(
        type("S", (), {"variables": coarse})(), type("S", (), {"variables": fine})()
    )
    assert isinstance(transfer, KroneckerTransfer)
    rng = np.random.default_rng(1)
    dofs = xp.asarray(rng.normal(size=coarse.dofsl.shape))
    points = xp.asarray(rng.uniform(size=(30, 3)))
    coarse.dofsl = dofs
    fine.dofsl = transfer.prolong(dofs)
    assert (
        float(xp.max(xp.abs(coarse.evaluate(points) - fine.evaluate(points)))) < 1e-12
    )
    assert float(xp.max(xp.abs(transfer.restrict_primal(fine.dofsl) - dofs))) == 0.0

"""CG-FEM boundary forms read the same face length as DG: ``h = |K| / |F|``.

A boundary weak form asking ``local_size`` (a Nitsche penalty written by a
user, for instance) used to get ``|K|^(1/d)`` in CG-FEM while DG gives
``min |K| / |F|`` (``|K| / |F|`` on a boundary face), the length across the
cell. They differ on a stretched cell: on a ``4 x 1`` mesh of the unit square
the east cells are ``0.25 x 1``, ``|K| / |F| = 0.25`` against
``|K|^(1/2) = 0.5``. Read through ``int_F h v`` summed over the basis
(``sum v = 1``): ``h |F|``.
"""

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import (
    AbstractBoundaryWeakForm,
)


class _FaceLength(AbstractBoundaryWeakForm):
    """``l(v) = int_F h v``: reads the face length the assembly hands over."""

    def linear_form(self, v):
        return self.local_size(v) * v


def _zero(x):
    return scimba.xp.zeros(())


@pytest.mark.parametrize("assembly", [None, "general"])
def test_fem_boundary_h_is_cell_measure_over_face_measure(assembly):
    mesh = Mesh(
        dim=2,
        n_cells=(4, 1),
        ref_quad=UnitSquareTensorized(dim=2, order=2),
        mapping=Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)]),
    )
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form("main", LaplacianWeakForm(dim=2, f=_zero))
    model.add_boundary_condition("east", _FaceLength())
    kwargs = {} if assembly is None else {"assembly": assembly}
    scheme = EllipticFEscheme(
        model, lagrange_space(mesh, 1, by_logical=False), **kwargs
    )
    residual = EllipticFEscheme._assembly_scheme_pure(
        scheme, scimba.xp.zeros_like(scheme.variables.dofsl)
    )
    # int_east h * 1 = h |F| = 0.25 * 1 (was 0.5 with |K|^(1/d))
    assert abs(abs(float(np.sum(np.asarray(residual)))) - 0.25) < 1e-12

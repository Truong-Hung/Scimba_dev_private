"""Stokes on a saddle-point scheme, stable pairs and unstable ones.

Two things are checked, and the second is the one that matters. That
Taylor-Hood converges at its theoretical rates -- fine. And that a pair
*failing* the inf-sup condition is caught: it does not fail loudly, its
velocity converges perfectly well, and only the pressure gives it away. A test
suite watching the velocity alone would pass on all four pairs here.

The inf-sup study itself -- the four pairs, their rates, and the pressure
column that separates them -- lives in
``examples/.../solve_stokes_saddle_2d.py``: it is four full solves on three
meshes each, i.e. a run, not a unit test. What stays here is the wiring.
"""

import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (  # noqa: E501
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_saddle_scheme import (
    EllipticSaddleScheme,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.stokes_weak_form import (
    StokesWeakForm,
    StokesWeakFormSingleSpace,
)

DIM = 2


def _mesh(n_cells):
    return Mesh(
        dim=DIM,
        n_cells=(n_cells, n_cells),
        ref_quad=UnitSquareTensorized(dim=DIM, order=4),
        mapping=Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)]),
    )


def _space(mesh, order, out_dim, basis_type):
    return lagrange_space(mesh, order, out_dim, basis_type=basis_type, by_logical=False)


def test_the_two_conventions_assemble_the_same_residual():
    """One space or two: same physics, and it must be the same numbers.

    ``StokesWeakForm`` receives one argument per space (velocity as a field,
    pressure as a scalar); ``StokesWeakFormSingleSpace`` receives a single
    ``vec`` space carrying both and splits it itself. Two classes rather than
    one branching on its input, because no signature can honestly be both --
    but they describe the same operator, so on a configuration where the two
    conventions cover the same discrete space the residuals must coincide
    exactly, not approximately.
    """
    order = 1
    mesh = _mesh(4)

    def basis(out_dim, basis_type):
        return _space(mesh, order, out_dim, basis_type)

    def source_constant(x):
        return scimba.xp.array([1.0, 0.5])

    two_spaces = AbstractPhysicalWeakModel(dim=DIM)
    two_spaces.add_weak_form("main", StokesWeakForm(dim=DIM, f=source_constant))
    scheme_two = EllipticSaddleScheme(
        two_spaces, [basis(DIM, "field"), basis(1, "scalar")]
    )

    one_space = AbstractPhysicalWeakModel(dim=DIM)
    one_space.add_weak_form(
        "main", StokesWeakFormSingleSpace(dim=DIM, f=source_constant)
    )
    scheme_one = EllipticFEscheme(one_space, [basis(DIM + 1, "vec")])

    residual_two = np.asarray(
        EllipticSaddleScheme._make_assembly_fn()(scheme_two, scheme_two._initial_dofs())
    )
    residual_one = np.asarray(
        EllipticFEscheme._make_assembly_fn()(scheme_one, scheme_one._initial_dofs())
    ).reshape(-1, DIM + 1)

    n_nodes = scheme_two.variables_list[0].n_nodes_total
    velocity_two = residual_two[: n_nodes * DIM].reshape(n_nodes, DIM)
    pressure_two = residual_two[n_nodes * DIM :]

    # ⚠ To the ULP, not to the bit. The two conventions describe the SAME
    # operator, but they do not sum in the same order: a single "vec" space
    # contracts the components together where two spaces contract them
    # separately. On CPU both orders landed on the same float; on GPU, where the
    # contractor fuses multiply-adds, 18 of the 50 entries differ by 1.4e-17
    # absolute (2.2e-16 relative) -- one ULP. The threshold stays safe: a real
    # divergence of convention (a sign, a factor, a swapped component) shows at
    # the scale of the residual itself, never at its epsilon.
    np.testing.assert_allclose(velocity_two, residual_one[:, :DIM], atol=1e-12)
    np.testing.assert_allclose(pressure_two, residual_one[:, DIM], atol=1e-12)

"""``PhiFEMscheme`` against frozen values of the former dense reference, and beyond.

The dense numpy scheme ``PoissonDirichletDirectPhiFEscheme`` (deleted 2026-11-18)
solved this 6x6 Q1 problem; its solution and errors are stored below. The
residual of ``PhiFEMscheme`` must vanish at that solution. Then the two things
the port exists for: the gradient of a loss with respect to the level set's
parameter through ``solve_with_implicit_diff``, and one compiled program for a
batch of radii. 6x6 Q1 is the smallest mesh with interior, cut and exterior
cells around the circle.
"""

import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.phi_fem.phifem_scheme import PhiFEMscheme
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers import LinearKrylov
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from scimba_jax.utils.scimba_pytree import ScimbaPytree

RADIUS = 2**0.5 / 4


def _phi(x):
    return (x[0] - 0.5) ** 2 + (x[1] - 0.5) ** 2 - RADIUS**2


def _u_exact(x):
    return _phi(x) * scimba.xp.exp(x[0]) * scimba.xp.sin(2 * scimba.xp.pi * x[1])


def _source(x):
    return -scimba.xp.trace(scimba.hessian(_u_exact)(x))


class _Circle(ScimbaPytree):
    """A level set whose radius is a leaf, hence a parameter of the scheme."""

    def __init__(self, radius):
        self.radius = scimba.xp.asarray(radius)

    def __call__(self, x):
        return (x[0] - 0.5) ** 2 + (x[1] - 0.5) ** 2 - self.radius**2


def _space(n_cells):
    mesh = Mesh(
        dim=2,
        n_cells=[n_cells, n_cells],
        ref_quad=UnitSquareTensorized(dim=2, order=3),
        mapping=Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)]),
    )
    return lagrange_space(mesh, 1, by_logical=False)


# Dense solve of the former reference on 6x6 Q1 (sigma_D = 1): half of each row of
# the 7x7 node grid, the solution being odd about the middle column.
_HALF_ROWS = [
    [0, 0, 0.7264125146514],
    [0, 0.8727459945111, 1.253649880065],
    [0.2530813016209, 1.535538596429, 1.27588466546],
    [0.4684477811524, 2.120474552214, 1.415640486043],
    [0.310502231068, 2.147763445291, 1.71662770582],
    [0, 1.715114405921, 2.334656852379],
    [0, 0, 1.886823656768],
]
REFERENCE_SOLUTION = np.array([[*r, 0.0, *(-np.array(r[::-1]))] for r in _HALF_ROWS])
REFERENCE_L2_ERROR, REFERENCE_H1_ERROR = 0.010774521626556758, 0.19137450547240414


def test_the_residual_vanishes_at_the_reference_solution():
    scheme = PhiFEMscheme(LaplacianWeakForm(dim=2, f=_source), _space(6), _phi)
    w = scimba.xp.asarray(REFERENCE_SOLUTION.reshape(-1, 1))
    residual = scimba.jit(PhiFEMscheme._assembly_scheme_pure)(scheme, w)
    # 1.1e-16 at the unrounded solution; the 13 stored digits leave 1e-13.
    assert float(np.abs(np.asarray(residual)).max()) < 1e-11


def test_the_level_set_is_a_parameter_the_gradient_reaches():
    space = _space(6)
    solver = LinearKrylov(tol=1e-10, cg_solver="bicgstab", max_iter_linear=2000)

    # Built once outside; the level set is what varies (one compile for the
    # value, the gradient and the two finite-difference evaluations).
    base = PhiFEMscheme(LaplacianWeakForm(dim=2, f=_source), space, _Circle(RADIUS))

    def loss(radius):
        scheme = base.with_level_set(_Circle(radius))
        dofsl, _ = PhiFEMscheme.solve_pure(scheme, solver=solver)
        return scimba.xp.sum(dofsl**2)

    value, gradient = scimba.value_and_grad(loss)(RADIUS)
    loss = scimba.jit(loss)
    assert scimba.xp.isfinite(value) and scimba.xp.isfinite(gradient)
    # The hard masks carry no gradient; the ansatz `phi w` and the penalties do.
    assert abs(float(gradient)) > 1e-8
    eps = 1e-5
    finite = (loss(RADIUS + eps) - loss(RADIUS - eps)) / (2 * eps)
    assert abs(float(gradient) - float(finite)) < 1e-3 * abs(float(finite))


def test_a_batch_of_radii_is_one_program():
    space = _space(6)
    solver = LinearKrylov(tol=1e-10, cg_solver="bicgstab", max_iter_linear=2000)

    base = PhiFEMscheme(LaplacianWeakForm(dim=2, f=_source), space, _Circle(RADIUS))

    def solve(radius):
        # Built once outside; the level set and its masks are what the batch
        # varies (the constructor's boundary geometry is host-side).
        scheme = base.with_level_set(_Circle(radius))
        return PhiFEMscheme.solve_pure(scheme, solver=solver)[0]

    radii = scimba.xp.array([0.30, 0.33, RADIUS])
    batched = scimba.jit(scimba.vmap(solve))(radii)
    for k, radius in enumerate(radii):
        one = solve(radius)
        assert float(scimba.xp.abs(batched[k] - one).max()) < 1e-8

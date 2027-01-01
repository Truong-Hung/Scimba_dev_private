"""Linear elasticity in strong form, collocated with one point set per side.

The Timoshenko-Goodier cantilever is a cubic: a kernel basis augmented with
the cubic monomials contains it, so the collocation (interior equation,
displacement on one side, traction on the three others) returns it to
round-off. A wrong sign or factor in ``-div sigma`` or ``sigma n``, or
mismatched point sets and labels, leaves an error of order one.
"""

import numpy as np
import pytest

import scimba
from scimba_jax.domains.meshless_domains.domains_1d import Segment1D
from scimba_jax.domains.meshless_domains.domains_2d import Square2D
from scimba_jax.linear_approximation.basis.kernel_basis import KernelBasis
from scimba_jax.linear_approximation.basis.kernel_function import GaussianKernel
from scimba_jax.linear_approximation.collocation.collocation_elliptic import (
    EllipticCollocationScheme,
)
from scimba_jax.linear_approximation.collocation.collocation_solve import (
    LinearLeastSquares,
)
from scimba_jax.linear_approximation.variables.collocation_variables import (
    CollocationVariables,
)
from scimba_jax.physical_models.elliptic_pde.laplacians import LaplacianDirichletND
from scimba_jax.physical_models.elliptic_pde.linear_elasticity import (
    LinearElasticityND,
)

xp = scimba.xp
LENGTH, DEPTH, YOUNG, POISSON, LOAD = 4.0, 1.0, 1.0e3, 0.3, 1.0
MU = YOUNG / (2.0 * (1.0 + POISSON))
LAM = YOUNG * POISSON / (1.0 - POISSON**2)  # plane stress
INERTIA = DEPTH**3 / 12.0


def _u_exact(x):
    X, Y = x[0], x[1]
    scale = LOAD / (6.0 * YOUNG * INERTIA)
    u_x = (
        -scale
        * Y
        * ((6.0 * LENGTH - 3.0 * X) * X + (2.0 + POISSON) * (Y * Y - DEPTH**2 / 4.0))
    )
    u_y = scale * (
        3.0 * POISSON * Y * Y * (LENGTH - X)
        + (4.0 + 5.0 * POISSON) * DEPTH**2 * X / 4.0
        + (3.0 * LENGTH - X) * X * X
    )
    return xp.array([u_x, u_y])


def _sigma_exact(x):
    jac = scimba.jacfwd(_u_exact)(x)
    eps = 0.5 * (jac + jac.T)
    return 2.0 * MU * eps + LAM * xp.trace(eps) * xp.eye(2)


def _beam():
    beam = Square2D([(0.0, LENGTH), (-DEPTH / 2, DEPTH / 2)], is_main_domain=True)
    beam.set_boundaries_dict({s: [s] for s in ("west", "east", "north", "south")})
    return beam


def _side(side, n):
    """``n`` points along a side, and its outward normal."""
    t = (np.arange(n) + 0.5) / n
    x = {"west": 0.0 * t, "east": LENGTH + 0.0 * t}.get(side, LENGTH * t)
    y = {"north": DEPTH / 2 + 0.0 * t, "south": -DEPTH / 2 + 0.0 * t}.get(
        side, DEPTH * (t - 0.5)
    )
    normal = {"west": (-1, 0), "east": (1, 0), "north": (0, 1), "south": (0, -1)}
    return np.stack([x, y], -1), np.tile(np.asarray(normal[side], float), (n, 1))


def test_the_cantilever_is_collocated_exactly_with_cubic_monomials():
    model = LinearElasticityND(
        _beam(),
        mu=MU,
        lam=LAM,
        displacement={"west": lambda x, n, mu: _u_exact(x)},
        traction={
            "east": lambda x, n, mu: _sigma_exact(x) @ n,
            "north": None,
            "south": None,
        },
    )
    gx, gy = np.meshgrid(np.linspace(0.1, LENGTH - 0.1, 12), np.linspace(-0.4, 0.4, 4))
    interior = np.stack([gx.ravel(), gy.ravel()], -1)
    sides = {s: _side(s, {"west": 6, "east": 6}.get(s, 12)) for s in model.boundaries}
    basis = KernelBasis(
        dim=2,
        output_dim=2,
        kernel_function=GaussianKernel(sigma=0.8),
        centers=xp.asarray(interior[::2]),
        basis_type="field",
    )
    scheme = EllipticCollocationScheme(
        model,
        CollocationVariables(basis=basis, nb_variables=2, poly_degree=3),
        interior,
        {s: p for s, (p, _) in sides.items()},
        {s: n for s, (_, n) in sides.items()},
    )
    scheme = EllipticCollocationScheme.solve(scheme, solver=LinearLeastSquares())
    probe = xp.asarray([[LENGTH, 0.0], [1.3, 0.2], [2.7, -0.45]])
    got = scimba.vmap(scheme.variables.evaluate)(probe).reshape(-1, 2)
    want = scimba.vmap(_u_exact)(probe)
    assert float(xp.abs(got - want).max()) < 1e-8 * float(xp.abs(want).max())


def test_a_dict_of_one_boundary_set_is_the_single_array():
    segment = Segment1D((0.0, 1.0), is_main_domain=True)
    interior = xp.array([[0.2], [0.5], [0.8]])
    ends = xp.array([[0.0], [1.0]])
    basis = KernelBasis(
        dim=1,
        output_dim=1,
        kernel_function=GaussianKernel(sigma=0.3),
        centers=xp.concatenate([interior, ends]),
        basis_type="scalar",
    )
    pde = LaplacianDirichletND(
        segment,
        lambda x, mu: xp.array([2.0]),
        bc="weak",
        f_bc_rhs=lambda x, n, mu: xp.zeros(1),
    )

    def solved(bc):
        variables = CollocationVariables(basis=basis, nb_variables=1)
        scheme = EllipticCollocationScheme(pde, variables, interior, bc)
        return EllipticCollocationScheme.solve(scheme).variables.dofsl

    assert np.array_equal(
        np.asarray(solved(ends)), np.asarray(solved({"boundary": ends}))
    )


def test_every_side_needs_one_condition():
    with pytest.raises(ValueError, match="none"):
        LinearElasticityND(_beam(), displacement={"west": None})

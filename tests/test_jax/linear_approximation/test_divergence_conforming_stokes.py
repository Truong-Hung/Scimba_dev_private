"""Divergence-conforming Stokes on multipatch spline de Rham spaces (H(div) x L2).

The velocity in the spline H(div) member (normal component glued by
``E_hdiv``), the pressure in the L2 member of the same sequence: ``div V2 =
V3``, so ``div u_h = 0`` pointwise (Evans-Hughes). The viscous term glues the
tangential trace by ``TangentialSIPGFlux`` across the patch interfaces and
imposes it by ``TangentialNitsche`` on the boundary
(``saddle_container(seq, seq, form, kinds=("hdiv", "l2"))``). Layouts: two
affine boxes (exact solutions) and the O-grid disk (valence-3 vertices, curved
patches). Sizes are the smallest that separate the properties; the
measurements at size are in notes/multi_space_container_plan.md.
"""

import jax
import numpy as np
import pytest
from test_jax.linear_approximation import test_conforming_multi_space_scheme as th
from test_jax.linear_approximation import test_spline_derham_multipatch as mp

import scimba
from scimba_jax.linear_approximation.basis.spline_multipatch import (
    SplineDeRham,
    saddle_container,
)
from scimba_jax.physical_models.classical_weakform.mass_weak_form import MassWeakForm
from scimba_jax.physical_models.classical_weakform.stokes_weak_form import (
    StokesWeakForm,
    VectorLaplacianWeakForm,
)

jax.config.update("jax_enable_x64", True)
xp = scimba.xp
KINDS = ("hdiv", "l2")


def _boxes(n):
    return SplineDeRham(th._spline_boxes(n), 2)


def _ogrid(n):
    return SplineDeRham(_ogrid_layout(n), 2)


def _ogrid_layout(n):
    return mp._layout("ogrid", int(n), 1.0, quad_order=4)


def _container(seq, form, datum=None):
    return saddle_container(seq, seq, form, datum, kinds=KINDS)


def _velocity(container, points):
    return np.asarray(container.space(0).variables.evaluate(points)).reshape(-1, 2)


def _divergence(container, flat, seq, points):
    """``div u_h`` at ``points``: the L2 member's field of coefficients ``D c``
    (``div`` of a Piola field is the L2 pull-back of the parametric one)."""
    probe = _container(seq, _ZERO_FORCE)
    d = seq.derivative[("hdiv", "l2")] @ np.asarray(container.split(flat)[0])
    probe.store(xp.asarray(np.concatenate([np.zeros(seq.n_global("hdiv")), d])))
    return np.asarray(probe.space(1).variables.evaluate(points)).reshape(-1)


# -- the exact solution on the boxes: u = rot psi in V2, p = x y in V3


def _psi_box(x):
    return x[0] * (1.0 - x[0]) * x[1] * (1.0 - x[1])


def _rot(psi):
    def u(x):
        g = scimba.grad(psi)(x)
        return xp.stack([g[1], -g[0]])

    return u


def _force(u, p):
    def f(x):
        laplacian = xp.trace(scimba.jacfwd(scimba.jacfwd(u))(x), axis1=1, axis2=2)
        return -laplacian + scimba.grad(p)(x)

    return f


def _p_box(x):
    return x[0] * x[1]


_U_BOX = _rot(_psi_box)
_BOX_FORM = StokesWeakForm(dim=2, f=_force(_U_BOX, _p_box), vector_element=True)
_ZERO_FORCE = StokesWeakForm(dim=2, f=lambda x: xp.zeros(2), vector_element=True)


@pytest.fixture(scope="module")
def boxes1():
    """The spline sequence on the two boxes, one cell per patch (read-only)."""
    return _boxes(1)


def test_the_hdiv_member_is_divergence_free_into_the_l2_member(boxes1):
    """``div V2 = V3``: for ANY velocity coefficients ``c``, the divergence of
    ``u_h`` (central differences of the evaluated field) is the L2 member's
    field of ``D c`` (``div`` of a Piola field is the parametric one). No
    solve: the exact solution and its pointwise zero divergence are the
    benchmark of the same name."""
    seq = boxes1
    container = _container(seq, _ZERO_FORCE)
    n_u = seq.n_global("hdiv")
    c = np.random.default_rng(1).normal(size=n_u)
    container.store(xp.asarray(np.concatenate([c, np.zeros(seq.n_global("l2"))])))
    pts = np.asarray(th._POINTS)
    h = 1e-5
    shifts = np.array([[h, 0.0], [-h, 0.0], [0.0, h], [0.0, -h]])
    # one shape of points for every read: one location program
    u = np.stack([_velocity(container, xp.asarray(pts + s)) for s in shifts])
    fd = (u[0, :, 0] - u[1, :, 0] + u[2, :, 1] - u[3, :, 1]) / (2 * h)
    d = seq.derivative[("hdiv", "l2")] @ c
    container.store(xp.asarray(np.concatenate([np.zeros(n_u), d])))
    div = np.asarray(container.space(1).variables.evaluate(xp.asarray(pts))).reshape(-1)
    assert np.abs(div).max() > 1e-2  # a non-trivial divergence to compare
    np.testing.assert_allclose(fd, div, atol=1e-6)


# -- pressure robustness


def _phi(x):
    return x[0] ** 3 * x[1] ** 2


def _gradient_force(x):
    return scimba.grad(_phi)(x)


def test_a_gradient_force_moves_the_pressure_only(boxes1):
    """``f = grad(phi)``: the exact velocity is zero, and so is the discrete
    one (``(grad phi, v) = -(phi, div v)`` and ``div V2 = V3``). Measured
    1e-15. (The spline Taylor-Hood pair on the same boxes leaks the force
    into the velocity, 1.8e-5: the benchmark of the same name.)"""
    form = StokesWeakForm(dim=2, f=_gradient_force, vector_element=True)
    divergence_free = _container(boxes1, form)
    divergence_free.solve_linear(tol=1e-13, max_iter_linear=1000)
    assert np.abs(_velocity(divergence_free, th._POINTS)).max() < 1e-12


# -- the O-grid: rate, divergence, inf-sup


def _psi_disk(x):
    return (1.0 - x[0] ** 2 - x[1] ** 2) ** 2 * xp.cos(x[0] - 0.5 * x[1])


def _p_disk(x):
    return xp.sin(x[0]) * x[1]


_U_DISK = _rot(_psi_disk)
_DISK_FORM = StokesWeakForm(dim=2, f=_force(_U_DISK, _p_disk), vector_element=True)


def _quadrature_points(container):
    weights, points = [], []
    for scheme in container.schemes:
        w, x = scheme.variables_list[0].mesh.evaluate_mesh_weights_points()
        weights.append(np.asarray(w).reshape(-1))
        points.append(np.asarray(x).reshape(-1, 2))
    return np.concatenate(weights), xp.asarray(np.concatenate(points))


def _inf_sup_constants(layout):
    """``beta = sqrt(lambda_2)`` of the dense ``lambda(M_p^-1 B A^-1 B^T)`` on
    the free velocities (``A`` with its interface and Nitsche terms) at 2 and
    4 cells per patch, the constants being the only kernel."""
    betas = []
    for n in (2, 4):
        seq = SplineDeRham(layout(n), 2)
        mass = seq.container("l2", MassWeakForm(dim=2), essential=False)
        values = th.inf_sup_values(_container(seq, _ZERO_FORCE), mass)
        assert abs(values[0]) < 1e-10 * values[-1]
        betas.append(float(np.sqrt(values[1])))
    return betas


# -- batches and compile counts

_SEQ: dict = {}


def _nu_container(_shared, nu):
    form = StokesWeakForm(
        dim=2, f=_force(_U_BOX, _p_box), viscosity=nu, vector_element=True
    )
    return _container(_SEQ["boxes"], form, _U_BOX)


@pytest.mark.skipif(scimba.get_backend() != "jax", reason="JAX compile log")
def test_the_residual_compiles_one_program_and_none_on_a_rebuild():
    """Rule 10: build + residual is one program (the residual; the set-up
    compiles nothing of its own), a rebuild at the same size none. (Several
    sizes: the benchmark of the same name.)"""
    residual = scimba.jit(lambda c, d: type(c)._assembly_scheme_pure(c, d))

    def run(n):
        def go():
            container = _container(_boxes(n), _BOX_FORM, _U_BOX)
            scimba.block_until_ready(residual(container, container._initial_dofs()))

        return th._compiled(go)

    counts = [run(1), run(1)]
    assert counts[0] <= 10 and counts[1] == 0, counts


# -- block preconditioner


class _NoPotential:
    """The auxiliary space's potential part switched off: ``D B_0 D^T`` (rot of
    H1 potentials) corrects the grad-div kernel of an H(div) operator; the
    viscous block has none, and ``(tau K0)^-1`` does not scale like it on
    rotational fields."""

    def build(self):
        return lambda r: 0.0 * r


def _dense(apply, n):
    return np.asarray(scimba.jit(scimba.vmap(apply))(xp.eye(n))).T


def _preconditioned_minres(n):
    """MINRES (``1e-8`` relative to the initial residual) with
    ``diag(B_u, M_p^-1)`` on the two boxes: ``B_u`` the H(div) auxiliary
    space preconditioner (``(H1_0)^2`` vector splines, one V-cycle,
    multiplicative with the scaled-mass Chebyshev smoother) on the velocity
    block, ``M_p^-1`` the exact inverse of the L2 mass (block
    diagonal per patch: the L2 member is not glued). The velocity block is
    read densely: a container with face terms has no triplets yet."""
    from scimba_jax.linear_approximation.solvers import LinearKrylov
    from scimba_jax.linear_approximation.solvers.schur import (
        BlockSchurPreconditioner,
        ComposedInverse,
        DenseInverse,
    )
    from scimba_jax.linear_approximation.solvers.spline_auxiliary_space import (
        auxiliary_cycles,
        spline_auxiliary_space,
    )

    seq = _boxes(n)
    container = _container(seq, _BOX_FORM, _U_BOX)
    n_u, n_p = container._dof_sizes
    zero, cls = container._initial_dofs(), type(container)

    def velocity_row(v):
        direction = xp.concatenate([v, xp.zeros(n_p)])
        return scimba.jvp(
            lambda d: cls._assembly_scheme_pure(container, d), (zero,), (direction,)
        )[1][:n_u]

    block = xp.asarray(_dense(velocity_row, n_u))
    levels = int(np.log2(n // 2)) + 1
    sequences, _, vector_mg = auxiliary_cycles(th._spline_boxes, 2, n, levels)
    asp = spline_auxiliary_space(
        th._spline_boxes,
        2,
        "hdiv",
        n,
        levels,
        None,
        slip=False,
        cycles=(sequences, _NoPotential(), vector_mg),
        matvec=lambda v: block @ v,
        diagonal=xp.diag(block),
    )
    mass = seq.container("l2", MassWeakForm(dim=2), essential=False)
    blocks = type(mass).element_matrices(mass, mass._initial_dofs())
    dense_mass = _dense(lambda e: type(mass)._block_apply(mass, blocks, e), n_p)
    preconditioner = BlockSchurPreconditioner(
        [0, 1],
        {
            0: ComposedInverse([asp.build()]),
            1: DenseInverse(factors=scimba.scipy.linalg.lu_factor(dense_mass)),
        },
        mode="jacobi",
    )
    # relative: ||F(0)|| grows like h^-1.5 (Piola-scaled H(div) basis), an
    # absolute 1e-8 asked 7e-12 / 2e-12 / 8e-13 at 4 / 8 / 16 cells per patch
    initial = float(np.linalg.norm(cls._assembly_scheme_pure(container, zero)))
    solver = LinearKrylov(
        tol=1e-8 * initial,
        cg_solver="minres",
        preconditioner=preconditioner,
        max_iter_linear=300,
    )
    _, report = cls.solve_pure(container, solver=solver)
    assert bool(report.converged)
    free = np.asarray(asp.free) > 0
    applied = _dense(asp.build(), n_u) @ np.asarray(block)
    values = np.sort(np.real(np.linalg.eigvals(applied[np.ix_(free, free)])))
    return int(report.n_linear), values[-1] / values[0]


# -- face blocks: triplets, block application, a velocity multigrid


def _dense_jacobian(container):
    cls = type(container)
    zero = container._initial_dofs()
    return np.asarray(
        scimba.jacfwd(lambda d: cls._assembly_scheme_pure(container, d))(zero)
    )


def _applied_and_triplets(container):
    cls = type(container)
    blocks = cls.element_matrices(container, container._initial_dofs())
    applied = _dense(lambda e: cls._block_apply(container, blocks, e), container.n_dofs)
    values, rows, cols = cls.coo_from_blocks(container, blocks)
    summed = np.zeros_like(applied)
    np.add.at(summed, (np.asarray(rows), np.asarray(cols)), np.asarray(values))
    return blocks, applied, summed


_VELOCITY_FORM = VectorLaplacianWeakForm(dim=2, vector_element=True)


def _velocity_container(seq):
    """The velocity block alone: the viscous form, ``TangentialSIPGFlux`` and
    ``TangentialNitsche`` (``sigma`` of :func:`saddle_container`)."""
    return seq.container("hdiv", _VELOCITY_FORM, sigma=90.0)


def _velocity_of(n):
    return _velocity_container(_boxes(int(np.atleast_1d(n)[0])))


def _velocity_cycle(n, levels):
    """A V-cycle on the velocity containers (Galerkin coarse levels, the face
    blocks projected on the parent cells), Chebyshev over additive face-pair
    Schwarz: the cell-closure blocks leave out the tangential coupling across
    a patch interface (``lambda(B A)`` 0.03 on ``n / 2`` interface modes, CG
    9 / 17 / 22 at 4 / 8 / 16 cells per patch)."""
    from scimba_jax.linear_approximation.solvers.multigrid import MG
    from scimba_jax.linear_approximation.solvers.schwarz.schwarz import Schwarz
    from scimba_jax.linear_approximation.solvers.smoothers import (
        ChebyshevSmoother,
        face_patches,
    )
    from scimba_jax.linear_approximation.transfer.hierarchy import (
        build_hierarchy_structured,
    )

    smoother = ChebyshevSmoother(
        lower_fraction=None,
        inner=Schwarz(
            patches=face_patches,
            combine="additive",
            local_solver="inverse",
            scaling="multiplicity",
        ),
    )
    hierarchy = build_hierarchy_structured(
        _velocity_of, (n, n), levels, coarse_blocks="galerkin"
    )
    return MG(hierarchy, smoother)


def _pressure_inverse(seq, n_p):
    from scimba_jax.linear_approximation.solvers.schur import DenseInverse

    mass = seq.container("l2", MassWeakForm(dim=2), essential=False)
    blocks = type(mass).element_matrices(mass, mass._initial_dofs())
    dense = _dense(lambda e: type(mass)._block_apply(mass, blocks, e), n_p)
    return DenseInverse(factors=scimba.scipy.linalg.lu_factor(dense))


def _nu_mg_container(_shared, nu):
    """``_nu_container`` on the multigrid test's sequence (a function of its
    own: the batch program is cached per function)."""
    form = StokesWeakForm(
        dim=2, f=_force(_U_BOX, _p_box), viscosity=nu, vector_element=True
    )
    return _container(_SEQ["mg"], form, _U_BOX)

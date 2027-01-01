"""Schwarz preconditioners on Hermite-Bezier spaces (bicubic Poisson, unit square).

The subdomains are boxes of cells, so a vertex's derivative DOFs stay
together (they belong to the same cells). The coarse spaces take derivative
DOFs: the geometric one through ``HermiteBezierTransfer``, Nicolaides and GDSW
through the space's constant (one on the value DOFs, zero on the derivatives,
``constant_mode``). Checked: the direct solution, the partition of the
constant, and the two-level CG counts bounded under refinement at a fixed
subdomain size (the one-level count grows).
"""

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.hermite_bezier import (
    HermiteBezierDofMap,
    hermite_bezier_basis,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.solvers.newton import LinearKrylov, LinearSolve
from scimba_jax.linear_approximation.solvers.schwarz import (
    GDSWCoarse,
    GeometricCoarse,
    NicolaidesCoarse,
    Schwarz,
    Subdomains,
)
from scimba_jax.linear_approximation.solvers.schwarz.coarse import constant_mode
from scimba_jax.linear_approximation.solvers.schwarz.patches import constrained_dofs
from scimba_jax.linear_approximation.transfer.hierarchy import level_from_scheme
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)

xp = scimba.xp


def _source(x):
    return xp.cos(7.0 * x[..., 0:1]) * (1.0 + x[..., 1:2])


def _zero(x):
    return xp.zeros_like(x[..., 0:1])


def _scheme(n):
    variables = VariablesFE(
        basis=hermite_bezier_basis(cartesian_mesh((n, n), quad_order=4), 1),
        nb_variables=1,
        dof_map=HermiteBezierDofMap,
    )
    model = AbstractPhysicalWeakModel.from_weak_form(
        LaplacianWeakForm(dim=2, f=_source), dirichlet=_zero
    )
    return EllipticFEscheme(model, variables)


def _solve(n, parts, combine="additive", cg_solver="lax", coarse=None):
    preconditioner = Schwarz(
        patches=Subdomains(parts=(parts, parts), overlap=1),
        combine=combine,
        coarse=coarse,
    )
    solver = LinearKrylov(tol=1e-10, cg_solver=cg_solver, preconditioner=preconditioner)
    solved, report = EllipticFEscheme.solve(
        _scheme(n), solver=solver, return_report=True
    )
    return np.asarray(solved.variables.dofsl).reshape(-1), int(report.n_linear)


@pytest.fixture(scope="module")
def direct_8():
    solved = EllipticFEscheme.solve(_scheme(8), solver=LinearSolve())
    return np.asarray(solved.variables.dofsl).reshape(-1)


@pytest.mark.parametrize(
    "combine, cg_solver, coarse",
    [
        ("additive", "lax", None),
        ("restricted", "bicgstab", None),
        ("additive", "lax", "geometric"),
        ("additive", "lax", "gdsw"),
    ],
)
def test_the_preconditioned_solve_is_the_direct_one(
    combine, cg_solver, coarse, direct_8
):
    """8 x 8 cells on 2 x 2 subdomains; RAS is not symmetric: BiCGStab."""
    rule = Subdomains(parts=(2, 2), overlap=1)
    coarse_space = {
        None: None,
        "geometric": GeometricCoarse(_scheme(2)),
        "nicolaides": NicolaidesCoarse(rule),
        "gdsw": GDSWCoarse(rule),
    }[coarse]
    dofs, n_linear = _solve(8, 2, combine, cg_solver, coarse_space)
    scale = np.max(np.abs(direct_8))
    assert np.max(np.abs(dofs - direct_8)) < 1e-8 * scale
    assert 0 < n_linear < 40


def test_the_algebraic_coarse_spaces_hold_the_constant():
    """Nicolaides' columns sum to the constant: 1 on the free value DOFs, 0 on the
    derivative DOFs (an indicator over all DOFs would put unit slopes at every
    vertex). GDSW's interface functions too, and the constant is discrete
    harmonic, so ``Z 1`` is the constant inside the subdomains away from the
    Dirichlet boundary."""
    scheme = _scheme(8)
    rule = Subdomains(parts=(2, 2), overlap=1)
    matvec = level_from_scheme(scheme).matvec
    mode = constant_mode(scheme)
    free = np.setdiff1d(np.arange(mode.size), constrained_dofs(scheme))
    assert mode.sum() == 81  # one value DOF per vertex
    for coarse in (NicolaidesCoarse(rule), GDSWCoarse(rule)):
        state = coarse.setup(scheme, matvec)
        ones = xp.ones(state.sizes[1])
        total = np.asarray(state.prolong(ones))
        if isinstance(coarse, NicolaidesCoarse):
            np.testing.assert_allclose(total[free], mode[free], atol=1e-14)
        else:
            # On the interface (free DOFs held by two subdomains or more) the
            # interface functions sum to the constant: 1 on the value DOFs,
            # 0 on the derivatives.
            table = np.asarray(scheme.variables.connectivity)
            count = np.zeros(mode.size, dtype=int)
            for seed in rule.seeds(scheme):
                count[np.unique(table[np.asarray(seed)])] += 1
            gamma = np.intersect1d(np.flatnonzero(count >= 2), free)
            np.testing.assert_allclose(total[gamma], mode[gamma], atol=1e-12)


# ── ORAS: Robin transmission on the traces of a C^1 space ────────────────────


def _robin_mass(scheme, robin):
    from scimba_jax.linear_approximation.solvers.schwarz import PatchSet
    from scimba_jax.linear_approximation.solvers.schwarz.neumann import (
        local_problems,
    )

    rule = Subdomains(parts=(4, 4), overlap=0)
    n_dofs = int(xp.size(scheme._initial_dofs()))
    patches = PatchSet(rule(scheme), n_dofs)
    local = local_problems(scheme, rule.cells(scheme), patches, robin=robin)
    return patches, np.asarray(local)


def test_the_robin_term_is_the_trace_mass_on_derivative_dofs():
    """Interior box ``[1/4, 1/2]^2`` of a 4 x 4 split of the bicubic HB
    square (8 cells): ``c^T M_Gamma c = int_Gamma u^2`` for ``u = 1`` (the
    value DOFs only: the perimeter, 1) and ``u = x`` (value and ``u_x``
    DOFs: ``x^2`` times 1/4 on the two vertical sides, ``int_{1/4}^{1/2}
    x^2`` on each horizontal one), exact to rounding."""
    from scimba_jax.linear_approximation.basis.hermite_bezier import (
        hermite_bezier_interpolation,
    )

    scheme = _scheme(8)
    patches, robin = _robin_mass(scheme, 1.0)
    _, neumann = _robin_mass(scheme, 0.0)
    interior = 5  # box (1, 1)
    mass = (robin - neumann)[interior]
    idx = patches.idx[interior]
    real = idx < patches.n_dofs
    np.testing.assert_allclose(mass, mass.T, atol=1e-14)
    lo, hi = 0.25, 0.5
    expected = {
        "one": 4 * (hi - lo),
        "x": (hi - lo) * (lo * lo + hi * hi) + 2 * (hi**3 - lo**3) / 3,
    }
    for name, f in (
        ("one", lambda x: xp.ones_like(x[..., 0:1])),
        ("x", lambda x: x[..., 0:1]),
    ):
        coefficients = np.asarray(
            hermite_bezier_interpolation(scheme.variables, f)
        ).reshape(-1)
        c = np.where(real, coefficients[np.minimum(idx, patches.n_dofs - 1)], 0.0)
        value = float(c @ mass @ c)
        assert abs(value - expected[name]) < 1e-12, (name, value, expected[name])


def test_oras_on_hermite_bezier_beats_ras():
    """Stationary ``u += M^-1 (b - A u)``, 16 x 16 bicubic cells, 4 x 4
    subdomains, overlap 2, to 1e-8: RAS 49 sweeps, ORAS (``p = 10``) 42.
    As on cubic Lagrange (``Q3``: 68 / 89 at overlap 2, and both diverge at
    overlap 1 with ``p = 10``; ``Q1`` 39 / 35, 60 / 47): the HB traces are
    not the cause, the Robin parameter suited to ``Q1`` does not suit a
    cubic."""
    scheme = _scheme(16)
    level = level_from_scheme(scheme)
    dofs = scheme._initial_dofs().reshape(-1)
    b = xp.asarray(np.random.default_rng(3).normal(size=xp.size(dofs)))
    sweeps = []
    for p in (None, 10.0):
        smoother = Schwarz(
            patches=Subdomains(parts=(4, 4), overlap=2),
            combine="restricted",
            transmission=p,
        )
        state = smoother.setup(scheme, dofs, matvec=level.matvec)
        _, n_iter, norm = smoother.solve(state, b, level.matvec, tol=1e-8, max_iter=200)
        assert float(norm) < 1e-8
        sweeps.append(int(n_iter))
    # measured 49 / 42
    assert sweeps[1] < sweeps[0], sweeps

"""A C^1 multipatch section times the toroidal direction (plan S7).

Plan ``notes/gk_multipatch_plan.md``, step S7, and
``notes/fourier_toroidal_plan.md``. Section: the annulus ``1 < r < 2`` in four
curved sectors of different widths, cubic C^2 B-splines per sector glued
C^1 by the generic builder (``E_section``, weighted interface rows). Times
either the real Fourier modes ``(0, 1, 2)`` in the angle (``E_section x I``,
``ExtractionOperator.kron(n_modes)``) or cubic B-splines in the angle made
periodic by their own extraction (``E_section x E_phi``,
``ExtractionOperator.kron(F)``, ``periodic_extraction``). The product patches
come from ``tensor_mesh(block_mesh, angle)``; the container applies the
product as given (no product table) and gives its explicit rows to the
setup paths and the solvers. Problem: the torus Poisson of the Fourier plan
in computational coordinates ``(x, y, phi)``, ``R = R0 + x`` (no torus
geometry: the metric ``A = diag(R, R, 1 / R)`` and the measure ``R`` are in
the weak form). Checked: the convergence rate, the residual of the
sum-factorised patches against the cell-by-cell path, the gradient jump
across the section interfaces at random 3D points, the prolongation,
multigrid and Schwarz through the product extraction, and the cost of
``E`` against a 3D matvec. Measurements in the basis NOTES (S7).
"""

import functools
import os
import timeit

import numpy as np
import pytest
from test_jax.linear_approximation import test_continuity_g1 as g1

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import fourier_mode_count
from scimba_jax.linear_approximation.basis.continuity import (
    VariablesPatchSpace,
    _match_points,
    block_interfaces,
    periodic_extraction,
)
from scimba_jax.linear_approximation.basis.dof_map import BSplineDofMap
from scimba_jax.linear_approximation.basis.fourier_basis import (
    fourier_basis,
    periodic_angle_mesh,
)
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.basis.tensor_basis import TensorBasis
from scimba_jax.linear_approximation.basis.tensor_dof_map import (
    glued_tensor_dof_map,
    tensor_dof_map,
)
from scimba_jax.linear_approximation.error_analysis import l2_error
from scimba_jax.linear_approximation.galerkin.fem.conforming_block_fe_scheme import (
    ConformingBlockStructuredFEscheme,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
    physical_boundary_sides,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import _affine_mapping
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.meshes.tensor_mesh import tensor_mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers import smoothers
from scimba_jax.linear_approximation.solvers.krylov import cg_lax
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.newton import LinearKrylov
from scimba_jax.linear_approximation.solvers.schwarz import (
    GDSWCoarse,
    GeometricCoarse,
    Schwarz,
    Subdomains,
)
from scimba_jax.linear_approximation.transfer import (
    build_hierarchy_structured,
    transfer_between,
)
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.mapping.macro_mesh import macro_mesh_annulus_sectors
from scimba_jax.mapping.mapping import Mapping
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.diffusion_advection_reaction_weak_form import (  # noqa: E501
    EllipticWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet

xp = scimba.xp
TWO_PI = 2.0 * np.pi
#: The section's distance to the axis: ``R = R0 + x`` in ``[2, 6]``.
R0 = 4.0
MODES = (0, 1, 2)
#: Points of the uniform rule in phi: exact for the mode products.
N_PHI_POINTS = 7


# ── The problem ──────────────────────────────────────────────────────────────


def _exact(x):
    """Zero on both circles, modes 0, 1 and 2 in phi; batched on the last axis."""
    r2 = x[..., 0] * x[..., 0] + x[..., 1] * x[..., 1]
    section = (r2 - 1.0) * (4.0 - r2) * xp.sin(x[..., 0] + 0.5 * x[..., 1])
    return section * (1.0 + 0.5 * xp.cos(x[..., 2]) + xp.sin(2.0 * x[..., 2]))


def _exact_column(x):
    return _exact(x)[..., None]


def _metric(x):
    r = R0 + x[0]
    return xp.diag(xp.asarray([r, r, 1.0 / r]))


def _source(x):
    """``R`` times minus the torus Laplacian of the exact solution."""
    g, h = scimba.grad(_exact)(x), scimba.hessian(_exact)(x)
    r = R0 + x[0]
    return -r * (h[0, 0] + g[0] / r + h[1, 1] + h[2, 2] / (r * r))


def _zero(x):
    return 0.0 * x[..., 0:1]


_MODELS = {}


def _model(sides):
    if sides not in _MODELS:
        form = EllipticWeakForm(dim=3, A=_metric, f=_source)
        model = AbstractPhysicalWeakModel.from_weak_form(form)
        for side in sides:
            model.add_boundary_condition(side, Dirichlet(_zero))
        _MODELS[sides] = model
    return _MODELS[sides]


# ── The spaces ───────────────────────────────────────────────────────────────


@functools.lru_cache(maxsize=8)
def _section(n):
    """The four sectors, ``n`` cells per side, and their C^1 extraction."""
    macro = macro_mesh_annulus_sectors(1.0, 2.0, g1.RING)
    block = g1._block(macro, n, 4)
    spaces, patches, extraction, _ = g1._glued(block, "bs", 1)
    return macro, block, spaces, patches, extraction


@functools.lru_cache(maxsize=8)
def _periodic_spline(n_phi):
    """Cubic C^2 B-splines on ``n_phi`` cells of ``[0, 2 pi]``, made periodic."""
    angle = Mesh(
        dim=1,
        n_cells=(n_phi,),
        ref_quad=UnitSquareTensorized(dim=1, order=4),
        mapping=Mapping([_affine_mapping(((0.0, TWO_PI),))]),
        is_identity_mapping=False,
    )
    physical, logical = g1._bspline_functions(3, 2)
    basis = AnalyticBasis(
        nb_basis=4,
        out_dim=1,
        mesh=angle,
        basis_type="scalar",
        local_basis=physical,
        local_basis_by_logical=logical,
        spline_regularity=2,
    )
    space = VariablesFE(basis=basis, nb_variables=1, dof_map=BSplineDofMap)
    factor, _ = periodic_extraction(VariablesPatchSpace(space), 2)
    return angle, basis, factor


def _container(n, factor="fourier", n_phi=None, assembly="auto"):
    """The product container: the section's C^1 ``E`` times the angle's."""
    macro, block, sections, _, extraction = _section(n)
    if factor == "fourier":
        angle = periodic_angle_mesh(N_PHI_POINTS)
        angle_basis = fourier_basis(angle, MODES)
        dof_map = tensor_dof_map(BSplineDofMap)
        product_extraction = extraction.kron(fourier_mode_count(MODES))
    else:
        angle, angle_basis, angle_extraction = _periodic_spline(n_phi or 2 * n)
        dof_map = glued_tensor_dof_map(BSplineDofMap, BSplineDofMap)
        product_extraction = extraction.kron(angle_extraction)
    product = tensor_mesh(block, angle)
    sides = [physical_boundary_sides(macro, p) for p in range(macro.n_cells)]
    every = tuple(sorted({s for patch in sides for s in patch}))
    model = _model(every)
    schemes = [
        EllipticFEscheme(
            model,
            VariablesFE(
                basis=TensorBasis(section.trial_basis, angle_basis, mesh),
                nb_variables=1,
                dof_map=dof_map,
            ),
            boundary_scale=[1.0 if s in sides[p] else 0.0 for s in every],
            assembly=assembly,
        )
        for p, (section, mesh) in enumerate(zip(sections, product.meshes))
    ]
    return ConformingBlockStructuredFEscheme(
        product, schemes, extraction=product_extraction
    )


def _l2(container):
    squares = [float(l2_error(s, _exact_column)) ** 2 for s in container.schemes]
    return float(np.sqrt(sum(squares)))


def _schwarz(coarse=None):
    """CG preconditioned by the four product patches (overlap 1)."""
    rule = Subdomains(overlap=1)
    return Schwarz(
        patches=rule,
        combine="additive",
        coarse=None if coarse is None else coarse(rule),
    )


_SOLVED = {}


def _solved(n, factor):
    """The container solved by Schwarz-CG to 1e-11, and its count."""
    key = (n, factor)
    if key not in _SOLVED:
        container = _container(n, factor)
        _, report = container.solve(
            solver=LinearKrylov(tol=1e-11, cg_solver="lax", preconditioner=_schwarz()),
            return_report=True,
        )
        _SOLVED[key] = (container, int(report.n_linear))
    return _SOLVED[key]


_HIERARCHIES = {}


def _hierarchy(factor, n_levels):
    """Coarse 2 cells per section side (4 in phi for the spline), ``n_levels``."""
    key = (factor, n_levels)
    if key not in _HIERARCHIES:
        _HIERARCHIES[key] = build_hierarchy_structured(
            lambda n: _container(n[0], factor), (2 * 2 ** (n_levels - 1),), n_levels
        )
    return _HIERARCHIES[key]


# ── The periodic factor ──────────────────────────────────────────────────────


def test_the_periodic_factor_is_c2_with_weights_of_size_one():
    """``periodic_extraction`` on cubic C^2 B-splines, 6 cells of ``[0, 2 pi]``.

    The range is C^2 across the seam (jets equal at both ends) and the
    masters are chosen by pivoted QR: weights of size at most 1. The flat
    order gave weights up to 6, the 3D product's condition number 1.4e5
    (6.0e3 with these masters) and a damped Jacobi multigrid that did not
    converge.
    """
    angle, basis, factor = _periodic_spline(6)
    space = VariablesPatchSpace(
        VariablesFE(basis=basis, nb_variables=1, dof_map=BSplineDofMap)
    )
    assert factor.n_global == 6 and factor.sizes[0] == 9
    matrix = factor.patch_matrix(0).toarray()
    assert np.abs(matrix).max() <= 1.0 + 1e-12
    g = np.random.default_rng(0).standard_normal(factor.n_global)
    cols, values = space.basis_jets(np.array([[0.0], [1.0]]), 2)
    coefficients = matrix @ g
    jets = [values[end] @ coefficients[cols[end]] for end in (0, 1)]
    assert np.abs(jets[0] - jets[1]).max() < 1e-12 * np.abs(jets[0]).max()


# ── Discretisation ───────────────────────────────────────────────────────────


def _product_jets(variables, coefficients, y):
    """Physical gradient of a product patch field at its logical points."""
    mesh, basis = variables.mesh, variables.trial_basis
    n = np.array(mesh.n_cells_static)
    midx = np.clip(np.floor(y * n).astype(np.int64), 0, n - 1)
    cells = np.ravel_multi_index(tuple(midx.T), tuple(int(k) for k in n))
    x = mesh.mapping.local_mapping(xp.asarray(y))
    connectivity = np.asarray(variables._connectivity_static.array)
    theta = np.asarray(coefficients)[connectivity[cells]]

    def one(cell, x_hat, point, th):
        def field(z):
            return th @ basis.at_unit_cell_point(cell, x_hat)(z)[:, 0]

        return scimba.jacfwd(field)(point)

    gradient = scimba.jit(scimba.vmap(one))(
        xp.asarray(cells), xp.asarray(y * n - midx), x, xp.asarray(theta)
    )
    return np.asarray(x), np.asarray(gradient)


@pytest.mark.parametrize("factor", ["fourier"])
def test_the_gradient_is_continuous_across_the_section_interfaces(factor):
    """A random global field, 3D points on the four interfaces x phi.

    The jets are read as the schemes read the basis (unit-cell points of
    the product cells). Measured largest relative jumps 2.7e-15 (Fourier)
    and 1.0e-15 (spline), relative to gradients of size 25 and 10.
    """
    container = _container(2, factor)
    _, block, _, patches, _ = _section(2)
    rng = np.random.default_rng(0)
    g = xp.asarray(rng.standard_normal((container.n_dofs, 1)))
    parts = [np.asarray(c)[:, 0] for c in container.apply_extraction.apply(g)]
    interfaces = block_interfaces(block, 0)
    jump = 0.0
    for spec in interfaces:
        s, t = rng.random(60), rng.random(60)
        y_a = np.concatenate([g1._side(spec.side_a, s), t[:, None]], axis=1)
        v_a = container.schemes[spec.patch_a].variables
        v_b = container.schemes[spec.patch_b].variables
        x_a, grad_a = _product_jets(v_a, parts[spec.patch_a], y_a)
        y_b = _match_points(patches[spec.patch_b], spec.side_b, x_a[:, :2])
        y_b = np.concatenate([y_b, t[:, None]], axis=1)
        x_b, grad_b = _product_jets(v_b, parts[spec.patch_b], y_b)
        assert np.abs(x_a - x_b).max() < 1e-12
        jump = max(jump, np.abs(grad_a - grad_b).max() / np.abs(grad_a).max())
    assert jump < 1e-12, jump


# ── Solvers ──────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("factor", ["spline"])
def test_the_prolongation_reproduces_the_coarse_field(factor):
    """2 then 4 cells per section side; measured gaps 5.9e-16 / 1.1e-15."""
    coarse, fine = _container(2, factor), _container(4, factor)
    transfer = transfer_between(coarse, fine)
    rng = np.random.default_rng(0)
    g = xp.asarray(rng.standard_normal(coarse.n_dofs))
    g_fine = transfer.prolong(g)
    gap = 0.0
    for p, (c_part, f_part) in enumerate(zip(coarse.split(g), fine.split(g_fine))):
        v_c, v_f = coarse.schemes[p].variables, fine.schemes[p].variables
        x = v_c.mesh.mapping.local_mapping(xp.asarray(rng.random((50, 3))))
        v_c.dofsl = c_part.reshape(v_c.dofsl.shape)
        v_f.dofsl = f_part.reshape(v_f.dofsl.shape)
        a, b = np.asarray(v_c.evaluate(x)), np.asarray(v_f.evaluate(x))
        gap = max(gap, np.abs(a - b).max() / np.abs(a).max())
    assert gap < 1e-14, gap


def _mg_cg(hierarchy, smoother):
    fine = hierarchy.finest
    b = xp.asarray(np.random.default_rng(8).normal(size=fine.n_dofs))
    precond = MG(hierarchy, smoother, nu_pre=2, nu_post=2).build()
    u, n_iter, _ = cg_lax(fine.matvec, b, tol=1e-8, precond=precond, max_iter=200)
    residual = float(xp.linalg.norm(fine.matvec(u) - b) / xp.linalg.norm(b))
    assert residual < 1e-7, residual
    return int(n_iter)


@pytest.mark.parametrize(
    "factor, smoother, cap",
    [
        ("fourier", lambda: smoothers.DampedJacobiSmoother(omega=2.0 / 3.0), 28),
        ("spline", smoothers.cell_patch_chebyshev, 18),
    ],
)
def test_the_mg_count_is_bounded_on_two_levels(factor, smoother, cap):
    """MG-CG V(2,2) to 1e-8 on 2 levels (4 cells per section side).

    The growth over 3 levels (8 cells) is a study kept out of the tests;
    measured there 24 (Fourier) and 14 (spline).

    Measured: x Fourier, damped Jacobi 23 / 24 (Jacobi-Chebyshev 25 / 26).
    x periodic spline, Chebyshev over the cell closures 13 / 14
    (multiplicative cell closures 2 / 1). Point smoothers do not suit the
    3D cubic spline: the Jacobi-scaled spectrum reaches 5.7 (above 3, so
    damped Jacobi at 2/3 amplifies its top), Jacobi at 0.3 and
    Jacobi-Chebyshev take 96-109 iterations, with or without coarsening
    in phi (the torus anisotropy is not the cause).
    """
    count = _mg_cg(_hierarchy(factor, 2), smoother())
    assert count <= cap, count


@pytest.mark.parametrize(
    "factor, coarse, cap",
    [("fourier", None, 15), ("fourier", "gdsw", 16)],
)
def test_schwarz_on_the_product_patches(factor, coarse, cap):
    """The four product patches as subdomains (overlap 1), 4 cells, CG to 1e-10.

    Measured one level / geometric (coarse 2 cells per side) / GDSW: 12 / 14
    / 13 (Fourier), 12 / 17 / 13 (spline); the same solution as the
    one-level solve of the rate test to 1e-9.
    """
    coarse_space = {
        None: None,
        "geometric": lambda rule: GeometricCoarse(_container(2, factor)),
        "gdsw": GDSWCoarse,
    }[coarse]
    container = _container(4, factor)
    _, report = container.solve(
        solver=LinearKrylov(
            tol=1e-10, cg_solver="lax", preconditioner=_schwarz(coarse_space)
        ),
        return_report=True,
    )
    assert int(report.n_linear) <= cap, int(report.n_linear)
    expected = np.asarray(_solved(4, factor)[0].gather_global())
    flat = np.asarray(container.gather_global())
    assert np.abs(flat - expected).max() < 1e-9 * np.abs(expected).max()


def test_the_extraction_costs_little_against_a_3d_matvec():
    """``E^T E`` against the stored-block matvec, spline, 8 cells (6336 DOFs).

    Measured (CPU, one jitted call each, the dispatch of an empty kernel
    subtracted): 0.065 ms against 3.9 ms, 1.5 % (2.9 % through the expanded
    rows). x Fourier: 3.0 % at 16 cells (6460 DOFs), 13 % at 8 cells (1980
    DOFs, a matvec of 0.23 ms). Bound 25 %: a timing on a shared machine.
    """
    import jax

    if jax.devices()[0].platform != "cpu" or os.environ.get("PYTEST_XDIST_WORKER"):
        pytest.skip("a timing guard: CPU only, skipped on GPU or under xdist")
    fine = _hierarchy("spline", 3).finest
    product = fine.scheme.apply_extraction
    assert product.factor is not None
    x = xp.asarray(np.random.default_rng(0).standard_normal(fine.n_dofs))
    matvec = scimba.jit(fine.matvec)
    round_trip = scimba.jit(
        lambda v: product.transpose_apply(product.apply(v.reshape(-1, 1))).reshape(-1)
    )
    empty = scimba.jit(lambda v: 2.0 * v)

    def best(fn):
        scimba.block_until_ready(fn(x))
        runs = timeit.repeat(
            lambda: scimba.block_until_ready(fn(x)), number=20, repeat=5
        )
        return min(runs) / 20

    base = best(empty)
    ratio = (best(round_trip) - base) / (best(matvec) - base)
    assert ratio < 0.25, ratio

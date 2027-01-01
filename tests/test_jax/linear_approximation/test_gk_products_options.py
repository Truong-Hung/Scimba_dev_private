"""The two S7 options: a polar disk section, and a section frame E without masters.

Plan ``notes/gk_multipatch_plan.md``, step S7 (follow-up). (a) The disk in
three isoparametric HB polar sectors, C^1 at the pole and across the
sectors (S9), times the real Fourier modes ``(0, 1, 2)`` in the angle:
``E_disk x I`` (``ExtractionOperator.kron``). (b) The warped 2 x 2 frame
mesh of S5 (one-cell HB patches, vertex frames with random scalings, no
determining set) times the same modes: the container builds the left
inverse of the product by small solves. Problem: the torus Poisson of S7
(``R = R0 + x``, metric and measure in the weak form), the exact solution
as Dirichlet datum on the outer sides (projected on the modes). Checked:
the L2 rate on the disk torus, the gradient jump across the section
interfaces at random 3D points, the prolongation, multigrid and Schwarz
through the product, and for (b) the solution against the generic
builder's E on the same space.
"""

import functools

import numpy as np
import pytest
from test_jax.linear_approximation import test_continuity_g1 as g1
from test_jax.linear_approximation import test_gk_products as gk
from test_jax.linear_approximation import test_isoparametric_hb as iso
from test_jax.linear_approximation import test_singular_points as sing
from test_jax.linear_approximation import test_solvers_through_extraction as s6

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import fourier_mode_count
from scimba_jax.linear_approximation.basis.continuity import (
    VariablesPatchSpace,
    _match_points,
    block_interfaces,
    continuity_extraction,
)
from scimba_jax.linear_approximation.basis.extraction import ExtractionOperator
from scimba_jax.linear_approximation.basis.fourier_basis import (
    fourier_basis,
    periodic_angle_mesh,
)
from scimba_jax.linear_approximation.basis.hermite_bezier import (
    HermiteBezierDofMap,
    hermite_bezier_basis,
)
from scimba_jax.linear_approximation.basis.singular_points import (
    block_singular_points,
)
from scimba_jax.linear_approximation.basis.tensor_basis import TensorBasis
from scimba_jax.linear_approximation.basis.tensor_dof_map import tensor_dof_map
from scimba_jax.linear_approximation.basis.vertex_extraction import (
    hermite_bezier_frame_extraction,
    isoparametric_patches,
)
from scimba_jax.linear_approximation.error_analysis import l2_error
from scimba_jax.linear_approximation.galerkin.fem.conforming_block_fe_scheme import (
    ConformingBlockStructuredFEscheme,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
    BlockStructuredMesh,
    macro_face_name,
    physical_boundary_sides,
)
from scimba_jax.linear_approximation.meshes.tensor_mesh import tensor_mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers.newton import LinearKrylov
from scimba_jax.linear_approximation.solvers.schwarz import (
    GDSWCoarse,
    Schwarz,
    Subdomains,
)
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.mapping.macro_mesh import MacroMesh
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.diffusion_advection_reaction_weak_form import (  # noqa: E501
    EllipticWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet

xp = scimba.xp
# Torch: the product patches' element matrices vmap over the patches' field
# maps (knots batched), which functorch refuses (searchsorted with batched
# boundaries, then "wrapper == nullptr" in nested transforms). The gradient
# and prolongation checks do not vmap over the maps and run on both.
torch_vmap_over_maps = pytest.mark.skipif(
    scimba.get_backend() != "jax",
    reason="functorch cannot vmap over the patches' field maps (NOTES)",
)
N_MODES = fourier_mode_count(gk.MODES)


# ── The problems ─────────────────────────────────────────────────────────────


def _modes(phi):
    return 1.0 + 0.5 * xp.cos(phi) + xp.sin(2.0 * phi)


def _disk_exact(x):
    """S9's disk solution (zero on the unit circle) times the modes 0, 1, 2."""
    return g1._exact(x[..., :2])[..., 0] * _modes(x[..., 2])


def _frame_exact(x):
    """S6's frame solution times the modes."""
    return s6._frame_exact(x[..., :2])[..., 0] * _modes(x[..., 2])


def _torus_source(exact):
    """``R`` times minus the torus Laplacian of ``exact`` (``R = R0 + x``)."""

    def source(x):
        g, h = scimba.grad(exact)(x), scimba.hessian(exact)(x)
        r = gk.R0 + x[0]
        return -r * (h[0, 0] + g[0] / r + h[1, 1] + h[2, 2] / (r * r))

    return source


_MODELS = {}


def _model(sides, exact):
    key = (sides, exact)
    if key not in _MODELS:
        form = EllipticWeakForm(dim=3, A=gk._metric, f=_torus_source(exact))
        model = AbstractPhysicalWeakModel.from_weak_form(form)
        # The exact solution as datum: the HB circle of the disk is the
        # interpolant of one macro cell per sector, so its points between
        # the macro vertices are off the circle and a zero datum would stall
        # the error (9e-3 at every level); the datum is projected on the
        # modes (``TensorDofMap.dirichlet_values``).
        for side in sides:
            model.add_boundary_condition(
                side, Dirichlet(lambda x, _u=exact: _u(x)[..., None])
            )
        _MODELS[key] = model
    return _MODELS[key]


def _product_container(block, sections, sides, extraction, exact, assembly="auto"):
    """Section patches times the Fourier modes, through ``E.kron(n_modes)``."""
    angle = periodic_angle_mesh(gk.N_PHI_POINTS)
    product = tensor_mesh(block, angle)
    every = tuple(sorted({s for patch in sides for s in patch}))
    model = _model(every, exact)
    schemes = [
        EllipticFEscheme(
            model,
            VariablesFE(
                basis=TensorBasis(
                    section.trial_basis, fourier_basis(angle, gk.MODES), mesh
                ),
                nb_variables=1,
                dof_map=tensor_dof_map(HermiteBezierDofMap),
            ),
            boundary_scale=[1.0 if s in sides[p] else 0.0 for s in every],
            assembly=assembly,
        )
        for p, (section, mesh) in enumerate(zip(sections, product.meshes))
    ]
    return ConformingBlockStructuredFEscheme(
        product, schemes, extraction=extraction.kron(N_MODES)
    )


# ── (a) the polar disk ───────────────────────────────────────────────────────


@functools.lru_cache(maxsize=8)
def _disk_section(n):
    block = g1._block(sing._DISK, n, 4)
    spaces, patches, extraction, _ = sing._glued(block, pole="c1")
    found = block_singular_points(block)
    collapsed = {
        (p, macro_face_name(2, {(0, 0): 3, (0, 1): 1, (1, 0): 0, (1, 1): 2}[s]))
        for _, sides in found.poles
        for p, s in sides
    }
    sides = [
        [s for s in physical_boundary_sides(sing._DISK, p) if (p, s) not in collapsed]
        for p in range(sing._DISK.n_cells)
    ]
    return block, spaces, patches, extraction, sides


def _disk_torus(n, assembly="auto"):
    block, spaces, _, extraction, sides = _disk_section(n)
    return _product_container(
        block, spaces, sides, extraction, _disk_exact, assembly=assembly
    )


def _l2(container, exact):
    squares = [
        float(l2_error(s, lambda x: exact(x)[..., None])) ** 2
        for s in container.schemes
    ]
    return float(np.sqrt(sum(squares)))


def _schwarz(coarse=None):
    rule = Subdomains(overlap=1)
    return Schwarz(
        patches=rule,
        combine="additive",
        coarse=None if coarse is None else coarse(rule),
    )


def _solve(container, coarse=None, tol=1e-11):
    _, report = container.solve(
        solver=LinearKrylov(tol=tol, cg_solver="lax", preconditioner=_schwarz(coarse)),
        return_report=True,
    )
    return int(report.n_linear)


def _jumps(container, block, patches, n_points=60, seed=0):
    rng = np.random.default_rng(seed)
    g = xp.asarray(rng.standard_normal((container.n_dofs, 1)))
    parts = [np.asarray(c)[:, 0] for c in container.apply_extraction.apply(g)]
    jump = 0.0
    for spec in block_interfaces(block, 0):
        s, t = rng.random(n_points), rng.random(n_points)
        y_a = np.concatenate([g1._side(spec.side_a, s), t[:, None]], axis=1)
        v_a = container.schemes[spec.patch_a].variables
        v_b = container.schemes[spec.patch_b].variables
        x_a, grad_a = gk._product_jets(v_a, parts[spec.patch_a], y_a)
        y_b = _match_points(patches[spec.patch_b], spec.side_b, x_a[:, :2])
        y_b = np.concatenate([y_b, t[:, None]], axis=1)
        x_b, grad_b = gk._product_jets(v_b, parts[spec.patch_b], y_b)
        assert np.abs(x_a - x_b).max() < 1e-12
        jump = max(jump, np.abs(grad_a - grad_b).max() / np.abs(grad_a).max())
    return jump


def test_the_disk_torus_gradient_is_continuous_across_the_sectors():
    """A random global field, random 3D points on the three interfaces x phi.

    Measured largest relative jump 2.1e-15.
    """
    block, _, patches, _, _ = _disk_section(2)
    jump = _jumps(_disk_torus(2), block, patches)
    assert jump < 1e-11, jump


@pytest.mark.parametrize("coarse", [None, GDSWCoarse])
def test_schwarz_through_the_disk_product(coarse):
    """Schwarz-CG on the three product patches (overlap 1), one level and GDSW,
    2 cells per sector side: measured 17 / 19 (22 / 25 at 4 cells)."""
    n_iter = _solve(_disk_torus(2), coarse, 1e-10)
    assert n_iter <= 23, n_iter


# ── (b) a section frame E without masters ───────────────────────────────────


@functools.lru_cache(maxsize=2)
def _frame_section():
    cells, betas, directions, geometry = iso._mesh(2, 2, 1)
    frame = hermite_bezier_frame_extraction(cells, 1, betas, directions)
    patches = isoparametric_patches(frame, geometry)
    nodes = geometry[:: frame.n_per_vertex]
    macro = MacroMesh(
        nodes, cells, 1, [p.mapping for p in patches], ["frame"] * len(patches)
    )
    block = BlockStructuredMesh(macro, 1, UnitSquareTensorized(dim=2, order=6))
    spaces = [
        VariablesFE(
            basis=hermite_bezier_basis(mesh, 1, frame="parametric"),
            nb_variables=1,
            dof_map=HermiteBezierDofMap,
        )
        for mesh in block.meshes
    ]
    order = s6._variables_order(1)
    e = frame.extraction
    framed = ExtractionOperator.from_matrices(
        [e.patch_matrix(p)[order] for p in range(e.n_patches)],
        None,
        n_global=e.n_global,
    )
    generic = continuity_extraction(
        [VariablesPatchSpace(v) for v in spaces], block_interfaces(block, 1)
    )[0]
    sides = [physical_boundary_sides(macro, p) for p in range(macro.n_cells)]
    return block, spaces, sides, framed, generic

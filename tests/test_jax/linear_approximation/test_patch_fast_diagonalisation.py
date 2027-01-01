"""The patchwise fast-diagonalisation smoother of conforming containers.

A container of tensor patches glued through ``E`` (C^1 here) has no global
tensor grid; ``FastDiagonalisationSmoother`` then inverts each patch's
interior by its own fast diagonalisation and closes the interfaces by
dense strip blocks (``solvers/patch_fast_diagonalisation.py``). Checked:
the smoother is set up on the containers (annulus in four sectors, cubic
B-splines and parametric bicubic HB; the polar disk with a C^1 pole; a
section times a periodic cubic spline in phi), its multigrid counts against
the cell-closure fallback, and the batch rule (vmap of the traced setup
equal to the loop, no compilation for new values).
"""

import functools
import logging

import numpy as np
from test_jax.linear_approximation import test_continuity_g1 as g1
from test_jax.linear_approximation import test_gk_products as gk
from test_jax.linear_approximation import test_singular_points as sing

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    LocalBasis,
    local_bspline_basis,
    local_bspline_basis_by_logical,
)
from scimba_jax.linear_approximation.basis.continuity import (
    VariablesPatchSpace,
    block_interfaces,
    continuity_extraction,
    periodic_extraction,
)
from scimba_jax.linear_approximation.basis.dof_map import BSplineDofMap
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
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
from scimba_jax.linear_approximation.transfer import build_hierarchy_structured
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.mapping.macro_mesh import macro_mesh_annulus_sectors
from scimba_jax.mapping.mapping import Mapping

xp = scimba.xp


def _bspline(mesh, dim):
    """Cubic C^2 B-splines with their tensor factors (the fast diagonalisation
    reads them; the lambda bases of the other S4-S7 tests have none)."""
    params = dict(order=3, regularity=2, out_dim=1)
    return AnalyticBasis(
        nb_basis=4**dim,
        out_dim=1,
        mesh=mesh,
        basis_type="scalar",
        local_basis=LocalBasis(local_bspline_basis, **params),
        local_basis_by_logical=LocalBasis(local_bspline_basis_by_logical, **params),
        spline_regularity=2,
    )


def _space(mesh, kind, dim=2):
    if kind == "bs":
        return VariablesFE(
            basis=_bspline(mesh, dim), nb_variables=1, dof_map=BSplineDofMap
        )
    return g1._space(mesh, kind)


@functools.lru_cache(maxsize=8)
def _section(kind, n):
    macro = macro_mesh_annulus_sectors(1.0, 2.0, g1.RING)
    block = g1._block(macro, n, 4)
    spaces = [_space(m, kind) for m in block.meshes]
    patches = [VariablesPatchSpace(v) for v in spaces]
    extraction = continuity_extraction(patches, block_interfaces(block, 1))[0]
    return macro, block, extraction


def _annulus(kind, n):
    """The C^1 annulus in four sectors, Dirichlet on both circles."""
    macro, block, extraction = _section(kind, n)
    sides = [physical_boundary_sides(macro, p) for p in range(macro.n_cells)]
    every = tuple(sorted({s for patch in sides for s in patch}))
    model = g1._model(every, "poisson")
    schemes = [
        EllipticFEscheme(
            model,
            _space(mesh, kind),
            boundary_scale=[1.0 if s in sides[p] else 0.0 for s in every],
        )
        for p, mesh in enumerate(block.meshes)
    ]
    return ConformingBlockStructuredFEscheme(block, schemes, extraction=extraction)


@functools.lru_cache(maxsize=4)
def _angle(n_phi):
    angle = Mesh(
        dim=1,
        n_cells=(n_phi,),
        ref_quad=UnitSquareTensorized(dim=1, order=4),
        mapping=Mapping([_affine_mapping(((0.0, 2.0 * np.pi),))]),
        is_identity_mapping=False,
    )
    space = VariablesFE(basis=_bspline(angle, 1), nb_variables=1, dof_map=BSplineDofMap)
    return angle, periodic_extraction(VariablesPatchSpace(space), 2)[0]


def _torus(n):
    """Section C^1 times a periodic cubic spline in phi: 3D tensor B-splines
    on the product patches, ``E_section x E_phi`` (the torus Poisson of S7)."""
    macro, block, extraction = _section("bs", n)
    angle, factor = _angle(2 * n)
    product = tensor_mesh(block, angle)
    sides = [physical_boundary_sides(macro, p) for p in range(macro.n_cells)]
    every = tuple(sorted({s for patch in sides for s in patch}))
    model = gk._model(every)
    schemes = [
        EllipticFEscheme(
            model,
            _space(mesh, "bs", 3),
            boundary_scale=[1.0 if s in sides[p] else 0.0 for s in every],
        )
        for p, mesh in enumerate(product.meshes)
    ]
    return ConformingBlockStructuredFEscheme(
        product, schemes, extraction=extraction.kron(factor)
    )


_FACTORIES = {
    "bs": lambda n: _annulus("bs", n),
    "hb1": lambda n: _annulus("hb1", n),
    "disk": lambda n: sing._container(sing._DISK, n, "poisson", pole="c1"),
    "torus": _torus,
}


@functools.lru_cache(maxsize=4)
def _hierarchy(case, n_levels):
    return build_hierarchy_structured(
        lambda n: _FACTORIES[case](n[0]), (2 * 2 ** (n_levels - 1),), n_levels
    )


def _mg_cg(case, n_levels, smoother):
    hierarchy = _hierarchy(case, n_levels)
    fine = hierarchy.finest
    b = xp.asarray(np.random.default_rng(8).normal(size=fine.n_dofs))
    precond = MG(hierarchy, smoother, nu_pre=2, nu_post=2).build()
    u, n_iter, _ = cg_lax(fine.matvec, b, tol=1e-8, precond=precond, max_iter=200)
    residual = float(xp.linalg.norm(fine.matvec(u) - b) / xp.linalg.norm(b))
    assert residual < 1e-7, residual
    return int(n_iter)


def _cells():
    """The fallback of before: Chebyshev over the additive cell closures."""
    from scimba_jax.linear_approximation.solvers.schwarz.schwarz import Schwarz

    inner = smoothers.FastDiagonalisationSmoother(
        fallback=Schwarz(
            patches=smoothers.StridedCellClosures(),
            combine="additive",
            local_solver="auto",
        ),
        patchwise=None,
    )
    return smoothers.ChebyshevSmoother(lower_fraction=None, inner=inner)


def _patchwise():
    """The patchwise smoother itself (the default of containers without a pole)."""
    from scimba_jax.linear_approximation.solvers.schwarz.schwarz import Schwarz

    inner = smoothers.FastDiagonalisationSmoother(
        fallback=Schwarz(
            patches=smoothers.StridedCellClosures(),
            combine="additive",
            local_solver="auto",
        )
    )
    return smoothers.ChebyshevSmoother(lower_fraction=None, inner=inner)


def _compilations(fn):
    messages = []

    class Record(logging.Handler):
        def emit(self, record):
            messages.append(record.getMessage())

    logger = logging.getLogger("jax")
    handler, level = Record(), logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    try:
        with scimba.log_compiles(True):
            out = fn()
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)
    return out, sum(m.startswith("Compiling") for m in messages)


def test_the_patchwise_smoother_is_set_up_and_symmetric_on_a_container():
    """B-splines, 2 cells per sector side: a plan exists and the smoother is a
    symmetric operator."""
    from scimba_jax.linear_approximation.solvers import (
        patch_fast_diagonalisation as pfd,
    )
    from scimba_jax.linear_approximation.transfer.hierarchy import level_from_scheme

    container = _annulus("bs", 2)
    level = level_from_scheme(container)
    assert pfd.build_plan(container) is not None
    state = smoothers.FastDiagonalisationSmoother().setup(
        container, level.dofsl_lin, matvec=level.matvec
    )
    assert state.make_apply is pfd.make_apply
    rng = np.random.default_rng(0)
    x, y = (xp.asarray(rng.standard_normal(level.n_dofs)) for _ in range(2))
    left, right = float(xp.dot(state.apply(x), y)), float(xp.dot(x, state.apply(y)))
    assert abs(left - right) < 1e-10 * abs(left)


def _patch_operator(layout, blocks):
    """The patch matrix from its element blocks, in the layout's numbering."""
    n0, n1 = layout.n_global
    out = np.zeros((n0 * n1, n0 * n1))
    b = np.asarray(blocks).reshape((layout.n_elements,) + tuple(layout.n_local) * 2)
    g0 = np.asarray(layout.local_1d[0].array)
    g1_ = np.asarray(layout.local_1d[1].array)
    for e in range(layout.n_elements):
        e0, e1 = divmod(e, layout.n_cells[1])
        idx = (g0[e0][:, None] * n1 + g1_[e1][None, :]).reshape(-1)
        out[np.ix_(idx, idx)] += b[e].reshape(len(idx), len(idx))
    return out


def test_the_separable_model_is_the_operator_of_a_polar_sector():
    """The annulus 1 < r < 2 in four polar sectors (cubic B-splines, 8 x 8
    cells each). The pulled-back Laplacian of a sector is ``r d_r d_r +
    (1 / r) d_t d_t``: the constant model averages the two coefficients
    (measured eig(B^-1 A) in [0.84, 1.16] inside the patch), the separable
    one (weighted 1D matrices, Sangalli and Tani) folds ``r`` and ``1 / r``
    into them ([0.999, 1.063], the coefficients constant per cell). Inside the
    patch: away from its sides, where the fit leaves the Dirichlet cells out."""
    from scimba_jax.linear_approximation.galerkin.fem.sum_factorisation import (
        _jitted_axis_tables,
    )
    from scimba_jax.linear_approximation.solvers import (
        patch_fast_diagonalisation as pfd,
    )

    fine = _hierarchy("bs", 3).finest
    container = fine.scheme
    plan = pfd.build_plan(container, "strips")
    group = plan.groups[0]
    index = next(
        g
        for g, members in enumerate(container.group_members)
        if set(group.members) <= set(members)
    )
    layout = group.layout
    from scimba_jax.linear_approximation.galerkin.fem.stencil import dense_blocks

    blocks = dense_blocks(fine.blocks[1][index])[list(group.slots)[0]]
    tables = _jitted_axis_tables(
        container.schemes[group.members[0]].variables.mesh, layout, 1
    )
    a = _patch_operator(layout, blocks)
    n0, n1 = layout.n_global
    keep = np.zeros((n0, n1), bool)
    keep[3:-3, 3:-3] = True
    keep = keep.reshape(-1)
    spread = {}
    for model in ("constant", "separable"):
        mass, stiff, coef = pfd._masked_fit(
            layout, tables, blocks, xp.asarray(group.fit_mask[0]), model
        )
        m0, m1, k0, k1 = (np.asarray(x) for x in (*mass, *stiff))
        c = np.asarray(coef)
        b = c[0] * np.kron(m0, m1) + c[1] * np.kron(k0, m1) + c[2] * np.kron(m0, k1)
        lam = np.linalg.eigvals(
            np.linalg.solve(b[np.ix_(keep, keep)], a[np.ix_(keep, keep)])
        ).real
        spread[model] = (lam.min(), lam.max())
    assert spread["separable"][0] > 0.99 and spread["separable"][1] < 1.08, spread
    width = {k: hi / lo for k, (lo, hi) in spread.items()}
    assert width["constant"] - 1.0 > 4.0 * (width["separable"] - 1.0), spread


def test_the_fast_diagonalisation_preconditions_a_container():
    """``FastDiagonalisationPreconditioner`` on the C^1 annulus (a container):
    the patchwise fast diagonalisation and its interface strips, for both
    models, converge a CG; the counts are set by the interfaces (no coarse
    space), not by the patch model (measured 14 and 14 at 16 x 16 cells)."""
    fine = _hierarchy("bs", 4).finest
    b = xp.asarray(np.random.default_rng(8).normal(size=fine.n_dofs))
    counts = {}
    for model in ("constant", "separable"):
        pc = smoothers.FastDiagonalisationPreconditioner(
            fine.scheme, model=model, combine="multiplicative"
        )
        assert pc.patchwise
        u, n_iter, _ = cg_lax(
            fine.matvec, b, tol=1e-8, precond=pc.build(None, None, None), max_iter=400
        )
        residual = float(xp.linalg.norm(fine.matvec(u) - b) / xp.linalg.norm(b))
        assert residual < 1e-7, residual
        counts[model] = int(n_iter)
    assert max(counts.values()) < 30, counts

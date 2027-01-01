"""Paths through a weighted extraction that S6 refused (plan S6 follow-up).

Annulus in four sectors glued C^1 (cubic B-splines, every interface row of
``E`` weighted) and the vertex-frame ``E`` of S5 (betas, no masters).
Checked: a nonlocal boundary term (the exterior Dirichlet-to-Neumann map of
the Laplacian on the outer circle) assembled through ``E``, equal to
``E^T A_loc E`` and converging; the views and smoothers that remain refused
say why.
"""

import numpy as np
import pytest
from test_jax.linear_approximation import test_patch_fast_diagonalisation as pfd_test

import scimba
from scimba_jax.linear_approximation.error_analysis import l2_error
from scimba_jax.linear_approximation.galerkin.fem.conforming_block_fe_scheme import (
    ConformingBlockStructuredFEscheme,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.galerkin.nonlocal_boundary import (
    nonlocal_face_data,
    nonlocal_operator,
)
from scimba_jax.linear_approximation.solvers.newton import LinearSolve
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.diffusion_advection_reaction_weak_form import (  # noqa: E501
    EllipticWeakForm,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import (
    Dirichlet,
    LaplaceCircleFarField,
    Robin,
)

xp = scimba.xp


def _scalar(x):
    """``g(r) cos(theta)``, ``g = (r - 1)(8/3 - r)``: zero on the inner circle,
    and ``g'(2) = -g(2) / 2`` on the outer one, the exterior Dirichlet-to-
    Neumann map of the mode ``cos(theta)`` (the far field holds exactly)."""
    r = xp.sqrt(x[0] * x[0] + x[1] * x[1])
    return (r - 1.0) * (8.0 / 3.0 - r) * x[0] / r


def _exact(x):
    return scimba.vmap(_scalar)(x.reshape(-1, 2)).reshape(x.shape[:-1] + (1,))


def _source(x):
    hessian = scimba.hessian(_scalar)(x)
    return -(hessian[0, 0] + hessian[1, 1]).reshape(1)


def _zero(x):
    return xp.zeros(1)


_MODEL = AbstractPhysicalWeakModel(dim=2)
_MODEL.add_weak_form("main", LaplacianWeakForm(dim=2, f=_source))
# the sectors' west sides are the inner circle, their east sides the outer one
_MODEL.add_boundary_condition("west", Dirichlet(_zero))
_MODEL.add_boundary_condition("east", LaplaceCircleFarField(1.0))


def _far_field_container(n, model=_MODEL):
    _, block, extraction = pfd_test._section("bs", n)
    schemes = [
        EllipticFEscheme(model, pfd_test._space(mesh, "bs"), boundary_scale=[1.0, 1.0])
        for mesh in block.meshes
    ]
    return ConformingBlockStructuredFEscheme(block, schemes, extraction=extraction)


def _dense_coo(triplets, n):
    values, rows, cols = triplets
    out = np.zeros((n, n))
    np.add.at(out, (np.asarray(rows), np.asarray(cols)), np.asarray(values))
    return out


def test_a_nonlocal_term_is_assembled_through_a_weighted_extraction():
    """The global operator is ``E^T A_loc E``, ``A_loc`` the same condition
    assembled over the patches' concatenated local numbering (one operator
    for all the faces of the circle: it couples them across the patches).
    Measured 2e-16 relative."""
    container = _far_field_container(2)
    (op,) = container._nonlocal
    extraction = container.extraction
    offsets = np.concatenate([[0], np.cumsum(extraction.sizes)])
    parts = []
    for p, scheme in enumerate(container.schemes):
        data = nonlocal_face_data(scheme.variables, "east")
        parts.append({**data, "rows": data["rows"] + offsets[p]})
    merged = {k: np.concatenate([part[k] for part in parts]) for k in parts[0]}
    local = nonlocal_operator(LaplaceCircleFarField(1.0), "east", merged, 2)
    a_loc = _dense_coo(local.coo(1), int(offsets[-1]))
    e = extraction.matrix().toarray()
    expected = e.T @ a_loc @ e
    got = _dense_coo(op.coo(1), container.n_dofs)
    assert np.abs(got - expected).max() < 1e-13 * np.abs(expected).max()


def _l2(container):
    container.solve(solver=LinearSolve())
    return np.sqrt(sum(float(l2_error(s, _exact)) ** 2 for s in container.schemes))


def test_the_far_field_solution_is_accurate():
    """A source in the annulus, zero inside, the exact far field outside.

    For the mode ``cos(theta)`` the far field is the Robin condition
    ``d_n u + u / 2 = 0``, so the local Robin solve is the reference of the
    discretisation without the nonlocal quadrature. Measured L2 errors on
    4 / 8 / 16 cells per sector side: far field 3.5e-5 / 3.4e-6 / 7.0e-7,
    Robin 3.3e-5 / 2.0e-6 / 1.2e-7 (rate 4.06). The far field's own
    quadrature (Gauss points, near-singular kernel) then limits the rate,
    as on the permutation container (Q3: 2.4e-5 / 1.9e-6).
    """
    robin = AbstractPhysicalWeakModel(dim=2)
    robin.add_weak_form("main", LaplacianWeakForm(dim=2, f=_source))
    robin.add_boundary_condition("west", Dirichlet(_zero))
    robin.add_boundary_condition("east", Robin(0.5, _zero))
    far = _l2(_far_field_container(4))
    local = _l2(_far_field_container(4, robin))
    # one level (4 cells), bound = 1.4 x the measured 3.5e-5 (Robin 3.3e-5)
    assert far < 4.9e-5, far
    assert far < 1.5 * local, (far, local)


def test_the_block_table_views_say_what_to_read_instead():
    """``patch_to_global`` / ``patch_signs`` have no meaning for a row of
    several entries; the message points to the rows of ``E``."""
    container = pfd_test._annulus("bs", 2)
    with pytest.raises(NotImplementedError, match="patch_matrix"):
        container.patch_to_global
    with pytest.raises(NotImplementedError, match="patch_matrix"):
        container.patch_signs
    # ``owner`` is the masters: defined for the generic C^1 extraction
    assert container.owner.shape == (container.n_dofs,)


# ── GenEO: local Neumann problems through E ──────────────────────────────────


def test_the_local_neumann_problems_sum_to_the_operator():
    """Patches as subdomains without overlap: ``sum_i R_i^T A_i^N R_i = A`` on
    the free DOFs, each cell's element matrix spread through its rows of
    ``E`` (``X_c^T A_c X_c``). Measured 1e-16 relative, HB and B-splines."""
    from scimba_jax.linear_approximation.solvers.schwarz import Subdomains
    from scimba_jax.linear_approximation.solvers.schwarz.neumann import (
        local_problems,
    )
    from scimba_jax.linear_approximation.solvers.schwarz.patches import (
        PatchSet,
        constrained_dofs,
    )
    from scimba_jax.linear_approximation.transfer.hierarchy import level_from_scheme

    for kind in ("hb1", "bs"):
        container = pfd_test._annulus(kind, 2)
        rule = Subdomains(overlap=0)
        n = container.n_dofs
        patchset = PatchSet(rule(container), n, cover=False)
        held = constrained_dofs(container)
        neumann = np.asarray(
            local_problems(container, rule.cells(container), patchset, 0.0, held)
        )
        total = np.zeros((n, n))
        for i in range(patchset.n_patches):
            dofs = patchset.idx[i][patchset.mask[i] > 0]
            total[np.ix_(dofs, dofs)] += neumann[i][: len(dofs), : len(dofs)]
        level = level_from_scheme(container)
        a = np.asarray(scimba.jit(scimba.vmap(level.matvec))(xp.eye(n))).T
        free = np.setdiff1d(np.arange(n), held)
        gap = np.abs(total - a)[np.ix_(free, free)].max()
        assert gap < 1e-12 * np.abs(a).max(), (kind, gap)


@pytest.mark.parametrize("kind", ["hb1", "bs"])
def test_geneo_on_a_weighted_extraction_gives_the_direct_solution(kind):
    """The four sectors as subdomains (overlap 1), GenEO nev = 4, CG to 1e-10.

    Measured 11 iterations (HB and B-splines; one level 11, GDSW 11: four
    subdomains leave a coarse space little to do), the direct solution to
    2e-11 relative.
    """
    from scimba_jax.linear_approximation.solvers.newton import LinearKrylov
    from scimba_jax.linear_approximation.solvers.schwarz import (
        GenEOCoarse,
        Schwarz,
        Subdomains,
    )

    rule = Subdomains(overlap=1)
    container = pfd_test._annulus(kind, 4)
    _, report = container.solve(
        solver=LinearKrylov(
            tol=1e-10,
            cg_solver="lax",
            preconditioner=Schwarz(
                patches=rule, combine="additive", coarse=GenEOCoarse(rule, nev=4)
            ),
        ),
        return_report=True,
    )
    flat = np.asarray(container.gather_global())
    direct = pfd_test._annulus(kind, 4)
    direct.solve(solver=LinearSolve())
    expected = np.asarray(direct.gather_global())
    assert np.abs(flat - expected).max() < 1e-8 * np.abs(expected).max()
    # bound = 14 # this does not work on gpu
    bound = 16
    assert int(report.n_linear) <= bound, int(report.n_linear)


def test_hiptmair_refuses_a_weighted_extraction_and_says_why():
    """Hiptmair's auxiliary space is built from block DOF tables of vector
    elements, which a weighted E (scalar C^k gluing) never glues."""
    from scimba_jax.linear_approximation.solvers.smoothers import HiptmairSmoother
    from scimba_jax.linear_approximation.transfer.hierarchy import level_from_scheme

    container = pfd_test._annulus("bs", 2)
    level = level_from_scheme(container)
    with pytest.raises(NotImplementedError, match="scalar C\\^k"):
        HiptmairSmoother(lambda mesh: None).setup(
            container, level.dofsl_lin, matvec=level.matvec
        )


# ── Multigrid through a vertex-frame E (S5 meshes, plan 2.7) ─────────────────


def _frame_problem(nx, n=1, dirichlet=True):
    """The warped ``nx x nx`` frame mesh of S5 (random frame scalings), its
    element maps, and the Poisson model of the S6 frame solve."""
    from test_jax.linear_approximation import test_isoparametric_hb as iso
    from test_jax.linear_approximation import test_solvers_through_extraction as s6

    from scimba_jax.linear_approximation.basis.vertex_extraction import (
        hermite_bezier_frame_extraction,
        isoparametric_patches,
    )
    from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
        physical_boundary_sides,
    )
    from scimba_jax.mapping.macro_mesh import MacroMesh

    cells, betas, directions, geometry = iso._mesh(nx, nx, n)
    frame = hermite_bezier_frame_extraction(cells, n, betas, directions)
    patches = isoparametric_patches(frame, geometry)
    nodes = geometry[:: frame.n_per_vertex]
    macro = MacroMesh(
        nodes, cells, 1, [p.mapping for p in patches], ["frame"] * len(patches)
    )
    sides = [physical_boundary_sides(macro, p) for p in range(macro.n_cells)]
    every = tuple(sorted({s for patch in sides for s in patch}))
    model = AbstractPhysicalWeakModel(dim=2)
    if dirichlet:
        model.add_weak_form("main", LaplacianWeakForm(dim=2, f=s6._frame_source))
        for side in every:
            model.add_boundary_condition(side, Dirichlet(s6._frame_exact))
    else:
        # natural conditions: -Delta u + u = f
        model.add_weak_form(
            "main",
            EllipticWeakForm(
                dim=2,
                A=lambda x: xp.eye(2),
                c=lambda x: 1.0 + 0.0 * x[0],
                f=s6._frame_source,
            ),
        )
        every = ()
    return (cells, betas, directions, n), frame, macro, sides, every, model


def _frame_level(problem, k):
    """The container of the frame mesh with ``k x k`` cells per element: the
    coarse frame ``E`` (``k = 1``) or the refined frame's on the patches."""
    from test_jax.linear_approximation import test_solvers_through_extraction as s6

    from scimba_jax.linear_approximation.basis.extraction import ExtractionOperator
    from scimba_jax.linear_approximation.basis.hermite_bezier import (
        HermiteBezierDofMap,
        hermite_bezier_basis,
    )
    from scimba_jax.linear_approximation.basis.vertex_extraction import (
        frame_extraction_on_patches,
        refine_frame_mesh,
    )
    from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
        BlockStructuredMesh,
    )
    from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
    from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE

    (cells, betas, directions, n), frame, macro, sides, every, model = problem
    quad = UnitSquareTensorized(dim=2, order=2 * n + 4)
    block = BlockStructuredMesh(macro, k, quad)
    spaces = [
        VariablesFE(
            basis=hermite_bezier_basis(mesh, n, frame="parametric"),
            nb_variables=1,
            dof_map=HermiteBezierDofMap,
        )
        for mesh in block.meshes
    ]
    if k == 1:
        order = s6._variables_order(n)
        e = frame.extraction
        extraction = ExtractionOperator.from_matrices(
            [e.patch_matrix(p)[order] for p in range(e.n_patches)],
            None,
            n_global=e.n_global,
        )
    else:
        refined = refine_frame_mesh(
            cells, n, betas, directions, levels=int(round(np.log2(k)))
        )
        extraction = frame_extraction_on_patches(refined, n, spaces[0].connectivity)
    schemes = [
        EllipticFEscheme(
            model, v, boundary_scale=[1.0 if s in sides[p] else 0.0 for s in every]
        )
        for p, v in enumerate(spaces)
    ]
    return ConformingBlockStructuredFEscheme(block, schemes, extraction=extraction)


# ── ORAS: Robin transmission on a conforming container ───────────────────────


def test_a_frame_extraction_has_scaled_owners():
    """A vertex frame with one factor per axis (n = 1) has no masters, but
    every global DOF is read alone by some row (``c_l = w g_j``): ``owner``
    gives those rows, and ``c[owner] / w`` reads the DOFs back."""
    container = _frame_level(_frame_problem(2), 1)
    owner = container.owner
    matrix = container.extraction.matrix().tocsr()
    assert owner.shape == (container.n_dofs,)
    rows = matrix[owner]
    assert np.all(np.diff(rows.indptr) == 1)  # one entry each
    np.testing.assert_array_equal(rows.indices, np.arange(container.n_dofs))
    g = np.random.default_rng(0).standard_normal(container.n_dofs)
    np.testing.assert_allclose((matrix @ g)[owner] / rows.data, g, rtol=1e-13)


def test_the_dirichlet_lifting_does_not_grow_with_the_patches():
    """The quintic frame with Dirichlet data on every physical side, 2 x 2
    and 3 x 3 patches: the residual's program holds the datum's jets once
    (one ``vmap`` over the stacked patches, conditions and points), so its
    size does not depend on the number of patches or conditions. Measured
    2 932 equations at 4 and 9 patches (JAX 0.11.2, the count shifts by tens
    with the JAX version); the site-by-site data
    made 35 575, 63 735 and 103 159 (one call of 1 340 per patch and
    condition, and the patches' own liftings). The solve (three traces)
    is 8 937 equations at 4, 9 and 16 patches and 81 to 729 DOFs (fem
    NOTES)."""
    if scimba.get_backend() != "jax":
        pytest.skip("jaxpr equation count (JAX)")
    import re

    import jax
    from test_jax.linear_approximation.test_solvers_through_extraction import (
        _equations,
    )

    JAX_VERSION = tuple(int(p) for p in re.findall(r"\d+", jax.__version__)[:2])
    # "0.12.0" -> (0, 12) ; "0.10.0" -> (0, 10) ; "0.12.0rc1" -> (0, 12)

    counts = []
    for nx in (2, 3):
        container = _frame_level(_frame_problem(nx, 2), 1)
        cls = type(container)
        jaxpr = jax.make_jaxpr(lambda f, c=container: cls._assembly_scheme_pure(c, f))(
            xp.zeros(container.n_dofs)
        )
        counts.append(_equations(jaxpr.jaxpr))
    if JAX_VERSION >= (0, 12):
        assert counts[0] == counts[1]  # Rémi: this depends on Jax version :-(
    # true on jax 0.12.1 but not 0.10.0
    else:
        counts[1] < 5000
    assert counts[0] < 5000, counts

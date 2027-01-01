"""Slow runs moved from tests/test_jax/linear_approximation/test_solvers_through_extraction.py (each took more than 10 s)."""

import numpy as np
import pytest
import scipy.sparse.linalg
from test_jax.linear_approximation import test_isoparametric_hb as iso
from test_jax.linear_approximation.test_solvers_through_extraction import (
    BlockStructuredMesh,
    HermiteBezierDofMap,
    LinearSolve,
    MacroMesh,
    UnitSquareTensorized,
    VariablesFE,
    _container,
    _dense,
    _equations,
    _frame_container,
    _frame_exact,
    _hierarchy,
    _mg_cg,
    _rhs,
    _variables_order,
    hermite_bezier_basis,
    hermite_bezier_frame_extraction,
    iso,
    isoparametric_patches,
    np,
    pytest,
    scimba,
    smoothers,
    xp,
)

from scimba_jax.linear_approximation.basis.continuity import (
    VariablesPatchSpace,
    block_interfaces,
    continuity_extraction,
)
from scimba_jax.linear_approximation.basis.extraction import ExtractionOperator
from scimba_jax.linear_approximation.basis.vertex_extraction import (
    hermite_bezier_frame_extraction,
)
from scimba_jax.linear_approximation.solvers import smoothers
from scimba_jax.linear_approximation.solvers.newton import LinearKrylov, LinearSolve
from scimba_jax.linear_approximation.solvers.schwarz import Schwarz, Subdomains
from scimba_jax.linear_approximation.transfer import transfer_between


def bench_a_biharmonic_mg_solve_gives_the_direct_solution():
    """Simply supported plate, cubic B-splines glued C^1, 2 / 4 / 8 cells.

    Measured MG-CG (V(2,2), Jacobi-Chebyshev) to 1e-12: 45 iterations.
    """
    hierarchy = _hierarchy("bs", 3, "plate")
    scheme = hierarchy.finest.scheme
    u, n_iter = _mg_cg(
        hierarchy, smoothers.ChebyshevSmoother(), b=_rhs(scheme), tol=1e-12
    )
    direct = _container("bs", 8, "plate")
    direct.solve(solver=LinearSolve())
    expected = np.asarray(direct.gather_global())
    assert np.abs(np.asarray(u) - expected).max() < 1e-8 * np.abs(expected).max()
    assert n_iter <= 60, n_iter


@pytest.mark.parametrize("n", [1, 2])
def bench_the_dirichlet_data_of_a_field_map_are_its_jets_and_stay_small(n):
    """``d^q (g o F)`` at the vertices of a parametric HB patch on a field map,
    by truncated Taylor arithmetic (the map's closed-form jets, the datum's
    derivatives by one chain), against nested forward mode through ``F``:
    measured gaps 6e-17. The program of one call (JAX) has 503 / 1339
    equations for n = 1 / 2 (the jets once per vertex), against 2237 /
    23929 by nested forward mode through the map's Horner loops (the
    quintic frame solve with Dirichlet data then compiled in more than
    5 GB); 2000 leaves a margin and fails on the old route at n = 2. A
    container takes this call once per patch group and datum structure
    (test_weighted_extraction_paths)."""
    import itertools

    from scimba_jax.linear_approximation.basis.hermite_bezier import (
        partial_derivative,
    )

    cells, betas, directions, geometry = iso._mesh(2, 1, n)
    frame = hermite_bezier_frame_extraction(cells, n, betas, directions)
    patches = isoparametric_patches(frame, geometry)
    nodes = geometry[:: frame.n_per_vertex]
    macro = MacroMesh(
        nodes, cells, 1, [p.mapping for p in patches], ["frame"] * len(patches)
    )
    block = BlockStructuredMesh(macro, 1, UnitSquareTensorized(dim=2, order=4))
    variables = VariablesFE(
        basis=hermite_bezier_basis(block.meshes[0], n, frame="parametric"),
        nb_variables=1,
        dof_map=HermiteBezierDofMap,
    )
    dof_map = variables._dof_map
    indices = np.arange(4 * (n + 1) ** 2)  # every slot of the four vertices
    positions = xp.zeros((indices.size, 2))
    values = np.asarray(variables.dirichlet_values(_frame_exact, positions, indices))
    mapping = dof_map.mesh.mapping

    def composed(z):
        return _frame_exact(mapping.local_mapping(z[None])[0])

    y = dof_map._logical_vertices(indices)
    keys = list(itertools.product(range(n + 1), repeat=2))
    reference = np.stack(
        [
            np.asarray(scimba.vmap(partial_derivative(composed, k))(y)).reshape(
                indices.size, -1
            )
            for k in keys
        ],
        axis=1,
    )[np.arange(indices.size), dof_map.derivative_slots(indices)]
    gap = np.abs(values - reference).max() / np.abs(reference).max()
    assert gap < 1e-12, gap
    if scimba.get_backend() == "jax":
        import jax

        jaxpr = jax.make_jaxpr(
            lambda p: variables.dirichlet_values(_frame_exact, p, indices)
        )(positions)
        count = _equations(jaxpr.jaxpr)
        assert count < 2000, count


def bench_a_solve_through_the_vertex_frame_extraction():
    """2 x 2 warped elements (one interior vertex), random frame scalings:
    the derivative rows are weighted with one entry each, so a Dirichlet
    derivative DOF carries ``d / beta``. No masters: the container builds the
    left inverse by small solves. Same space as the generic builder on the
    same element maps, so the same discrete solution: measured 2e-13
    relative (1e-12 on 3 x 3 elements by direct solves, with the same L2
    error, 2.1e-4, to 12 digits). CG converges in 33 iterations here; on 3 x
    3 it stops at its cap of 64 with a residual of 7e-5 (the random
    scalings), which is why the grid is not larger."""
    cells, betas, directions, geometry = iso._mesh(2, 2, 1)
    frame = hermite_bezier_frame_extraction(cells, 1, betas, directions)
    assert frame.extraction.masters is None
    order = _variables_order(1)

    def by_frame(block, spaces):
        e = frame.extraction
        return ExtractionOperator.from_matrices(
            [e.patch_matrix(p)[order] for p in range(e.n_patches)],
            None,
            n_global=e.n_global,
        )

    def by_builder(block, spaces):
        return continuity_extraction(
            [VariablesPatchSpace(v) for v in spaces], block_interfaces(block, 1)
        )[0]

    framed = _frame_container(frame, cells, geometry, by_frame)
    extraction = framed.extraction
    assert extraction.masters is None and extraction.has_left_inverse
    assert sum(extraction.single_entry_rows(p)[0].size for p in range(2)) > 0
    # Krylov: 5.7 s per solve against 9.6 s for a dense Jacobian (compiled).
    krylov = LinearKrylov(tol=1e-13, cg_solver="lax")
    framed.solve(solver=krylov)
    generic = _frame_container(frame, cells, geometry, by_builder)
    generic.solve(solver=krylov)
    a = np.concatenate(
        [np.asarray(s.variables.dofsl).reshape(-1) for s in framed.schemes]
    )
    b = np.concatenate(
        [np.asarray(s.variables.dofsl).reshape(-1) for s in generic.schemes]
    )
    assert np.abs(a - b).max() < 1e-10 * np.abs(b).max()
    # The left inverse reads the global DOFs back: E R c = c on the space.
    g = np.asarray(framed.gather_global())
    again = np.concatenate(
        [np.asarray(p).reshape(-1) for p in framed.split(xp.asarray(g))]
    )
    assert np.abs(again - a).max() < 1e-12 * np.abs(a).max()


@pytest.mark.parametrize("kind", ["hb1", "bs"])
def bench_the_prolongation_reproduces_the_coarse_field(kind):
    """2 then 4 cells per sector side, a random coarse field.

    Measured field gap 6e-16 (HB) and 9e-16 (B-splines) relative at random
    points; ``R_c R_loc E_f P`` is the identity to 7e-15.
    """
    coarse, fine = _container(kind, 2), _container(kind, 4)
    transfer = transfer_between(coarse, fine)
    assert transfer.fine_extraction is not None  # the weighted path
    rng = np.random.default_rng(0)
    g = xp.asarray(rng.standard_normal(coarse.n_dofs))
    g_fine = transfer.prolong(g)
    gap = 0.0
    for p, (c_part, f_part) in enumerate(zip(coarse.split(g), fine.split(g_fine))):
        v_c, v_f = coarse.schemes[p].variables, fine.schemes[p].variables
        x = v_c.mesh.mapping.local_mapping(xp.asarray(rng.random((50, 2))))
        v_c.dofsl = c_part.reshape(v_c.dofsl.shape)
        v_f.dofsl = f_part.reshape(v_f.dofsl.shape)
        a, b = np.asarray(v_c.evaluate(x)), np.asarray(v_f.evaluate(x))
        gap = max(gap, np.abs(a - b).max() / np.abs(a).max())
    assert gap < 1e-14, gap
    back = transfer.restrict_primal(g_fine)
    assert float(xp.max(xp.abs(back - g))) < 1e-13
    r = xp.asarray(rng.standard_normal(fine.n_dofs))
    left = float(xp.sum(g_fine * r))
    assert abs(left - float(xp.sum(g * transfer.restrict_dual(r)))) < 1e-12 * abs(left)


def bench_the_coo_export_is_the_operator_and_solves_directly():
    """``E^T A E`` in triplets: the operator to 1.5e-16, and a sparse direct
    solve of the exported matrix equals the Schwarz-CG solve (HB, 4 cells)."""
    container = _container("hb1", 4)
    cls = type(container)
    n = container.n_dofs
    blocks = cls.element_matrices(container, container._initial_dofs().reshape(-1))
    values, rows, cols = cls.coo_from_blocks(container, blocks)
    matrix = scipy.sparse.csr_matrix((np.asarray(values), (rows, cols)), shape=(n, n))
    operator = _dense(lambda v: cls._block_apply(container, blocks, v), n)
    assert np.abs(matrix.toarray() - operator).max() < 1e-13 * np.abs(operator).max()
    direct = scipy.sparse.linalg.spsolve(matrix.tocsc(), np.asarray(_rhs(container)))
    # Plain CG stalls on HB (the derivative DOFs spread the spectrum).
    container.solve(
        solver=LinearKrylov(
            tol=1e-13,
            cg_solver="lax",
            preconditioner=Schwarz(patches=Subdomains(overlap=1), combine="additive"),
        )
    )
    iterative = np.asarray(container.gather_global())
    assert np.abs(direct - iterative).max() < 1e-9 * np.abs(direct).max()


@pytest.mark.parametrize("kind, cap", [("hb1", 21), ("bs", 26)])
def bench_the_mg_count_is_bounded_over_three_levels(kind, cap):
    """V(2,2), damped Jacobi (the diagonal of ``E^T A E`` from the triplets).

    Measured MG-CG to 1e-8 on 2 / 3 levels (4 / 8 cells per sector side,
    coarse 2): HB 16 / 18, B-splines 22 / 23.
    """
    counts = [
        _mg_cg(_hierarchy(kind, n), smoothers.DampedJacobiSmoother(omega=2.0 / 3.0))[1]
        for n in (2, 3)
    ]
    assert abs(counts[1] - counts[0]) <= 2 and max(counts) <= cap, counts


def bench_merged_subdomains_join_blocks():
    """``Subdomains(merge=...)``: blocks joined into one subdomain each.

    Two pairs of sectors: two subdomains whose DOFs are the unions of the
    sectors' (overlap 0), and the Schwarz solve still gives the direct
    solution. A block in two groups is refused.
    """
    container = _container("hb1", 2)
    single = Subdomains(overlap=0)(container)
    merged = Subdomains(overlap=0, merge=((0, 1), (2, 3)))(container)
    assert len(single) == 4 and len(merged) == 2
    assert np.array_equal(merged[0], np.union1d(single[0], single[1]))
    assert np.array_equal(merged[1], np.union1d(single[2], single[3]))
    partial = Subdomains(overlap=0, merge=((1, 2),))(container)
    assert len(partial) == 3
    assert np.array_equal(partial[1], np.union1d(single[1], single[2]))
    with pytest.raises(ValueError, match="two groups"):
        Subdomains(merge=((0, 1), (1, 2)))(container)
    _, report = container.solve(
        solver=LinearKrylov(
            tol=1e-10,
            cg_solver="lax",
            preconditioner=Schwarz(
                patches=Subdomains(overlap=1, merge=((0, 1), (2, 3))),
                combine="additive",
            ),
        ),
        return_report=True,
    )
    direct = _container("hb1", 2)
    direct.solve(solver=LinearSolve())
    expected = np.asarray(direct.gather_global())
    flat = np.asarray(container.gather_global())
    assert np.abs(flat - expected).max() < 1e-8 * np.abs(expected).max()

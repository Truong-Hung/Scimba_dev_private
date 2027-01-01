"""One solve per mode on a product sequence: Krylov, direct, Schwarz, multigrid, sums.

The operator is the H(div) one of mode ``n``, ``M2 + a Dv^T M3 Dv`` on a torus
section, ``u . n = 0``: symmetric positive definite, with cos / sin coupling.
Each preconditioner must reach the direct solution and be symmetric; a second
mode (same structure) must not compile another Krylov program.
"""

import numpy as np
import pytest
import scipy.sparse

import scimba
from scimba_jax.linear_approximation.basis.periodic_factor import FourierFactor
from scimba_jax.linear_approximation.basis.product_derham import ProductDeRham
from scimba_jax.linear_approximation.meshes.unstructured_mesh import UnstructuredMesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers import mode_solvers, sparse_direct
from scimba_jax.linear_approximation.solvers.mode_multigrid import SectionHierarchy
from scimba_jax.linear_approximation.solvers.mode_solvers import (
    AdditiveSpaces,
    ChebyshevJacobi,
    MassInverse,
    SparseDirect,
    on_matrices,
    schwarz_inverse,
    solve_mode,
)
from scimba_jax.linear_approximation.solvers.schwarz import (
    Schwarz,
    Subdomains,
    VertexStars,
)
from scimba_jax.linear_approximation.solvers.schwarz.patches import constrained_dofs
from scimba_jax.mapping.mesh_hierarchy import mesh_hierarchy_ogrid_disk
from scimba_jax.time_discrete.schur_crank_nicolson import SchurCrankNicolson

xp = scimba.xp
WEIGHT = 30.0


@pytest.fixture(scope="module")
def problem():
    hierarchy = mesh_hierarchy_ogrid_disk(2, n=1)
    sequences = [
        ProductDeRham(
            UnstructuredMesh(
                np.asarray(hierarchy[k].nodes) + np.array([3.0, 0.0]),
                np.asarray(hierarchy[k].cells),
                UnitSquareTensorized(dim=2, order=4),
                order=2,
            ),
            0,
            FourierFactor((0, 2)),
        )
        for k in range(2)
    ]
    fine = sequences[-1]
    div = fine.divergence()
    stiffness = div.T @ fine.mass("l2") @ div
    operator = (fine.mass("hdiv") + WEIGHT * stiffness).held(fine.free("hdiv"))
    rng = np.random.default_rng(0)
    b = fine.free("hdiv") * rng.standard_normal(fine.n_dofs("hdiv"))
    children = [np.asarray(hierarchy.children_of(0))]
    return sequences, children, operator, xp.asarray(b)


def _inverse(name, problem, mode):
    sequences, children, operator, _ = problem
    matrix = operator.matrix(mode)
    carrier = sequences[-1].carrier("hdiv")
    if name == "stars":
        return schwarz_inverse(
            Schwarz(VertexStars(), combine="additive"), carrier, matrix
        )
    if name == "subdomains":
        # overlapping cell groups of a multi-space scheme
        rule = Subdomains(parts=3, overlap=1)
        return schwarz_inverse(Schwarz(rule, combine="additive"), carrier, matrix)
    if name == "sweep":
        return schwarz_inverse(Schwarz(VertexStars()), carrier, matrix)
    if name == "chebyshev":
        return ChebyshevJacobi(matrix, degree=6)
    if name == "multigrid":
        hierarchy = SectionHierarchy(sequences, children, "hdiv")
        return hierarchy.inverse(matrix, Schwarz(VertexStars()), nu_pre=1, nu_post=1)
    return AdditiveSpaces(
        [None], [_inverse("stars", problem, mode)], matrix.diagonal(), 0.5
    )


@pytest.mark.parametrize(
    "name", ["stars", "sweep", "subdomains", "multigrid", "sum", "chebyshev"]
)
def test_every_preconditioner_reaches_the_direct_solution(problem, name):
    _, _, operator, b = problem
    exact, report = solve_mode(operator, 1, b, SparseDirect(operator.matrix(1)))
    assert report.iterations == 0 and report.residual < 1e-10
    inverse = _inverse(name, problem, 1)
    x, report = solve_mode(operator, 1, b, inverse, "lax", 1e-10, 200)
    assert report.residual < 1e-9
    assert xp.abs(x - exact).max() < 1e-7 * xp.abs(exact).max()
    _, plain = solve_mode(operator, 1, b, None, "lax", 1e-10, 2000)
    assert report.iterations < plain.iterations
    u, v = np.random.default_rng(1).standard_normal((2, b.shape[0]))
    left = float(xp.asarray(v) @ inverse(xp.asarray(u)))
    right = float(xp.asarray(u) @ inverse(xp.asarray(v)))
    assert abs(left - right) < 1e-8 * max(abs(left), 1e-12)


def test_a_second_mode_compiles_no_krylov_program(problem):
    _, _, operator, b = problem
    solve_mode(operator, 1, b, _inverse("stars", problem, 1), "lax")
    before = mode_solvers._krylov._cache_size()
    solve_mode(operator, 0, b, _inverse("stars", problem, 0), "lax")
    assert mode_solvers._krylov._cache_size() == before


def test_a_direct_factor_works_inside_a_compiled_solve(problem):
    _, _, operator, b = problem
    inverse = AdditiveSpaces([None], [SparseDirect(operator.matrix(1))])
    _, report = solve_mode(operator, 1, b, inverse, "lax", 1e-10)
    assert report.iterations <= 2 and report.residual < 1e-9


def test_the_reduced_crank_nicolson_conserves_the_energy(problem):
    """``M u' = Dv^T M3 q``, ``q' = -Dv u``: the energy at the solver's tolerance,
    and the same step as the full coupled matrix."""
    sequences, _, _, b = problem
    seq = sequences[-1]
    mass, mass_q, div = seq.mass("hdiv"), seq.mass("l2"), seq.divergence()
    stepper = SchurCrankNicolson(mass, [-div], [div.T @ mass_q], 0.3, seq.free("hdiv"))
    mode = 1
    u, q = b, div.apply(mode, b) * 0.1

    def energy(u, q):
        return float(u @ mass.apply(mode, u) + q @ mass_q.apply(mode, q))

    inverse = SparseDirect(stepper.operator.matrix(mode))
    start = energy(u, q)
    for _ in range(4):
        rhs = stepper.rhs(mode, u, [q])
        new, report = solve_mode(stepper.operator, mode, rhs, inverse)
        (q_new,) = stepper.finish(mode, u, new, [q])
        half = 0.5 * float(stepper.dt)
        momentum = mass.apply(mode, new - u) - half * div.transpose(
            mode, mass_q.apply(mode, q + q_new)
        )
        free = xp.asarray(seq.free("hdiv"))
        assert xp.abs(free * momentum).max() < 1e-9
        u, q = new, q_new
    assert abs(energy(u, q) - start) < 1e-9 * start


@pytest.mark.parametrize("name", ["stars", "multigrid"])
def test_a_free_boundary_is_declared_free_by_the_carrier(problem, name):
    """The same operator WITHOUT the essential condition. A carrier that declares the
    boundary DOFs anyway is wrong (its patches drop them, the cycle zeroes them):
    the preconditioned operator then had eigenvalues of negative real part."""
    sequences, children, _, _ = problem
    seq = sequences[-1]
    div = seq.divergence()
    operator = seq.mass("hdiv") + WEIGHT * (div.T @ seq.mass("l2") @ div)
    matrix = operator.matrix(1)
    if name == "stars":
        carrier = seq.carrier("hdiv", essential=False)
        assert constrained_dofs(carrier).size == 0
        assert constrained_dofs(seq.carrier("hdiv")).size > 0
        inverse = schwarz_inverse(Schwarz(VertexStars()), carrier, matrix)
    else:
        hierarchy = SectionHierarchy(sequences, children, "hdiv", essential=False)
        inverse = hierarchy.inverse(matrix, Schwarz(VertexStars()), nu_pre=1, nu_post=1)
    b = xp.asarray(np.random.default_rng(5).standard_normal(matrix.shape[0]))
    exact = np.linalg.solve(matrix.toarray(), np.asarray(b))
    x, report = solve_mode(operator, 1, b, inverse, "lax", 1e-10, 60)
    assert report.residual < 1e-9 and report.iterations < 40
    np.testing.assert_allclose(np.asarray(x), exact, atol=1e-6 * np.abs(exact).max())


def test_a_sweep_follows_the_couplings_of_the_matrix(problem):
    """``A`` couples DOFs two cells apart (a product of sparse maps): two patches of one
    colour must share no entry of it, else the sweep is a block Jacobi there and may
    amplify. The colours read off the cells do not see these entries."""
    sequences, _, _, _ = problem
    seq = sequences[-1]
    div, mass = seq.divergence(), seq.mass("l2")
    k = (div.T @ mass @ div).matrix(1)
    wide = (seq.mass("hdiv").matrix(1) + k @ k).tocsr()
    carrier = seq.carrier("hdiv", essential=False)

    def clashes(schwarz):
        patchset, _ = schwarz._topology(carrier, wide.shape[0])
        schwarz._sweep_colours(carrier, patchset)
        member = scipy.sparse.csr_matrix(
            (np.ones(patchset.idx.size), (np.repeat(np.arange(patchset.n_patches),
             patchset.width), patchset.idx.reshape(-1))),
            shape=(patchset.n_patches, wide.shape[0] + 1),
        )[:, :-1]  # fmt: skip
        coupled = (member @ abs(wide) @ member.T).tocoo()
        colours = np.asarray(patchset.sweep)
        apart = coupled.row != coupled.col
        return int(np.sum(apart & (colours[coupled.row] == colours[coupled.col])))

    rule = Schwarz(VertexStars(rule="closure"))
    assert clashes(rule) > 0
    assert clashes(on_matrices(rule, [wide])) == 0


def test_the_patches_of_two_multi_space_schemes_are_not_shared(problem):
    """Same rule, same size: another mesh or other held DOFs are other patches."""
    sequences, _, _, _ = problem
    seq = sequences[-1]
    schwarz = Schwarz(VertexStars(), combine="additive")
    free, held = seq.carrier("hdiv", False), seq.carrier("hdiv")
    keys = [schwarz._topology(c, seq.n_dofs("hdiv"))[1] for c in (free, held)]
    assert keys[0] != keys[1]
    moved = UnstructuredMesh(
        np.asarray(seq.mesh.nodes) * 1.1, np.asarray(seq.mesh.cells),
        seq.mesh.ref_quad, order=2,
    )  # fmt: skip
    other = ProductDeRham(moved, 0, seq.factor).carrier("hdiv")
    assert schwarz._topology(other, seq.n_dofs("hdiv"))[1] != keys[1]


def test_a_single_level_is_refused(problem):
    sequences, children, _, _ = problem
    with pytest.raises(ValueError, match="two nested levels"):
        SectionHierarchy(sequences[:1], children, "hdiv")


def test_an_augmented_factorisation_applies_the_schur_inverse():
    rng = np.random.default_rng(2)
    a, b, c = rng.standard_normal((3, 4, 4))
    a, d = a + 8 * np.eye(4), 3.0 * np.eye(4)
    r = rng.standard_normal(4)
    inverse = SparseDirect(np.block([[a, b], [c, d]]), keep=4)
    expected = np.linalg.solve(a - b @ np.linalg.inv(d) @ c, r)
    np.testing.assert_allclose(np.asarray(inverse(xp.asarray(r))), expected, atol=1e-12)


def test_the_mass_inverse_is_exact_as_a_product(problem):
    sequences, _, _, _ = problem
    mass = sequences[0].mass("h1")
    inverse = MassInverse(mass, 2)
    x = xp.asarray(np.random.default_rng(3).standard_normal(mass.shape[0]))
    products = scimba.jit(scimba.vmap(lambda n: inverse.apply(n, mass.apply(n, x))))(
        xp.arange(2)
    )
    np.testing.assert_allclose(np.asarray(products), np.stack([x, x]), atol=1e-11)
    ones = np.ones(mass.shape[0])
    lumped = inverse.matrix(0) @ (mass.matrix(0) @ ones)
    np.testing.assert_allclose(lumped, ones, atol=1e-11)


@pytest.mark.parametrize("order", [0, 1])
@pytest.mark.parametrize("kind", ["hdiv", "hcurl", "l2"])
def test_the_reference_frame_transfer_is_the_physical_one_on_nested_cells(kind, order):
    """Curved Q2 O-grid cells split by ``mesh_hierarchy``: the geometry is nested, so
    the slots' reference matrices (signs per cell) are the physical fit."""
    from scimba_jax.linear_approximation.transfer.vector_element import (
        NestedVectorElementTransfer,
    )

    hierarchy = mesh_hierarchy_ogrid_disk(2, n=1)
    coarse, fine = (
        ProductDeRham(
            UnstructuredMesh(
                np.asarray(hierarchy[k].nodes),
                np.asarray(hierarchy[k].cells),
                UnitSquareTensorized(dim=2, order=2 * order + 4),
                order=2,
            ),
            order,
            FourierFactor((1,)),
        )
        .carrier(kind, False)
        .variables_list[0]
        for k in range(2)
    )
    children = np.asarray(hierarchy.children_of(0))
    reference = NestedVectorElementTransfer(coarse, fine, children)
    physical = NestedVectorElementTransfer(coarse, fine, children, frame="physical")
    scale = float(xp.abs(physical.per_cell).max())
    gap = float(xp.abs(reference.per_cell - physical.per_cell).max())
    assert gap < 1e-11 * scale


@pytest.mark.parametrize("kind", ["hdiv", "hcurl", "l2"])
def test_a_degree_step_is_the_inclusion_of_the_lower_degree(kind):
    """``k = 0`` into ``k = 1`` on the same curved cells (a ``(n, 1)`` table): the
    assembled reference prolongation is the dense physical fit of the two spaces."""
    from scimba_jax.linear_approximation.solvers.mode_multigrid import (
        _space_prolongation,
    )
    from scimba_jax.linear_approximation.transfer.vector_element import (
        vector_element_prolongation,
    )

    hierarchy = mesh_hierarchy_ogrid_disk(1, n=1)
    mesh = UnstructuredMesh(
        np.asarray(hierarchy[0].nodes),
        np.asarray(hierarchy[0].cells),
        UnitSquareTensorized(dim=2, order=6),
        order=2,
    )
    coarse, fine = (
        ProductDeRham(mesh, k, FourierFactor((1,)))
        .carrier(kind, False)
        .variables_list[0]
        for k in (0, 1)
    )
    identity = np.arange(mesh.n_cells_total)[:, None]
    reference = _space_prolongation(coarse, fine, identity).toarray()
    dense = vector_element_prolongation(coarse, fine)  # on the flat (dof, field)
    width = dense.shape[0] // reference.shape[0]
    expected = np.kron(reference, np.eye(width))
    np.testing.assert_allclose(expected, dense, atol=1e-11 * np.abs(dense).max())


def test_a_sparse_coarse_lu_is_the_dense_one(problem):
    """``MG(coarse="sparse")``: the host LU of the coarsest level, the same cycle."""
    sequences, children, operator, b = problem
    hierarchy = SectionHierarchy(sequences, children, "hdiv")
    matrix = operator.matrix(0)
    cycles = [
        hierarchy.inverse(matrix, Schwarz(VertexStars()), coarse=coarse)
        for coarse in ("lu", "sparse")
    ]
    dense, sparse = (scimba.jit(lambda c, r: c(r))(c, b) for c in cycles)
    np.testing.assert_allclose(
        np.asarray(sparse), np.asarray(dense), atol=1e-10 * float(xp.abs(dense).max())
    )


def test_the_default_ordering_of_a_symmetric_pattern_fills_less(problem):
    """Minimum degree on ``A^T + A`` (pivot 0.01, symmetric mode) by default on an
    FE pattern: less fill than COLAMD, the same residual; COLAMD for a
    pattern that is not symmetric."""
    _, _, operator, b = problem
    matrix = operator.matrix(1)
    before = (matrix.indices.copy(), matrix.data.copy())
    assert sparse_direct.ordering_of(matrix) == sparse_direct.SYMMETRIC_PATTERN
    # the pattern check leaves the caller's (non-canonical) CSR as it is
    assert all((a == b).all() for a, b in zip(before, (matrix.indices, matrix.data)))
    rhs = np.asarray(b)
    colamd = sparse_direct.host_lu(matrix, "colamd")
    default = SparseDirect(matrix)
    for x, fill in [
        (colamd.solve(rhs), colamd.L.nnz + colamd.U.nnz),
        (np.asarray(default(b)), int(default.nnz)),
    ]:
        assert np.linalg.norm(matrix @ x - rhs) < 1e-10 * np.linalg.norm(rhs)
    # measured 1540 against 2117 on this operator
    assert int(default.nnz) < 0.85 * (colamd.L.nnz + colamd.U.nnz)
    default.release()
    # one entry off the symmetric pattern keeps the minimum degree (the JET Schur
    # matrices store 99 % of their transposed entries); a triangle does not
    skew = scipy.sparse.lil_matrix(matrix)
    skew[0, matrix.shape[0] - 1] = 1e-3
    assert sparse_direct.ordering_of(skew) == sparse_direct.SYMMETRIC_PATTERN
    triangle = scipy.sparse.tril(matrix).tocsr()
    assert sparse_direct.pattern_symmetry(triangle) == 0.0
    assert sparse_direct.ordering_of(triangle) == sparse_direct.GENERAL_PATTERN


def test_a_coupled_hierarchy_carries_two_members_end_to_end(problem):
    """``coupled_carrier`` numbers two members one after the other; a coupled
    section multigrid on ``diag(A, M3)`` solves both blocks."""
    from scimba_jax.linear_approximation.basis.product_derham import coupled_carrier

    sequences, children, operator, _ = problem
    fine = sequences[-1]
    carrier = coupled_carrier([(fine, "hdiv", True), (fine, "l2", False)])
    n_u, n_p = fine.n_dofs("hdiv"), fine.n_dofs("l2")
    assert int(scimba.xp.size(carrier._initial_dofs())) == n_u + n_p
    pairs = [(s, s) for s in sequences]
    hierarchy = SectionHierarchy(pairs, children, ("hdiv", "l2"), (True, False))
    assert hierarchy.prolongations[0].shape[0] == n_u + n_p
    matrix = scipy.sparse.block_diag(
        [operator.matrix(1), fine.mass("l2").matrix(1)], format="csr"
    )
    inverse = hierarchy.inverse(matrix, Schwarz(VertexStars()), nu_pre=1, nu_post=1)
    b = np.random.default_rng(3).standard_normal(n_u + n_p)
    b[:n_u] *= fine.free("hdiv")
    exact = scipy.sparse.linalg.spsolve(matrix.tocsc(), b)
    from scimba_jax.linear_approximation.solvers.krylov import linear_solve

    product = mode_solvers.coo_operator(matrix)
    x, n_iter, _ = linear_solve(
        "fgmres:30", product, xp.asarray(b), 1e-10 * np.linalg.norm(b), inverse, 60
    )
    assert int(n_iter) < 30
    np.testing.assert_allclose(np.asarray(x), exact, atol=1e-6 * np.abs(exact).max())

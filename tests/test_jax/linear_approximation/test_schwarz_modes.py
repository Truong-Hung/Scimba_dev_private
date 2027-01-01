"""The mode-block preconditioner of a section x Fourier space (``schwarz/modes``).

Toroidal modes as Schwarz patches: the fast extraction (every mode probed at
once) against the generic one, the LU and MG local solvers, a phi-averaged
model operator, and the factor transfer the section multigrid runs on.
"""

import jax
import numpy as np
import pytest
from test_jax.linear_approximation import test_fourier_toroidal_fem as torus
from test_jax.linear_approximation import test_tensor_assembly as tensor

import scimba
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.newton import LinearKrylov
from scimba_jax.linear_approximation.solvers.schwarz import (
    ModeBlocks,
    ModeJacobi,
    ModePatches,
    Schwarz,
    block_tridiagonal,
)
from scimba_jax.linear_approximation.transfer.hierarchy import (
    build_hierarchy_structured,
    transfer_between_spaces,
)
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.diffusion_advection_reaction_weak_form import (  # noqa: E501
    EllipticWeakForm,
)

jax.config.update("jax_enable_x64", True)

MODES = (0, 1, 2)


def _pde(phi_dependent):
    """Torus metric plus an R-phi cross term (the helix couples cos and sin);
    ``phi_dependent``: times ``1 + 0.3 sin phi`` (the modes couple)."""

    def a(x):
        k = scimba.xp.diag(scimba.xp.asarray([x[0], x[0], 1.0 / x[0]]))
        k = k + 0.3 * scimba.xp.asarray([[0, 0, 1.0], [0, 0, 0], [1.0, 0, 0]])
        return k * (1.0 + 0.3 * scimba.xp.sin(x[2])) if phi_dependent else k

    return AbstractPhysicalWeakModel.from_weak_form(
        EllipticWeakForm(
            dim=3, A=a, f=lambda x: x[0] * torus._minus_torus_laplacian(x)
        ),
        dirichlet=lambda x: scimba.xp.zeros(1),
    )


def _factory(phi_dependent):
    def make(counts):
        n = int(np.atleast_1d(counts)[0])
        space = torus._space(n, modes=MODES, n_phi=3 * max(MODES) + 1)
        return EllipticFEscheme(_pde(phi_dependent), space)

    return make


def _iterations(scheme, preconditioner):
    solver = LinearKrylov(
        tol=1e-10,
        cg_solver="bicgstab",
        preconditioner=preconditioner,
        max_iter_linear=500,
    )
    _, report = EllipticFEscheme.solve(scheme, solver=solver, return_report=True)
    assert bool(report.converged)
    return int(report.n_linear)


def _matvec(scheme):
    dofs = scheme._initial_dofs().reshape(-1)
    return scimba.jit(
        lambda v: scimba.jvp(
            lambda d: EllipticFEscheme._assembly_scheme_pure(scheme, d), (dofs,), (v,)
        )[1]
    )


@pytest.mark.parametrize("kind", ["structured", "unstructured"])
def test_the_fast_extraction_is_the_generic_one(kind):
    """All modes probed at once (2 x colours products) against
    ``Schwarz(patches=ModePatches())``'s extraction: measured 6e-14, 9e-14."""
    scheme = EllipticFEscheme(_pde(False), tensor._space(kind))
    matvec = _matvec(scheme)
    n_dofs = int(scimba.xp.size(scheme._initial_dofs()))
    dofs, blocks = ModeBlocks().blocks(scheme, matvec)
    _, reference = Schwarz(patches=ModePatches()).local_blocks(scheme, matvec)
    for m in range(dofs.shape[0]):
        real = dofs[m] < n_dofs
        size = int(real.sum())
        order = np.argsort(dofs[m][real])
        fast = np.asarray(blocks[m])[:size, :size][np.ix_(order, order)]
        np.testing.assert_allclose(
            fast, np.asarray(reference[m])[:size, :size], atol=1e-11
        )


def test_lu_per_mode_is_exact_on_an_axisymmetric_operator():
    """Block-diagonal in n: one Krylov iteration (33 without)."""
    assert _iterations(_factory(False)((4, 4)), ModeBlocks()) == 1


def test_lu_per_mode_preconditions_coupled_modes():
    """Coefficients depending on phi: measured 105 without, 7 with the
    blocks of the operator itself, and the phi-averaged model operator (the
    axisymmetric one, JOREK's choice) close behind."""
    plain = _iterations(_factory(True)((8, 8)), None)
    own = _iterations(_factory(True)((8, 8)), ModeBlocks())
    model = _iterations(
        _factory(True)((8, 8)), ModeBlocks(model=_factory(False)((8, 8)))
    )
    assert own < plain / 8
    assert model < plain / 4


def test_a_section_multigrid_per_mode(phi_dependent=False):
    """``local_solver="mg"``: one V(2, 2) cycle of a two-level section
    multigrid, every mode at once (``FactorTransfer``, ``ModeJacobi``).
    Measured 5 (axisymmetric) and 6 (coupled modes) iterations on 8 x 8 with
    three levels (the same on 16 x 16 and with modes 0..8); the bound is
    kept on 4 x 4 with two levels (bound not probed at this size)."""
    factory = _factory(phi_dependent)
    hierarchy = build_hierarchy_structured(
        factory, (4, 4), 2, coarse_blocks="rediscretised"
    )
    mg = MG(hierarchy, ModeJacobi(omega=0.6), nu_pre=2, nu_post=2)
    assert _iterations(factory((4, 4)), ModeBlocks(local_solver="mg", mg=mg)) <= 8


def test_the_factor_transfer_prolongs_each_mode_exactly():
    """A Q2 section field per mode, prolonged to the refined section: the
    same function (nested Q2 spaces)."""
    coarse = torus._space(2, modes=MODES, n_phi=7)
    fine = torus._space(4, modes=MODES, n_phi=7)
    transfer = transfer_between_spaces(coarse, fine)
    assert type(transfer).__name__ == "FactorTransfer"
    values = np.random.default_rng(0).normal(size=coarse.dofsl.shape)
    coarse.dofsl = scimba.xp.asarray(values)
    fine.dofsl = transfer.prolong(coarse.dofsl)
    rng = np.random.default_rng(1)
    points = scimba.xp.asarray(
        np.stack(
            [rng.uniform(1, 2, 30), rng.uniform(0, 1, 30), rng.uniform(0, 6.28, 30)], -1
        )
    )
    np.testing.assert_allclose(
        np.asarray(fine.evaluate(points)),
        np.asarray(coarse.evaluate(points)),
        atol=1e-10,
    )


# -- the block-tridiagonal local solver, and the frozen preconditioner ----------


def test_the_block_tridiagonal_lu_solves_both_ways():
    """Random batched block-tridiagonal matrices of uneven levels: solve and
    transposed solve against the dense ones (measured 1e-15)."""
    rng = np.random.default_rng(3)
    widths, batch = (3, 5, 2, 4), 2
    n = sum(widths)
    bounds = np.cumsum((0,) + widths)
    dense = np.zeros((batch, n, n))
    diag, lower, upper = [], [], []
    for i, w in enumerate(widths):
        d = rng.normal(size=(batch, w, w)) + 4 * w * np.eye(w)
        diag.append(d)
        dense[:, bounds[i] : bounds[i + 1], bounds[i] : bounds[i + 1]] = d
        if i:
            b = rng.normal(size=(batch, w, widths[i - 1]))
            c = rng.normal(size=(batch, widths[i - 1], w))
            lower.append(b)
            upper.append(c)
            dense[:, bounds[i] : bounds[i + 1], bounds[i - 1] : bounds[i]] = b
            dense[:, bounds[i - 1] : bounds[i], bounds[i] : bounds[i + 1]] = c
    data = block_tridiagonal.factor(diag, lower, upper)
    r = rng.normal(size=(batch, n))
    parts = [scimba.xp.asarray(r[:, a:b]) for a, b in zip(bounds[:-1], bounds[1:])]
    for transpose in (False, True):
        got = np.concatenate(
            [np.asarray(x) for x in block_tridiagonal.solve(data, parts, transpose)],
            axis=1,
        )
        matrix = np.swapaxes(dense, 1, 2) if transpose else dense
        want = np.linalg.solve(matrix, r[..., None])[..., 0]
        np.testing.assert_allclose(got, want, atol=1e-12)


def test_the_levels_make_the_section_graph_block_tridiagonal():
    """An edge joins levels differing by at most one (unstructured section)."""
    scheme = EllipticFEscheme(_pde(False), tensor._space("unstructured"))
    probed = ModeBlocks()._probe(scheme, _matvec(scheme))
    graph = probed["graph"]
    level = block_tridiagonal.level_sets(graph)
    assert level.max() >= 2
    assert np.abs(level[graph.row] - level[graph.col]).max() <= 1


@pytest.mark.parametrize("kind", ["structured", "unstructured"])
def test_the_block_tridiagonal_solver_is_the_dense_lu(kind):
    """Same operator as the dense LU on the same probed blocks (measured 9e-18
    and 2e-17 relative); a reaction term keeps mode 0 invertible."""
    scheme = EllipticFEscheme(tensor._pde(), tensor._space(kind))
    matvec = _matvec(scheme)
    r = scimba.xp.asarray(
        np.random.default_rng(4).normal(size=scimba.xp.size(scheme._initial_dofs()))
    )
    out = []
    for solver in ("lu", "block_tridiagonal"):
        op = ModeBlocks(local_solver=solver).build(scheme, None, operator=matvec)
        out.append((np.asarray(op(r)), np.asarray(op.transpose(r))))
    for got, want in zip(out[1], out[0]):
        np.testing.assert_allclose(got, want, atol=1e-11 * np.abs(want).max())


def test_the_block_tridiagonal_solver_is_exact_on_an_axisymmetric_operator():
    assert (
        _iterations(
            _factory(False)((4, 4)), ModeBlocks(local_solver="block_tridiagonal")
        )
        == 1
    )


def test_a_frozen_mode_block_preconditioner_is_the_built_one(
    solver="block_tridiagonal",
):
    """Set up once outside the solve: the same counts (1 axisymmetric, 7
    coupled); in single precision too (measured 1 and 7)."""
    for phi_dependent, count in ((False, 1), (True, 7)):
        scheme = _factory(phi_dependent)((8, 8))
        frozen = ModeBlocks(local_solver=solver).freeze(scheme)
        assert _iterations(scheme, frozen) == count
    single = ModeBlocks(local_solver=solver, precision="float32").freeze(
        _factory(False)((4, 4))
    )
    assert _iterations(_factory(False)((4, 4)), single) <= 3  # measured 1 on 8 x 8


def test_mode_jacobi_is_the_coloured_jacobi():
    """``mode_jacobi``: the diagonal from ``2 x colours`` products equals the
    one ``coloured_jacobi`` reads off the element matrices, and it
    preconditions the same Krylov solve to the same count."""
    from scimba_jax.linear_approximation.solvers.preconditioners import (
        coloured_jacobi,
    )
    from scimba_jax.linear_approximation.solvers.schwarz import mode_jacobi

    scheme = _factory(True)((4, 4))
    fast = mode_jacobi(scheme, probe_batch=4)
    reference = coloured_jacobi(scheme)
    np.testing.assert_allclose(
        np.asarray(fast.inverse).reshape(-1),
        np.asarray(reference.inverse).reshape(-1),
        rtol=1e-10,
    )
    assert _iterations(scheme, fast) == _iterations(scheme, reference)

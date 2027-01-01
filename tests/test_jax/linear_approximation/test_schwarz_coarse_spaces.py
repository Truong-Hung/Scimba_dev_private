"""Algebraic coarse spaces of the two-level Schwarz methods: Nicolaides, GDSW.

Q1 Poisson on the unit square (the problems of ``test_schwarz.py``): the
columns of ``Z`` (a partition of unity; interface classes extended
discrete-harmonically), the iteration counts against the number of
subdomains, the high-contrast channel benches, and the frozen two-level
preconditioner (no recompilation for an identical one).
"""

import contextlib
import logging

import jax
import numpy as np
import pytest
from test_jax.linear_approximation.test_schwarz import (
    _helmholtz,
    _matvec,
    _poisson,
)

import scimba
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.solvers.newton import LinearKrylov
from scimba_jax.linear_approximation.solvers.schwarz import (
    GDSWCoarse,
    GeometricCoarse,
    NicolaidesCoarse,
    Schwarz,
    Subdomains,
    dof_components,
)
from scimba_jax.linear_approximation.solvers.schwarz import coarse as coarse_module
from scimba_jax.linear_approximation.solvers.schwarz.patches import (
    constrained_dofs,
)
from scimba_jax.linear_approximation.transfer.hierarchy import level_from_scheme
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.diffusion_advection_reaction_weak_form import (  # noqa: E501
    EllipticWeakForm,
)

jax.config.update("jax_enable_x64", True)

COARSE_SPACES = {
    "nicolaides": NicolaidesCoarse,
    "gdsw": GDSWCoarse,
    "rgdsw": lambda rule: GDSWCoarse(rule, reduced=True),
}


def _dense(operator, n):
    """The matrix of a linear map on flat vectors, by its columns."""
    return np.asarray(scimba.vmap(operator)(scimba.xp.eye(n))).T


def _z(state):
    return _dense(state.prolong, state.sizes[1])


def _interiors(scheme, parts):
    """Each box's interior DOFs (those only its own cells hold)."""
    return Subdomains(parts=parts, overlap=0, rule="interior")(scheme)


# -- the columns of Z -----------------------------------------------------------


def test_nicolaides_columns_are_a_partition_of_unity():
    """One column per subdomain, ``D_i R_i^T 1``: they sum to one on the free
    DOFs, to zero on the Dirichlet ones."""
    scheme = _poisson(16)
    rule = Subdomains(parts=(4, 4), overlap=1)
    # the operator's triplets: E by a sparse product
    state = NicolaidesCoarse(rule).setup(scheme, level_from_scheme(scheme).matvec)
    z = _z(state)
    n_dofs = z.shape[0]
    constrained = constrained_dofs(scheme)
    free = np.setdiff1d(np.arange(n_dofs), constrained)
    assert z.shape[1] == 16
    np.testing.assert_allclose(z[free].sum(axis=1), 1.0, atol=1e-14)
    assert np.abs(z[constrained]).max() == 0.0
    # each column lives on its (grown) subdomain
    for column, patch in zip(z.T, rule(scheme)):
        assert set(np.flatnonzero(column)) <= set(patch)


def test_nicolaides_takes_one_column_per_component():
    """Two components (the real form of Helmholtz): one column per subdomain
    and component, each on its component, summing to one per component."""
    scheme = _helmholtz(n=8)
    rule = Subdomains(parts=(2, 2), overlap=1)
    state = NicolaidesCoarse(rule).setup(scheme, level_from_scheme(scheme).matvec)
    z = _z(state)
    component = dof_components(scheme)
    assert z.shape[1] == 8
    for column in z.T:
        assert np.unique(component[np.flatnonzero(column)]).size == 1
    np.testing.assert_allclose(z.sum(axis=1), 1.0, atol=1e-14)


@pytest.mark.parametrize("reduced", [False, True])
def test_gdsw_columns_are_discrete_harmonic(reduced):
    """4 x 4 boxes: 24 edges and 9 vertices (RGDSW: the 9 vertices). On the
    interface the functions are the classes' indicators (RGDSW: 1 / 2 on an
    edge between two vertices), summing to one; inside each subdomain ``A Z =
    0`` (measured 1e-15); zero on the Dirichlet DOFs. The constants are
    harmonic: the sum is one inside the four subdomains off the boundary.
    Built on a plain matvec: the blocks and ``E`` probed (``E`` exact)."""
    scheme = _poisson(16)
    rule = Subdomains(parts=(4, 4), overlap=1)
    state = GDSWCoarse(rule, reduced=reduced).setup(scheme, _matvec(scheme))
    z = _z(state)
    n_dofs = z.shape[0]
    constrained = constrained_dofs(scheme)
    interiors = _interiors(scheme, (4, 4))
    inside = np.concatenate(interiors)
    interface = np.setdiff1d(np.arange(n_dofs), np.concatenate([inside, constrained]))
    assert z.shape[1] == (9 if reduced else 33)
    np.testing.assert_allclose(z[interface].sum(axis=1), 1.0, atol=1e-14)
    values = np.unique(np.round(z[interface], 14))
    assert set(values) <= ({0.0, 0.5, 1.0} if reduced else {0.0, 1.0})
    a = _dense(_matvec(scheme), n_dofs)
    free_inside = np.setdiff1d(inside, constrained)
    assert np.abs((a @ z)[free_inside]).max() < 1e-12
    assert np.abs(z[constrained]).max() == 0.0
    off_boundary = np.concatenate([interiors[k] for k in (5, 6, 9, 10)])
    np.testing.assert_allclose(z[off_boundary].sum(axis=1), 1.0, atol=1e-12)
    e = z.T @ a @ z
    solved = scimba.scipy.linalg.lu_solve(state.factor, scimba.xp.asarray(e))
    np.testing.assert_allclose(np.asarray(solved), np.eye(z.shape[1]), atol=1e-12)


def test_gdsw_refuses_a_space_without_shared_dofs():
    """One subdomain: no interface, no GDSW space."""
    scheme = _poisson(4)
    with pytest.raises(ValueError, match="shared by two subdomains"):
        GDSWCoarse(Subdomains(parts=(1, 1))).setup(scheme, _matvec(scheme))


@pytest.mark.parametrize("compiled", [False, True])
def test_geometric_galerkin_product_by_chunks(monkeypatch, compiled):
    """``E = Z^T A Z`` of the geometric space, 7 coarse columns at a time (25
    coarse DOFs: three chunks and a remainder), is the product in one batch,
    on a plain matvec (mapped eagerly) and on the element blocks (compiled)."""
    fine = _poisson(8)
    matvec = level_from_scheme(fine).matvec if compiled else _matvec(fine)
    space = GeometricCoarse(_poisson(4))
    whole = space.setup(fine, matvec)
    monkeypatch.setattr(coarse_module, "GALERKIN_CHUNK", 7)
    chunked = space.setup(fine, matvec)
    r = scimba.xp.asarray(np.random.default_rng(0).normal(size=81))
    np.testing.assert_allclose(
        np.asarray(chunked.apply(r)), np.asarray(whole.apply(r)), atol=1e-12
    )


# -- two levels: the count against the number of subdomains ---------------------


def _iterations(parts, coarse=None):
    """CG iterations to 1e-8 on the rough 32 x 32 Poisson, AS overlap 1."""
    rule = Subdomains(parts=parts, overlap=1)
    preconditioner = Schwarz(
        patches=rule,
        combine="additive",
        coarse=None if coarse is None else COARSE_SPACES[coarse](rule),
    )
    solver = LinearKrylov(tol=1e-8, cg_solver="lax", preconditioner=preconditioner)
    _, report = EllipticFEscheme.solve(
        _poisson(32, rough=True), solver=solver, return_report=True
    )
    return int(report.n_linear)


@pytest.mark.parametrize("coarse", ["nicolaides", "gdsw"])
def test_two_levels_do_not_grow_with_the_subdomains(coarse):
    """Hybrid two levels, built inside the solve. Measured on 2^2 / 4^2 / 8^2
    subdomains: one level 17, 22, 25; Nicolaides 17, 20, 16; GDSW 16, 16, 14;
    RGDSW 17, 18, 15 (geometric 16, 16, 14; GenEO nev = 4 13, 13, 11). On
    64^2, 4^2 / 8^2 / 16^2: one level 30, 36, 45; Nicolaides 27, 22, 15; GDSW
    20, 16, 14; RGDSW 23, 19, 15."""
    counts = [_iterations((p, p), coarse) for p in (2, 8)]
    one_level = _iterations((8, 8))
    # the one level grows by 8 from 2^2 to 8^2; two levels do not grow
    assert counts[-1] <= counts[0] + 1, counts
    assert max(counts) < one_level, (counts, one_level)
    assert counts[-1] < one_level - 5, (counts, one_level)


# -- high contrast ----------------------------------------------------------------


def _contrast_iterations(scheme, coarse):
    rule = Subdomains(parts=(4, 4), overlap=1)
    preconditioner = Schwarz(
        patches=rule, combine="additive", coarse=COARSE_SPACES[coarse](rule)
    )
    solver = LinearKrylov(tol=1e-8, preconditioner=preconditioner, max_iter_linear=500)
    _, report = EllipticFEscheme.solve(scheme, solver=solver, return_report=True)
    assert bool(report.converged)
    return int(report.n_linear)


def _paired_channels_scheme(contrast):
    """Two separate horizontal channels in each of the two middle rows of
    subdomains (one-cell channels, a fully low cell row between them),
    stopped near the walls: every vertical edge there is crossed by two."""
    h = 1.0 / 32

    def band(t, c):
        return (t > c - h / 2 - 1e-12) & (t < c + 1.5 * h)

    def kappa(x):
        inside_x = (x[0] > 2 * h) & (x[0] < 1 - 2 * h)
        on = (band(x[1], 10 * h) | band(x[1], 14 * h)) | (
            band(x[1], 18 * h) | band(x[1], 22 * h)
        )
        return 1.0 + (contrast - 1.0) * (on & inside_x)

    scheme = _poisson(32)
    scheme.pde = AbstractPhysicalWeakModel.from_weak_form(
        EllipticWeakForm(
            dim=2,
            A=lambda x: kappa(x) * scimba.xp.eye(2),
            f=lambda x: scimba.xp.sin(13 * x[0]) * scimba.xp.cos(7 * x[1]) + x[0],
        ),
        dirichlet=lambda x: scimba.xp.zeros(1),
    )
    return scheme


def test_two_channels_through_one_edge_defeat_gdsw():
    """One function per edge cannot give two channels crossing it two values:
    GDSW is not robust any more. Measured (contrast 1 / 1e2 / 1e4 / 1e6):
    GDSW 16 / 27 / 38 / 47, RGDSW 18 / 28 / 46 / 61, Nicolaides 20 / 34 / 56
    / 74, geometric 16 / 29 / 52 / 67, one level 22 / 39 / 58 / 73; GenEO
    (nev = 12, tau = 0.5), whose local eigenvectors see the channels, 18 /
    18 / 19 / 22."""
    gdsw = [
        _contrast_iterations(_paired_channels_scheme(c), "gdsw") for c in (1.0, 1e6)
    ]
    assert gdsw[1] > 2 * gdsw[0], gdsw


# -- frozen: set up once, no recompilation ---------------------------------------


@contextlib.contextmanager
def _compilations():
    """Count the XLA compilations in the block (JAX's loggers).

    BACKEND DIFFERENCE (torch): nothing is logged on these loggers, the count
    stays at zero.
    """

    class Counter(logging.Filter):
        count = 0

        def filter(self, record):
            if "Compiling" in record.getMessage():
                Counter.count += 1
            return False

    counter = Counter()
    names = ("jax._src.interpreters.pxla", "jax._src.dispatch")
    for name in names:
        logging.getLogger(name).addFilter(counter)
    try:
        with scimba.log_compiles(True):
            yield Counter
    finally:
        for name in names:
            logging.getLogger(name).removeFilter(counter)


def _two_level(coarse):
    rule = Subdomains(parts=(4, 4), overlap=1)
    return Schwarz(rule, combine="additive", coarse=COARSE_SPACES[coarse](rule))


def _solve(preconditioner):
    _, report = EllipticFEscheme.solve(
        _poisson(32, rough=True),
        solver=LinearKrylov(tol=1e-8, preconditioner=preconditioner),
        return_report=True,
    )
    return int(report.n_linear)


@pytest.mark.parametrize("coarse", ["nicolaides", "rgdsw"])
def test_a_frozen_two_level_schwarz_compiles_once(coarse):
    """Frozen and built give the same count. A second identical object, set
    up again on a new identical scheme, shares the treedef and compiles
    nothing, frozen or built inside the solve."""
    frozen = _two_level(coarse).freeze(_poisson(32, rough=True))
    counts = [_solve(frozen), _solve(_two_level(coarse))]
    assert counts[0] == counts[1]
    with _compilations() as compiled:
        again = _two_level(coarse).freeze(_poisson(32, rough=True))
        counts.append(_solve(again))
        counts.append(_solve(_two_level(coarse)))
    assert compiled.count == 0
    assert counts[2] == counts[3] == counts[0]
    assert scimba.tree_util.tree_structure(frozen) == scimba.tree_util.tree_structure(
        again
    )
    assert len(scimba.tree_util.tree_leaves(frozen.coarse)) > 0

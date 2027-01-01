"""Reduced bases (phase A of notes/rom_plan.md): builders, fields, snapshots.

Minimal sizes: 1D P1 FEM and P1 DG on a few cells; synthetic snapshot sets
where the expected basis or greedy picks are known by hand.
"""

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_basis
from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
    EllipticDGscheme,
)
from scimba_jax.linear_approximation.galerkin.dg.flux import SIPGFlux
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.diffusion_advection_reaction_weak_form import (  # noqa: E501
    EllipticWeakForm,
)
from scimba_jax.rom.basis import (
    POD,
    StrongGreedy,
    WeakGreedy,
    energy_rank,
)
from scimba_jax.rom.field import ReducedField
from scimba_jax.rom.hyperreduction.collateral import CollateralBasis
from scimba_jax.rom.inner_product import InnerProduct
from scimba_jax.rom.reduced_solve import reduced_galerkin_solve
from scimba_jax.rom.snapshots import snapshots
from scimba_jax.utils.scimba_pytree import ScimbaPytree

pytestmark = pytest.mark.skipif(
    scimba.get_backend() != "jax", reason="ROM: JAX only (user decision 2026-10-28)"
)

N_CELLS = 4


# ----------------------------------------------------------------------
# A parametric problem: -mu u'' + u' + u = f, mu a leaf
# ----------------------------------------------------------------------
class Diffusion(ScimbaPytree):
    def __init__(self, mu):
        self.mu = scimba.xp.asarray(mu)

    def __call__(self, x):
        return self.mu * scimba.xp.eye(1)


def advection(x):
    return scimba.xp.ones(1)


def reaction(x):
    return scimba.xp.ones(())


def source(x):
    return scimba.xp.sin(3.0 * x[0])


def lifting_data(x):
    return scimba.xp.array([1.0 + x[0]])


def _basis():
    mesh = cartesian_mesh(n_cells=(N_CELLS,), quad_order=3)
    return lagrange_basis(mesh, 1, by_logical=False)


BASIS = _basis()
FE_SPACE = VariablesFE(basis=BASIS, nb_variables=1)
DG_SPACE = VariablesDG(basis=BASIS, nb_variables=1)


def _model(mu, advect=True):
    form = EllipticWeakForm(
        dim=1,
        A=Diffusion(mu),
        b=advection if advect else None,
        c=reaction,
        f=source,
    )
    return AbstractPhysicalWeakModel.from_weak_form(form, dirichlet=lifting_data)


def build_fe(_shared, mu):
    return EllipticFEscheme(_model(mu), FE_SPACE)


def build_dg(_shared, mu):
    return EllipticDGscheme(_model(mu), DG_SPACE, SIPGFlux(sigma=4.0))


MUS = scimba.xp.array([0.2, 0.5, 1.0])


def _rank_k(n, n_s, k, seed=0):
    rng = np.random.default_rng(seed)
    return scimba.xp.asarray(rng.normal(size=(n, k)) @ rng.normal(size=(k, n_s)))


def _inner_products():
    n = FE_SPACE.n_nodes_total
    return {
        "identity": (InnerProduct.identity(n), "auto"),
        "lumped": (InnerProduct.l2(FE_SPACE, lumped=True), "auto"),
        "mass_snapshots": (InnerProduct.l2(FE_SPACE), "snapshots"),
        "mass_svd": (InnerProduct.l2(FE_SPACE), "svd"),
        "energy": (InnerProduct.energy(build_fe(None, 1.0)), "snapshots"),
    }


# ----------------------------------------------------------------------
# POD
# ----------------------------------------------------------------------
@pytest.mark.parametrize("name", list(_inner_products()))
def test_pod_recovers_a_rank_k_set_with_orthonormal_modes(name):
    ip, method = _inner_products()[name]
    n = FE_SPACE.n_nodes_total
    s = _rank_k(n, 4, 3)
    basis = POD(r=3, inner_product=ip, method=method).build(s)
    # measured <= 1e-14 (relative) on every product
    error = basis.projection_error(s) / ip.norm(s)
    assert float(scimba.xp.max(error)) < 1e-10
    np.testing.assert_allclose(np.asarray(basis.gram()), np.eye(3), atol=1e-12)
    sv = np.asarray(basis.singular_values)
    assert sv[3] < 1e-7 * sv[0]


def test_svd_and_snapshot_methods_give_the_same_space():
    ip = InnerProduct.l2(FE_SPACE)
    s = _rank_k(FE_SPACE.n_nodes_total, 4, 4, seed=1)
    a = POD(r=2, inner_product=ip, method="svd").build(s)
    b = POD(r=2, inner_product=ip, method="snapshots").build(s)
    pa = a.modes @ a.coefficients(scimba.xp.eye(a.n))
    pb = b.modes @ b.coefficients(scimba.xp.eye(b.n))
    np.testing.assert_allclose(np.asarray(pa), np.asarray(pb), atol=1e-9)
    np.testing.assert_allclose(
        np.asarray(a.singular_values), np.asarray(b.singular_values), rtol=1e-9
    )


def test_the_default_inner_product_is_the_consistent_l2_mass():
    builder = POD(r=1, space=FE_SPACE)
    assert builder.inner_product.kind == "fe_mass"
    with pytest.raises(ValueError, match="no inner product"):
        POD(r=1)


def test_energy_tolerance_rule():
    n = 6
    q, _ = np.linalg.qr(np.random.default_rng(2).normal(size=(n, 4)))
    sigma = np.array([1.0, 0.1, 0.01, 0.001])
    s = scimba.xp.asarray(q * sigma[None, :])
    # discarded energy after r = 1: 1.0e-2, after r = 2: 1.0e-4
    assert energy_rank(sigma, 1e-3) == 2
    assert energy_rank(sigma, 2e-2) == 1
    builder = POD(tol=1e-3, inner_product=InnerProduct.identity(n))
    assert builder.build(s).r == 2
    # a batch: the largest r over the sets
    s2 = scimba.xp.asarray(q * np.array([1.0, 0.5, 0.3, 0.1])[None, :])
    assert builder.with_rank(scimba.xp.stack([s, s2])).r == 4
    with pytest.raises(ValueError, match="r is static"):
        scimba.jit(builder.build)(s)


# ----------------------------------------------------------------------
# Greedy
# ----------------------------------------------------------------------
def _greedy_set():
    e = np.eye(4)
    cols = [3.0 * e[0], 2.0 * e[1], 1.0 * e[2], 2.9 * e[0] + 0.1 * e[1]]
    return scimba.xp.asarray(np.stack(cols, axis=1))


class ScaledResidual(ScimbaPytree):
    """``R_j(u) = c_j (u - s_j)``: the error of candidate j, scaled by c_j."""

    def __init__(self, c, s):
        self.c = c
        self.s = s

    def __call__(self, j, u):
        return self.c[j] * (u - scimba.xp.take(self.s, j, axis=1))


def test_strong_greedy_picks_the_worst_approximated_snapshots():
    s = _greedy_set()
    basis = StrongGreedy(r=3, inner_product=InnerProduct.identity(4)).build(s)
    assert np.asarray(basis.selected).tolist() == [0, 1, 2]
    np.testing.assert_allclose(np.asarray(basis.errors), [3.0, 2.0, 1.0], atol=1e-12)
    np.testing.assert_allclose(np.asarray(basis.gram()), np.eye(3), atol=1e-12)
    # tolerance: after 2 picks the largest error is 1 (relative 1/3)
    tol_builder = StrongGreedy(tol=0.5, inner_product=InnerProduct.identity(4))
    assert tol_builder.build(s).r == 2


def test_weak_greedy_follows_the_estimator():
    s = _greedy_set()
    c = scimba.xp.array([1.0, 1.0, 10.0, 1.0])
    ip = InnerProduct.identity(4)
    # estimates c_j * error_j: [3, 2, 10, 2.9] first, then [*, 2, *, ~0.1]...
    from_residuals = WeakGreedy(r=3, inner_product=ip).build(
        s, residuals=ScaledResidual(c, s)
    )
    assert np.asarray(from_residuals.selected).tolist() == [2, 0, 1]
    np.testing.assert_allclose(
        np.asarray(from_residuals.errors), [10.0, 3.0, 2.0], atol=1e-12
    )

    def estimator(basis):
        return c * basis.projection_error(s)

    from_callable = WeakGreedy(r=3, inner_product=ip).build(s, estimator=estimator)
    assert np.asarray(from_callable.selected).tolist() == [2, 0, 1]
    with pytest.raises(ValueError, match="exactly one"):
        WeakGreedy(r=1, inner_product=ip).build(s)


# ----------------------------------------------------------------------
# Batches and compilation
# ----------------------------------------------------------------------
def test_vmap_over_snapshot_sets_equals_separate_builds():
    sets = scimba.xp.stack(
        [_rank_k(FE_SPACE.n_nodes_total, 4, 4, seed=k) for k in range(3)]
    )
    for builder in (
        POD(r=2, space=FE_SPACE),
        StrongGreedy(r=2, space=FE_SPACE),
    ):
        batched = scimba.vmap(builder.build)(sets)
        for k in range(3):
            one = builder.build(sets[k])
            # the projectors: free of the sign of each mode
            np.testing.assert_allclose(
                np.asarray(batched.modes[k] @ batched.modes[k].T),
                np.asarray(one.modes @ one.modes.T),
                atol=1e-10,
            )
            modes = batched.modes[k]
            gram = modes.T @ builder.inner_product.apply(modes)
            np.testing.assert_allclose(np.asarray(gram), np.eye(2), atol=1e-12)


@pytest.mark.parametrize("cls", [POD, StrongGreedy, CollateralBasis])
def test_new_snapshot_values_do_not_recompile(cls):
    build = scimba.jit(lambda builder, s: builder.build(s).modes)
    n = FE_SPACE.n_nodes_total

    def first():
        scimba.block_until_ready(
            build(cls(r=2, space=FE_SPACE), _rank_k(n, 4, 4, seed=0))
        )

    def again():
        scimba.block_until_ready(
            build(cls(r=2, space=FE_SPACE), _rank_k(n, 4, 4, seed=1))
        )
        scimba.block_until_ready(
            build(cls(r=2, space=FE_SPACE), _rank_k(n, 4, 4, seed=2))
        )

    assert scimba.count_compilations(first) > 0
    assert scimba.count_compilations(again) == 0, (
        "new snapshot values recompiled the build"
    )


# ----------------------------------------------------------------------
# DEIM
# ----------------------------------------------------------------------
def test_deim_reproduces_a_function_of_the_collateral_span():
    xi = _rank_k(10, 6, 4, seed=3)
    basis = CollateralBasis(r=4).build(xi)
    indices = np.asarray(basis.indices)
    assert len(set(indices.tolist())) == 4
    np.testing.assert_allclose(
        np.asarray(basis.matrix()), np.asarray(basis.modes)[indices], atol=0
    )
    f = xi @ scimba.xp.asarray([0.3, -1.0, 2.0, 0.5, 0.0, 1.5])
    np.testing.assert_allclose(
        np.asarray(basis.interpolate(basis.sample(f))), np.asarray(f), atol=1e-11
    )
    truncated = basis.truncate(2)
    assert np.asarray(truncated.indices).tolist() == indices[:2].tolist()


# ----------------------------------------------------------------------
# Snapshots, lifting, reconstruction (FEM and DG)
# ----------------------------------------------------------------------


def test_lifting_round_trip():
    snaps = snapshots(build_fe, MUS, matrix_free=False)
    ends = np.array([0, N_CELLS])  # the two boundary nodes of the 1D P1 space
    np.testing.assert_array_equal(np.asarray(snaps.values)[ends], 0.0)
    np.testing.assert_allclose(
        np.asarray(snaps.lifting)[ends], [[1.0] * 3, [2.0] * 3], atol=1e-14
    )
    for k in range(3):
        scheme = build_fe(None, MUS[k])
        dofs, _ = EllipticFEscheme.solve_pure(scheme, matrix_free=False)
        np.testing.assert_allclose(
            np.asarray(snaps.full()[:, k]), np.asarray(dofs).reshape(-1), atol=1e-12
        )
    basis = POD(r=3, space=FE_SPACE).build(snaps)
    field = ReducedField(
        basis, basis.coefficients(snaps.values[:, 1]), snaps.lifting[:, 1]
    )
    np.testing.assert_allclose(
        np.asarray(field.dofs()), np.asarray(snaps.full()[:, 1]), atol=1e-12
    )
    # the reduced Galerkin solve with the full snapshot basis is the FOM solve
    rom = reduced_galerkin_solve(basis, build_fe(None, MUS[1]), snaps.lifting[:, 1])
    np.testing.assert_allclose(
        np.asarray(rom.dofs()), np.asarray(snaps.full()[:, 1]), atol=1e-10
    )

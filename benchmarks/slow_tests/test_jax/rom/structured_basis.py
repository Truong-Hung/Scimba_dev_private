import numpy as np
import pytest
from test_jax.rom.test_structured_basis import (
    DG_SPACE,
    DIM,
    ELASTIC_SPACE,
    NEDELEC_SPACE,
    PRESSURE,
    THERMAL_SPACE,
    VELOCITY,
    _decays,
    _errors,
    _report,
    _uniform,
    build_dg,
    build_elastic,
    build_nedelec,
    build_stokes,
    stokes,
    thermal,  # noqa: F401
)

import scimba
from scimba_jax.linear_approximation.solvers.newton import LinearSolve
from scimba_jax.rom.basis import POD, ReducedBasis, StrongGreedy, WeakGreedy
from scimba_jax.rom.field import ReducedField
from scimba_jax.rom.inner_product import InnerProduct
from scimba_jax.rom.snapshots import snapshots


def bench_thermal_block_scalar_pod_and_greedy(thermal):
    train, test = thermal
    ranks = [1, 2, 4, 8, 12]
    pod = POD(r=12, space=THERMAL_SPACE).build(train)
    assert isinstance(pod, ReducedBasis) and pod.kind == "scalar"
    errors = _errors(pod, test.values, ranks)
    _report("thermal POD", pod.singular_values, ranks, errors)
    # measured 1.8e-01 (r=1) to 2.0e-03 (r=12)
    assert _decays(errors, 3e-2)
    # weak greedy on the FOM residuals (dual L2 norm of the residual)
    greedy = WeakGreedy(r=8, space=THERMAL_SPACE).build(train, residuals=train.residual)
    greedy_errors = _errors(greedy, test.values, [1, 2, 4, 8])
    _report("thermal weak greedy", greedy.errors, [1, 2, 4, 8], greedy_errors)
    assert len(set(np.asarray(greedy.selected).tolist())) == 8
    # measured 2.7e-01 (r=1) to 3.7e-02 (r=8)
    assert _decays(greedy_errors, 0.3)


def bench_elasticity_shared_components_against_monolithic():
    low, high = [1.0, 0.05], [10.0, 0.45]
    train = snapshots(build_elastic, _uniform(2, low, high, 12), solver=LinearSolve())
    test = snapshots(build_elastic, _uniform(3, low, high, 6), solver=LinearSolve())
    shared = POD(r=6, space=ELASTIC_SPACE).build(train)
    mono = POD(r=12, space=ELASTIC_SPACE, structure="monolithic").build(train)
    assert (shared.kind, shared.components, shared.n_reduced) == ("shared", 2, 12)
    assert (mono.kind, mono.components, mono.n_reduced) == ("monolithic", 1, 12)
    # one scalar basis of the node values of both displacement components
    assert shared.modes.shape == (ELASTIC_SPACE.n_nodes_total, 6)
    np.testing.assert_allclose(np.asarray(shared.gram()), np.eye(6), atol=1e-11)
    ranks = [1, 2, 3, 6]
    e_shared = _errors(shared, test.values, ranks)
    e_mono = _errors(mono, test.values, [2 * r for r in ranks])
    e_mono_same_r = _errors(mono, test.values, ranks)
    _report(
        "elasticity shared (r, 2r unknowns)", shared.singular_values, ranks, e_shared
    )
    _report(
        "elasticity monolithic (2r)",
        mono.singular_values,
        [2 * r for r in ranks],
        e_mono,
    )
    _report("elasticity monolithic (r)", mono.singular_values, ranks, e_mono_same_r)
    # measured: shared 3.3e-01 (r=1) to 4.8e-05 (r=6); monolithic 7.6e-04 (2
    # modes) to 1.4e-08 (12 modes, the FOM solve's accuracy)
    assert _decays(e_shared, 1e-2) and _decays(e_mono, 1e-3)
    # Same number of reduced unknowns: the monolithic POD is the optimal 2r-dim
    # space of the training set (Eckart-Young), the shared one a 2r-dim space.
    train_shared = float(
        scimba.xp.sum(shared.truncate(3).projection_error(train.values) ** 2)
    )
    train_mono = float(
        scimba.xp.sum(mono.truncate(6).projection_error(train.values) ** 2)
    )
    assert train_mono <= train_shared * (1 + 1e-9)
    # the reconstruction is component by component: u_c = Phi a_c
    a = shared.coefficients(train.values[:, 0])
    nodal = train.values[:, 0].reshape(-1, DIM)
    for c in range(DIM):
        np.testing.assert_allclose(
            np.asarray(a[6 * c : 6 * (c + 1)]),
            np.asarray(shared.modes.T @ shared.inner_product.apply(nodal[:, c])),
            atol=1e-12,
        )
    np.testing.assert_allclose(
        np.asarray(shared.full_modes() @ a),
        np.asarray(shared.reconstruct(a)),
        atol=1e-13,
    )


def bench_dg_advection_diffusion_parametric_velocity():
    low, high = [0.0, 0.2], [np.pi / 2, 1.0]
    train = snapshots(build_dg, _uniform(8, low, high, 16), solver=LinearSolve())
    test = snapshots(build_dg, _uniform(9, low, high, 6), solver=LinearSolve())
    basis = POD(r=8, space=DG_SPACE).build(train)
    assert basis.kind == "scalar" and basis.inner_product.kind == "dg_mass"
    ranks = [1, 2, 4, 8]
    errors = _errors(basis, test.values, ranks)
    _report("dg advection-diffusion", basis.singular_values, ranks, errors)
    # measured 3.3e-01 (r=1) to 2.3e-02 (r=8)
    assert _decays(errors, 0.2)


def bench_nedelec_field_basis():
    low, high = [0.1, 0.1, 0.1], [2.0, 5.0, 5.0]
    train = snapshots(build_nedelec, _uniform(4, low, high, 16), solver=LinearSolve())
    test = snapshots(build_nedelec, _uniform(5, low, high, 6), solver=LinearSolve())
    basis = POD(r=8, space=NEDELEC_SPACE).build(train)
    assert (basis.kind, basis.components) == ("field", 1)
    # the vector mass of the edge space: modes orthonormal in L2 of the field
    assert basis.inner_product.kind == "fe_mass"
    np.testing.assert_allclose(np.asarray(basis.gram()), np.eye(8), atol=1e-11)
    ranks = [1, 2, 4, 8]
    errors = _errors(basis, test.values, ranks)
    _report("nedelec POD", basis.singular_values, ranks, errors)
    # measured 7.8e-01 (r=1) to 1.5e-04 (r=8)
    assert _decays(errors, 1e-2)
    # the modes are vector fields: reconstruct and evaluate one
    a = basis.coefficients(test.values[:, :2])
    field = ReducedField(basis, a.T, test.lifting[:, :2].T)
    points = scimba.xp.asarray([[0.3, 0.4], [0.7, 0.2]])
    assert field.evaluate(points).shape == (2, 2, DIM)


def bench_per_block_options_and_tolerances(stokes):
    train, _ = stokes
    spaces = [VELOCITY, PRESSURE]
    # a tolerance on the velocity, a size on the pressure; a lumped velocity mass
    basis = POD(
        r=(None, 3), tol=(1e-6, None), space=spaces, inner_product=("lumped", "l2")
    ).build(train)
    assert basis.ranks[1] == 3 and basis.block(0).inner_product.kind == "diagonal"
    s = np.asarray(basis.block(0).singular_values)
    r0 = basis.ranks[0]
    assert (s[r0:] ** 2).sum() <= 1e-6 * (s**2).sum() < (s[r0 - 1 :] ** 2).sum()
    assert basis.truncate((2, 1)).ranks == (2, 1)
    # the energy product of the velocity block needs vector modes on it
    scheme = build_stokes(None, scimba.xp.asarray([1.0, 1.0, 0.5]))
    energy = InnerProduct.energy(scheme, space=0)
    with pytest.raises(ValueError, match="one component"):
        POD(r=2, space=spaces, inner_product=(energy, "l2"))
    mixed = POD(
        r=(4, 2),
        space=spaces,
        structure=("monolithic", "auto"),
        inner_product=(energy, "l2"),
    ).build(train)
    assert mixed.kinds == ("monolithic", "scalar")
    np.testing.assert_allclose(np.asarray(mixed.gram()), np.eye(6), atol=1e-9)
    with pytest.raises(ValueError, match="global"):
        StrongGreedy(tol=(1e-3, 1e-2), space=spaces).build(train)

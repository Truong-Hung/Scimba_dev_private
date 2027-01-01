"""Accuracy studies moved from tests/test_jax/rom/test_residual_metric.py (setup 46 s).

The TP of the course (400 training and 100 test parameters, 257 cells): ``Y = I``
against ``P = L_0^{-1}`` on the closure manifold, hyper-reduced = full metric,
the report, ``FullDecode`` against the old expression; the 2D nonlinear
diffusion (20 x 20 Q1) with ``P`` a V-cycle of the Laplacian; the ``petrov``
refusal of an ECSW model. Measured numbers are printed (``-s``). Run by hand:

    pytest benchmarks/slow_tests/test_jax/rom/residual_metric.py -s \
        -o python_files="*.py" -o python_functions="bench_*"
"""

import numpy as np
import pytest

from scimba_jax.rom.hyperreduction import ResidualDEIM
from scimba_jax.rom.inner_product import InnerProduct
from scimba_jax.rom.manifold.elliptic import FullDecode
from scimba_jax.rom.nonlinear import NonlinearROM
from scimba_jax.rom.residual_metric import PreconditionedMetric
from tests.test_jax.helpers import rom_tp_cases as tp
from tests.test_jax.rom.test_residual_metric import (  # noqa: F401
    Diffusion2D,
    burgers,
    scimba,
)


@pytest.fixture(scope="module")
def diffusion_data():
    """The example's size, with snapshots, POD and test solves."""
    return Diffusion2D(n=20, with_data=True)


@pytest.fixture(scope="module")
def case():
    return tp.TPCase()


@pytest.fixture(scope="module")
def inverse(case):
    """``P = L_0^{-1}`` as a dense matrix (same operator as ``inverse_of``)."""
    return PreconditionedMetric.from_matrix(
        np.linalg.inv(np.asarray(case.energy.dense()))
    )


def rom_of(case, metric, hyper):
    return NonlinearROM.build(
        case.problem,
        None,
        case.train,
        manifold=case.manifold,
        snapshots=case.snapshots,
        hyper_reduction=hyper,
        projection="lspg",
        residual_metric=metric,
        return_report=True,
    )


@pytest.fixture(scope="module")
def tp_results(case, inverse):
    """Errors of the closure manifold, ``Y = I`` against ``P = L_0^{-1}``."""
    ident = InnerProduct.identity(case.energy.n)
    out = {}
    for name, metric in (("I", ident), ("L0^-1", inverse)):
        for label, hyper in (("full", "none"), ("deim", ResidualDEIM(m=60))):
            rom, report = rom_of(case, metric, hyper)
            u = case.solve(rom)
            out[(name, label)] = (case.error(u), u, report)
    exact = case.manifold.coefficients(case.fom.T)
    rec = np.stack([np.asarray(case.manifold.decode(a)) for a in np.asarray(exact).T])
    out["reconstruction"] = case.error(rec)
    out["projection"] = case.error(
        np.asarray(case.full.reconstruct(case.full.coefficients(case.fom.T)).T)
    )
    print(
        "TP (r=4 closure, 100 unseen mu): reconstruction at exact a "
        f"{out['reconstruction']:.2e}, projection on 20 modes "
        f"{out['projection']:.2e}"
    )
    for key, (e, _, _) in ((k, v) for k, v in out.items() if isinstance(k, tuple)):
        print(f"  Y = {key[0]:6s} {key[1]:5s}: error {e:.2e}")
    return out


def bench_identity_metric_is_wrong_and_the_inverse_recovers_the_reconstruction(
    tp_results,
):
    wrong, _, _ = tp_results[("I", "full")]
    right, _, _ = tp_results[("L0^-1", "full")]
    assert wrong > 1e-2  # the TP: 4.8e-2 (finite differences)
    assert right < 3.0 * tp_results["reconstruction"]  # the TP: 1.55e-4
    assert wrong > 100.0 * right


@pytest.mark.parametrize("name", ["I", "L0^-1"])
def bench_hyper_reduced_equals_the_full_metric(tp_results, name):
    e_full, u_full, _ = tp_results[(name, "full")]
    e_deim, u_deim, _ = tp_results[(name, "deim")]
    gap = np.abs(u_full - u_deim).max() / np.abs(u_full).max()
    print(f"  Y = {name}: full {e_full:.3e}, DEIM(m=60) {e_deim:.3e}, gap {gap:.1e}")
    assert abs(e_deim - e_full) < 1e-2 * e_full + 1e-9


def bench_report_states_where_the_metric_is_applied(tp_results):
    deim = tp_results[("L0^-1", "deim")][2]
    assert deim["residual_metric"].startswith("P^T P")
    assert "offline: 60 applications" in deim["metric_cost"]
    assert "online: none" in deim["metric_cost"]
    full = tp_results[("L0^-1", "full")][2]
    assert full["hyper_reduction"] == "none (full decode)"
    assert "applied online" in full["online_cost"]
    assert full["residual_metric"].startswith("P^T P")


def bench_full_decode_system_with_an_inner_product_is_the_old_expression(case):
    """``FullDecode`` with ``X``: ``(w_aj^T value, w_aj^T a_j)`` as before, bitwise."""
    manifold, problem = case.manifold, case.problem
    mu = case.test[0]
    z = case.a0
    x = case.energy
    fd = FullDecode(x)
    g, h = fd.system(problem, "lspg", mu, z, manifold)
    lifting = problem.lifting(mu)

    def residual(u):
        return problem.residual(mu, u)

    value, jvp = scimba.linearize(residual, lifting + manifold.decode(z))
    tangent = manifold.tangent(z).matrix()
    a_j = scimba.vmap(jvp, in_axes=1, out_axes=1)(tangent)
    w_aj = x.solve(a_j)
    # the same expression up to the summation order (GPU reductions differ)
    np.testing.assert_allclose(g, w_aj.T @ value, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(h, w_aj.T @ a_j, rtol=1e-12, atol=1e-14)


def bench_multigrid_metric_gives_the_error_of_the_exact_inverse(diffusion_data):
    errors = {}
    for name, metric in (
        ("default L2", None),
        ("identity", InnerProduct.identity(diffusion_data.energy.n)),
        ("P = A^-1", PreconditionedMetric.inverse_of(diffusion_data.energy)),
        ("P = V-cycle", PreconditionedMetric.multigrid(diffusion_data.multigrid, 1)),
    ):
        rom, report = diffusion_data.model(metric)
        errors[name] = diffusion_data.error(rom)
        print(
            f"2D diffusion LSPG ({name}): max error {errors[name].max():.3e}"
            + (f"  [{report['metric_cost']}]" if metric is not None else "")
        )
        if name == "P = V-cycle":
            assert report["metric_cost"].startswith("offline: 24 applications")
            assert "online: none" in report["metric_cost"]
    exact, mg = errors["P = A^-1"], errors["P = V-cycle"]
    np.testing.assert_allclose(mg, exact, rtol=1e-2)
    assert exact.max() < errors["identity"].max()
    assert exact.max() < errors["default L2"].max()


def bench_petrov_is_refused_without_an_lspg_hyper_reduction(burgers):
    from scimba_jax.rom.dynamics import ReducedModel

    problem, snaps, basis, _ = burgers
    galerkin_rom = ReducedModel.build(problem, basis, snaps, hyper_reduction="ecsw")
    with pytest.raises(NotImplementedError, match="petrov"):
        galerkin_rom.reduced_residual(test="petrov")

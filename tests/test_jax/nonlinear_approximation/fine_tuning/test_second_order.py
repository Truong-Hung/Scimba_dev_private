"""Second-order fine-tuning helpers: diagnostics, gauge, options.

Small networks (hidden 8x8, 200 points): the measured kernel dimension of the
Jacobian of the output equals the nominal gauge of the families whose gauge is
exact (low-rank pairs, LoKr, VeRA) and 0 for the others. A Jacobian with fewer
rows than parameters would report a rank-limited kernel, hence 200 > n_theta.
"""

from __future__ import annotations

import jax
import numpy as np
import pytest

import scimba
from scimba_jax.nonlinear_approximation.fine_tuning import (
    SECOND_ORDER_OPTIONS,
    adapter_summary,
    balance_adapters,
    fine_tune,
    gram_report,
    second_order_options,
    spectrum_report,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.networks.scanned_mlp import ScannedMLP

jax.config.update("jax_enable_x64", True)

X = scimba.random.normal(scimba.random.key(1), (200, 2))


def _out(model):
    return scimba.vmap(model)(X)


def _mlp():
    return MLP(in_size=2, out_size=1, hidden_sizes=[8, 8], key=scimba.random.key(0))


@pytest.mark.parametrize(
    ("family", "cfg"),
    [
        ("pissa", {"r": 2}),
        ("lora", {"r": 2}),
        ("lokr", {}),
        ("vera", {}),
        ("svf", {}),
        ("diag", {}),
        ("bias", {}),
    ],
)
def test_measured_kernel_is_nominal_gauge(family, cfg):
    model = fine_tune(_mlp(), family, key=scimba.random.key(3), **cfg)
    summary = adapter_summary(model)
    report = gram_report(model, _out, tol=1e-9)
    assert summary.n_theta == report.n_theta
    assert len(summary.layers) == 3
    assert report.n_rows > report.n_theta
    assert report.kernel_dim == summary.nominal_gauge


def test_dora_kernel_at_least_nominal():
    # the normalised rows add a radial direction to the r^2 gauge
    model = fine_tune(_mlp(), "dora", key=scimba.random.key(3), r=2)
    report = gram_report(model, _out, tol=1e-9)
    assert report.kernel_dim >= adapter_summary(model).nominal_gauge


def test_gram_report_refuses_large_dense():
    model = fine_tune(_mlp(), "pissa", r=2)
    with pytest.raises(ValueError, match="max_params"):
        gram_report(model, _out, max_params=10)


def test_spectrum_report_exact_matrix():
    rng = np.random.default_rng(0)
    jac = rng.normal(size=(30, 5)) @ rng.normal(size=(5, 8))  # rank 5
    rep = spectrum_report(jac)
    assert (rep.rank, rep.kernel_dim, rep.n_theta) == (5, 3, 8)
    assert rep.gap > 1e6


def test_adapter_summary_without_adapter():
    summary = adapter_summary(_mlp())
    assert summary.layers == []
    assert summary.n_theta == summary.n_total


@pytest.mark.parametrize("family", ["lora", "pissa", "dora"])
def test_balance_adapters(family):
    model = fine_tune(_mlp(), family, key=scimba.random.key(3), r=3)
    # unbalance the gauge without changing the product
    for layer in model.layers:
        layer.adapter.A = 3.0 * layer.adapter.A
        layer.adapter.B = layer.adapter.B / 3.0
    new = balance_adapters(model)
    np.testing.assert_allclose(_out(new), _out(model), atol=1e-12)
    for layer in new.layers:
        a, b = layer.adapter.A, layer.adapter.B
        np.testing.assert_allclose(a @ a.T, b.T @ b, atol=1e-12)
    # the input is not modified
    a0 = model.layers[0].adapter.A
    assert not np.allclose(
        a0 @ a0.T, model.layers[0].adapter.B.T @ model.layers[0].adapter.B
    )


def test_balance_adapters_scanned():
    net = ScannedMLP(2, 1, [6, 6, 6], key=scimba.random.key(0))
    model = fine_tune(net, "lora", key=scimba.random.key(3), r=2)
    new = balance_adapters(model)
    np.testing.assert_allclose(_out(new), _out(model), atol=1e-12)
    ad = new.adapter
    gram_a = np.einsum("lri,lsi->lrs", ad.A, ad.A)
    gram_b = np.einsum("lor,los->lrs", ad.B, ad.B)
    np.testing.assert_allclose(gram_a, gram_b, atol=1e-12)


def test_second_order_options():
    assert second_order_options("ENG")["matrix_regularization"] == 1e-4
    assert second_order_options("SS-BFGS") == {}
    opts = second_order_options("ENG", matrix_regularization=1e-3)
    assert opts["matrix_regularization"] == 1e-3
    assert SECOND_ORDER_OPTIONS["ENG"]["matrix_regularization"] == 1e-4  # untouched


def test_projector_gram_report_and_eng_options():
    """The Gram of ENG has the nominal gauge as kernel; ENG with the options runs."""
    from scimba_jax.domains.meshless_domains.domains_2d import Square2D
    from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa: E501
        ApproximationSpace,
    )
    from scimba_jax.nonlinear_approximation.fine_tuning import projector_gram_report
    from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
        DomainSampler,
        TensorizedSampler,
    )
    from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import (
        Projector,
    )
    from scimba_jax.physical_models.elliptic_pde.laplacians import (
        LaplacianDirichletND,
    )

    def f_rhs(xy):
        return (
            2
            * scimba.xp.pi**2
            * scimba.xp.sin(scimba.xp.pi * xy[0:1])
            * (scimba.xp.sin(scimba.xp.pi * xy[1:2]))
        )

    dx = Square2D([(-1.0, 1.0), (-1.0, 1.0)], is_main_domain=True)
    sampler = TensorizedSampler([DomainSampler(dx)], bc=True)
    nn = MLP(in_size=2, out_size=1, hidden_sizes=[6, 6], key=scimba.random.key(0))
    space = ApproximationSpace({"x": 2}, [(nn, "scalar", None)], model_type="x")
    adapted = fine_tune(space, "pissa", r=2)
    model = LaplacianDirichletND(dx, f_rhs, bc="weak", model_type="x")
    weights = {"interior": [1.0], "boundary": [40.0]}
    proj = Projector(
        model,
        adapted,
        sampler,
        optimizer="ENG",
        weights=weights,
        **second_order_options("ENG"),
    )
    # 160 rows for 54 parameters: the kernel is the gauge (4 + 4 + 1)
    rep = projector_gram_report(proj, scimba.random.key(5), 80, 80, tol=1e-9)
    assert rep.n_theta == proj.optimizer.n_theta == adapter_summary(adapted).n_theta
    assert rep.kernel_dim == adapter_summary(adapted).nominal_gauge
    key, trained = proj.project(scimba.random.key(0), adapted, 5, 40, 40)
    assert np.isfinite(float(trained.best_loss["total"]))

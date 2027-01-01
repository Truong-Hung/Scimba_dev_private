"""Slow runs moved from tests/test_jax/nonlinear_approximation/optimizers/test_matrix_free_ng.py (each over 5 s); run by hand, not by pytest."""

import pytest
from test_jax.nonlinear_approximation.optimizers.test_matrix_free_ng import (
    N_COLLOC,
    f_rhs,
    post_processing,
)

import scimba
from scimba_jax.domains.meshless_domains.domains_2d import Square2D
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
    TensorizedSampler,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import Projector
from scimba_jax.nonlinear_approximation.optimizers.optimizers import ENGOptimizer
from scimba_jax.physical_models.elliptic_pde.laplacians import LaplacianDirichletND


@pytest.mark.parametrize("blocks", [False, True])
def bench_mfeng_projects_by_conjugate_gradient(blocks, monkeypatch):
    """A Projector step of MFENG runs its conjugate gradient, Gram never built.

    ⚠ With MSE losses ENG's analytic gradient (`grad_from_jactheta`) took a
    shortcut through the assembled Gram and a direct solve, and MFENG never
    ran its CG (the iteration counter stayed at 0). With the block
    preconditioner, only the diagonal blocks are assembled.
    """
    from scimba_jax.nonlinear_approximation.approximation_spaces.finite_basis_approximation_spaces import (  # noqa: E501
        FiniteBasisApproximationSpace,
        make_cartesian_window_function,
    )

    def no_gram(*args, **kwargs):
        raise AssertionError("the whole Gram was assembled")

    monkeypatch.setattr(ENGOptimizer, "gram_matrix_function", no_gram)
    monkeypatch.setattr(ENGOptimizer, "gram_and_grad_function", no_gram)

    box = [(-1.0, 1.0), (-1.0, 1.0)]
    domain_x = Square2D(box, is_main_domain=True)
    sampler = TensorizedSampler([DomainSampler(domain_x)], bc=False)
    window, n_subdomains = make_cartesian_window_function(box, 2)
    networks = [
        MLP(in_size=2, out_size=1, hidden_sizes=[4], key=scimba.random.key(i))
        for i in range(n_subdomains)
    ]
    space = FiniteBasisApproximationSpace(
        {"x": 2},
        [(networks, "scalar", None)],
        window_function=window,
        model_type="x",
        post_processing=post_processing,
    )
    model = LaplacianDirichletND(domain_x, f_rhs, bc="strong", model_type="x")
    options = (
        {"block_diagonal_preconditioning": True, "n_subdomains": n_subdomains}
        if blocks
        else {}
    )
    pinn = Projector(model, space, sampler, optimizer="MFENG", **options)
    _, pinn = pinn.project(scimba.random.key(0), space, 1, N_COLLOC)
    assert int(pinn.optimizer.total_cg_exit) > 0

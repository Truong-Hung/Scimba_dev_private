"""Tests for the vmapped PINN ensemble.

The property that matters is EQUIVALENCE: the ensemble must compute what a loop
over ordinary Projectors computes. Speed is measured in the example, not
asserted here -- a timing assertion would be flaky on a shared machine and
would not catch the failure that actually threatens this class, which is a
member silently sharing something with another.
"""

from __future__ import annotations

import pytest

import scimba
from scimba_jax.domains.meshless_domains.domains_1d import Segment1D
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa: E501
    ApproximationSpace,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
    TensorizedSampler,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.numerical_solvers.ensemble_projectors import (
    EnsemblePINNProjector,
    stack_spaces,
)
from scimba_jax.physical_models.ode.anti_derivative import (
    AntiDerivative1D,
    make_grf_and_antiderivative,
)
from scimba_jax.utils.functional_fields import make_functional_field_class

DOMAIN = Segment1D((0.0, 1.0), is_main_domain=True)
SAMPLER = TensorizedSampler([DomainSampler(DOMAIN)], bc=True, model_type="x")


def make_pdes(n_members: int):
    """Build ``n_members`` antiderivative problems with distinct GRF sources.

    Args:
        n_members: How many.

    Returns:
        The list of models.
    """
    f_class = make_functional_field_class("f")
    keys = scimba.random.split(scimba.random.key(0), n_members)

    return [
        AntiDerivative1D(
            main_domain=DOMAIN, f_rhs=f_class(make_grf_and_antiderivative(k)[0])
        )
        for k in keys
    ]


def make_space(seed: int, hidden=(8, 8)):
    """One small approximation space.

    Args:
        seed: The weight seed.
        hidden: Hidden layer sizes.

    Returns:
        The space.
    """
    network = MLP(
        in_size=1,
        out_size=1,
        hidden_sizes=list(hidden),
        key=scimba.random.key(seed),
    )
    return ApproximationSpace({"x": 1}, [(network, "scalar", None)], model_type="x")


def test_stack_spaces_refuses_mismatched_architectures():
    """Silently keeping the first member's structure is the failure to avoid.

    ``create_batch`` documents that an aux_data field keeps the FIRST model's
    value and drops the rest without raising. The ensemble must not inherit
    that: two members with different widths is a user error, and it has to say
    so.
    """
    with pytest.raises(ValueError, match="treedef"):
        stack_spaces([make_space(0, (8, 8)), make_space(1, (16, 16))])


def test_stack_spaces_gives_every_leaf_a_member_axis():
    """The stacked space must carry the members on a leading axis."""
    spaces = [make_space(i) for i in range(3)]
    stacked = stack_spaces(spaces)
    leaves = scimba.tree_util.tree_leaves(stacked)
    single = scimba.tree_util.tree_leaves(spaces[0])
    assert len(leaves) == len(single)
    assert all(leaf.shape[0] == 3 for leaf in leaves)
    assert all(got.shape[1:] == want.shape for got, want in zip(leaves, single))


def test_ensemble_needs_one_space_per_pde():
    """Members do not share parameters, so the counts must match."""
    with pytest.raises(ValueError, match="one space per PDE"):
        EnsemblePINNProjector(make_pdes(3), [make_space(0)], SAMPLER)


def test_member_loss_equals_a_plain_projector_loss():
    """Each member's loss is the loss a Projector of that PDE computes."""
    from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import (
        Projector,
    )

    pdes, spaces = make_pdes(2), [make_space(i) for i in range(2)]
    ensemble = EnsemblePINNProjector(pdes, spaces, SAMPLER)
    _, sample_dict = SAMPLER.sample(scimba.random.key(3), 16, 4)

    for pde, space in zip(pdes, spaces):
        member = ensemble.losses_function(space, sample_dict, pde)["total"]
        plain = Projector(pde, space, SAMPLER).losses_function(space, sample_dict)
        assert scimba.xp.allclose(member, plain["total"], rtol=1e-12)


def test_project_trains_every_member():
    """A short run goes through and leaves one finite best loss per member."""
    pdes, spaces = make_pdes(2), [make_space(i) for i in range(2)]
    ensemble = EnsemblePINNProjector(pdes, spaces, SAMPLER)
    _, ensemble = ensemble.project(scimba.random.key(0), 2, 16, 4)

    assert ensemble.best_loss.shape == (2,)
    assert bool(scimba.xp.all(scimba.xp.isfinite(ensemble.best_loss)))


def test_project_equals_a_loop_of_projectors():
    """Same seeds, same points: each member is what its own Projector trains."""
    from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import (
        Projector,
    )

    pdes = make_pdes(2)
    ensemble = EnsemblePINNProjector(pdes, [make_space(i) for i in range(2)], SAMPLER)
    _, ensemble = ensemble.project(scimba.random.key(0), 6, 16, 4, scan_chunk=3)
    x = scimba.xp.linspace(0.0, 1.0, 7).reshape(-1, 1)
    values = ensemble.evaluate(x)
    for i, pde in enumerate(pdes):
        space = make_space(i)
        projector = Projector(pde, space, SAMPLER, optimizer="Adam")
        _, plain = projector.project(
            scimba.random.key(0), space, 6, 16, 4, scan_chunk=3
        )
        expected = scimba.vmap(plain.space.models[0])(x)
        assert scimba.xp.allclose(values[i], expected, rtol=1e-10, atol=1e-12)


def test_second_project_compiles_nothing():
    """The epoch scan is compiled once per structure and chunk length: a second
    ``project``, and a new ensemble built alike, compile nothing."""
    pdes = make_pdes(2)
    ensemble = EnsemblePINNProjector(pdes, [make_space(i) for i in range(2)], SAMPLER)
    key, ensemble = ensemble.project(scimba.random.key(0), 4, 16, 4)
    assert scimba.count_compilations(lambda: ensemble.project(key, 4, 16, 4)) == 0
    assert ensemble.losses_history.shape == (4, 2)
    twin = EnsemblePINNProjector(pdes, [make_space(i) for i in range(2)], SAMPLER)
    assert scimba.count_compilations(lambda: twin.project(key, 4, 16, 4)) == 0

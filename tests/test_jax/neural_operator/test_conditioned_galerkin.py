"""A Galerkin operator whose learned basis is conditioned by the PDE's data.

The four things worth testing here, and the reason each one exists:

* the latent code must be **carried, not optimised** -- a ``z`` that slipped
  into the active set is an exact null direction in the Gram;
* the conditioned operator must **reduce to the plain one** when the network
  ignores ``z``. That oracle is what protects everything else: it says the
  plumbing (space substitution, beta packing, decoder split) changes nothing;
* a batch of PDEs must produce **different** solutions -- the control of
  ``uq_batched_transport_1d.py``, since a stacking that kept the first model
  would look like a result instead of raising;
* ``n_theta`` must equal the declared weights **exactly, inside and outside
  the jit** -- the repository's acceptance criterion.
"""

from __future__ import annotations

import copy

import pytest

import scimba
from scimba_jax.domains.meshless_domains.domains_1d import Segment1D
from scimba_jax.linear_approximation.basis.analytic_bases import local_taylor_basis
from scimba_jax.linear_approximation.basis.general_bases import (
    PatchwiseParametricBasis,
)
from scimba_jax.linear_approximation.galerkin.dg.flux import SIPGFlux
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.neural_operator.physic_no.solver_based import (
    ConditionedDGOperator,
    DGSolverOperator,
    FieldConditionedDGOperator,
    FourierLatentNet,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (
    auto_partition,
)
from scimba_jax.physical_models.abstract_physical_model import AbstractPhysicalModel
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.diffusion_advection_reaction_weak_form import (  # noqa: E501
    EllipticWeakForm,
)
from scimba_jax.utils.scimba_pytree import ScimbaPytree

DIM = 1
EPS = 0.05
N_CELLS = 4
ORDER = 2
LATENT = 2

_MAPPING = Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)])


# ── The family ───────────────────────────────────────────────────────────────


class LinearTransport(ScimbaPytree):
    """``b(x; mu) = mu_0 + mu_1 x``, carried by a LEAF so a batch can stack it.

    Args:
        mu: ``(2,)``.
    """

    def __init__(self, mu):
        self.mu = scimba.xp.asarray(mu, dtype=float)

    def __call__(self, x: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """``b(x)``, of shape ``(1,)``.

        Args:
            x: One physical point.

        Returns:
            The transport there.
        """
        return scimba.xp.array([self.mu[0] + self.mu[1] * x[0]])


class AdvectionDiffusion(AbstractPhysicalModel):
    """The sampled model: it carries ``mu`` and nothing else.

    Args:
        domain: The segment.
        mu: ``(2,)``, this PDE's transport.
    """

    def __init__(self, domain, mu):
        super().__init__(main_domain=domain)
        self.mu = scimba.xp.asarray(mu, dtype=float)


def weak_model_of(pde: AdvectionDiffusion) -> AbstractPhysicalWeakModel:
    """The bridge: the sampled model becomes a weak form.

    ⚠ A module-level function, not a lambda: it lives in the operator's
    ``aux_data``, so a closure rebuilt per call would give a fresh treedef and
    a compilation per construction.

    Args:
        pde: The sampled model.

    Returns:
        The variational model.
    """
    form = EllipticWeakForm(
        dim=DIM,
        A=lambda x: EPS * scimba.xp.eye(DIM),
        b=LinearTransport(pde.mu),
        c=lambda x: scimba.xp.zeros(()),
        f=lambda x: scimba.xp.ones(()),
    )
    return AbstractPhysicalWeakModel.from_weak_form(
        form, dirichlet=lambda x: scimba.xp.zeros(1)
    )


def mu_of(pde: AdvectionDiffusion) -> scimba.xp.ndarray:
    """The latent code of step one: the PDE's parameters, read as they are.

    Args:
        pde: The sampled model.

    Returns:
        ``mu``.
    """
    return pde.mu


# ── The conditioned network ──────────────────────────────────────────────────


class ConditionedNet(ScimbaPytree):
    """``N(x, z)``: the network sees the point AND this PDE's latent code.

    ⚠ ``z`` is a plain ``scimba.xp`` field: written that way it lands in ``children``
    (so a batch can vary it) and, being undeclared, it is frozen -- which is
    the pair one wants for a code that is data, not a parameter.

    Args:
        net: The MLP, of input size ``DIM + latent_size``.
        latent_size: Length of ``z``.
    """

    def __init__(self, net, latent_size: int):
        self.net = net
        self.z = scimba.xp.zeros((latent_size,))

    def __call__(self, x: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """The network at one point, conditioned by ``z``.

        Args:
            x: One point, ``(dim,)``.

        Returns:
            ``(1,)``.
        """
        return self.net(scimba.xp.concatenate([x, self.z]))


class IgnoringNet(ConditionedNet):
    """The same object, that IGNORES ``z``. The oracle's other half.

    Its point is to be conditionable in structure while being the plain network
    in behaviour, so that the conditioned operator and the plain one can be
    compared on the SAME weights.
    """

    def __call__(self, x: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """The network at one point, ignoring ``z``.

        Args:
            x: One point, ``(dim,)``.

        Returns:
            ``(1,)``.
        """
        return self.net(x)


def multiplier(u: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """``exp(2 tanh(N))``: positive, worth 1 at ``N = 0``, and wide.

    Args:
        u: The network's output.

    Returns:
        The multiplier.
    """
    return scimba.xp.exp(2.0 * scimba.xp.tanh(u[0]))


def enriched(u, y, i, mesh):
    """``m(x) T_k(x)``: the local Taylor basis, modulated by the network.

    Args:
        u: The network's output at ``y``.
        y: The physical point.
        i: The cell index.
        mesh: The mesh.

    Returns:
        ``(nb_basis, out_dim)``.
    """
    return local_taylor_basis(y, i, mesh, order=ORDER, out_dim=1) * multiplier(u)


def make_space(network) -> VariablesDG:
    """A DG space whose basis carries ``network``.

    Args:
        network: The parametric function.

    Returns:
        The space.
    """
    mesh = Mesh(
        dim=DIM,
        n_cells=[N_CELLS],
        ref_quad=UnitSquareTensorized(dim=DIM, order=2 * ORDER + 2),
        mapping=_MAPPING,
    )
    basis = PatchwiseParametricBasis(
        nb_basis=ORDER + 1,
        out_dim=1,
        mesh=mesh,
        patchwise_parametric_function=network,
        local_basis=enriched,
        basis_type="scalar",
        use_local_coords=True,
    )
    return VariablesDG(basis=basis, nb_variables=1)


def make_flux() -> SIPGFlux:
    """The SIPG flux of this order.

    Returns:
        The flux.
    """
    return SIPGFlux(sigma=10.0 * ORDER * (ORDER + 1), h=None)


def count(pytree) -> int:
    """The number of reals in a pytree's leaves.

    Args:
        pytree: Any pytree.

    Returns:
        The count.
    """
    return int(
        sum(
            scimba.xp.size(leaf)
            for leaf in scimba.tree_util.tree_leaves(pytree)
            if hasattr(leaf, "size")
        )
    )


@pytest.fixture
def domain():
    """The unit segment.

    Returns:
        The domain.
    """
    return Segment1D((0.0, 1.0), is_main_domain=True)


@pytest.fixture
def points():
    """A grid of evaluation points, ``(n, 1)``.

    Returns:
        The points.
    """
    return scimba.xp.linspace(0.0, 1.0, 21)[:, None]


# ── T1: what is carried, and what is optimised ───────────────────────────────


def test_latent_is_carried_not_optimised():
    """The active leaves are the MLP's weights, exactly; ``z`` is not one."""
    net = MLP(
        in_size=DIM + LATENT, out_size=1, hidden_sizes=[8], key=scimba.random.key(0)
    )
    conditioned = ConditionedNet(net, LATENT)
    space = make_space(conditioned)

    active, _ = auto_partition(space)
    assert count(active) == count(net), (
        f"{count(active)} active reals for {count(net)} weights: something "
        "frozen slipped in (the mesh? the quadrature? z?)."
    )


def test_latent_does_not_change_the_treedef():
    """Two latent codes give the SAME treedef, so one executable serves both."""
    net = MLP(
        in_size=DIM + LATENT, out_size=1, hidden_sizes=[8], key=scimba.random.key(0)
    )
    first = make_space(ConditionedNet(net, LATENT))

    second_net = copy.copy(first.trial_basis.patchwise_parametric_function)
    second_net.z = scimba.xp.array([0.3, -1.7])
    second = make_space(second_net)

    assert scimba.tree_util.tree_structure(first) == scimba.tree_util.tree_structure(
        second
    )


# ── T2: the oracle ───────────────────────────────────────────────────────────


def test_reduces_to_the_plain_operator(domain, points):
    """Ignoring ``z``, the conditioned operator IS ``DGSolverOperator``.

    Bit for bit, on the same weights. Everything else this module adds --
    space substitution, beta packing, decoder split -- is silent by
    construction if this holds, and suspect otherwise.
    """
    net = MLP(in_size=DIM, out_size=1, hidden_sizes=[8], key=scimba.random.key(1))
    pde = AdvectionDiffusion(domain, [1.0, 0.4])

    plain = DGSolverOperator(make_space(net), make_flux(), weak_model_fn=weak_model_of)
    conditioned = ConditionedDGOperator(
        make_space(IgnoringNet(net, LATENT)),
        make_flux(),
        mu_of,
        weak_model_fn=weak_model_of,
    )

    expected = plain.evaluate_at(plain.propagator(plain.encoder(pde)), points)
    got = conditioned.evaluate_at(
        conditioned.propagator(conditioned.encoder(pde)), points
    )
    assert scimba.xp.array_equal(expected, got)


def test_beta_carries_the_latent_code(domain):
    """``beta`` is the DOFs then ``z``, and ``beta_shape`` says so."""
    net = MLP(
        in_size=DIM + LATENT, out_size=1, hidden_sizes=[8], key=scimba.random.key(2)
    )
    operator = ConditionedDGOperator(
        make_space(ConditionedNet(net, LATENT)),
        make_flux(),
        mu_of,
        weak_model_fn=weak_model_of,
    )
    mu = scimba.xp.array([1.1, 0.3])
    beta = operator.propagator(operator.encoder(AdvectionDiffusion(domain, mu)))

    n_dofs = N_CELLS * (ORDER + 1)
    assert operator.beta_shape() == (n_dofs + LATENT,)
    assert beta.shape == (n_dofs + LATENT,)
    assert scimba.xp.allclose(beta[n_dofs:], mu)


# ── T3: the batch ────────────────────────────────────────────────────────────


def test_latent_changes_the_solution(domain, points):
    """The code is not decorative: two codes, two different bases."""
    net = MLP(
        in_size=DIM + LATENT, out_size=1, hidden_sizes=[8], key=scimba.random.key(4)
    )
    operator = ConditionedDGOperator(
        make_space(ConditionedNet(net, LATENT)),
        make_flux(),
        mu_of,
        weak_model_fn=weak_model_of,
    )
    pde = AdvectionDiffusion(domain, [1.0, 0.4])
    dofs = operator.propagator(operator.encoder(pde))[: N_CELLS * (ORDER + 1)]

    # ⚠ Same DOFs, two codes: what changes is the BASIS alone, so any
    # difference here is the conditioning and nothing else.
    first = operator.evaluate_at(
        scimba.xp.concatenate([dofs, scimba.xp.zeros(LATENT)]), points
    )
    second = operator.evaluate_at(
        scimba.xp.concatenate([dofs, scimba.xp.array([2.0, -2.0])]), points
    )
    assert not scimba.xp.allclose(first, second)


# ── T4: the gradient, and the parameter count ────────────────────────────────


def test_ndof_counts_the_weights_only(domain):
    """Step one adds NO parameter: ``mu`` is the PDE's frozen data."""
    net = MLP(
        in_size=DIM + LATENT, out_size=1, hidden_sizes=[8], key=scimba.random.key(5)
    )
    operator = ConditionedDGOperator(
        make_space(ConditionedNet(net, LATENT)),
        make_flux(),
        mu_of,
        weak_model_fn=weak_model_of,
    )
    assert operator.ndof() == count(net)


def test_parameter_count_survives_the_jit_boundary(domain, points):
    """The same count inside and outside the jit.

    ⚠ A shared ACTIVE leaf is invisible outside the jit -- ``auto_partition``
    deduplicates by identity -- and becomes two independent tracers inside it.
    The symptom is a count that differs, then an ``add got incompatible
    shapes`` deep in a Gram assembly that names nothing.
    """
    net = MLP(
        in_size=DIM + LATENT, out_size=1, hidden_sizes=[8], key=scimba.random.key(6)
    )
    operator = ConditionedDGOperator(
        make_space(ConditionedNet(net, LATENT)),
        make_flux(),
        mu_of,
        weak_model_fn=weak_model_of,
    )
    outside = count(auto_partition(operator.variables)[0])

    @scimba.jit
    def inside_count(op):
        active, _ = auto_partition(op.variables)
        return count(active)

    assert inside_count(operator) == outside


# ── Step two: conditioned by the FIELD, not by the parameters ────────────────


def field_of(pde: AdvectionDiffusion) -> LinearTransport:
    """The PDE's transport field, as a callable of ``x``.

    ⚠ A module-level function: ``field_of_pde`` lives in the operator's
    ``aux_data``.

    Args:
        pde: The sampled model.

    Returns:
        ``b``.
    """
    return LinearTransport(pde.mu)


N_POINTS, N_MODES = 32, 5


def make_latent_net(key) -> FourierLatentNet:
    """A Fourier latent network sized for this test's grid.

    Args:
        key: Random generator state.

    Returns:
        The latent network.
    """
    return FourierLatentNet(
        MLP(
            in_size=FourierLatentNet.feature_size(N_MODES),
            out_size=LATENT,
            hidden_sizes=[8],
            key=key,
        ),
        n_points=N_POINTS,
        n_modes=N_MODES,
        latent_size=LATENT,
    )


def make_field_operator(key) -> FieldConditionedDGOperator:
    """The step-two operator on this test's family.

    Args:
        key: Random generator state.

    Returns:
        The operator.
    """
    net = MLP(in_size=DIM + LATENT, out_size=1, hidden_sizes=[8], key=key)
    return FieldConditionedDGOperator(
        make_space(ConditionedNet(net, LATENT)),
        make_flux(),
        field_of,
        scimba.xp.linspace(0.0, 1.0, N_POINTS)[:, None],
        make_latent_net(scimba.random.key(100)),
        weak_model_fn=weak_model_of,
    )


def test_fourier_features_are_sampling_independent():
    """The spectrum of the same field does not depend on how finely it is read.

    ⚠ Without the ``1 / n_points``, doubling the grid doubles every
    coefficient, and weights trained on one sampling mean nothing on another.
    """

    def signal(n):
        return scimba.xp.cos(2 * scimba.xp.pi * scimba.xp.arange(n) / n)[:, None]

    coarse = FourierLatentNet(
        lambda f: f, n_points=32, n_modes=4, latent_size=1
    ).spectrum(scimba.xp.ravel(signal(32)))
    fine = FourierLatentNet(
        lambda f: f, n_points=64, n_modes=4, latent_size=1
    ).spectrum(scimba.xp.ravel(signal(64)))
    assert scimba.xp.allclose(coarse, fine, atol=1e-12)


def test_too_many_modes_is_refused():
    """Asking for more modes than the grid carries raises rather than pads."""
    with pytest.raises(ValueError, match="modes asked"):
        FourierLatentNet(lambda f: f, n_points=8, n_modes=9, latent_size=1)


def test_field_operator_never_reads_the_parameters(domain, points):
    """The claim that makes step two an operator, made checkable.

    ⚠ ``mu`` is poisoned with ``nan``, and the field is rebuilt from a clean
    copy. A finite answer proves the code came from the sampled VALUES; a
    ``nan`` would prove the operator had a shortcut to the parameters.
    """
    operator = make_field_operator(scimba.random.key(8))
    honest = AdvectionDiffusion(domain, [1.0, 0.4])
    good_values = operator.code(honest)

    poisoned = AdvectionDiffusion(domain, [scimba.xp.nan, scimba.xp.nan])
    # The field itself must stay usable -- what is under test is that nothing
    # ELSE reaches for `mu`.
    operator_with_clean_field = copy.copy(operator)
    operator_with_clean_field.field_of_pde = lambda _pde: LinearTransport([1.0, 0.4])
    code = operator_with_clean_field.code(poisoned)

    assert scimba.xp.allclose(code, good_values)
    assert scimba.xp.isfinite(operator_with_clean_field.latent(code)).all()


def test_field_operator_counts_both_networks(domain):
    """``n_theta`` = basis network + latent network, exactly."""
    basis_key, latent_key = scimba.random.key(10), scimba.random.key(100)
    operator = make_field_operator(basis_key)
    basis_net = MLP(in_size=DIM + LATENT, out_size=1, hidden_sizes=[8], key=basis_key)
    assert operator.ndof() == count(basis_net) + count(make_latent_net(latent_key))


def test_gradient_reaches_the_latent_network(domain, points):
    """The loss moves the encoder, through the solve and the implicit adjoint."""
    operator = make_field_operator(scimba.random.key(11))
    pde = AdvectionDiffusion(domain, [1.0, 0.4])

    def loss(op):
        return scimba.xp.sum(
            op.evaluate_at(op.propagator(op.encoder(pde)), points) ** 2
        )

    grads = scimba.grad(loss)(operator)
    leaves = [
        leaf
        for leaf in scimba.tree_util.tree_leaves(grads.latent_net)
        if hasattr(leaf, "size")
    ]
    assert leaves, "no gradient at all reached the latent network"
    assert any(float(scimba.xp.abs(leaf).max()) > 0.0 for leaf in leaves)


def test_operators_built_alike_share_a_treedef():
    """The scheme factory compares by its parts, not by identity.

    It used to be a closure per operator: two operators built alike had two
    treedefs, hence two compiled programs.
    """
    net = MLP(in_size=DIM, out_size=1, hidden_sizes=[8], key=scimba.random.key(1))

    def build(flux):
        return DGSolverOperator(make_space(net), flux, weak_model_fn=weak_model_of)

    first = scimba.tree_util.tree_structure(build(make_flux()))
    assert first == scimba.tree_util.tree_structure(build(make_flux()))
    other_flux = SIPGFlux(sigma=1.0, h=None)
    assert first != scimba.tree_util.tree_structure(build(other_flux))

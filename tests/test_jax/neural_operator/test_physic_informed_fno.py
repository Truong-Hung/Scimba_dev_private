"""An FNO whose decoder is a continuous series.

What is worth testing here is what separates this operator from a discrete
FNO and from the Q1-decoded U-Net:

* the decoder is evaluable at an ARBITRARY point and differentiable there to
  second order -- without that there is no strong PDE residual, which is the
  whole point;
* the three bases really are three bases, and the shapes follow;
* a sine basis with an unbiased projection gives homogeneous Dirichlet
  EXACTLY -- and the default projection destroys it, which is a documented
  trap rather than a bug, so it is pinned too;
* the PDE's data never receives gradient.
"""

from __future__ import annotations

import pytest

import scimba
from scimba_jax.domains.meshless_domains.domains_nd import HypercubeND
from scimba_jax.neural_operator.data_for_no.grid_data import GridData
from scimba_jax.neural_operator.discrete_no.grid_based.geofno_operator import (
    DiscreteGeoFNO,
)
from scimba_jax.neural_operator.physic_no.grid_based.physic_informed_fno import (
    CONTINUOUS_SYNTHESES,
    GeoFNO,
    PhysicInformedFNO,
    ResidualDeformation,
)

BASES = ("sine", "cosine", "fourier")


@pytest.fixture
def grid():
    """A 16x16 grid on the unit square.

    Returns:
        The grid data.
    """
    domain = HypercubeND([[0.0, 1.0], [0.0, 1.0]], is_main_domain=True)
    return GridData(2, domain, (16, 16))


def make(grid, basis: str, **kwargs) -> PhysicInformedFNO:
    """A small operator on that grid.

    Args:
        grid: The grid data.
        basis: The spectral basis.
        **kwargs: Passed to the operator.

    Returns:
        The operator.
    """
    return PhysicInformedFNO(
        grid,
        1,
        1,
        scimba.random.key(0),
        channels=8,
        n_modes=4,
        n_layers=3,
        basis=basis,
        **kwargs,
    )


def source(grid) -> scimba.xp.ndarray:
    """A NON-constant field on the grid.

    ⚠ Non-constant on purpose. A constant input excites the mode 0 alone,
    which IS constant in the cosine and Fourier bases -- so the Laplacian
    would come out exactly zero and the test would pass for the wrong reason.

    Args:
        grid: The grid data.

    Returns:
        ``(*shape, 1)``.
    """
    return scimba.xp.sin(3.0 * grid.grid[..., :1]) * scimba.xp.cos(
        2.0 * grid.grid[..., 1:2]
    )


def spectrum(operator, grid) -> scimba.xp.ndarray:
    """The propagator's output on that source.

    Args:
        operator: The operator.
        grid: The grid data.

    Returns:
        ``beta``.
    """
    return operator.propagator(operator.lifting(source(grid)))


@pytest.mark.parametrize("basis", ["sine", "fourier"])
def test_beta_shape_is_declared_correctly(grid, basis):
    """What the propagator returns matches what ``beta_shape`` announces."""
    operator = make(grid, basis)
    beta = spectrum(operator, grid)
    assert beta.shape == operator.beta_shape()
    assert scimba.xp.isfinite(beta).all()
    # ⚠ Real whatever the basis: a Fourier spectrum is packed as (2, ...) so
    # that beta survives the real-array bookkeeping of ParamFunction.
    assert not scimba.xp.iscomplexobj(beta)


@pytest.mark.parametrize("basis", BASES)
def test_the_decoder_evaluates_off_grid(grid, basis):
    """Any point, not just the nodes -- which is what a sampler needs."""
    operator = make(grid, basis)
    beta = spectrum(operator, grid)
    points = scimba.random.uniform(scimba.random.key(1), (7, 2))

    values = scimba.vmap(lambda p: operator.decoder(beta, p))(points)
    assert values.shape == (7, 1)
    assert scimba.xp.isfinite(values).all()


def test_sine_basis_gives_exact_dirichlet(grid):
    """Sine basis + unbiased projection: zero on the boundary, exactly.

    The boundary condition comes from the basis, not from a loss term.
    """
    operator = make(
        grid,
        "sine",
        projection=lambda v: v[:1],
        final_channel_mlp=False,
        final_activation=False,
    )
    beta = spectrum(operator, grid)

    for point in ([0.0, 0.5], [1.0, 0.5], [0.3, 0.0], [0.3, 1.0]):
        value = operator.decoder(beta, scimba.xp.array(point))
        assert float(scimba.xp.abs(value).max()) < 1e-12, f"not zero at {point}"
    # ... and not trivially zero everywhere.
    assert (
        float(scimba.xp.abs(operator.decoder(beta, scimba.xp.array([0.5, 0.5]))).max())
        > 1e-6
    )


def test_the_default_projection_destroys_the_boundary_condition(grid):
    """A documented trap, pinned so it cannot become a silent surprise.

    ``Q`` acts after the series and has a bias, so ``Q(0) != 0``: a sine basis
    alone does NOT give a Dirichlet solution end to end. Measured at +0.089 on
    the boundary. The ways out are in the module docstring.
    """
    operator = make(grid, "sine")
    beta = spectrum(operator, grid)
    value = float(
        scimba.xp.abs(operator.decoder(beta, scimba.xp.array([0.0, 0.5]))).max()
    )
    assert value > 1e-3


def test_a_boundary_module_can_impose_the_condition(grid):
    """The user's way out: a final ``(x, u) -> u`` applied after ``Q``."""

    def clamp(x, u):
        weight = scimba.xp.prod(x * (1.0 - x))
        return weight * u

    operator = make(grid, "sine", boundary=clamp)
    beta = spectrum(operator, grid)
    assert (
        float(scimba.xp.abs(operator.decoder(beta, scimba.xp.array([0.0, 0.5]))).max())
        < 1e-12
    )
    assert (
        float(scimba.xp.abs(operator.decoder(beta, scimba.xp.array([0.5, 0.5]))).max())
        > 1e-9
    )


@pytest.mark.parametrize("projection", ["mlp", "linear"])
def test_projection_options(grid, projection):
    """Both named projections build and run."""
    operator = make(grid, "sine", projection=projection)
    value = operator.decoder(spectrum(operator, grid), scimba.xp.array([0.4, 0.6]))
    assert value.shape == (1,)
    assert scimba.xp.isfinite(value).all()


def test_unknown_basis_and_projection_are_refused(grid):
    """Refused at construction, with a message that names the options."""
    with pytest.raises(ValueError, match="unknown spectral basis"):
        make(grid, "chebyshev")
    with pytest.raises(ValueError, match="unknown projection"):
        make(grid, "sine", projection="wavelet")


@pytest.mark.parametrize("basis", ["sine", "fourier"])
def test_gradient_reaches_the_weights(grid, basis):
    """The loss moves the operator, through the whole chain."""
    operator = make(grid, basis)
    points = scimba.random.uniform(scimba.random.key(2), (5, 2))
    field = source(grid)

    def loss(op):
        beta = op.propagator(op.lifting(field))
        return scimba.xp.sum(scimba.vmap(lambda p: op.decoder(beta, p))(points) ** 2)

    grads = scimba.grad(loss)(operator)
    leaves = [
        leaf
        for leaf in scimba.tree_util.tree_leaves(grads)
        if hasattr(leaf, "size") and scimba.xp.size(leaf)
    ]
    assert leaves
    assert any(float(scimba.xp.abs(leaf).max()) > 0.0 for leaf in leaves)


def test_ndof_counts_every_learned_block(grid):
    """``n_theta`` is the sum of the declared parts, and nothing else.

    ⚠ The repository's acceptance criterion. A frozen array slipping into the
    active set costs O(P^3) in a Gram and is an exact null direction.
    """
    operator = make(grid, "sine")
    parts = [
        operator.lifting,
        *operator.blocks,
        operator.spectral,
        operator.channel_mlp,
        operator.projection,
    ]
    expected = sum(
        int(scimba.xp.size(leaf))
        for part in parts
        for leaf in scimba.tree_util.tree_leaves(part)
        if hasattr(leaf, "size")
    )
    assert operator.ndof() == expected


# ── GeoFNO: a deformation, and what it must not break ────────────────────────


def deformation_and_points(grid):
    """An analytic map of the unit square onto itself, and where to sample.

    A gentle shear rather than the identity: a map that changes nothing would
    let a broken deformation path pass unnoticed.

    Args:
        grid: The grid data.

    Returns:
        ``(deformation, sample_points)``.
    """
    from scimba_jax.mapping.mapping import InvertibleFunction

    def forward(x):
        return scimba.xp.array([x[0], 0.5 * (x[1] + x[0] * (1.0 - x[0]))])

    def backward(y):
        return scimba.xp.array([y[0], 2.0 * y[1] - y[0] * (1.0 - y[0])])

    nodes = (
        CONTINUOUS_SYNTHESES["sine"](2, (16, 16), [(0.0, 1.0)] * 2)
        .nodes()
        .reshape(-1, 2)
    )
    return InvertibleFunction(forward, backward), nodes


def make_geo(grid, **kwargs):
    """A small GeoFNO on that grid.

    Args:
        grid: The grid data.
        **kwargs: Passed to the operator.

    Returns:
        ``(operator, sample_points)``.
    """
    deformation, points = deformation_and_points(grid)
    operator = GeoFNO(
        grid,
        1,
        1,
        scimba.random.key(0),
        deformation=deformation,
        sample_points=points,
        channels=8,
        n_modes=4,
        n_layers=3,
        basis="sine",
        **kwargs,
    )
    return operator, points


def test_two_sources_give_two_codes_under_vmap(grid):
    """Different inputs must give different latents -- UNDER ``vmap``.

    ⚠ The test that was missing, and it cost a full day. A Python loop over the
    batch passed while the batch itself was degenerate: every PDE was reading
    the SAME source, so the operator could only learn the family mean and every
    variant scored the level of a constant predictor. A batching check that does
    not run under ``vmap`` checks nothing.
    """
    operator, points = make_geo(grid)
    fields = scimba.xp.stack(
        [
            scimba.vmap(
                lambda p, c=centre: scimba.xp.exp(-scimba.xp.sum((p - c) ** 2) / 0.05)
            )(points)[:, None]
            for centre in (scimba.xp.array([0.3, 0.3]), scimba.xp.array([0.7, 0.6]))
        ]
    )

    loop = scimba.xp.stack([operator.encode_values(f) for f in fields])
    vmapped = scimba.vmap(operator.encode_values)(fields)

    assert float(scimba.xp.std(vmapped, axis=0).max()) > 1e-6, "the batch is degenerate"
    assert scimba.xp.allclose(loop, vmapped, atol=1e-12), "vmap disagrees with the loop"


def test_the_deformation_is_never_inverted(grid):
    """The forward pass uses ``T`` only -- which is what allows a plain net.

    With the continuous analysis, ``T`` appears solely inside the basis
    functions, on both the analysis and the synthesis side. A deformation whose
    ``backward`` raises must therefore go through untouched.
    """

    class ForwardOnly:
        def __call__(self, x):
            return 0.5 * x + 0.25

        def backward(self, y):
            raise AssertionError("backward must never be called")

    deformation, points = deformation_and_points(grid)
    del deformation
    operator = GeoFNO(
        grid,
        1,
        1,
        scimba.random.key(0),
        deformation=ForwardOnly(),
        sample_points=points,
        channels=8,
        n_modes=4,
        n_layers=3,
    )
    values = scimba.xp.ones((points.shape[0], 1))
    beta = operator.propagator(operator.encode_values(values))
    assert scimba.xp.isfinite(operator.decoder(beta, scimba.xp.array([0.4, 0.4]))).all()


def test_residual_deformation_starts_near_its_affine_part(grid):
    """``a x + b + s f(x)`` with a small ``s`` starts where it was placed.

    ⚠ The property the paper's parameterisation buys, and the one a random
    invertible network does not have: measured, such a network sent 0% of the
    disk into the latent cube and the operator scored worse than predicting
    zero.
    """
    from scimba_jax.nonlinear_approximation.networks.mlp import MLP

    inner = MLP(in_size=2, out_size=2, hidden_sizes=[8], key=scimba.random.key(3))
    deformation = ResidualDeformation(inner, factor=1.0, offset=0.0, scale=1e-3)
    points = scimba.random.uniform(scimba.random.key(4), (64, 2))

    moved = scimba.vmap(deformation)(points)
    assert float(scimba.xp.abs(moved - points).max()) < 1e-2


def test_discrete_wrapper_matches_and_super_resolves(grid):
    """The discrete view agrees with the decoder, and reads anywhere.

    ⚠ ``evaluate_at`` is the reason the continuous decoder is worth keeping
    underneath a discrete interface: the support is an ARGUMENT, not a property
    of the weights. Measured on the disk example, the relative error on a
    64x64 grid never seen in training equalled the one on the 32x32 it was
    trained on, to the printed digit.
    """
    operator, points = make_geo(grid)
    wrapper = DiscreteGeoFNO(operator, points)
    values = scimba.vmap(
        lambda p: scimba.xp.exp(-scimba.xp.sum((p - 0.4) ** 2) / 0.05)
    )(points)[:, None]

    beta = operator.propagator(operator.encode_values(values))
    direct = scimba.vmap(lambda x: operator.decoder(beta, x))(points)
    assert scimba.xp.allclose(wrapper(values), direct, atol=1e-12)

    elsewhere = scimba.random.uniform(scimba.random.key(5), (37, 2))
    read = wrapper.evaluate_at(values, elsewhere)
    assert read.shape == (37, 1)
    assert scimba.xp.isfinite(read).all()
    # The wrapper shares the weights rather than copying them.
    assert wrapper.ndof() == operator.ndof()


def _identity_lifting(a):
    return a


@pytest.mark.parametrize("basis", BASES)
def test_the_encoder_samples_on_the_nodes_of_the_transform(grid, basis, monkeypatch):
    """The data are sampled where the transform and the synthesis put the nodes.

    Regression: the encoder sampled on ``grid_data.grid`` (``linspace``, both
    ends, spacing ``L/(n-1)``) while the transform and the decoder assume the
    basis' nodes (``a + jL/n``, cell centres or interior nodes): a shift of
    up to one cell, with no error raised.
    """
    from scimba_jax.neural_operator.physic_no.grid_based import physic_informed_fno

    def field(x):
        return x[0:1] + 2.0 * x[1:2]

    monkeypatch.setattr(
        physic_informed_fno, "interior_rhs_callables", lambda m: [field]
    )
    operator = make(grid, basis, lifting=_identity_lifting)
    sampled = operator.encoder(None)
    nodes = operator.synthesis.nodes()
    expected = scimba.vmap(field)(nodes.reshape(-1, 2)).reshape(*nodes.shape[:-1], 1)
    assert scimba.xp.allclose(sampled, expected, atol=1e-12)

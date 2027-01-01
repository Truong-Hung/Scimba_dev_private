"""An operator whose domain is an input.

What has to hold:

* the boundary condition must come from the ARCHITECTURE -- ``u = phi w`` is
  zero wherever ``phi`` is, whatever the (untrained) network answers;
* the reconstruction must agree with ``solution``, since the example uses the
  first on stored predictions and the second on live ones;
* the geometry must actually reach the network: two different level sets must
  give two different answers, UNDER ``vmap``. ⚠ That last one is the test whose
  absence cost a day elsewhere today.
"""

import pytest

import scimba
from scimba_jax.domains.meshless_domains.domains_nd import HypercubeND
from scimba_jax.neural_operator.data_for_no.grid_data import GridData
from scimba_jax.neural_operator.discrete_no.grid_based.fno import FNO
from scimba_jax.neural_operator.discrete_no.grid_based.phifem_fno import PhiFEMFNO

SIDE = 17


@pytest.fixture
def operator():
    """A small phi-FEM-FNO on a 17x17 grid.

    Returns:
        The operator.
    """
    grid = GridData(2, HypercubeND([(0.0, 1.0)] * 2), (SIDE, SIDE))
    backbone = FNO(
        grid, 2, 1, scimba.random.key(0), n_modes=4, hidden_channels=8, n_blocks=2
    )
    return PhiFEMFNO(backbone, phi_channel=1)


def channels(radius=0.3, centre=(0.5, 0.5)):
    """Input channels ``(f, phi)`` for a disk of that radius.

    Args:
        radius: the disk's radius,
        centre: its centre.

    Returns:
        ``(SIDE, SIDE, 2)``.
    """
    axis = scimba.xp.linspace(0.0, 1.0, SIDE)
    x, y = scimba.xp.meshgrid(axis, axis, indexing="ij")
    phi = (x - centre[0]) ** 2 + (y - centre[1]) ** 2 - radius**2
    return scimba.xp.stack([scimba.xp.ones_like(phi), phi], axis=-1)


def test_the_boundary_condition_holds_without_training(operator):
    """``u = phi w`` is zero where ``phi`` is -- by construction, not by fitting.

    The network here is freshly initialised and answers nonsense; the boundary
    condition holds anyway, which is the entire point of predicting ``w``.
    """
    inputs = channels()
    solution = operator.solution(inputs)[..., 0]
    phi = inputs[..., 1]

    # Where phi is small, so is u -- bounded by |phi| * max|w|, not by luck.
    band = scimba.xp.abs(phi) < 1e-2
    largest_w = scimba.xp.abs(operator(inputs)).max()
    assert float(scimba.xp.abs(solution)[band].max()) <= 1e-2 * float(largest_w) + 1e-12
    # ... and the solution is not trivially zero everywhere.
    assert float(scimba.xp.abs(solution).max()) > 0.0


def test_reconstruct_agrees_with_solution(operator):
    """The two routes to ``u`` give the same thing.

    ``solution`` runs the network; ``reconstruct`` reuses a prediction. The
    example relies on both, so they must not drift apart.
    """
    inputs = channels()
    predicted = operator(inputs)
    assert scimba.xp.allclose(
        operator.reconstruct(predicted, inputs), operator.solution(inputs), atol=1e-12
    )


def test_predict_solution_gives_up_the_boundary_condition(operator):
    """The paper's second variant, pinned so the trade-off stays visible.

    ⚠ Asking the network for ``u`` directly means the boundary condition is no
    longer structural -- it has to be learned. This is not a bug to fix, it is
    the reason the first variant exists.
    """
    inputs = channels()
    direct = PhiFEMFNO(operator.backbone, phi_channel=1, predict_solution=True)

    band = scimba.xp.abs(inputs[..., 1]) < 1e-2
    on_boundary = scimba.xp.abs(direct.solution(inputs)[..., 0])[band].max()
    assert float(on_boundary) > 1e-6, "the direct variant should NOT vanish there"


def test_the_geometry_reaches_the_network_under_vmap(operator):
    """Two domains, two answers -- and the same under ``vmap`` as in a loop.

    ⚠ The test that was missing elsewhere today. A batch that merely runs proves
    nothing: if every member read the same geometry, the shapes would be right
    and everything downstream quietly wrong.
    """
    batch = scimba.xp.stack(
        [channels(0.20), channels(0.35), channels(0.28, (0.4, 0.6))]
    )

    batched = scimba.jit(scimba.vmap(operator.solution))(batch)
    assert batched.shape == (3, SIDE, SIDE, 1)

    spread = scimba.xp.std(batched, axis=0)
    assert float(spread.max()) > 1e-6, "degenerate batch: the geometry is ignored"
    for index in range(3):
        assert scimba.xp.allclose(
            batched[index], operator.solution(batch[index]), atol=1e-10
        )


def test_the_wrapper_shares_the_backbone_weights(operator):
    """No copy: training through the wrapper trains the network it holds."""
    assert operator.ndof() == operator.backbone.ndof()

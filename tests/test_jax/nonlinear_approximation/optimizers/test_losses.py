"""Loss terms (ScimbaLoss, weighted, MSE, MAE) and their ProjectorLosses dict."""

import os
import shutil

import pytest

import scimba
from scimba_jax.nonlinear_approximation.optimizers.losses import (
    ProjectorLosses,
    ScimbaLoss,
    ScimbaMAE,
    ScimbaMSE,
    ScimbaWeightedLoss,
    g_id,
)

xp = scimba.xp
N = 11
_k = scimba.random.split(scimba.random.key(0), 2)
LEFT, RIGHT = (scimba.random.normal(k, (N, 1)) for k in _k)
WEIGHTS = {"interior": [2.0], "boundary": [2.0, 3.0]}
# Unweighted per-component losses, imbalanced so that reweighting has work to do.
CUR = {"interior": xp.array([1.0]), "boundary": xp.array([4.0, 0.01])}


def msum(a, b):
    return a + b


def mg(a):
    return 2 * a


def _losses():
    """Labels inserted unsorted: JAX flattens dicts in sorted-key order."""
    return ProjectorLosses(
        {
            "interior": (ScimbaMSE(2.0),),
            "boundary": (ScimbaMAE(2.0), ScimbaMAE(3.0)),
        }
    )


def _all_weights(losses):
    return xp.concatenate([losses.get_weights(k) for k in sorted(losses.losses)])


def test_loss_terms_against_their_formula():
    assert xp.all(g_id(LEFT) == LEFT)
    assert ScimbaLoss(msum).g is g_id
    for loss, ref in (
        (ScimbaLoss(msum, mg), 2 * xp.mean(LEFT + RIGHT)),
        (ScimbaWeightedLoss(msum, 2.0), 2 * xp.mean(LEFT + RIGHT)),
        (ScimbaMSE(2.0), 2 * xp.mean((LEFT - RIGHT) ** 2)),
        (ScimbaMAE(2.0), 2 * xp.mean(xp.abs(LEFT - RIGHT))),
    ):
        assert xp.allclose(loss(LEFT, RIGHT), ref)
        restored = type(loss).tree_unflatten(*loss.tree_flatten()[::-1])
        assert restored.f is loss.f
    assert ScimbaMSE().weight == 1.0 and ScimbaMAE().weight == 1.0


def test_projector_losses_values_history_and_weights():
    losses = _losses()
    pairs = {
        "interior": ((LEFT,), (RIGHT,)),
        "boundary": ((LEFT, RIGHT), (RIGHT, 2 * LEFT)),
    }
    for key, terms in losses.losses.items():
        assert losses.losses_history[key].shape == (0, len(terms))
        assert xp.all(losses.get_weights(key) == xp.array(WEIGHTS[key]))
    value = losses(pairs)
    total = 0.0
    for key, terms in losses.losses.items():
        raw = xp.array([t(lhs, rhs) for t, lhs, rhs in zip(terms, *pairs[key])])
        assert xp.allclose(value[key], raw / losses.get_weights(key))
        total += raw.sum()
    assert xp.allclose(value["total"], total)
    assert all(bool(xp.all(v == xp.inf)) for v in losses.get_infinity_losses().values())
    history = losses.set_initial_losses_history(3)
    assert history.losses is losses.losses and history.losses_history[
        "boundary"
    ].shape == (3, 2)
    for i in (2, -1):
        history = history.update_losses_history(i, value)
        assert all(
            bool(xp.all(value[k] == history.losses_history[k][i])) for k in value
        )
    # set_weights follows JAX's sorted-key order, keeps f and leaves the original
    new = losses.set_weights(
        {"interior": xp.array([7.0]), "boundary": xp.array([8.0, 9.0])}
    )
    assert xp.all(new.get_weights("interior") == 7.0)
    assert xp.all(new.get_weights("boundary") == xp.array([8.0, 9.0]))
    assert xp.all(losses.get_weights("interior") == 2.0)
    assert new.losses["interior"][0].f is losses.losses["interior"][0].f
    assert xp.allclose(
        new.losses["interior"][0](xp.zeros((N, 1)), xp.ones((N, 1))), 7.0
    )


def test_reweight_formula_balance_and_jit():
    """``w <- w (mean(w l) / (w l + eps))^alpha``, renormalised to mean one."""
    losses, alpha, eps = _losses(), 0.05, 1e-8
    w = _all_weights(losses)
    lo = xp.concatenate([CUR[k] for k in sorted(CUR)])
    expected = w * (xp.mean(w * lo) / (w * lo + eps)) ** alpha
    new = losses.reweight(CUR, alpha=alpha, eps=eps)
    assert xp.allclose(_all_weights(new), expected / xp.mean(expected))
    jitted = scimba.jit(lambda lo, cur: lo.reweight(cur, alpha=alpha, eps=eps))(
        losses, CUR
    )
    assert xp.allclose(_all_weights(jitted), _all_weights(new))

    def spread(a):
        weighted = _all_weights(losses.reweight(CUR, alpha=a)) * lo
        return xp.max(weighted) / xp.min(weighted)

    assert spread(0.5) < spread(0.05) < spread(0.0)
    # alpha = 0 only renormalises: a fixed point once the mean is one
    once = losses.reweight(CUR, alpha=0.0)
    assert xp.allclose(_all_weights(once.reweight(CUR, alpha=0.0)), _all_weights(once))


@pytest.mark.parametrize("n_epochs", [0, 2])
def test_save_and_load_round_trip(n_epochs, tmp_path):
    postfix = "postfix_" + os.environ.get("PYTEST_XDIST_WORKER", "master")
    losses = _losses()
    if n_epochs:
        losses = losses.set_initial_losses_history(n_epochs)
    where = dict(
        postfix=postfix, path=str(tmp_path) + "/", folder_name="test/", verbose=True
    )
    losses.save(__file__, **where)
    location = tmp_path / "test" / f"test_losses_{postfix}"
    assert location.exists()
    success, metadata = losses._load_metadata(str(location), True)
    assert success and metadata["n_epochs"] == n_epochs
    epochs, loaded = _losses().load(__file__, **where)
    assert epochs == n_epochs and set(loaded.losses) == set(losses.losses)
    for a, b in zip(losses.losses_history.values(), loaded.losses_history.values()):
        assert xp.all(a == b)
    shutil.rmtree(location)

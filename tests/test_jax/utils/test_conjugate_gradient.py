"""Matrix-free conjugate gradient, with and without a preconditioner."""

import pytest

import scimba
from scimba_jax.utils.conjugate_gradient import conjugate_gradient


@pytest.mark.parametrize("precond", [True, False])
def test_cg_solves_a_small_spd_system(precond):
    key_a, key_x = scimba.random.split(scimba.random.key(0))
    A = scimba.random.uniform(key_a, shape=(2, 2))
    A = A @ A.T + 0.1 * scimba.xp.eye(2)
    x_ref = scimba.random.uniform(key_x, shape=(2,))
    b = A @ x_ref
    inv_a = scimba.xp.linalg.inv(A)
    x, it = conjugate_gradient(
        lambda v: A @ v, b, 1e-10, 10, (lambda v: inv_a @ v) if precond else None
    )
    assert it <= 2
    assert scimba.xp.allclose(x, x_ref, atol=1e-8)

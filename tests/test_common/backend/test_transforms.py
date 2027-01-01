"""Transformations written once with scimba, run on JAX and torch."""

import numpy as np
import pytest
import torch

import scimba

rng = np.random.default_rng(1)
X = rng.standard_normal(4)
Y = rng.standard_normal(3)
PTS = rng.standard_normal((5, 2))
MAT = rng.standard_normal((3, 4))
PARAMS = {
    "w1": rng.standard_normal((6, 2)),
    "b1": rng.standard_normal(6),
    "w2": rng.standard_normal((1, 6)),
}


# ------------------------------------------------------------------ functions
def f(x):
    return scimba.xp.sum(scimba.xp.sin(x) * x**2)


def f_aux(x):
    return f(x), {"norm": scimba.xp.linalg.norm(x)}


def g(x, y):
    return scimba.xp.concatenate(
        [scimba.xp.tanh(x[:3] * y), scimba.xp.atleast_1d(scimba.xp.dot(x, x))]
    )


def mlp(params, p):
    h = scimba.xp.tanh(params["w1"] @ p + params["b1"])
    return (params["w2"] @ h)[0]


def loss(params, pts):
    return scimba.xp.mean(scimba.vmap(mlp, in_axes=(None, 0))(params, pts) ** 2)


# ---------------------------------------------------------------------- tests
def test_grad_and_value_and_grad(both):
    both(lambda x: scimba.grad(f)(x), X)
    both(lambda x: scimba.value_and_grad(f)(x), X)
    both(lambda x: scimba.grad(f_aux, has_aux=True)(x), X)
    both(lambda x: scimba.value_and_grad(f_aux, has_aux=True)(x), X)
    both(
        lambda x, y: scimba.grad(lambda a, b: scimba.xp.sum(g(a, b)), argnums=(0, 1))(
            x, y
        ),
        X,
        Y,
    )


def test_grad_wrt_a_dict_of_parameters_keeps_the_structure(both):
    out = both(lambda p, x: scimba.grad(loss)(p, x), PARAMS, PTS)
    assert set(out) == set(PARAMS)


def test_jacobians_and_hessian(both):
    both(lambda x, y: scimba.jacrev(g)(x, y), X, Y)
    both(lambda x, y: scimba.jacfwd(g)(x, y), X, Y)
    both(lambda x, y: scimba.jacobian(g, argnums=(0, 1))(x, y), X, Y)
    both(lambda x, y: scimba.jacrev(g, argnums=1)(x, y), X, Y)
    both(lambda x: scimba.hessian(f)(x), X)
    both(lambda p, x: scimba.jacrev(mlp)(p, x), PARAMS, PTS[0])


def test_vmap_axes_and_keywords(both):
    def h(a, b, scale=1.0):
        return scale * a * scimba.xp.sum(b)

    both(lambda a, b: scimba.vmap(h, in_axes=(0, None))(a, b), MAT, Y)
    both(lambda a, b: scimba.vmap(h, in_axes=[0, None], out_axes=1)(a, b), MAT, Y)
    both(lambda a, b: scimba.vmap(h, in_axes=(1, None))(a, b), MAT, Y)
    # keyword arguments are mapped over axis 0, as in JAX
    both(lambda a, b, s: scimba.vmap(h, in_axes=(0, None))(a, b, scale=s), MAT, Y, Y)
    both(lambda a: scimba.vmap(scimba.vmap(lambda u: u * u))(a), MAT)
    both(
        lambda p, x: scimba.vmap(
            mlp, in_axes=({"w1": None, "b1": None, "w2": None}, 0)
        )(p, x),
        PARAMS,
        PTS,
    )


def test_pinn_laplacian_and_its_parameter_gradient(both):
    def laplacian(params, pts):
        hess = scimba.vmap(scimba.hessian(lambda p: mlp(params, p)))(pts)
        return scimba.xp.trace(hess, axis1=1, axis2=2)

    both(laplacian, PARAMS, PTS)
    both(
        lambda p, x: scimba.grad(lambda q: scimba.xp.sum(laplacian(q, x) ** 2))(p),
        PARAMS,
        PTS,
    )


def test_per_point_parameter_jacobian(both):
    # the ENG idiom: jacrev with respect to the parameters, per point, vmapped
    both(
        lambda p, x: scimba.vmap(scimba.jacrev(mlp), in_axes=(None, 0))(p, x),
        PARAMS,
        PTS,
    )


def test_jvp_vjp_linearize_transpose(both):
    both(lambda x, t: scimba.jvp(f, (x,), (t,)), X, X[::-1].copy())
    both(lambda x, t: scimba.jvp(f_aux, [x], [t], has_aux=True), X, X[::-1].copy())

    def pullback(x, y, ct):
        out, fn = scimba.vjp(g, x, y)
        return out, fn(ct)

    both(pullback, X, Y, rng.standard_normal(4))

    def linearized(x, t):
        out, fn = scimba.linearize(f, x)
        return out, fn(t)

    both(linearized, X, X[::-1].copy())

    def transposed(m, ct):
        t = scimba.linear_transpose(lambda v: m @ v, scimba.xp.zeros(4))
        return t(ct)

    both(transposed, MAT, Y)


def test_stop_gradient_and_checkpoint(both):
    both(
        lambda x: scimba.grad(lambda a: scimba.xp.sum(a * scimba.stop_gradient(a)))(x),
        X,
    )
    both(lambda x: scimba.grad(scimba.checkpoint(f))(x), X)


def test_functional_update_under_vmap_and_grad(both):
    idx = np.array([0, 2, 0])

    def upd(x):
        return scimba.xp.sum(scimba.at(x)[idx].add(x[:3] ** 2) ** 2)

    both(lambda m: scimba.vmap(upd)(m), MAT)
    both(lambda m: scimba.vmap(scimba.grad(upd))(m), MAT)
    both(
        lambda x: scimba.grad(
            lambda a: scimba.xp.sum(scimba.at(a)[1:3].set(a[:2] * 3.0) ** 3)
        )(x),
        X,
    )
    # mode="drop": out-of-bounds updates (after the wrap of negative indices)
    # are dropped, as JAX does; torch raised on them
    out = np.array([0, 9, -1, 4])

    def drop(x):
        y = scimba.at(x)[out].set(x[:4] * 2.0, mode="drop")
        return scimba.at(y)[out].add(x[:4], mode="drop")

    both(lambda m: scimba.vmap(drop)(m), MAT)
    both(
        lambda m: scimba.vmap(scimba.grad(lambda r: scimba.xp.sum(drop(r) ** 2)))(m),
        MAT,
    )


def test_torch_refuses_the_global_random_generator_under_vmap():
    scimba.set_backend("torch")
    try:
        with pytest.raises(RuntimeError):
            scimba.vmap(lambda a: a + torch.rand(()))(torch.ones(3))
    finally:
        scimba.set_backend("jax")


@pytest.mark.parametrize(
    "index",
    [
        lambda x, i: x[i],
        lambda x, i: x[:, i],
        lambda x, i: x[..., i],
        lambda x, i: x[i, :, 2],
        lambda x, i: x[i, 1, i],
        lambda x, i: x[i, :, i],
        lambda x, i: x[None, i],
        lambda x, i: x[1:, i],
    ],
)
def test_index_by_an_integer_the_derivative_has_touched(both, index):
    """A cell index captured by a vjp in a vmap still indexes (torch: no .item())."""
    x = np.arange(60.0).reshape(3, 4, 5)
    cells = np.array([2, 0, 1])

    def case(x, cells):
        def one(i):
            def rows(u):
                touched = i + (0 * u).astype(i.dtype)  # wrapped by the derivative
                return index(x * u, touched)

            return scimba.vjp(rows, scimba.xp.ones(()))[0]

        return scimba.vmap(one)(cells)

    both(case, x, cells)


def test_solve_a_batch_against_one_vector_under_vmap(both):
    """jnp.linalg.solve(A (Q, n, n), b (n,)) inside a vmap: b broadcast."""
    rng = np.random.default_rng(1)
    a = rng.standard_normal((4, 3, 2, 2)) + 3 * np.eye(2)
    b = rng.standard_normal((4, 2))
    both(lambda a, b: scimba.vmap(scimba.xp.linalg.solve)(a, b), a, b)


def test_vmap_over_an_empty_batch(both):
    """JAX maps an empty batch to empty outputs of the right shape."""
    out = both(
        lambda x: scimba.vmap(lambda p: scimba.xp.linalg.norm(p - 1.0)[None])(x),
        np.zeros((0, 2)),
    )
    assert out.shape == (0, 1)


def test_forward_derivative_of_a_small_solve_under_two_vmaps(both):
    """torch's forward rule for linalg.solve is wrong under two nested vmaps
    (errors ~1e2 on a 2x2); scimba solves 2x2 / 3x3 by cofactors."""
    c = np.array([[1.0, 2.0], [0.5, 3.0]])
    p = np.array(
        [[[0.3, 0.7], [1.1, 0.4], [0.6, 0.9]], [[0.2, 0.5], [0.8, 0.8], [1.3, 0.1]]]
    )
    j = np.array([[2.0, 0.3], [0.1, 1.5]])

    def case(c, p):
        def h(q, ci):
            return scimba.xp.linalg.solve(j * ci[1] + scimba.xp.diag(q), q * ci)

        return scimba.vmap(
            lambda ci, ps: scimba.vmap(
                lambda pi: scimba.jacfwd(lambda q: h(q, ci))(pi)
            )(ps)
        )(c, p)

    out = both(case, c, p)
    ref = np.stack(
        [
            np.stack(
                [
                    np.asarray(case(c[i : i + 1], p[i : i + 1, k : k + 1]))[0, 0]
                    for k in range(3)
                ]
            )
            for i in range(2)
        ]
    )
    np.testing.assert_allclose(out, ref, rtol=1e-12)


def test_vmap_out_axes_none_under_an_outer_vmap(both):
    """torch refuses out_dims=None for an output batched by an outer vmap."""

    def inner(x):
        return scimba.vmap(
            lambda e: (x * 2.0, e * scimba.xp.sum(x)), out_axes=(None, 0)
        )(scimba.xp.eye(2))

    both(lambda m: scimba.vmap(inner)(m), np.arange(6.0).reshape(3, 2))


def test_at_add_with_integer_indices_under_vmap(both):
    """The index_put route of at().add, batched values and batched indices."""
    idx = np.array([0, 1, 1, 3])
    both(
        lambda v: scimba.vmap(lambda r: scimba.at(scimba.xp.zeros(4))[idx].add(r))(v),
        np.arange(8.0).reshape(2, 4),
    )
    both(
        lambda i: scimba.vmap(lambda k: scimba.at(scimba.xp.zeros(4))[k].add(1.0))(i),
        np.array([[0, 0], [3, 1]]),
    )


def test_eval_shape_computes_on_a_shape_dtype_struct():
    """A function that computes on its argument gives its output's shape.

    The torch version used to call the function on the struct itself: any
    arithmetic raised, which a field model caught and read as "scalar".
    """
    out = {}
    try:
        for name in ("jax", "torch"):
            scimba.set_backend(name)
            normal = scimba.xp.asarray([0.6, 0.8])
            struct = scimba.eval_shape(
                lambda x: x - scimba.xp.dot(x, normal) * normal,
                scimba.ShapeDtypeStruct((2,), float),
            )
            out[name] = tuple(struct.shape)
    finally:
        scimba.set_backend("jax")
    assert out == {"jax": (2,), "torch": (2,)}

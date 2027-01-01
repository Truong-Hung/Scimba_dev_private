"""Per-point Jacobian of the PINN Laplacian residual w.r.t. the parameters.

Same network (3 -> 20 x 3 -> 1, tanh), same weights, same 2000 points, three
ways, median of 10 repetitions after warm-up (CPU, float64):

1. old scimba_torch style: per point, jacrev w.r.t. a dict of parameters
   (functional form), plus one evaluation to read the output shape;
2. scimba style in plain torch.func: per point, vjp w.r.t. the parameters, then
   vmap over the cotangent basis (value included), leaves flattened;
3. scimba style through the scimba layer (scimba.vmap / vjp / hessian, torch).

Run: python bench_jacobians.py
"""

import statistics
import time

import torch
import torch.func as tf

import scimba

scimba.set_backend("torch")
torch.manual_seed(0)
torch.set_default_dtype(torch.float64)
N, SIZES = 2000, [3, 20, 20, 20, 1]
params = {}
for i, (a, b) in enumerate(zip(SIZES[:-1], SIZES[1:], strict=True)):
    params[f"w{i}"] = torch.randn(b, a) / a**0.5
    params[f"b{i}"] = torch.zeros(b)
X = torch.rand(N, 2)
MU = 1.0 + torch.rand(N, 1)


def u(p, x, mu):
    h = torch.cat([x, mu])
    for i in range(len(SIZES) - 1):
        h = p[f"w{i}"] @ h + p[f"b{i}"]
        if i < len(SIZES) - 2:
            h = torch.tanh(h)
    return h[0]


def residual(p, x, mu):
    hess = tf.jacrev(tf.jacrev(lambda y: u(p, y, mu)))(x)
    return (-(hess[0, 0] + hess[1, 1]) - 1.0).reshape(1)


def old_style():
    def per_point(x, mu):
        jac = tf.jacrev(residual, 0)(params, x, mu)
        shape = residual(params, x, mu).shape  # the extra evaluation of _mjactheta
        return torch.cat([j.reshape(shape + (-1,)) for j in jac.values()], dim=-1)

    return tf.vmap(per_point)(X, MU)


def scimba_style():
    def per_point(x, mu):
        value, pullback = tf.vjp(lambda p: residual(p, x, mu), params)
        basis = torch.eye(1).reshape(1, *value.shape)
        rows = tf.vmap(lambda ct: pullback(ct)[0])(basis)
        leaves = torch.utils._pytree.tree_leaves(rows)
        return value, torch.cat([leaf.reshape(1, -1) for leaf in leaves], dim=1)

    return tf.vmap(per_point)(X, MU)


def residual_layer(p, x, mu):
    hess = scimba.hessian(lambda y: u(p, y, mu))(x)
    return (-(hess[0, 0] + hess[1, 1]) - 1.0).reshape(1)


def scimba_layer():
    def per_point(x, mu):
        value, pullback = scimba.vjp(lambda p: residual_layer(p, x, mu), params)
        basis = scimba.xp.eye(1).reshape(1, *value.shape)
        rows = scimba.vmap(lambda ct: pullback(ct)[0])(basis)
        leaves = scimba.tree_leaves(rows)
        return value, scimba.xp.concatenate([leaf.reshape(1, -1) for leaf in leaves], axis=1)

    return scimba.vmap(per_point)(X, MU)


def timed(fn, reps=10):
    fn()
    fn()
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return 1e3 * statistics.median(times)


# same Jacobians up to the column order (scimba sorts the dict keys, as JAX)
ref = torch.sort(old_style(), dim=-1).values
for fn in (scimba_style, scimba_layer):
    assert torch.allclose(torch.sort(fn()[1], dim=-1).values, ref)
for name, fn in [
    ("1. old scimba_torch style", old_style),
    ("2. scimba style, torch.func", scimba_style),
    ("3. scimba style, scimba layer", scimba_layer),
]:
    print(f"{name:32s} {timed(fn):8.1f} ms")

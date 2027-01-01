"""ParamFunction family against closed forms.

One analytic function ``g(t, x, mu) = (sin t + x0 mu) * 1 + arange`` is wrapped
in each class (generic shape, vector, matrix, field, scalar); every operator is
checked once per class on a small batch of points.
"""

import pytest

import scimba
from scimba_jax.nonlinear_approximation.model_class.funcparam import ParamFunction
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamFieldFunction,
    ParamMatrixFunction,
    ParamScalarFunction,
    ParamVecFunction,
)

xp = scimba.xp
N = 5
T = {"t": 1, "x": 0, "v": 0, "mu": 0}
X = {"t": 0, "x": 2, "v": 0, "mu": 0}
X_MU = {"t": 0, "x": 2, "v": 0, "mu": 1}
T_X_MU = {"t": 1, "x": 2, "v": 0, "mu": 1}
T_X_V_MU = {"t": 1, "x": 2, "v": 2, "mu": 1}

# kind -> (output shape, constructor(dims, fn, f_type))
KINDS = {
    "base": ((2, 3), lambda d, f, ft: ParamFunction(d, f, ft)),
    "vec": ((3,), lambda d, f, ft: ParamVecFunction(3, d, f, ft)),
    "matrix": ((2, 2), lambda d, f, ft: ParamMatrixFunction(d, f, ft)),
    "field": ((2,), lambda d, f, ft: ParamFieldFunction(d, f, ft, "x")),
    "scalar": ((1,), lambda d, f, ft: ParamScalarFunction(d, f, ft)),
}


def _pts(n_x=2, n_v=0, seed=0):
    """Batch ``(t, x, [v,] mu)`` of N uniform points in [-2, 2]."""
    keys = scimba.random.split(scimba.random.key(seed), 4)
    sizes = [1, n_x] + ([n_v] if n_v else []) + [1]
    return tuple(
        scimba.random.uniform(k, (N, s), minval=-2.0, maxval=2.0)
        for k, s in zip(keys, sizes)
    )


def _ev(pf, *args, model=None):
    return pf.vmap_on_physical_variables()(model, *args)


def _g(shape):
    """``g(t, x, mu)`` and its t / tt / x0 / x-Jacobian derivatives."""
    off = xp.arange(float(xp.prod(xp.array(shape)))).reshape(shape)
    one = xp.ones(shape)
    return {
        "f": lambda t, x, mu: one * (xp.sin(t[0]) + x[0] * mu[0]) + off,
        "t": lambda t, x, mu: one * xp.cos(t[0]),
        "tt": lambda t, x, mu: -one * xp.sin(t[0]),
        "x0": lambda t, x, mu: one * mu[0],
        "jac_x": lambda t, x, mu: xp.stack((one * mu[0], 0.0 * one), axis=-1),
        "t0": lambda x, mu: one * x[0] * mu[0] + off,
    }


def _ref(fn, *args):
    return scimba.vmap(fn)(*args)


def _make(kind, fn=None, dims=T_X_MU, f_type="t_x_mu"):
    shape, cls = KINDS[kind]
    fn = fn or _g(shape)["f"]
    return cls(dims, lambda _m, *a: fn(*a), f_type)


def test_construction_signatures_and_errors():
    for kind, (shape, cls) in KINDS.items():
        if kind == "field":
            continue
        for dims, ft, argnums in (
            (X_MU, "x_mu", {"x": 1, "mu": 2}),
            (X, "x", {"x": 1}),
            (T, "t", {"t": 1}),
        ):
            pf = cls(dims, lambda m, *a: m(*a), ft)
            assert (pf.dims, pf.f_type, pf.argnums) == (dims, ft, argnums)
    assert ParamScalarFunction(X, lambda m, x: x, "x").size == 1
    with pytest.raises(ValueError):
        ParamFunction(X_MU, lambda m, *a: a, f_type="t_x_mu")
    with pytest.raises(ValueError):
        ParamFieldFunction({"t": 0, "x": 2, "mu": 1}, lambda m, *a: a, "x_mu", "v")
    xv = {"t": 0, "x": 2, "v": 1, "mu": 1}
    for main, size in (("x", 2), ("v", 1)):
        f = ParamFieldFunction(xv, lambda m, *a: a, "x_v_mu", main)
        assert (f.main_var, f.size, f.argnums) == (
            main,
            size,
            {"x": 1, "v": 2, "mu": 3},
        )
    f = ParamFieldFunction(T, lambda m, *a: a, "t", "t")
    assert (f.size, f.argnums) == (1, {"t": 1})
    # _like converts a generic ParamFunction, the private factories a vector one
    base = ParamFunction(xv, lambda m, *a: a, "x_v_mu")
    for like in (
        ParamScalarFunction(xv, base.fn, base.f_type)._like(base),
        ParamFieldFunction(xv, base.fn, base.f_type, "x")._like(base),
        ParamMatrixFunction(xv, base.fn, base.f_type)._like(base),
    ):
        assert (like.dims, like.f_type, like.argnums) == (xv, "x_v_mu", base.argnums)
    vec2 = ParamVecFunction(2, xv, base.fn, "x_v_mu")
    field = ParamFieldFunction._ParamFieldFunction__from_paramvec_function(vec2, "x")
    assert (field.main_var, field.size) == ("x", 2)
    with pytest.raises(ValueError):
        ParamFieldFunction._ParamFieldFunction__from_paramvec_function(vec2, "v")
    vec1 = ParamVecFunction(1, xv, base.fn, "x_v_mu")
    scal = ParamScalarFunction._ParamScalarFunction__from_paramvec_function(vec1)
    assert isinstance(scal, ParamScalarFunction) and scal.size == 1
    with pytest.raises(ValueError, match="size must be 1"):
        ParamScalarFunction._ParamScalarFunction__from_paramvec_function(vec2)


def test_call_with_and_without_model():
    w = xp.arange(6.0).reshape(2, 3)
    pf = ParamFunction(X_MU, lambda m, x, mu: m(xp.concatenate([x, mu])), "x_mu")
    x, mu = _pts()[1:]
    model = lambda z: (w @ z).reshape(2, 1)  # noqa: E731
    assert pf(model, x[0], mu[0]).shape == (2, 1)
    ref = xp.einsum("ij,nj->ni", w, xp.concatenate([x, mu], -1))[..., None]
    assert xp.allclose(_ev(pf, x, mu, model=model), ref)
    # a function without model argument is called on the variables only
    nomodel = ParamFunction(X_MU, lambda x, mu: x + mu, "x_mu")
    assert xp.allclose(nomodel(x, mu), x + mu)
    with pytest.raises(TypeError):
        nomodel(model, x, mu)


def test_get_args_extended_function():
    var = ParamFunction(X_MU, lambda m, *a: m(*a), "x_mu")

    def same(*args):
        return args[0]

    def same_kw(*args, **kwargs):
        return args[0]

    assert var.get_args_extended_function(same) is same
    assert var.get_args_extended_function(same_kw) is same_kw
    for bad in (lambda *args, test: 0, lambda test, *args: 0, lambda test: test):
        with pytest.raises(ValueError):
            var.get_args_extended_function(bad)
    x, mu = xp.ones((1, 2)), 2 * xp.ones((1, 1))
    assert xp.all(var.get_args_extended_function(lambda mu: mu)(x, mu) == mu)
    var_x = ParamFunction(X, lambda m, *a: m(*a), "x")
    with pytest.raises(ValueError):
        var_x.get_args_extended_function(lambda mu: mu)
    assert var_x.get_args_extended_function(lambda: None)(x) is None


@pytest.mark.parametrize("kind", ["base", "vec", "field", "scalar"])
def test_with_normals_inserts_n_and_keeps_the_value(kind):
    var = _make(kind)
    t, x, mu = _pts()
    n = -x
    with pytest.raises((TypeError, RuntimeError)):
        var(None, t[0], x[0], n[0], mu[0])
    varn = var.with_normals()
    assert isinstance(varn, type(var))
    assert varn.f_type == "t_x_n_mu" and varn.dims == T_X_MU | {"n": 2}
    assert xp.allclose(_ev(varn, t, x, n, mu), _ev(var, t, x, mu))
    no_x = ParamFunction(T, lambda m, t: t, "t").with_normals()
    assert (no_x.f_type, no_x.dims) == ("t", T)


def test_pre_and_post_processing_and_compose():
    _, x, mu = _pts()
    model = lambda z: 2.0 * z  # noqa: E731
    flat = ParamFunction(X_MU, lambda m, *a: m(xp.concatenate(a, -1)), "x_mu")
    post = flat.compose_post_processing_with(lambda r, x, mu: r.reshape(3, 1) + mu)
    ref = 2.0 * xp.concatenate([x, mu], -1)[..., None] + mu[:, None]
    assert xp.allclose(_ev(post, x, mu, model=model), ref)
    raw = ParamFunction(X_MU, lambda m, *a: m(*a), "x_mu")
    pre = raw.compose_with_pre_processing(lambda *a: (xp.concatenate(a, -1),))
    assert xp.allclose(_ev(pre, x, mu, model=model), _ev(flat, x, mu, model=model))
    pre2 = raw.compose_with_pre_processing(lambda *a: xp.concatenate(a, -1))
    assert xp.allclose(_ev(pre2, x, mu, model=model), _ev(flat, x, mu, model=model))
    # compose with a ParamFunction, in both orders, and with plain callables
    sq = ParamFunction(X_MU, lambda m, *a: m(xp.concatenate(a, -1)) ** 2, "x_mu")
    sq_flat = _ev(sq.compose(flat), x, mu, model=model)
    assert xp.allclose(sq_flat, _ev(flat.compose(sq, inverse=True), x, mu, model=model))
    shifted = raw.compose(lambda *a: xp.concatenate([v + 1 for v in a], -1))
    assert xp.allclose(
        _ev(shifted, x, mu, model=model), 2.0 * (xp.concatenate([x, mu], -1) + 1)
    )
    plus = flat.compose(lambda r: r + 1, inverse=True)
    assert xp.allclose(_ev(plus, x, mu, model=model), _ev(flat, x, mu, model=model) + 1)
    with pytest.raises(TypeError):
        flat.compose(1)


@pytest.mark.parametrize("kind", list(KINDS))
def test_arithmetic(kind):
    shape, _ = KINDS[kind]
    var = _make(kind)
    other = _make(kind, lambda t, x, mu: xp.ones(shape) * (2.0 + x[1] ** 2))
    t, x, mu = args = _pts()
    a, b = _ev(var, *args), _ev(other, *args)
    two = lambda *args: 2.0 * xp.ones(shape)  # noqa: E731
    cases = [
        (-var, -a),
        (var + other, a + b),
        (var + two, a + 2),
        (var + 1, a + 1),
        (1 + var, a + 1),
        (var - other, a - b),
        (var - two, a - 2),
        (var - 1, a - 1),
        (1 - var, 1 - a),
        (var * other, a * b),
        (var * two, 2 * a),
        (var * 2.0, 2 * a),
        (2.0 * var, 2 * a),
        (var / other, a / b),
        (var / two, a / 2),
        (var / 2.0, a / 2),
        (2.0 / other, 2 / b),
    ]
    for res, ref in cases:
        assert res.dims == var.dims and res.argnums == var.argnums
        assert xp.allclose(_ev(res, *args), ref)
    for op in (
        lambda: var + "a",
        lambda: var - "a",
        lambda: var * "a",
        lambda: var / "a",
    ):
        with pytest.raises(TypeError):
            op()


def test_add_broadcast_and_incompatible_dims():
    col = ParamFunction(X_MU, lambda m, x, mu: xp.ones((3, 1)) * x[0], "x_mu")
    row = ParamFunction(X_MU, lambda m, x, mu: xp.arange(3.0)[None] * mu[0], "x_mu")
    _, x, mu = _pts()
    ref = x[:, 0, None, None] + xp.arange(3.0)[None, None] * mu[:, 0, None, None]
    assert xp.allclose(_ev(col + row, x, mu), ref)
    other_dims = ParamFunction({"x": 1, "mu": 2}, lambda m, x, mu: x, "x_mu")
    with pytest.raises(ValueError):
        col + other_dims


@pytest.mark.parametrize("kind", list(KINDS))
def test_time_derivatives_and_set_t_0(kind):
    shape, cls = KINDS[kind]
    g = _g(shape)
    no_t = (
        cls(X, lambda m, x: x, "x")
        if kind != "field"
        else _make(kind, dims=X, f_type="x", fn=lambda x: x)
    )
    for op in (no_t.d_t, no_t.d_tt, lambda: no_t.set_t_0(0.0)):
        with pytest.raises(ValueError):
            op()
    var = _make(kind)
    args = _pts()
    assert xp.allclose(_ev(var.d_t(), *args), _ref(g["t"], *args))
    assert xp.allclose(_ev(var.d_tt(), *args), _ref(g["tt"], *args))
    # set_t_0 drops t whatever its position in the signature
    swapped = cls(T_X_MU, lambda _m, x, t, mu: g["f"](t, x, mu), "x_t_mu")
    for v in (var, swapped):
        v0 = v.set_t_0(0.0)
        assert v0.dims["t"] == 0 and v0.f_type == "x_mu"
        assert xp.allclose(_ev(v0, *args[1:]), _ref(g["t0"], *args[1:]))


@pytest.mark.parametrize("rev", [True, False])
def test_partial_derivatives_and_jacobians(rev):
    shape = (2, 1)
    g = _g(shape)
    var = _make("base", g["f"])
    args = _pts()
    d_t = var.partial_derivative_wrt_arg(var.argnums["t"], 0, rev)
    assert xp.allclose(_ev(d_t, *args), _ref(g["t"], *args))
    for d_x in (
        var.partial_derivative_wrt_arg(var.argnums["x"], 0, rev),
        var.partial_derivative("x", 0, rev),
    ):
        assert xp.allclose(_ev(d_x, *args), _ref(g["x0"], *args))
    for jac in (var.jacobian_wrt_arg(var.argnums["x"], rev), var.jacobian("x", rev)):
        assert xp.allclose(_ev(jac, *args), _ref(g["jac_x"], *args))
    no_x = ParamFunction(T, lambda m, t: t, "t")
    with pytest.raises(ValueError):
        no_x.partial_derivative("x", 0, rev)
    with pytest.raises(ValueError):
        no_x.jacobian("x", rev)
    vec = _make("vec")
    assert xp.allclose(
        _ev(vec.partial_derivative("x", 0), *args), _ref(_g((3,))["x0"], *args)
    )


def test_scalar_differential_operators():
    t, x, v, mu = args = _pts(n_v=2)

    def scal(fn):
        return ParamScalarFunction(T_X_V_MU, lambda _m, *a: fn(*a)[None], "t_x_v_mu")

    f = scal(
        lambda t, x, v, mu: xp.sin(x[0]) + x[1] ** 2 * mu[0] + t[0] * v[0] + v[1] ** 2
    )
    zero = xp.zeros(N)
    hess = xp.stack(
        [xp.stack([-xp.sin(x[:, 0]), zero], -1), xp.stack([zero, 2 * mu[:, 0]], -1)], -2
    )
    expected = {
        f.gradient("x"): xp.stack([xp.cos(x[:, 0]), 2 * x[:, 1] * mu[:, 0]], -1),
        f.gradient("mu"): x[:, 1:] ** 2,
        f.gradient("v"): xp.stack([t[:, 0], 2 * v[:, 1]], -1),
        f.partial_derivative("mu", 0): x[:, 1:] ** 2,
        f.partial_derivative("v", 0): t,
        f.partial_derivative("v", 1): 2 * v[:, 1:],
        f.hessian("x"): hess,
        f.laplacian("x"): (-xp.sin(x[:, 0]) + 2 * mu[:, 0])[:, None],
        f.laplacian("v"): 2 * xp.ones((N, 1)),
        f.d_tt(): xp.zeros((N, 1)),
        f**3: (_ev(f, *args)) ** 3,
    }
    for res, ref in expected.items():
        assert xp.allclose(_ev(res, *args), ref, atol=1e-5)
    with pytest.raises(ValueError, match="var invalid_var not a valid symbol"):
        f.gradient_wrt_arg("invalid_var")
    # anisotropic Laplacian -div(A grad f) with A = diag(1, 3)
    aniso = f.anisotropic_laplacian("x", lambda *args: xp.diag(xp.array([1.0, 3.0])))
    ref = xp.sin(x[:, 0]) - 6 * mu[:, 0]
    assert xp.allclose(xp.ravel(_ev(aniso, *args)), ref, atol=1e-5)


def test_scalar_advection_min_max_and_compose():
    t, x, mu = args = _pts()
    sq = ParamScalarFunction(
        T_X_MU, lambda _m, t, x, mu: (x[0] ** 2 + x[1] ** 2)[None], "t_x_mu"
    )
    rot = ParamFieldFunction(
        T_X_MU, lambda _m, t, x, mu: xp.array([x[1], -x[0]]), "t_x_mu", "x"
    )
    assert isinstance(sq.advection("x", rot), ParamScalarFunction)
    assert xp.allclose(_ev(sq.advection("x", rot), *args), 0.0, atol=1e-5)
    ref = (2.5 * 2 * (x[:, 0] + x[:, 1]))[:, None]
    assert xp.allclose(_ev(sq.advection("x", 2.5), *args), ref, atol=1e-5)
    one_d = ParamScalarFunction(
        {"t": 0, "x": 1, "v": 0, "mu": 0}, lambda _m, x: x**2, "x"
    )
    assert xp.allclose(_ev(one_d.advection("x", 3.0), x[:, :1]), 6 * x[:, :1])
    a = ParamScalarFunction(T_X_MU, lambda _m, t, x, mu: t * x[:1], "t_x_mu")
    b = ParamScalarFunction(X, lambda _m, x: x[1:], "x")
    pt = (xp.array([2.0]), xp.array([1.0, 3.0]), xp.array([0.0]))
    low, high = a.minimum(b), a.maximum(b)
    assert isinstance(low, ParamScalarFunction) and isinstance(
        high, ParamScalarFunction
    )
    assert xp.allclose(low(None, *pt), 2.0) and xp.allclose(high(None, *pt), 3.0)
    assert xp.allclose(a.minimum(1.5)(None, *pt), 1.5)
    first = ParamScalarFunction(T_X_MU, lambda _m, x: x[:1], "t_x_mu")
    composed = first.compose(lambda t, x, mu: x**2)
    assert xp.allclose(_ev(composed, *args), x[:, :1] ** 2)


def test_vector_components_roll_and_cat():
    args = _pts()
    vec = _make("vec")
    a = _ev(vec, *args)
    comps = vec.components()
    assert len(comps) == 3 and all(isinstance(c, ParamScalarFunction) for c in comps)
    for i, c in enumerate(comps):
        assert c.dims == vec.dims and xp.all(_ev(c, *args) == a[:, i])
    assert xp.all(_ev(vec.component(1), *args) == a[:, 1])
    assert xp.allclose(_ev(vec.roll(1), *args), xp.roll(a, 1, axis=1))
    field = _make("field")
    rolled = field.roll(1)
    assert isinstance(rolled, ParamVecFunction)
    assert xp.allclose(_ev(rolled, *args), xp.roll(_ev(field, *args), 1, axis=1))
    cat = ParamVecFunction.cat((vec, _make("scalar")))
    assert (cat.size, cat.f_type, cat.dims) == (4, "t_x_mu", T_X_MU)
    ref = xp.concatenate([a, _ev(_make("scalar"), *args)], -1)
    assert xp.allclose(_ev(cat, *args), ref)
    s = ParamScalarFunction({"x": 2, "mu": 0}, lambda _m, x, mu: x[:1], "x_mu")
    assert ParamFieldFunction.cat((s, s)).dims == s.dims


@pytest.mark.parametrize("main_var", ["x", "v"])
def test_field_dot(main_var):
    dims = {"t": 0, "x": 2, "v": 1, "mu": 1}
    size = dims[main_var]
    field = ParamFieldFunction(
        dims,
        lambda _m, x, v, mu: x[0] * mu[0] + v[0] + xp.arange(size),
        "x_v_mu",
        main_var,
    )
    keys = scimba.random.split(scimba.random.key(1), 3)
    args = tuple(scimba.random.uniform(k, (N, s)) for k, s in zip(keys, (2, 1, 1)))
    a = _ev(field, *args)
    for other, ref in (
        (field, xp.sum(a * a, -1)),
        (lambda *_: 2 * xp.ones(size), 2 * xp.sum(a, -1)),
        (3.0, 3 * xp.sum(a, -1)),
    ):
        res = field.dot(other)
        assert isinstance(res, ParamScalarFunction) and res.size == 1
        assert xp.allclose(_ev(res, *args), ref[:, None])
    with pytest.raises(TypeError):
        field.dot("a")


def test_field_divergence_curl_and_matrix_divergence():
    x2, x3 = _pts()[1], _pts(n_x=3)[1]
    mu = xp.zeros((N, 1))

    def field(d, fn):
        return ParamFieldFunction(
            {"x": d, "mu": 1}, lambda _m, x, mu: fn(x), "x_mu", "x"
        )

    for d, x in ((2, x2), (3, x3)):
        div = field(d, lambda x: x).divergence("x")
        assert isinstance(div, ParamScalarFunction)
        assert xp.allclose(_ev(div, x, mu), float(d))
    curl2 = field(2, lambda x: xp.array([x[1], -x[0]])).curl("x")
    assert isinstance(curl2, ParamScalarFunction)
    assert xp.allclose(_ev(curl2, x2, mu), -2.0 * xp.ones((N, 1)))
    curl3 = field(3, lambda x: xp.array([0.0, x[2], -x[1]])).curl("x")
    assert isinstance(curl3, ParamFieldFunction)
    assert xp.allclose(_ev(curl3, x3, mu), xp.array([-2.0, 0.0, 0.0]))
    with pytest.raises(ValueError, match="Curl is not defined for 1D fields."):
        field(1, lambda x: x).curl("x")
    with pytest.raises(ValueError, match="more than 3 components"):
        field(4, lambda x: x).curl("x")

    def m(_model, x):
        x0, x1, x2 = x
        return xp.array([[x0 * x0, x0 * x1, x0 * x2], [x1 * x2, 3.0 * x0, x1 * x1]])

    div = ParamMatrixFunction({"x": 3, "mu": 0}, m, f_type="x").divergence("x")
    assert xp.allclose(div(None, xp.array([1.5, -2.0, 0.5])), xp.array([6.0, 0.0]))

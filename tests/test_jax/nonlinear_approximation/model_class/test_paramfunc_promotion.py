"""Signature promotion of ParamFunctions: ``_infer_common_f_type``,
``get_paramfunc_promoted``, ``_to_paramfunc``, the binary operators and ``cat``.

The user's variable order is kept; a new variable is inserted at its canonical
place (t, x, v, mu).
"""

import scimba
from scimba_jax.nonlinear_approximation.model_class.funcparam import (
    _infer_common_f_type,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamFieldFunction,
    ParamScalarFunction,
    ParamVecFunction,
)

xp = scimba.xp
X_MU = {"x": 1, "mu": 0}
T_X_MU = {"t": 1, "x": 1, "mu": 0}
X_T_MU = {"x": 1, "t": 1, "mu": 0}
V_MU = {"v": 1, "mu": 0}
x, t, v, mu = xp.array([2.0]), xp.array([1.0]), xp.array([3.0]), xp.zeros(0)


def _s(dims, fn, f_type):
    return ParamScalarFunction(dims, fn, f_type)


F_X = _s(X_MU, lambda m, x, mu: x, "x_mu")
F_T = _s(T_X_MU, lambda m, t, x, mu: t, "t_x_mu")
F_TX = _s(T_X_MU, lambda m, t, x, mu: t * x, "t_x_mu")
F_XT = _s(X_T_MU, lambda m, x, t, mu: x * t, "x_t_mu")
F_V = _s(V_MU, lambda m, v, mu: v, "v_mu")
TXM, XTVM = (t, x, mu), (x, t, v, mu)


def test_infer_common_f_type():
    for a, b, ref in (
        ("t_x_mu", "t_x_mu", "t_x_mu"),
        ("x_v_t_mu", "x_v_t_mu", "x_v_t_mu"),
        ("t_x_mu", "x_mu", "t_x_mu"),
        ("x_v_t_mu", "x_mu", "x_v_t_mu"),
        ("x_t_mu", "v_mu", "x_t_v_mu"),
        ("x_mu", "t_x_mu", "t_x_mu"),
        ("x_mu", "t_v_mu", "t_x_v_mu"),
        ("x_v_t_mu", "x_t_mu", "x_v_t_mu"),
    ):
        assert _infer_common_f_type(a, b) == ref, (a, b)


def test_promoted_pairs_and_conversions():
    fs, gs = F_TX.get_paramfunc_promoted(F_T)
    assert fs is F_TX and gs is F_T
    fs, gs = F_X.get_paramfunc_promoted(F_TX)
    assert fs.f_type == gs.f_type == "t_x_mu" and fs.dims == {"t": 1, "x": 1, "mu": 0}
    assert xp.allclose(fs(None, *TXM), 2.0) and xp.allclose(gs(None, *TXM), 2.0)
    fs, gs = F_XT.get_paramfunc_promoted(F_V)
    assert fs.f_type == gs.f_type == "x_t_v_mu"
    assert xp.allclose(fs(None, *XTVM), 2.0) and xp.allclose(gs(None, *XTVM), 3.0)
    assert F_T._to_paramfunc(F_X) is F_X
    for const in (3.0, xp.array([3.0])):
        c = F_T._to_paramfunc(const)
        assert c.f_type == "t_x_mu" and xp.allclose(c(None, *TXM), 3.0)
    by_name = F_T._to_paramfunc(lambda x: 2.0 * x)
    assert "x" in by_name.f_type and "t" not in by_name.f_type
    assert "t" in F_T._to_paramfunc(lambda x, t: x + t).f_type


def test_arithmetic_promotes_the_signature():
    one = _s(X_MU, lambda m, x, mu: 1.0, "x_mu")
    for h, ref_type, args, ref in (
        (F_TX * 3.0, "t_x_mu", TXM, 6.0),
        (4.0 * F_X, "x_mu", (x, mu), 8.0),
        (F_X + F_T, "t_x_mu", TXM, 3.0),
        (F_T - one, "t_x_mu", TXM, 0.0),
        (F_X * F_T, "t_x_mu", TXM, 2.0),
        (F_TX / F_X, "t_x_mu", TXM, 1.0),
        (F_XT * F_V, "x_t_v_mu", XTVM, 6.0),
        ((F_X * F_T).d_t(), "t_x_mu", TXM, 2.0),
        (F_T * (lambda x: 3.0 * x), "t_x_mu", TXM, 6.0),
    ):
        assert h.f_type == ref_type and xp.allclose(h(None, *args), ref, atol=1e-6)
    lap = (_s(X_MU, lambda m, x, mu: x**2, "x_mu") + one).laplacian("x")
    assert xp.allclose(lap(None, x, mu), 2.0, atol=1e-5)


def test_cat_and_dot_promote_the_signature():
    for parts, f_type, args, ref in (
        ([F_T, F_TX], "t_x_mu", TXM, [1.0, 2.0]),
        ([F_X, F_T], "t_x_mu", TXM, [2.0, 1.0]),
        ([F_XT, F_V], "x_t_v_mu", XTVM, [2.0, 3.0]),
        ([F_T, F_TX, F_T + F_TX], "t_x_mu", TXM, [1.0, 2.0, 3.0]),
    ):
        cat = ParamVecFunction.cat(parts)
        assert cat.f_type == f_type and cat.size == len(ref)
        assert xp.allclose(cat(None, *args), xp.array(ref))
    vec = ParamVecFunction(
        2, T_X_MU, lambda m, t, x, mu: xp.array([x[0], t[0]]), "t_x_mu"
    )
    assert ParamVecFunction.cat([F_T, vec]).size == 3
    sq = _s(T_X_MU, lambda m, t, x, mu: x**2, "t_x_mu")
    n = ParamFieldFunction(X_MU, lambda m, x, mu: xp.ones(1), "x_mu", "x")
    dot = sq.gradient("x").dot(n)
    assert "t" in dot.f_type and xp.allclose(dot(None, *TXM), 4.0, atol=1e-5)
    sq_x = _s(X_MU, lambda m, x, mu: x**2, "x_mu")
    assert xp.allclose(sq_x.gradient("x").dot(xp.ones(1))(None, x, mu), 4.0)

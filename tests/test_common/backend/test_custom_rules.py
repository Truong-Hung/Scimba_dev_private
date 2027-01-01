"""custom_jvp / custom_vjp on both backends, with the usage patterns of scimba_jax."""

import numpy as np
import pytest

import scimba

rng = np.random.default_rng(7)
X = rng.standard_normal(5) * 3
M = rng.standard_normal((4, 5)) * 3


def straight_through():
    """floor(x) with a tangent of 2 t: the rule differs from autodiff on purpose."""
    f = scimba.custom_jvp(lambda x: scimba.xp.floor(x))
    f.defjvp(lambda primals, tangents: (scimba.xp.floor(primals[0]), 2.0 * tangents[0]))
    return f


def test_custom_jvp_forward_and_reverse(both):
    def loss(x):
        return scimba.xp.sum(straight_through()(x) * x)

    both(lambda x: scimba.jvp(straight_through(), (x,), (scimba.xp.ones_like(x),)), X)
    both(lambda x: scimba.jacfwd(straight_through())(x), X)
    both(lambda x: scimba.grad(loss)(x), X)  # reverse mode transposes the rule
    both(lambda m: scimba.vmap(scimba.grad(loss))(m), M)
    both(lambda x: scimba.jit(scimba.grad(loss))(x), X)


def slope():
    """The pattern of jet_probe._slope: d/dy must not be asked, d/dslope is 1."""
    f = scimba.custom_jvp(lambda y, s: s)

    def rule(primals, tangents):
        y, s = primals
        dy, ds = tangents
        if not isinstance(dy, scimba.custom_derivatives.SymbolicZero):
            raise ValueError("derivative in y requested")
        if isinstance(ds, scimba.custom_derivatives.SymbolicZero):
            return s, scimba.xp.zeros_like(s)
        return s, ds

    f.defjvp(rule, symbolic_zeros=True)
    return f


def test_custom_jvp_symbolic_zeros(both):
    def loss(y, s):
        return scimba.xp.sum(slope()(y, s) ** 2)

    both(lambda y, s: scimba.grad(loss, argnums=1)(y, s), X, X[::-1].copy())
    both(
        lambda y, s: scimba.jvp(lambda t: slope()(y, t), (s,), (s,)), X, X[::-1].copy()
    )
    for name in ("jax", "torch"):
        scimba.set_backend(name)
        try:
            with pytest.raises(ValueError, match="derivative in y"):
                scimba.grad(loss, argnums=0)(scimba.xp.asarray(X), scimba.xp.asarray(X))
        finally:
            scimba.set_backend("jax")


def clip_gradient():
    f = scimba.custom_vjp(lambda x: x)
    mone = scimba.xp.asarray(-1.0)
    one = scimba.xp.asarray(1.0)
    f.defvjp(lambda x: (x, None), lambda res, g: (scimba.xp.clip(g, mone, one),))
    return f


def test_custom_vjp_clip(both):
    def loss(x):
        return scimba.xp.sum(10.0 * clip_gradient()(x) + x**2)

    both(lambda x: scimba.grad(loss)(x), X)
    both(lambda m: scimba.vmap(scimba.grad(loss))(m), M)
    both(lambda x: scimba.jit(scimba.grad(loss))(x), X)


def implicit_solve():
    """The pattern of solvers/base.py: a static operator, a dict of parameters, a
    None argument, residuals, and an integer report in the output."""

    def solve(op, params, b, extra):
        x = op(b) / params["a"]
        return x, {"iterations": scimba.xp.asarray(3)}

    f = scimba.custom_vjp(solve, nondiff_argnums=(0,))

    def fwd(op, params, b, extra):
        out = solve(op, params, b, extra)
        return out, (params, out[0])

    def bwd(op, res, g):
        params, x = res
        gx, _ = g  # the report carries no gradient
        return {"a": -scimba.xp.sum(gx * x) / params["a"]}, op(gx) / params["a"], None

    f.defvjp(fwd, bwd)
    return f


def test_custom_vjp_with_static_dict_none_and_report(both):
    def loss(params, b):
        x, report = implicit_solve()(lambda v: 2.0 * v, params, b, None)
        return scimba.xp.sum(x**2) + 0.0 * report["iterations"]

    params = {"a": np.array(1.7)}
    out = both(lambda p, b: scimba.grad(loss, argnums=(0, 1))(p, b), params, X)
    # the rule is exact: compare with the analytic gradient
    a, x = 1.7, 2.0 * X / 1.7
    np.testing.assert_allclose(out[0]["a"], -np.sum(2 * x * x) / a)
    np.testing.assert_allclose(out[1], 2.0 * 2 * x / a)
    both(
        lambda p, m: scimba.vmap(scimba.grad(loss, argnums=1), in_axes=(None, 0))(p, m),
        params,
        M,
    )


def test_custom_vjp_runs_the_function_outside_differentiation(both):
    """Nothing to differentiate: the function itself, as JAX evaluates it (torch
    used to run the forward rule through an autograd.Function); under a
    gradient, the rule."""

    def case(x):
        calls = []

        @scimba.custom_vjp
        def triple(y):
            return 3.0 * y

        def fwd(y):
            calls.append("fwd")
            return triple(y), None

        def bwd(_, g):
            return (g,)  # not 3 g: the rule, not the autodiff

        triple.defvjp(fwd, bwd)
        value = triple(x)
        gradient = scimba.grad(lambda y: scimba.xp.sum(triple(y)))(x)
        return value, gradient, np.array(float(len(calls)))

    value, gradient, n_fwd = both(case, X)
    np.testing.assert_allclose(value, 3.0 * X)
    np.testing.assert_allclose(gradient, np.ones_like(X))
    assert n_fwd == 1.0


def test_custom_vjp_forward_rule_calling_the_function(both):
    """A forward rule may call the function itself (JAX runs the primal)."""

    def case(x):
        @scimba.custom_vjp
        def square(y):
            return y * y

        def fwd(y):
            return square(y), y  # calls the decorated function again

        def bwd(y, g):
            return (2.0 * y * g,)

        square.defvjp(fwd, bwd)
        return scimba.grad(lambda y: scimba.xp.sum(square(y)))(x)

    out = both(case, np.array([1.0, 3.0]))
    np.testing.assert_allclose(out, [2.0, 6.0])


def test_custom_jvp_forward_mode_over_a_vmap(both):
    """jacfwd of a vmap of a custom_jvp function (torch: the jvp reads what
    setup_context saved for forward mode)."""

    def case(x):
        @scimba.custom_jvp
        def f(y):
            return scimba.xp.sin(y)

        @f.defjvp
        def f_jvp(primals, tangents):
            (y,), (t,) = primals, tangents
            return scimba.xp.sin(y), scimba.xp.cos(y) * t

        return scimba.jacfwd(lambda z: scimba.vmap(f)(z))(x)

    both(case, np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]))


def test_custom_jvp_second_derivative_forward_over_forward(both):
    """torch lost a custom rule under forward over forward (zero second derivative)."""

    def case(x):
        @scimba.custom_jvp
        def f(y):
            return scimba.xp.sin(y)

        @f.defjvp
        def f_jvp(primals, tangents):
            (y,), (t,) = primals, tangents
            return scimba.xp.sin(y), scimba.xp.cos(y) * t

        one = scimba.xp.ones_like(x)

        def first(y):
            return scimba.jvp(f, (y,), (one,))[1]

        return scimba.jvp(first, (x,), (one,))[1], scimba.jacfwd(scimba.jacfwd(f))(x[0])

    out = both(case, np.array([0.7, 1.3]))
    np.testing.assert_allclose(out[0], -np.sin([0.7, 1.3]))


def _implicit_square_root(b):
    """theta with w * theta**2 = f(b), by Newton, differentiated implicitly.

    Every constant (the weights, the connectivity, the cell indices) is built
    inside the differentiated function, and the rules close over them: torch
    wraps such constants at the grad level, which its custom rules run below.
    """
    xp = scimba.xp
    connectivity = xp.asarray(np.array([[0, 1], [1, 2], [2, 3]]))
    cells = xp.arange(3)
    w = xp.asarray(np.array([0.5, 0.25]))

    def local(theta_loc, i, f):
        return w * (theta_loc * theta_loc - f[i])

    def residual(theta, f):
        loc = scimba.vmap(lambda i: local(theta[connectivity[i]], i, f))(cells)
        return scimba.at(xp.zeros(4))[connectivity.ravel()].add(loc.ravel())

    def jacobian(theta, f):
        blocks = scimba.vmap(
            lambda i: scimba.jacrev(local)(theta[connectivity[i]], i, f)
        )(cells)
        return scimba.at(xp.zeros((4, 4)))[
            connectivity[:, :, None], connectivity[:, None, :]
        ].add(blocks)

    @scimba.custom_vjp
    def newton(theta0, f):
        theta = theta0
        # print("\n@@@@@@@@@@@@@@@@@@@@@")
        for _ in range(30):
            # print("\n")
            # print("theta: ", theta.device)
            # print("f: ", f.device)
            # print("jacobian(theta, f): ", jacobian(theta, f).device)
            # print("residual(theta, f): ", residual(theta, f).device)
            # mat = xp.linalg.solve(jacobian(theta, f), residual(theta, f))
            # print("mat: ", mat.device)
            # print("\n")
            theta = theta - xp.linalg.solve(jacobian(theta, f), residual(theta, f))
        # print("@@@@@@@@@@@@@@@@@@@@@\n")
        return theta

    def newton_fwd(theta0, f):
        theta = newton(theta0, f)
        return theta, (theta, f)

    def newton_bwd(saved, g):
        theta, f = saved
        lam = xp.linalg.solve(jacobian(theta, f).T, -g)
        _, pullback = scimba.vjp(lambda fa: residual(theta, fa), f)
        return xp.zeros_like(theta), pullback(lam)[0]

    newton.defvjp(newton_fwd, newton_bwd)
    f = b * xp.ones(3) + xp.asarray(np.array([1.0, 2.0, 3.0]))
    return xp.sum(newton(xp.ones(4), f) ** 3)


def test_custom_rule_closing_over_constants_built_under_grad(both):
    """torch: "wrapper == nullptr" in the vmap of the rule, then a zero Jacobian
    from its jacrev (same level number as the grad it runs below)."""
    both(lambda b: scimba.grad(_implicit_square_root)(b), 0.7)
    both(
        lambda b: scimba.vmap(scimba.grad(_implicit_square_root))(b),
        np.array([0.2, 0.9]),
    )


def test_custom_jvp_rule_closing_over_a_constant_built_under_grad(both):
    """The same for a jvp rule, reached in forward and reverse mode."""

    def case(x):
        def inner(y):
            scale = scimba.xp.asarray(np.array([2.0, 3.0]))

            @scimba.custom_jvp
            def f(z):
                return scimba.xp.sin(z) * scale

            @f.defjvp
            def f_jvp(primals, tangents):
                (z,), (t,) = primals, tangents
                lifted = scimba.vmap(lambda c, u: c * u)(scale, scimba.xp.cos(z) * t)
                return f(z), lifted

            return scimba.jacrev(f)(y) + scimba.jacfwd(f)(y)

        return scimba.jacfwd(inner)(x), scimba.grad(lambda v: scimba.xp.sum(inner(v)))(
            x
        )

    both(case, np.array([0.4, 1.1]))


def _cg(matvec, b, tol=1e-13):
    """Plain CG stopped on the residual: zero iterations for a zero b."""

    def go(state):
        _, r, _, _ = state
        return scimba.xp.linalg.norm(r) > tol

    def step(state):
        x, r, p, rr = state
        ap = matvec(p)
        alpha = rr / scimba.xp.vdot(p, ap)
        x, r = x + alpha * p, r - alpha * ap
        rr_new = scimba.xp.vdot(r, r)
        return x, r, r + (rr_new / rr) * p, rr_new

    x0 = scimba.xp.zeros_like(b)
    return scimba.while_loop(go, step, (x0, b, b, scimba.xp.vdot(b, b)))[0]


def _spd_solve(theta, b):
    """``A(theta)^-1 b``, ``A`` closed over by the operator, as in the mass solves."""
    xp = scimba.xp
    base = xp.asarray(np.array([[4.0, 1.0, 0.0], [1.0, 3.0, 0.5], [0.0, 0.5, 2.0]]))
    a = base + theta * xp.eye(3)
    return scimba.lax.custom_linear_solve(lambda v: a @ v, b, _cg, symmetric=True)


def test_custom_linear_solve_differentiates_implicitly(both):
    """torch differentiated the CG iterations: zero at a zero right-hand side
    (where linear_transpose linearizes), hence a zero restriction P^T."""
    b = np.array([1.0, -2.0, 0.5])
    both(lambda v: scimba.jacrev(lambda u: _spd_solve(0.3, u))(v), np.zeros(3))
    both(lambda v: scimba.jacfwd(lambda u: _spd_solve(0.3, u))(v), np.zeros(3))
    both(lambda t: scimba.grad(lambda s: scimba.xp.sum(_spd_solve(s, b) ** 2))(t), 0.3)
    both(lambda t: scimba.jacfwd(lambda s: _spd_solve(s, b))(t), 0.3)
    both(
        lambda m: scimba.vmap(scimba.grad(lambda u: scimba.xp.sum(_spd_solve(0.3, u))))(
            m
        ),
        np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]]),
    )
    both(
        lambda v: scimba.linear_transpose(lambda u: _spd_solve(0.3, u), v)(v),
        np.ones(3),
    )


def test_symbolic_zeros_level_by_level(both):
    """An input the current level does not perturb gets a symbolic zero.

    The structure of a jet probe: ``slope`` refuses a tangent in ``y`` (it
    would be a second derivative), ``probe``'s derivative in ``y`` is
    ``slope``. torch gave every input a materialized tangent at every level:
    ``slope`` raised under an outer derivative in ``(v, s)`` only.
    """

    def case(v, s):
        zero = scimba.custom_derivatives.SymbolicZero

        @scimba.custom_jvp
        def slope(y, s):
            return s

        def slope_jvp(primals, tangents):
            (_, s), (dy, ds) = primals, tangents
            if not isinstance(dy, zero):
                raise ValueError("a second derivative in y")
            return s, scimba.xp.zeros_like(s) if isinstance(ds, zero) else ds

        slope.defjvp(slope_jvp, symbolic_zeros=True)

        @scimba.custom_jvp
        def probe(y, v, s):
            return v

        def probe_jvp(primals, tangents):
            (y, v, s), (dy, dv, _) = primals, tangents
            out = scimba.xp.zeros_like(v) if isinstance(dv, zero) else dv
            if not isinstance(dy, zero):
                out = out + slope(y, s) @ dy
            return v, out

        probe.defjvp(probe_jvp, symbolic_zeros=True)
        y0 = scimba.xp.asarray(np.array([0.3, 0.4]))

        def integrand(v, s):
            g = scimba.jacfwd(lambda y: probe(y, v, s))(y0)
            return scimba.xp.sum(g**2) * scimba.xp.sum(probe(y0, v, s) ** 3)

        return scimba.jacfwd(scimba.grad(integrand, argnums=(0, 1)), argnums=(0, 1))(
            v, s
        )

    both(case, np.array([1.5]), np.array([[0.2, -0.7]]))


def test_constants_built_under_grad_are_not_traced():
    """As in JAX: under grad, only what depends on the input is traced."""
    for name in ("jax", "torch"):
        scimba.set_backend(name)
        seen = {}

        def f(x):
            seen["constant"] = scimba.is_tracing(scimba.xp.ones(2) * 2.0)
            seen["dependent"] = scimba.is_tracing(x * 2.0)
            return scimba.xp.sum(x)

        try:
            scimba.grad(f)(scimba.xp.ones(2))
            assert seen == {"constant": False, "dependent": True}, name
        finally:
            scimba.set_backend("jax")

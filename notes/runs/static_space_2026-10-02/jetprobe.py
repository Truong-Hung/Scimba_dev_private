"""A jet probe: value c0 at the quadrature point, derivative c1, no second derivative."""
import jax, jax.numpy as jnp
from jax.custom_derivatives import SymbolicZero

@jax.custom_jvp
def jet_probe(y, c0, c1):
    return c0

def _jvp(primals, tangents):
    y, c0, c1 = primals
    dy, dc0, dc1 = tangents
    out = c0
    t = jnp.zeros_like(c0)
    if not isinstance(dc0, SymbolicZero):
        t = t + dc0
    if not isinstance(dy, SymbolicZero):
        t = t + _slope(y, c1) @ dy
    # dc1 contributes dc1 @ (y - x_q) = 0 at the point: dropped on purpose
    return out, t

jet_probe.defjvp(_jvp, symbolic_zeros=True)

@jax.custom_jvp
def _slope(y, c1):
    return c1

def _slope_jvp(primals, tangents):
    y, c1 = primals
    dy, dc1 = tangents
    if not isinstance(dy, SymbolicZero):
        raise NotImplementedError(
            "this weak form needs a second derivative of the unknown: "
            "an order-1 jet cannot give it")
    t = jnp.zeros_like(c1) if isinstance(dc1, SymbolicZero) else dc1
    return c1, t

_slope.defjvp(_slope_jvp, symbolic_zeros=True)

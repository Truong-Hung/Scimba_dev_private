import jax
import jax.numpy as jnp


def _j0(x: jnp.ndarray) -> jnp.ndarray:
    """Bessel J₀ via Abramowitz & Stegun §9.4 polynomial approx (|err| < 5e-8).

    Two-branch implementation:
      0 ≤ z ≤ 3  : polynomial in (z/3)²
      z > 3       : asymptotic  f₀(z)/√z · cos(θ₀(z))
    Both branches are JAX-differentiable (no Python control flow under JIT).
    """
    x = jnp.abs(x)
    t = (x / 3.0) ** 2
    j0_small = 1.0 + t * (
        -2.2499997
        + t
        * (
            1.2656208
            + t * (-0.3163866 + t * (0.0444479 + t * (-0.0039444 + t * 0.0002100)))
        )
    )

    x_safe = jnp.where(x < 3.0, 3.0, x)
    s = 3.0 / x_safe
    f0 = 0.79788456 + s * (
        -0.00000077
        + s
        * (
            -0.00552740
            + s * (-0.00009512 + s * (0.00137237 + s * (-0.00072805 + s * 0.00014476)))
        )
    )
    theta0 = (
        x_safe
        - 0.78539816
        + s
        * (
            -0.04166397
            + s
            * (
                -0.00003954
                + s
                * (0.00262573 + s * (-0.00054125 + s * (-0.0029333 + s * 0.00013558)))
            )
        )
    )
    j0_large = (x_safe**-0.5) * f0 * jnp.cos(theta0)
    return jnp.where(x < 3.0, j0_small, j0_large)


def _j1(x: jnp.ndarray) -> jnp.ndarray:
    sign = jnp.sign(x)
    x = jnp.abs(x)
    t = (x / 3.0) ** 2
    j1_small = x * (
        0.5
        + t
        * (
            -0.56249985
            + t
            * (
                0.21093573
                + t
                * (-0.03954289 + t * (0.00443319 + t * (-0.0031761 + t * 0.00001109)))
            )
        )
    )

    x_safe = jnp.where(x < 3.0, 3.0, x)
    s = 3.0 / x_safe
    f1 = 0.79788456 + s * (
        0.00000156
        + s
        * (
            0.01659667
            + s * (0.00017105 + s * (-0.00249511 + s * (0.00113653 + s * -0.00020033)))
        )
    )
    theta1 = (
        x_safe
        - 2.35619449
        + s
        * (
            0.12499612
            + s
            * (
                0.00005650
                + s
                * (-0.00637879 + s * (0.00074348 + s * (0.00079824 + s * -0.00029166)))
            )
        )
    )
    j1_large = (x_safe**-0.5) * f1 * jnp.cos(theta1)
    return sign * jnp.where(x < 3.0, j1_small, j1_large)


# ==========================================
# 2. CUSTOM VJP IMPLEMENTATION (Analytical)
# ==========================================
@jax.custom_jvp
def bessel_j0(x: jnp.ndarray) -> jnp.ndarray:
    return _j0(x)


@bessel_j0.defjvp
def bessel_j0_jvp(primals, tangents):
    (x,) = primals
    (x_dot,) = tangents

    primal_out = bessel_j0(x)
    # Derivative identity: d/dx J0(x) = -J1(x)
    tangent_out = -_j1(x) * x_dot

    return primal_out, tangent_out


@jax.custom_jvp
def bessel_j1(x: jnp.ndarray) -> jnp.ndarray:
    return _j1(x)


@bessel_j1.defjvp
def bessel_j1_jvp(primals, tangents):
    (x,) = primals
    (x_dot,) = tangents

    primal_out = bessel_j1(x)

    # Safe division for x=0 singularity
    x_safe = jnp.where(x == 0.0, 1.0, x)
    j1_over_x = jnp.where(x == 0.0, 0.5, primal_out / x_safe)

    # Derivative identity: d/dx J1(x) = J0(x) - J1(x)/x
    deriv = _j0(x) - j1_over_x
    tangent_out = deriv * x_dot

    return primal_out, tangent_out

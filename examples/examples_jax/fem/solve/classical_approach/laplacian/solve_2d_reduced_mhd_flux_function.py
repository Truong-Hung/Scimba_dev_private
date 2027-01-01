r"""Reduced MHD equilibrium: the unknown is the flux ``psi``, the space returns ``B``.

    B = curl psi = (d_y psi, -d_x psi),   (B, curl v) = (j, v)   for all v,
    psi = 0 on the boundary,   psi = sin(pi x) sin(pi y),   j = 2 pi^2 psi.

The space is scalar (``psi_h``, Q2) and a ``FeatureOp`` reads it as the
vector field ``B``: ``features = curl``, no model, ``identity=False``, the
output declared (``output_dim=2``, ``output_type="field"``). The weak form is
the equation of the UNKNOWN ``psi``, tested by the scalar basis and written
with ``B``: ``B . curl v`` returns the test function's size (``B * v`` would
return ``B``'s, which the assembly refuses). ``B . curl v = grad psi . grad v``,
so the solve is the Laplacian of ``psi``; what the operator buys is that the
space evaluates to ``B`` everywhere (errors, plots, a later coupling) and that
the raw flux stays reachable as ``u.raw``.

Checked in ``tests/test_jax/linear_approximation/test_feature_op.py``.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_basis
from scimba_jax.linear_approximation.error_analysis import l2_error
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.abstract_postprocessing_op import FeatureOp
from scimba_jax.physical_models.abstract_weak_form import AbstractWeakForm

xp = scimba.xp
ORDER = 2


def current(x):
    """``j = -Delta psi``."""
    return (2.0 * np.pi**2 * xp.sin(np.pi * x[0]) * xp.sin(np.pi * x[1])).reshape(1)


def b_exact(x):
    """``curl psi`` of the exact flux."""
    s, c = xp.sin(np.pi * x), xp.cos(np.pi * x)
    return np.pi * xp.stack([s[0] * c[1], -c[0] * s[1]])


class FluxFunctionForm(AbstractWeakForm):
    """``(B, curl v) = (j, v)``, ``B = Op(psi_h)``."""

    def __init__(self):
        super().__init__(dim=2)
        self.j = current

    def bilinear_form(self, b, v):
        return b.dot(v.curl("x"))

    def linear_form(self, v):
        return self.get_fields()["j"] * v


def curl(psi, x):
    return psi.curl("x")


def solve(n):
    """The scheme on ``n x n`` cells, solved."""
    mesh = cartesian_mesh([n, n], quad_order=ORDER + 2)
    op = FeatureOp(
        features=curl,
        identity=False,
        dim=2,
        linear=True,
        kills_constants=True,
        output_dim=2,
        output_type="field",
    )
    variables = VariablesFE(
        basis=lagrange_basis(mesh, ORDER), nb_variables=2, post_processing=op
    )
    model = AbstractPhysicalWeakModel.from_weak_form(
        FluxFunctionForm(), dirichlet=lambda x: xp.zeros(1)
    )
    return EllipticFEscheme.solve(EllipticFEscheme(model, variables))


# %%
errors = []
for n in (4, 8, 16):
    scheme = solve(n)
    errors.append(float(l2_error(scheme, b_exact)))
    print(f"{n:3d} x {n:<3d} cells, Q{ORDER}:  |B - B_h|_L2 = {errors[-1]:.3e}")
rates = np.log2(np.asarray(errors[:-1]) / np.asarray(errors[1:]))
print(f"  rates: {np.round(rates, 2)}  (expected {ORDER} on the derivative)")

# %%
side = np.linspace(0.0, 1.0, 41)
grid = np.stack(np.meshgrid(side, side, indexing="ij"), axis=-1).reshape(-1, 2)
inside = xp.asarray(np.clip(grid, 1e-9, 1.0 - 1e-9))
b_h = np.asarray(scheme.variables.evaluate(inside)).reshape(41, 41, 2)
b_ref = np.asarray(scimba.vmap(b_exact)(inside)).reshape(41, 41, 2)

fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
fig.suptitle(f"B = curl psi from a scalar Q{ORDER} space, 16 x 16 cells")
norm = np.linalg.norm(b_h, axis=-1)
im = ax[0].pcolormesh(side, side, norm.T, shading="auto", cmap="viridis")
ax[0].streamplot(side, side, b_h[..., 0].T, b_h[..., 1].T, color="w", density=0.8)
ax[0].set_title("|B_h| and field lines")
fig.colorbar(im, ax=ax[0])
err = np.linalg.norm(b_h - b_ref, axis=-1)
im = ax[1].pcolormesh(side, side, err.T, shading="auto", cmap="magma")
ax[1].set_title("|B_h - B|")
fig.colorbar(im, ax=ax[1])
for a in ax:
    a.set_aspect("equal")
    a.set_xlabel("x")
    a.set_ylabel("y")
plt.tight_layout()
plt.show()

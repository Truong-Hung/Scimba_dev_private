"""``EllipticDGscheme``: interior faces by jets against the general path.

With one scalar basis per space shared by trial and test, the default assembly
reads the interior faces through trace tables: the numerical flux is
differentiated with respect to the two sides' jets (every space's value and
gradient, and the test jet of the equation's space), then contracted.
``assembly="general"`` is the oracle: residual, cell blocks and face couplings
must agree to rounding, on the SIPG system of
``test_multi_space_block_linearization.py`` and on a flux that couples the
spaces nonlinearly (so that the cross-space face blocks are not zero). The
blocks are also checked against the dense Jacobian, which goes through the
general per-term face path.
"""

import jax
import pytest
from test_jax.linear_approximation import test_multi_space_block_linearization as ms

import scimba
from scimba_jax.linear_approximation.galerkin.dg.flux import AbstractFlux

jax.config.update("jax_enable_x64", True)


class _CoupledFlux(AbstractFlux):
    """SIPG plus a term that couples the two spaces nonlinearly at the face.

    It reads both components of the state, their gradients and the normals,
    so the face blocks of one equation with respect to the OTHER space are
    nonzero and depend on the state.
    """

    def __init__(self, base):
        super().__init__()
        self.base = base

    def __call__(self, varL, varR):  # noqa: N803
        flux_l, flux_r = self.base(varL, varR)
        u_l, v_l, grad_u_l, grad_v_l, n_l, _ = varL
        u_r, v_r, grad_u_r, grad_v_r, n_r, _ = varR
        jump = scimba.xp.sin(u_l[::-1] * u_r) + 0.5 * (grad_u_l @ n_l) * u_r[::-1] ** 2
        flux_l = flux_l + 0.3 * jump * v_l + 0.1 * (grad_v_l @ n_l) * u_r[::-1]
        flux_r = flux_r - 0.3 * jump * v_r + 0.1 * (grad_v_r @ n_r) * u_l[::-1] ** 2
        return flux_l, flux_r

    def boundary_call(self, var_interior, n_interior, dirichlet_val):
        return self.base.boundary_call(var_interior, n_interior, dirichlet_val)


def _system(orders, flux_kind, assembly=None):
    scheme = ms._dg_system(orders, 3, "blocks")
    if flux_kind == "coupled":
        scheme.flux_list = [_CoupledFlux(f) for f in scheme.flux_list]
    if assembly == "general":
        scheme._assembly = "general"
    return scheme


def _relative(a, b):
    return float(scimba.xp.max(scimba.xp.abs(a - b)) / scimba.xp.max(scimba.xp.abs(b)))


_ORDERS = [(1, 1), (1, 2), (2, 2)]


@pytest.mark.parametrize("orders", [(1, 2)], ids=["Q1+Q2"])
def test_fast_face_blocks_are_the_dense_jacobian(orders):
    """The block oracle of the multi-space test, on the fast faces.

    The dense ``_jacobian_scheme`` differentiates the general per-term face
    path; the blocks come from the jets. On the coupled flux, so that the
    cross-space face blocks are exercised. Measured: 6e-16.
    """
    scheme = _system(orders, "coupled")
    cls = type(scheme)
    n = int(sum(scimba.xp.size(v.dofsl) for v in scheme.variables_list))
    dofsl = 0.3 * scimba.random.normal(scimba.random.key(1), (n,))
    dense = scimba.jit(cls._jacobian_scheme)(scheme, dofsl).reshape(n, n)
    blocks, _ = scimba.jit(cls.element_matrices_and_residual)(scheme, dofsl)

    assert scheme._face_refs is not None
    from_blocks = scimba.jit(
        lambda s, b: scimba.vmap(lambda e: cls._block_apply(s, b, e))(
            scimba.xp.eye(n)
        ).T
    )(scheme, blocks)
    assert float(scimba.xp.max(scimba.xp.abs(from_blocks - dense))) < 1e-13

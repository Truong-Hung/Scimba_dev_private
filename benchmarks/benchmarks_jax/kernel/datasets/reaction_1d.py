"""1D reaction equation for kernel collocation.

Port of ``docs/examples/examples_jax/kernel/reaction_1d_matrix_free.py``, with
its constants kept unchanged:

    c(x)*u(x) = f(x)  in [-1, 1],  u = 0 on the boundary
    u(x) = sin(pi*x),  c(x) = 2   =>   f(x) = 2*sin(pi*x)

A reaction term needs no derivative of the kernel, so the collocation Jacobian
is essentially the kernel's Gram matrix; with the kernel width tied to the point
spacing its condition number stays flat as the size grows, which is the regime
where the matrix-free (CGLS) solve beats the dense one.
"""

from benchopt import BaseDataset

import scimba
from scimba_jax.domains.meshless_domains.base import VolumetricDomain
from scimba_jax.domains.meshless_domains.domains_1d import Segment1D
from scimba_jax.physical_models.abstract_physical_model import (
    PHYSICAL_RESIDUALS_TYPE,
    AbstractPhysicalModel,
)
from scimba_jax.physical_models.abstract_residuals import (
    NDARRAYS_FUNC_TYPE,
    PARAM_FUNC_TYPE,
    InteriorResidual,
)
from scimba_jax.physical_models.boundary_residuals import DirichletResidual

_REACTION_COEFF = 2.0
BOUNDS = (-1.0, 1.0)


def u_exact(x: scimba.xp.ndarray) -> scimba.xp.ndarray:
    return scimba.xp.sin(scimba.xp.pi * x)


def c_fn(x: scimba.xp.ndarray, mu=None) -> scimba.xp.ndarray:
    return _REACTION_COEFF


def f_rhs(x: scimba.xp.ndarray, mu=None) -> scimba.xp.ndarray:
    xv = x[0:1] if x.ndim > 0 else x
    return _REACTION_COEFF * scimba.xp.sin(scimba.xp.pi * xv)


def f_bc(x: scimba.xp.ndarray, n, mu=None) -> scimba.xp.ndarray:
    xv = x[0:1] if x.ndim > 0 else x
    return scimba.xp.zeros_like(xv)


class ReactionResidual(InteriorResidual):
    """``c(x)*u(x) = f(x)``: no kernel derivative anywhere in this residual."""

    def __init__(
        self,
        domain: VolumetricDomain,
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
        c_fn: NDARRAYS_FUNC_TYPE | None = None,
    ):
        super().__init__(domain=domain, size=1, model_type="x_mu", f_rhs=f_rhs)
        self.c = c_fn

    def construct_residual(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        rho = vars[0]
        return rho * self.c


class ReactionND(AbstractPhysicalModel):
    def __init__(
        self,
        main_domain: VolumetricDomain,
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
        f_bc_rhs: NDARRAYS_FUNC_TYPE | None = None,
        c: NDARRAYS_FUNC_TYPE | None = None,
    ):
        super().__init__(main_domain=main_domain)
        self.physical_residuals: PHYSICAL_RESIDUALS_TYPE = {
            self.main_domain.get_label(): ReactionResidual(main_domain, f_rhs, c),
        }
        for boundary in self.boundaries:
            self.physical_residuals[boundary] = DirichletResidual(
                domain=self.boundaries[boundary], model_type="x_mu", f_rhs=f_bc_rhs
            )


class Dataset(BaseDataset):
    name = "reaction_1d"

    def get_data(self):
        # The problem does not depend on the discretisation: the number of
        # points and the kernel width are solver parameters, as the mesh size
        # is for the fem benchmark.
        domain = Segment1D(scimba.xp.array([list(BOUNDS)]), is_main_domain=True)
        pde = ReactionND(domain, f_rhs=f_rhs, f_bc_rhs=f_bc, c=c_fn)

        return dict(
            pde=pde,
            u_exact_fn=u_exact,
            bounds=BOUNDS,
            args_for_init={},
            args_for_run={},
        )

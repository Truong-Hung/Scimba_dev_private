r"""1D conservation law with fitted shocks (NDNN method).

Non-diffusive neural network method of Lorin and Novruzi (J. Comput. Phys. 513,
2024), in the "modified" form of Pascal, Duvigneau and Monasse (Inria RR-9605,
2025). The variables are those of a
:class:`~scimba_jax.nonlinear_approximation.approximation_spaces.shock_fitting_approximation_spaces.ShockFittingApproximationSpace`:
``(u, N_0, ..., N_K, s_1, ..., s_K)``. Each collocation point goes to the network
of its cell, and on each line the Rankine-Hugoniot condition

.. math::

    s_i'(t) \, [N_{i} - N_{i-1}](t, s_i(t)) = [F(N_{i}) - F(N_{i-1})](t, s_i(t))

ties the neighbouring networks together.
"""

from __future__ import annotations

from typing import Sequence

import scimba
from scimba_jax.domains.meshless_domains.base import VolumetricDomain
from scimba_jax.nonlinear_approximation.approximation_spaces.shock_fitting_approximation_spaces import (  # noqa: E501
    cell_indicators,
    coordinate,
    heaviside,
    piecewise,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamVecFunction,
)
from scimba_jax.physical_models.abstract_conservative_pde import (
    AbstractConservativePDE,
)
from scimba_jax.physical_models.abstract_physical_model import (
    PHYSICAL_RESIDUALS_TYPE,
    AbstractPhysicalModel,
)
from scimba_jax.physical_models.abstract_residuals import (
    NDARRAYS_FUNC_TYPE,
    PARAM_FUNC_TYPE,
    InteriorResidual,
)
from scimba_jax.physical_models.temporal_pde.conservation_law import (
    add_dirichlet_and_initial_conditions,
    conservative_operator,
)


def _select(
    gate: PARAM_FUNC_TYPE, a: PARAM_FUNC_TYPE, b: PARAM_FUNC_TYPE
) -> PARAM_FUNC_TYPE:
    """``a`` where ``gate`` is 1, ``b`` where it is 0."""
    return gate * a + (1.0 - gate) * b


def _x_flux(flux: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
    """``F e_x``, one entry per conserved variable, from the ``(n_vars, 1)`` flux."""
    return flux.compose_post_processing_with(lambda value, *_: value.reshape(-1))


class ShockFittingResidual(InteriorResidual):
    r"""Conservation law split along K shock lines, RH on each, attraction terms.

    The conservation law may have a reaction and a source (``construct_R``,
    ``construct_rhs``), not a diffusion: there would be no shock to fit.

    Components, ``n_vars`` each: the PDE residual of the network of each cell,
    the Rankine-Hugoniot residual of each line, at ``x = s_i(t)``, then for each
    line of ``attracted`` the attraction term of RR-9605,
    ``(x - s_i(t)) |d_x u|``, with ``|d_x u|`` frozen and restricted to the two
    cells next to ``s_i``: it pulls the line to a steep region before its shock
    forms, when the RH residual vanishes wherever the line is.

    Crossing lines merge: the RH residual of a line crossed by its neighbour
    uses the network beyond that neighbour. A line that has crossed two others
    (three merged shocks) is not handled: its RH residual then uses a wrong
    state, without any error.

    Args:
        domain: The spatial domain.
        time_domain: The time domain.
        conservative_pde: The conservation law, its flux given by ``construct_F``.
        n_vars: The number of conserved variables.
        n_shocks: The number K of shock lines.
        attracted: Indices (from 0) of the lines pulled to the steep regions.
        model_type: The model type. Defaults to "t_x".

    Raises:
        ValueError: If the domain or the conservation law is not 1D.
    """

    def __init__(
        self,
        domain: VolumetricDomain,
        time_domain: tuple[float, float],
        conservative_pde: AbstractConservativePDE,
        n_vars: int = 1,
        n_shocks: int = 1,
        attracted: Sequence[int] = (),
        model_type: str = "t_x",
    ):
        # the cells are cut along x: shock fitting is 1D only
        if domain.dim != 1 or conservative_pde.dim != 1:
            raise ValueError(
                "shock fitting needs a 1D domain and a 1D conservation law, got "
                f"{domain.dim}D and {conservative_pde.dim}D"
            )
        super().__init__(
            domain=domain,
            size=n_vars * (1 + n_shocks + len(attracted)),
            model_type=model_type,
            time_domain=time_domain,
        )
        self.conservative_pde = conservative_pde
        self.n_shocks = n_shocks
        self.attracted = tuple(attracted)

    def construct_residual(
        self, u: PARAM_FUNC_TYPE, *variables: PARAM_FUNC_TYPE
    ) -> ParamVecFunction:
        """PDE residual in each cell, RH at each line, attraction terms.

        Args:
            u: The composite solution (unused: its x-derivative misses the jumps).
            *variables: The networks ``N_0, ..., N_K``, then the lines
                ``s_1, ..., s_K``.

        Returns:
            The residuals (PDE, RH for each line, attraction for each attracted
            line).

        Raises:
            ValueError: If the conservation law has no flux.
        """
        k = self.n_shocks
        nets, shocks = variables[: k + 1], variables[k + 1 :]
        like = nets[0]._like
        chis = cell_indicators(shocks)
        law = self.conservative_pde
        fluxes = [law.construct_F(n) for n in nets]
        if fluxes[0] is None:
            raise ValueError(
                f"shock fitting needs a flux, {type(law).__name__} has none"
            )
        # a reaction and a source are bounded: they leave Rankine-Hugoniot unchanged
        operators = [
            conservative_operator(law, n, flux=f, diffusion=False)
            for n, f in zip(nets, fluxes)
        ]
        pde = piecewise(chis, [n.d_t() + op for n, op in zip(nets, operators)])
        residuals = [like(pde)]
        # Rankine-Hugoniot only sees the flux through the line, F e_x
        x_fluxes = [_x_flux(f) for f in fluxes]

        # 1 while line i + 1 is right of line i, 0 once they have crossed
        gaps = [heaviside << (b - a) for a, b in zip(shocks[:-1], shocks[1:])]
        for i, s in enumerate(shocks):
            # states and fluxes on each side of line i
            u_l, f_l = nets[i], x_fluxes[i]
            u_r, f_r = nets[i + 1], x_fluxes[i + 1]
            # if a neighbouring line has crossed line i (merged shocks), skip the
            # network between them: take the state and flux of the cell beyond.
            # Only direct neighbours are checked: if line i has crossed two lines
            # (3 merged shocks), one side gets a wrong state, and nothing warns.
            if i > 0:
                u_l = _select(gaps[i - 1], u_l, nets[i - 1])
                f_l = _select(gaps[i - 1], f_l, x_fluxes[i - 1])
            if i < k - 1:
                u_r = _select(gaps[i], u_r, nets[i + 2])
                f_r = _select(gaps[i], f_r, x_fluxes[i + 2])
            # Rankine-Hugoniot: s'(t) [u] = [F(u)] at x = s_i(t)
            jump = s.d_t() * (u_r - u_l) - (f_r - f_l)
            # derivatives first, then x -> s_i(t)
            residuals.append(like(jump << {"x": s}))

        if self.attracted:
            u_x = piecewise(chis, [n.partial_derivative("x", 0) for n in nets])
            for i in self.attracted:
                weight = (scimba.xp.abs << ((chis[i] + chis[i + 1]) * u_x)).freeze()
                residuals.append(like((coordinate - shocks[i]) * weight))
        return ParamVecFunction.cat(residuals)


class ShockFittingConservationLaw1D(AbstractPhysicalModel):
    """1D conservation law with K fitted shocks; Dirichlet BC and IC on ``u``.

    Args:
        main_domain: The spatial domain.
        time_domain: The time domain.
        conservative_pde: The conservation law, its flux given by ``construct_F``.
        n_vars: The number of conserved variables.
        n_shocks: The number K of shock lines.
        attracted: Indices (from 0) of the lines pulled to the steep regions.
        bc: "weak" for a Dirichlet residual on ``u``, anything else for none.
        f_bc_rhs: The Dirichlet data, ``f(t, x, n)``.
        ic: "weak" for a projection residual on ``u``, None for none.
        f_ic_rhs: The initial condition, ``f(x)``.
        model_type: The model type. Defaults to "t_x".
    """

    def __init__(
        self,
        main_domain: VolumetricDomain,
        time_domain: tuple[float, float],
        conservative_pde: AbstractConservativePDE,
        n_vars: int = 1,
        n_shocks: int = 1,
        attracted: Sequence[int] = (),
        bc: str = "weak",
        f_bc_rhs: NDARRAYS_FUNC_TYPE | None = None,
        ic: str | None = "weak",
        f_ic_rhs: NDARRAYS_FUNC_TYPE | None = None,
        model_type: str = "t_x",
    ):
        super().__init__(main_domain=main_domain, time_domain=time_domain)
        self.physical_residuals: PHYSICAL_RESIDUALS_TYPE = {
            self.main_domain.get_label(): ShockFittingResidual(
                main_domain,
                time_domain,
                conservative_pde,
                n_vars,
                n_shocks,
                attracted,
                model_type,
            )
        }
        add_dirichlet_and_initial_conditions(
            self, n_vars, bc, f_bc_rhs, ic, f_ic_rhs, model_type
        )

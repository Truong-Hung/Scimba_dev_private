"""Mesh motions as mappings: a displacement field, or the flow of a velocity field.

:class:`DisplacedMap` is the map of a structured mesh moved by a field:
``y -> F(y) + s u(F(y))``, ``F`` the mesh's own mapping, ``y`` the logical
point, ``u`` read in the cell ``y`` falls in (no point location).
:class:`FlowMap` is the time-``n dt`` flow of a velocity field, by the
existing one-step flows (``Rk4Flow`` by default), on physical points.
Both are pytrees: the field's DOFs are leaves, so a mesh carrying them is
differentiable in the field (the mesh is not, its mapping is).
"""

from __future__ import annotations

from typing import Any

import scimba
from scimba_jax.linear_approximation.meshes.mesh import solve_small
from scimba_jax.mapping.mapping import InvertibleFunction
from scimba_jax.utils.scimba_pytree import ScimbaPytree


def field_at_point(field: Any, point: Any) -> Any:
    """``field(point)`` for a callable, or a located evaluation of a variables.

    Args:
        field: A callable ``x -> (dim,)`` or variables carrying ``dofsl``.
        point: One physical point, ``(dim,)``.

    Returns:
        The value, ``(dim,)``.
    """
    if hasattr(field, "trial_basis"):
        return type(field).local_evaluate_pure(field, field.dofsl, point)
    return field(point)


class DisplacedMap(InvertibleFunction):
    """``y -> F(y) + scale * u(F(y))`` on the logical points of a structured mesh.

    Args:
        mesh: The structured mesh being moved (``Mesh``): its mapping ``F`` and
            its cells.
        field: The displacement, variables on ``mesh`` (read cell by cell) or
            a callable ``x -> (dim,)``.
        scale: Factor on the displacement (a time step for a velocity).
        newton_iters: Newton iterations of :meth:`backward`.
    """

    def __init__(
        self, mesh: Any, field: Any, scale: float = 1.0, newton_iters: int = 8
    ):
        self.mesh = mesh
        self.field = field
        self.scale = scale
        self.newton_iters = int(newton_iters)

    def _base(self, y: Any) -> Any:
        return self.mesh.mapping.local_mapping(y[scimba.xp.newaxis, :])[0]

    def __call__(self, y: Any) -> Any:
        """The moved point of the logical point ``y``, ``(dim,)``."""
        x = self._base(y)
        if not hasattr(self.field, "trial_basis"):
            return x + self.scale * self.field(x)
        _, cell = self.mesh._cells_from_logical(y[scimba.xp.newaxis, :])
        cell = cell[0]
        x_hat = self.mesh._cell_to_unit_hypercube(cell, y)
        value = type(self.field).evaluate_at_unit_point_pure(
            self.field, self.field.dofsl, cell, x_hat
        )
        return x + self.scale * value

    def backward(self, x: Any) -> Any:
        """The logical point of a moved point: Newton from the unmoved preimage."""
        y = self.mesh.mapping.local_inverse_mapping(x[scimba.xp.newaxis, :])[0]

        def step(_: int, y: Any) -> Any:
            jac = scimba.jacfwd(self)(y)
            return y - solve_small(jac, self(y) - x)

        return scimba.lax.fori_loop(0, self.newton_iters, step, y)


class _FieldVelocity(ScimbaPytree):
    """A field as the vector field ``(u, mu) -> v(u)`` of a one-step flow."""

    def __init__(self, field: Any):
        self.field = field

    def __call__(self, u: Any, mu: Any) -> Any:
        return field_at_point(self.field, u)


def default_flow(dim: int, velocity: Any, dt: float) -> Any:
    """``Rk4Flow`` of a field (variables or callable ``x -> v(x)``)."""
    from scimba_jax.ode_approx.basic_discrete_ode_nets import Rk4Flow

    return Rk4Flow(dim=dim, vector_field=_FieldVelocity(velocity), dt=dt, params_dim=0)


class FlowMap(InvertibleFunction):
    """``x -> Phi^n(x)``, ``n`` steps of a one-step flow of a velocity field.

    The inverse is the same flow with ``-dt`` (exact up to the scheme's error).

    Args:
        flow: A one-step flow (``Rk4Flow``, ``ExplicitEulerFlow``...) whose
            state is the physical point; see :func:`default_flow`.
        n_steps: Number of steps.
    """

    def __init__(self, flow: Any, n_steps: int = 1):
        self.flow = flow
        self.n_steps = int(n_steps)

    def _run(self, flow: Any, x: Any) -> Any:
        mu = scimba.xp.zeros((0,), dtype=x.dtype)

        def step(_: int, z: Any) -> Any:
            return flow.step(flow, z, mu)

        return scimba.lax.fori_loop(0, self.n_steps, step, x)

    def __call__(self, x: Any) -> Any:
        """The point carried by the flow."""
        return self._run(self.flow, x)

    def backward(self, x: Any) -> Any:
        """The point carried back by the flow run with ``-dt``."""
        return self._run(self.flow.with_dt(-self.flow.dt), x)

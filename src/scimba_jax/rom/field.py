"""A reduced solution put back into its FE/DG spaces: ``u = Phi a + lifting``.

Evaluated anywhere through each space's own evaluation paths, gradients by
forward differentiation in the point; a batch of coefficients ``(B, n_red)``
gives a batch of fields. For several spaces (a multi-space scheme) the DOFs
are reconstructed jointly and split per space.
"""

from __future__ import annotations

from typing import Any

import numpy as np

import scimba
from scimba_jax.physical_models.pre_computation import with_dofs
from scimba_jax.utils.scimba_pytree import ScimbaPytree, StaticRef


def _as_spaces(space: Any) -> tuple:
    if space is None:
        return ()
    return tuple(space) if isinstance(space, (list, tuple)) else (space,)


class ReducedField(ScimbaPytree):
    """``Phi a + lifting`` in the snapshot space(s).

    Args:
        basis: The reduced basis (one block or structured).
        coefficients: ``(n_reduced,)`` or ``(B, n_reduced)``.
        lifting: ``(N,)`` or ``(B, N)`` (Dirichlet data); zero if None.
        space: The FE/DG variables (one, or the list of a multi-space
            scheme); ``basis.spaces`` if None.

    Raises:
        ValueError: If no space is known, or the spaces do not match the
            basis size.
    """

    def __init__(
        self,
        basis: Any,
        coefficients: scimba.xp.ndarray,
        lifting: scimba.xp.ndarray | None = None,
        space: Any = None,
    ):
        spaces = basis.spaces if space is None else _as_spaces(space)
        if not spaces:
            raise ValueError(
                "ReducedField needs the snapshot space: build the basis with "
                "`space=` (or from a Snapshots) or pass `space=`"
            )
        sizes = tuple(int(np.prod(s.dofsl.shape)) for s in spaces)
        if sum(sizes) != basis.n:
            raise ValueError(
                f"spaces of total size {sum(sizes)} for a basis of size {basis.n}"
            )
        self.basis = basis
        self.coefficients = coefficients
        self.lifting = lifting
        self.space_ref = StaticRef(tuple(spaces))
        self.sizes = sizes

    @property
    def spaces(self) -> tuple:
        """The FE/DG variables, one per space.

        Returns:
            A tuple.
        """
        return self.space_ref.value

    @property
    def space(self) -> Any:
        """The FE/DG variables (the tuple of them for several spaces).

        Returns:
            The space.
        """
        spaces = self.spaces
        return spaces[0] if len(spaces) == 1 else spaces

    @property
    def n_spaces(self) -> int:
        """Number of spaces.

        Returns:
            The count.
        """
        return len(self.spaces)

    @property
    def batched(self) -> bool:
        """Whether the coefficients carry a leading batch axis.

        Returns:
            True for ``(B, n_reduced)`` coefficients.
        """
        return self.coefficients.ndim == 2

    def _range(self, space: int) -> tuple[int, int]:
        start = int(np.sum(self.sizes[:space]))
        return start, start + self.sizes[space]

    def dofs(self, space: int | None = None) -> scimba.xp.ndarray:
        """The flat FOM DOFs ``Phi a + lifting``, of all spaces or of one.

        Args:
            space: Index of one space, or None for the joint vector.

        Returns:
            ``(N,)`` or ``(B, N)`` (``N`` of that space if given).
        """
        a = self.coefficients
        u = self.basis.reconstruct(a.T).T if self.batched else self.basis.reconstruct(a)
        if self.lifting is not None:
            u = u + self.lifting
        if space is None:
            return u
        start, stop = self._range(space)
        return u[..., start:stop]

    def variables(self, space: int | None = None) -> Any:
        """A copy of the space holding these DOFs (one field).

        Args:
            space: Index of one space; None gives all of them (a list for
                several spaces).

        Returns:
            The variables, or a list of them.

        Raises:
            ValueError: For a batched field.
        """
        if self.batched:
            raise ValueError("variables() of a batched field: index it first")
        if space is not None:
            return self._variables(space, self.dofs(space))
        out = [self._variables(i, self.dofs(i)) for i in range(self.n_spaces)]
        return out[0] if self.n_spaces == 1 else out

    def _variables(self, space: int, flat: Any) -> Any:
        variables = self.spaces[space]
        return with_dofs(variables, flat.reshape(variables.dofsl.shape))

    def _per_space(self, fn: Any, points: Any, space: int | None) -> Any:
        def on(i):
            def one(d, x):
                return fn(self._variables(i, d), x)

            if self.batched:
                return scimba.vmap(one, in_axes=(0, None))(self.dofs(i), points)
            return one(self.dofs(i), points)

        if space is not None:
            return on(space)
        out = [on(i) for i in range(self.n_spaces)]
        return out[0] if self.n_spaces == 1 else out

    def evaluate(self, points: scimba.xp.ndarray, space: int | None = None) -> Any:
        """Values at points.

        Args:
            points: ``(n, dim)``.
            space: Index of one space; None gives all of them.

        Returns:
            ``(n, nb_variables)``, or ``(B, n, nb_variables)``; a list (one
            per space) for several spaces.
        """
        return self._per_space(lambda v, x: v.evaluate(x), points, space)

    def gradient(self, points: scimba.xp.ndarray, space: int | None = None) -> Any:
        """Gradients in ``x`` at points.

        Args:
            points: ``(n, dim)``.
            space: Index of one space; None gives all of them.

        Returns:
            ``(n, nb_variables, dim)``, or ``(B, n, nb_variables, dim)``; a list
            for several spaces.
        """

        def grad(variables, x):
            return scimba.vmap(scimba.jacfwd(variables.local_evaluate))(x)

        return self._per_space(grad, points, space)

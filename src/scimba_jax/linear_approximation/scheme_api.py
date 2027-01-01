"""What a solver or a transfer may ask a Galerkin scheme about its API.

A leaf module, importable from anywhere (hierarchies, smoothers, schemes)
without a cycle.
"""

import copy
import functools
import importlib
from typing import Any, Callable

import scimba
from scimba_jax.physical_models.weak_boundary_conditions import split_space_key


def is_multi_space(scheme: Any) -> bool:
    """Whether a scheme speaks the multi-space API (flat DOFs, blocks per pair).

    False for a one-space scheme with the single-array API.

    Args:
        scheme: A Galerkin scheme.

    Returns:
        True for a scheme whose DOFs are concatenated per space.
    """
    return hasattr(scheme, "variables_list") and not getattr(
        scheme, "SINGLE_SPACE_API", False
    )


class OneSpaceAccess:
    """Accessors of a one-space scheme (``scheme.variables``).

    They raise on a scheme with several spaces.
    """

    def _the_space(self) -> Any:
        """The one space."""
        spaces = self.variables_list
        if len(spaces) != 1:
            raise AttributeError(
                f"{type(self).__name__} has {len(spaces)} spaces: read "
                "`variables_list[i]`, there is no single `variables`."
            )
        return spaces[0]

    @property
    def variables(self) -> Any:
        """The approximation space of a one-space scheme.

        Returns:
            ``variables_list[0]``.
        """
        return self._the_space()

    @variables.setter
    def variables(self, value: Any) -> None:
        # A NEW list: a shallow copy of the scheme shares the old one.
        self.variables_list = [value]

    @property
    def n_cells(self) -> Any:
        """Cells per direction of the mesh.

        Returns:
            ``variables.mesh.n_cells``.
        """
        return self._the_space().mesh.n_cells

    @property
    def order(self) -> int:
        """Local basis functions per cell.

        Returns:
            ``variables.trial_basis.nb_basis``.
        """
        return self._the_space().trial_basis.nb_basis

    @property
    def out_dim(self) -> int:
        """Components of the unknown.

        Returns:
            ``variables.trial_basis.out_dim``.
        """
        return self._the_space().trial_basis.out_dim

    @property
    def w(self) -> Any:
        """The reference volume weights.

        Returns:
            ``variables.mesh.ref_quad.volumic_weights``.
        """
        return self._the_space().mesh.ref_quad.volumic_weights


class OneArrayScheme:
    """Solve hooks of a scheme whose DOFs are ``variables.dofsl`` (one array)."""

    def _initial_dofs(self) -> Any:
        """Zeros shaped like the stored DOFs."""
        return scimba.xp.zeros_like(self.variables.dofsl)

    def _store_dofs(self, dofsl_sol: Any) -> None:
        """Write a solution back into the variables, in their shape."""
        self.variables.dofsl = dofsl_sol.reshape(self.variables.dofsl.shape)

    def assembly_scheme(self) -> Any:
        """Assemble the residual at the stored DOFs.

        Outside a trace (JAX), one compiled program: run eagerly, every
        operation of the assembly compiled alone (scheme NOTES).

        Returns:
            The residual.
        """
        if scimba.get_backend() == "jax" and scimba.outside_traces():
            return _assembly_at_stored(self)
        return self._assembly_scheme_pure(self, self.variables.dofsl)


class SpaceList(OneSpaceAccess):
    """What the multi-space FE and DG schemes share about their list of spaces.

    No field: the treedefs are the schemes' own.
    """

    #: ``(module, class)`` of the one-space subclass; set on the class a bare
    #: space (no list) turns into it.
    _MONO_SPACE: tuple = ()

    def __new__(cls, *args: Any, **kwargs: Any):
        """A single space given without a list builds the one-space subclass."""
        if cls.__dict__.get("_MONO_SPACE"):
            spaces = (
                args[1]
                if len(args) > 1
                else kwargs.get("variables_list", kwargs.get("variables"))
            )
            if spaces is not None and not isinstance(spaces, (list, tuple)):
                cls = cls._mono_class()
        return super().__new__(cls)

    @classmethod
    def _mono_class(cls) -> type:
        """The one-space subclass (imported on first use)."""
        module, name = cls._MONO_SPACE
        return getattr(importlib.import_module(module), name)

    def as_mono_space(self) -> Any:
        """This scheme under the one-array API, on the same data (a shallow copy).

        Returns:
            The scheme as the one-space subclass (itself if already one).

        Raises:
            ValueError: If the scheme has several spaces.
        """
        mono = self._mono_class()
        if isinstance(self, mono):
            return self
        if self.n_spaces != 1:
            raise ValueError(
                f"{type(self).__name__} has {self.n_spaces} spaces: the one-array "
                "API needs one."
            )
        out = copy.copy(self)
        out.__class__ = mono
        return out

    @property
    def n_spaces(self) -> int:
        """Number of spaces.

        Returns:
            ``len(variables_list)``.
        """
        return len(self.variables_list)

    @property
    def n_equations(self) -> int:
        """Number of equations.

        Returns:
            ``len(equation_spaces)``.
        """
        return len(self.equation_spaces)

    def _one_or_all(self, per_space: list) -> Any:
        """``per_space[0]`` for a one-space scheme, the list otherwise."""
        return per_space[0] if self.n_spaces == 1 else list(per_space)

    def _concat_dofs(self, dofsl_list: list) -> Any:
        """One flat vector from the per-space DOFs."""
        return scimba.xp.concatenate([d.reshape(-1) for d in dofsl_list])

    def _split_dofs(self, dofsl_flat: Any) -> list:
        """The per-space DOFs of a flat vector (static split, any input shape)."""
        parts = scimba.xp.split(dofsl_flat.reshape(-1), list(self._dof_splits))
        return [p.reshape(s) for p, s in zip(parts, self._dof_shapes)]

    def _resolve_key(self, key: str) -> list[tuple[int, str]]:
        """Which (space, side) pairs a boundary key applies to."""
        space, side = split_space_key(key)
        if space is None:
            return [(s, side) for s in range(self.n_spaces)]
        try:
            idx = int(space)
        except ValueError:
            raise KeyError(
                f"boundary key {key!r}: {space!r} is not a space index; "
                f"use '<i>/<side>' with i in 0..{self.n_spaces - 1}"
            ) from None
        if not 0 <= idx < self.n_spaces:
            raise KeyError(
                f"boundary key {key!r}: space {idx} out of range "
                f"(this scheme has {self.n_spaces})"
            )
        return [(idx, side)]

    def _initial_dofs(self) -> Any:
        """Zero DOFs, concatenated across all spaces."""
        return self._concat_dofs(
            [scimba.xp.zeros_like(v.dofsl) for v in self.variables_list]
        )

    def _store_dofs(self, dofsl_sol: Any) -> None:
        """Split the solution back into each space's variables."""
        for var, dofs in zip(self.variables_list, self._split_dofs(dofsl_sol)):
            var.dofsl = dofs


def one_array_dispatch(scheme_arg: int = 0) -> Callable:
    """Send a call to the one-array API when the scheme speaks it.

    The decorated function (the per-pair version) stays reachable as ``.core``.

    Args:
        scheme_arg: Position of the scheme among the arguments.

    Returns:
        The decorator.
    """

    def decorator(fn: Callable) -> Callable:
        name = fn.__name__

        @functools.wraps(fn)
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            scheme = args[scheme_arg] if len(args) > scheme_arg else None
            if getattr(scheme, "SINGLE_SPACE_API", False):
                return getattr(type(scheme), name)(*args, **kwargs)
            return fn(*args, **kwargs)

        wrapped.core = fn
        return wrapped

    return decorator


@scimba.jit
def _assembly_at_stored(scheme: Any) -> Any:
    """``scheme``'s residual at its stored DOFs, as one program."""
    return scheme._assembly_scheme_pure(scheme, scheme.variables.dofsl)

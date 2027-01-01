"""Support module to put functions as leaves of jax pytrees.

Two ways to batch a family of functions: a registry (:class:`AbstractFunctionalField`,
one function per member, chosen by a traced index) for unrelated functions, and
:class:`ParametricField` (one function, per-member parameters as data) for a
parametric family, evaluated once for the whole batch.
"""

from typing import Any, Callable

import numpy as np

import scimba
from scimba_jax.utils.scimba_pytree import ScimbaPytree, ValueEquality

NDARRAY_TYPE = scimba.Array


class AbstractFunctionalField(ScimbaPytree):
    """Abstract class for functional fields.

    Args:
        func: Function to be registered.
    """

    # static fields
    label: str = "abstract_functional_field"
    function_registry: list[Callable] = []
    branches: list[Callable] = []
    # non-static field
    func_id: NDARRAY_TYPE

    # @abstractmethod
    def __init__(self, func: Callable) -> None:
        self.func_id = scimba.xp.asarray(self.__class__.register(func))

    @classmethod
    def register(cls, func: Callable) -> int:
        """Register a function, or find it back if it is already there.

        Deduplicated by the function's identity, per class.

        Args:
            func: The function to register.

        Returns:
            The index of the function in the registry.
        """
        seen = cls.__dict__.get("_registered_ids")
        if seen is None:
            seen = {}
            cls._registered_ids = seen
        # Keyed by IDENTITY (the registry keeps the object alive, so its id is
        # stable): a callable pytree compares equal to another of the same
        # structure whatever its leaves, so keying by the object itself gave
        # every member of a family the index 0 -- the batch silently read the
        # first member (measured on the Geo-FNO disk example: 0.57 against 0.088).
        known = seen.get(id(func))
        if known is not None:
            return known
        fid = len(cls.function_registry)
        cls.function_registry.append(func)
        cls.branches.append((lambda fn: lambda *args: fn(*args))(func))
        seen[id(func)] = fid
        return fid

    # @abstractmethod
    def __call__(self, *args: Any) -> Any:
        """Evaluates the correspondig function at args."""
        # version without cached branches
        # branches = [
        # (lambda fn: lambda *args: fn(*args))(fn) for fn in self.function_registry
        # ]
        # return scimba.lax.switch(self.func_id, branches, *args)
        # version with cached branches
        return scimba.lax.switch(self.func_id, self.branches, *args)

    def __repr__(self) -> str:
        """String representation."""
        string = f"{self.__class__.__name__}: {self.label}, "
        string += f"{self.func_id}/{len(self.function_registry)}"
        return string


# class TypingFunctionalField(AbstractFunctionalField):
#     label: str = "default"
#     function_registry: list[Callable] = []
#     branches: list[Callable] = []

#     def __init__(self):
#         self.func_id = scimba.xp.asarray(-1)


class FixedFunction(ValueEquality, ScimbaPytree):
    """One fixed function, as a pytree node without leaves.

    Two instances are equal when they hold the same function object.

    Args:
        func: The function.
    """

    def __init__(self, func: Callable):
        self.func = func

    def __call__(self, *args: Any) -> Any:
        """Evaluate the function."""
        return self.func(*args)


def _as_leaf(value: Any) -> Any:
    """Turn a numeric Python scalar or numpy value into an array leaf.

    Args:
        value: One leaf of the parameter pytree.

    Returns:
        An array for ``int``, ``float``, ``complex`` (not ``bool``) and numpy
        values, the value itself otherwise.
    """
    if isinstance(value, (bool, np.bool_)):
        return value
    if isinstance(value, (int, float, complex, np.number, np.ndarray)):
        return scimba.xp.asarray(value)
    return value


class ParametricField(ScimbaPytree):
    """A member of a parametric family of functions: ``func(params, *args)``.

    The parametric counterpart of :class:`AbstractFunctionalField`: when the
    members of a family differ only by data (a series' coefficients, a centre,
    an amplitude), give the family ONE function and each member its
    parameters. The function is static (compared by identity: share the same
    function object across the family), the parameters are the pytree's
    leaves, so a batch of models stacks them and the batch is evaluated once
    under vmap. A registry of functions is evaluated branch by branch instead
    (``lax.switch`` on a batched index computes every branch).

    Args:
        func: ``func(params, *args)``, the family.
        params: This member's parameters, a pytree of arrays. Python numbers
            and numpy arrays are converted to array leaves (otherwise they would
            be static and a batch would keep the first member's value).
    """

    def __init__(self, func: Callable, params: Any) -> None:
        self.func = func
        # numeric Python scalars and numpy arrays have no pytree leaf (or sit in
        # the static aux_data): ``create_batch`` would silently keep member 0's
        # value for the whole batch. Make every numeric parameter a leaf.
        self.params = scimba.tree_util.tree_map(_as_leaf, params)

    def __call__(self, *args: Any) -> Any:
        """Evaluate the member at ``args``."""
        return self.func(self.params, *args)

    def __repr__(self) -> str:
        """String representation."""
        name = getattr(self.func, "__name__", type(self.func).__name__)
        return f"{type(self).__name__}({name})"


def make_functional_field_class(
    functional_field_label: str,
) -> type[AbstractFunctionalField]:
    """Create a functional field class.

    Args:
        functional_field_label: the custom label of the class.

    Returns:
        the new functional field class.
    """

    class NewFunctionalField(AbstractFunctionalField):
        """A new functional field class."""

        # static fields
        label: str = functional_field_label
        function_registry: list[Callable] = []
        branches: list[Callable] = []

        # def __init__(self, func: Callable):
        # self.func_id = scimba.xp.asarray(self.__class__.register(func))

        # def __call__(self, *args: Any) -> Any:
        #     branches = [
        #         (lambda fn: lambda *args: fn(*args))(fn)
        #         for fn in self.function_registry
        #     ]
        #     return scimba.lax.switch(self.func_id, branches, *args)

    return NewFunctionalField


if __name__ == "__main__":  # pragma: no cover
    N_query = 100

    xs = scimba.xp.linspace(0, 1, N_query)
    mu = scimba.xp.linspace(0, 1, N_query)
    xs = xs[:, None]
    mu = mu[:, None]

    def evaluate(func: Callable, *args: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Dummy.

        Args:
            func: dummy.
            *args: dummy.

        Returns:
            dummy
        """
        return func(*args)

    vmap_x = scimba.vmap(evaluate, in_axes=(None, 0, 0))
    vmap_x_f = scimba.vmap(vmap_x, in_axes=(0, None, None))
    j_vmap_x_f = scimba.jit(vmap_x_f)

    vmap_f = scimba.vmap(evaluate, in_axes=(0, None, None))
    vmap_f_x = scimba.vmap(vmap_f, in_axes=(None, 0, 0))
    j_vmap_f_x = scimba.jit(vmap_f_x)

    SourceClass = make_functional_field_class("source")

    B_total = 10
    functions = [
        lambda x, mu, i=i: scimba.xp.sin((i + 1) * scimba.xp.pi * x * mu)
        for i in range(B_total)
    ]
    funcs = [SourceClass(fn) for fn in functions]
    functree = scimba.tree_util.tree_map(lambda *xs: scimba.xp.stack(xs), *funcs)

    print(funcs[0])
    print(funcs[1])

    print("vmap_x_f(functree, xs).shape", vmap_x_f(functree, xs, mu).shape)
    print("j_vmap_x_f(functree, xs).shape", j_vmap_x_f(functree, xs, mu).shape)
    print("vmap_f_x(functree, xs).shape", vmap_f_x(functree, xs, mu).shape)
    print("j_vmap_f_x(functree, xs).shape", j_vmap_f_x(functree, xs, mu).shape)

    witness_x_f = scimba.xp.stack([scimba.vmap(f)(xs, mu) for f in functions], axis=0)
    witness_f_x = scimba.xp.transpose(witness_x_f, axes=(1, 0, 2))

    assert scimba.xp.allclose(vmap_x_f(functree, xs, mu), witness_x_f)
    assert scimba.xp.allclose(vmap_f_x(functree, xs, mu), witness_f_x)

    TestClass = make_functional_field_class("test")
    C_total = 20
    functions2 = [
        lambda x, mu, i=i: scimba.xp.cos((i + 1) * scimba.xp.pi * x * mu)
        for i in range(C_total)
    ]
    funcs2 = [TestClass(fn) for fn in functions2]
    functree2 = scimba.tree_util.tree_map(lambda *xs: scimba.xp.stack(xs), *funcs2)

    witness_x_f = scimba.xp.stack([scimba.vmap(f)(xs, mu) for f in functions2], axis=0)
    witness_f_x = scimba.xp.transpose(witness_x_f, axes=(1, 0, 2))

    assert scimba.xp.allclose(vmap_x_f(functree2, xs, mu), witness_x_f)
    assert scimba.xp.allclose(vmap_f_x(functree2, xs, mu), witness_f_x)

    print(funcs2[0])
    print(funcs2[1])

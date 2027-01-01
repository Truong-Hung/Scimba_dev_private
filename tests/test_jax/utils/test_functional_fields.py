from dataclasses import dataclass

import pytest

import scimba
from scimba_jax.utils.functional_fields import (
    # NDARRAY_TYPE,
    FixedFunction,
    ParametricField,
    make_functional_field_class,
)


def test_make_functional_field_register():
    TestClass = make_functional_field_class("test")
    assert isinstance(TestClass, type)
    assert len(TestClass.function_registry) == 0
    assert TestClass.label == "test"

    def f_0(x):
        return x

    def f_1(x):
        return 2 * x

    assert TestClass.register(f_0) == 0
    assert TestClass.register(f_1) == 1
    assert len(TestClass.function_registry) == 2
    assert TestClass.function_registry[0] is f_0
    assert TestClass.function_registry[1] is f_1

    SourceClass = make_functional_field_class("source")
    assert isinstance(SourceClass, type)
    assert len(SourceClass.function_registry) == 0
    assert SourceClass.label == "source"

    def f_3(x, mu):
        return 3 * x * mu

    assert SourceClass.register(f_3) == 0
    assert len(SourceClass.function_registry) == 1
    assert SourceClass.function_registry[0] is f_3

    assert len(TestClass.function_registry) == 2
    assert TestClass.function_registry[0] is f_0
    assert TestClass.function_registry[1] is f_1

    # try to re-register
    assert TestClass.register(f_0) == 0

    # an unhashable callable is deduplicated too: the registry keys by identity
    @dataclass
    class _Scaled:
        # A non-frozen dataclass sets __hash__ = None: an unhashable callable.
        a: float

        def __call__(self, x):
            return self.a * x

    scaled = _Scaled(2.0)
    assert TestClass.register(scaled) == 2
    assert TestClass.register(scaled) == 2
    assert TestClass.register(_Scaled(2.0)) == 3  # equal, but another object
    assert len(TestClass.function_registry) == 4
    assert TestClass.function_registry[2] is scaled


def test_functional_field_ravel_pytree():
    """Test compatibility with scimba.ravel."""
    TestClass = make_functional_field_class("test")
    B_total = 10
    functionsT = [
        lambda x, i=i: scimba.xp.sin((i + 1) * scimba.xp.pi * x) for i in range(B_total)
    ]
    funcsT = [TestClass(fn) for fn in functionsT]

    params, unravel = scimba.ravel(funcsT[1])
    params_scaled = params * 0.9
    new_proj = unravel(params_scaled)
    print(funcsT[1])
    print(new_proj)

    assert isinstance(new_proj, TestClass)

    with pytest.raises(TypeError):
        new_proj(scimba.xp.array(0.0))


def test_fixed_function_call():
    def f_0(x):
        return x

    f = FixedFunction(f_0)
    x = scimba.random.normal(scimba.random.key(0), (10,))
    assert scimba.xp.all(f(x) == f_0(x))


def _family(params, x):
    """A parametric family: a sine series with the given coefficients."""
    modes = scimba.xp.arange(1, params.shape[0] + 1)
    return scimba.xp.sum(params * scimba.xp.sin(scimba.xp.pi * modes * x[0]))[None]


def test_parametric_members_share_one_structure_and_batch_as_data():
    """Members of a family stack as a batch (as create_batch does) and the
    batch evaluates every member at once, without one branch per member."""
    members = [
        ParametricField(_family, scimba.xp.asarray(c))
        for c in ([1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.5, 0.5, -1.0])
    ]
    structures = {scimba.tree_util.tree_structure(m) for m in members}
    assert len(structures) == 1
    _, treedef = scimba.tree_util.tree_flatten(members[0])
    leaves = [scimba.tree_util.tree_flatten(m)[0] for m in members]
    batch = scimba.tree_util.tree_unflatten(
        treedef, [scimba.xp.stack(column) for column in zip(*leaves)]
    )
    x = scimba.xp.asarray([0.3])
    got = scimba.vmap(lambda member: member(x))(batch)
    expected = scimba.xp.stack([m(x) for m in members])
    assert scimba.xp.allclose(got, expected)


def test_numeric_parameters_given_as_python_or_numpy_are_leaves():
    """Python floats and numpy arrays used to sit outside the leaves, so
    create_batch silently reused member 0 for every member."""
    import numpy as np

    for make in (lambda c: tuple(c), lambda c: np.asarray(c), lambda c: float(c[0])):
        members = [ParametricField(_scale, make(c)) for c in ([1.0, 2.0], [3.0, 4.0])]
        assert all(len(scimba.tree_util.tree_leaves(m)) >= 1 for m in members)
        batch = scimba.tree_util.tree_map(lambda *a: scimba.xp.stack(a), *members)
        got = scimba.vmap(lambda m: m(scimba.xp.asarray(1.0)))(batch)
        want = scimba.xp.stack([m(scimba.xp.asarray(1.0)) for m in members])
        assert scimba.xp.allclose(got, want)
        assert not scimba.xp.allclose(got[0], got[1])


def _scale(params, x):
    """Sum of the parameters times x."""
    return scimba.xp.sum(scimba.xp.asarray(params)) * x


def test_a_residual_takes_a_parametric_source():
    from scimba_jax.domains.meshless_domains.domains_1d import Segment1D
    from scimba_jax.physical_models.abstract_residuals import InteriorResidual

    class Residual(InteriorResidual):
        def construct_residual(self, *vars):
            return vars[0]

    field = ParametricField(_family, scimba.xp.asarray([1.0, 2.0]))
    residual = Residual(domain=Segment1D((0.0, 1.0)), f_rhs=field)
    assert residual.f_rhs is field

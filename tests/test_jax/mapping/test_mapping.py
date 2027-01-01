"""Unit tests for scimba_jax.mapping.mapping module."""

import scimba
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.nonlinear_approximation.networks.structure_preserving_nets.invertible_nn import (  # noqa E501
    InvertibleNet,
)


class _ScaleNet(InvertibleNet):
    """Smallest dynamic mapping there is: x -> a x, with a trainable."""

    a: scimba.xp.ndarray

    def __init__(self, a):
        super().__init__(size=1, conditional_size=0, layers_list=[])
        self.a = a

    def __call__(self, x):
        return x * self.a

    def backward(self, y):
        return y / self.a


# =============================================================================
# InvertibleFunction tests
# =============================================================================


# =============================================================================
# Mapping tests
# =============================================================================


def test_mapping_setitem():
    """Test Mapping __setitem__ method."""

    def f1(x):
        return x + 1.0

    def f1_inv(x):
        return x - 1.0

    def f2(x):
        return x * 2.0

    def f2_inv(x):
        return x / 2.0

    def f3(x):
        return x**2

    def f3_inv(x):
        return scimba.xp.sqrt(x)

    inv_func1 = InvertibleFunction(f1, f1_inv)
    inv_func2 = InvertibleFunction(f2, f2_inv)
    inv_func3 = InvertibleFunction(f3, f3_inv)

    mapping = Mapping([inv_func1, inv_func2])

    # Replace first element
    mapping[0] = inv_func3
    assert mapping[0] is inv_func3
    assert mapping[1] is inv_func2

    # Replace second element
    mapping[1] = inv_func1
    assert mapping[0] is inv_func3
    assert mapping[1] is inv_func1

    # Test negative indexing
    mapping[-1] = inv_func2
    assert mapping[1] is inv_func2


def test_mapping_local_inverse_mapping():
    """Test Mapping local_inverse_mapping method."""

    # Define simple invertible functions
    def f1(x):
        return x + 1.0

    def f1_inv(x):
        return x - 1.0

    def f2(x):
        return x * 2.0

    def f2_inv(x):
        return x / 2.0

    inv_func1 = InvertibleFunction(f1, f1_inv)
    inv_func2 = InvertibleFunction(f2, f2_inv)

    mapping = Mapping([inv_func1, inv_func2])

    # Test with 1D array (single point)
    # y = [4.0], f1_inv(f2_inv([4.0])) = f1_inv([2.0]) = [1.0]
    y = scimba.xp.array([4.0])
    result = mapping.local_inverse_mapping(y)
    expected = scimba.xp.array([1.0])
    assert scimba.xp.allclose(result, expected)

    # Test with vector
    y = scimba.xp.array([4.0, 6.0, 8.0])
    result = mapping.local_inverse_mapping(y)
    # f1_inv(f2_inv([4,6,8])) = f1_inv([2,3,4]) = [1,2,3]
    expected = scimba.xp.array([1.0, 2.0, 3.0])
    assert scimba.xp.allclose(result, expected)

    # Test composition: local_inverse_mapping(local_mapping(x)) == x
    x = scimba.xp.array([1.0, 2.0, 3.0])
    y = mapping.local_mapping(x)
    x_recovered = mapping.local_inverse_mapping(y)
    assert scimba.xp.allclose(x_recovered, x)


def test_mapping_local_det_jac_composition():
    """Test determinant of Jacobian for composition."""
    # f1(x,y) = [2, 3] * x (element-wise), det(J1) = 2*3 = 6
    # f2(x,y) = x + [1, 2], det(J2) = 1*1 = 1
    # det(J_total) = det(J2 * J1) = det(J2) * det(J1) = 6

    def f1(x):
        return scimba.xp.array([2.0, 3.0]) * x

    def f1_inv(x):
        return scimba.xp.array([1.0 / 2.0, 1.0 / 3.0]) * x

    def f2(x):
        return x + scimba.xp.array([1.0, 2.0])

    def f2_inv(x):
        return x - scimba.xp.array([1.0, 2.0])

    inv_func1 = InvertibleFunction(f1, f1_inv)
    inv_func2 = InvertibleFunction(f2, f2_inv)

    mapping = Mapping([inv_func1, inv_func2])

    # Use shape (1, 2) for batch of 1 point with dim=2
    x = scimba.xp.array([[1.0, 2.0]])
    det_J, x_mapped = mapping.local_det_jac(x)

    assert scimba.xp.allclose(det_J, scimba.xp.array([6.0]))
    # x_mapped = f2(f1([[1,2]])) = f2([[2,6]]) = [[3,8]]
    assert scimba.xp.allclose(x_mapped, scimba.xp.array([[3.0, 8.0]]))


# =============================================================================
# Pytree tests for Mapping
# =============================================================================


def test_mapping_flatten_exposes_only_learnable_leaves():
    """Analytic mappings carry no leaves; a dynamic one carries its arrays.

    Asserted through the public pytree API rather than through the shape of
    aux_data: how the split is recorded is Mapping's business, what matters is
    that an optimizer sees exactly the dynamic parameters.
    """
    analytic = Mapping([InvertibleFunction(lambda x: x + 1.0, lambda x: x - 1.0)])
    assert scimba.tree_util.tree_leaves(analytic) == []

    dynamic = Mapping([_ScaleNet(scimba.xp.array([2.0]))])
    leaves = scimba.tree_util.tree_leaves(dynamic)
    assert len(leaves) == 1
    assert scimba.xp.allclose(leaves[0], scimba.xp.array([2.0]))


def test_mapping_structure_is_stable_under_placeholder_leaves():
    """The tree structure must not depend on what the leaves *are*.

    Regression test. Mapping used to decide, at every flatten, whether each
    entry was dynamic by inspecting its value. During a ``custom_vjp``
    backward JAX refills a tree with placeholder objects and re-flattens it; the
    dynamic mapping was then judged static, moved out of the children, and the
    structure no longer matched the primal's -- so any gradient reaching a
    mesh mapping died with a "bwd output structure" error, which is what broke
    every dynamic-mapping example.
    """
    mapping = Mapping(
        [
            InvertibleFunction(lambda x: x + 1.0, lambda x: x - 1.0),
            _ScaleNet(scimba.xp.array([2.0])),
        ]
    )
    leaves, treedef = scimba.tree_util.tree_flatten(mapping)
    refilled = scimba.tree_util.tree_unflatten(treedef, [object() for _ in leaves])
    assert scimba.tree_util.tree_structure(refilled) == treedef

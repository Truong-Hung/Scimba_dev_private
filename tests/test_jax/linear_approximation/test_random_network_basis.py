"""The random-feature bases: values, shapes, the partition of unity, what trains.

Three centres, two dimensions: the smallest input that still exercises the
per-centre indexing, the vector repeat and the trainable declarations.
"""

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.kernel_basis import KernelBasis
from scimba_jax.linear_approximation.basis.kernel_function import GaussianKernel
from scimba_jax.linear_approximation.basis.random_network_basis import (
    DeepBasis,
    RandomFeaturePOUBasis,
    RandomFeaturesBasis,
    _pou_window_1d,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (
    auto_partition,
)

KEY = scimba.random.key(0)

CENTERS = np.array([[0.2, 0.2], [0.5, 0.7], [0.8, 0.3]])
X = scimba.xp.array([0.4, 0.6])


def _n_active(tree):
    active, _ = auto_partition(tree)
    return sum(
        int(scimba.xp.size(leaf)) for leaf in scimba.tree_util.tree_leaves(active)
    )


def test_random_features_basis_is_the_activated_affine_map_per_centre():
    basis = RandomFeaturesBasis(
        dim=2, output_dim=1, centers=CENTERS, scale=0.3, activation="tanh", key=KEY
    )
    assert basis.nb_centers == 3
    for i in range(3):
        expected = scimba.xp.tanh(
            scimba.xp.dot(basis.w[i], X - CENTERS[i]) / 0.3 + basis.b[i]
        )
        assert np.allclose(basis(i, X), expected, atol=1e-14)
    assert np.allclose(basis.kernel_function(X, None, 1), basis(1, X))
    vec = RandomFeaturesBasis(
        dim=2, output_dim=3, centers=CENTERS, key=KEY, basis_type="vec"
    )
    out = vec(0, X)
    assert out.shape == (3,) and np.allclose(out, out[0])


def test_what_trains_is_what_was_declared():
    """The door rule: a feature is active iff its flag says so, centres apart."""
    fixed = RandomFeaturesBasis(dim=2, output_dim=1, centers=CENTERS, key=KEY)
    assert _n_active(fixed) == 0
    features = RandomFeaturesBasis(
        dim=2, output_dim=1, centers=CENTERS, key=KEY, learnable_features_bool=True
    )
    assert _n_active(features) == 3 * 2 + 3  # w and b
    everything = RandomFeaturesBasis(
        dim=2,
        output_dim=1,
        centers=CENTERS,
        key=KEY,
        learnable_features_bool=True,
        learnable_center_bool=True,
    )
    assert _n_active(everything) == 3 * 2 + 3 + 3 * 2


def test_the_pou_window_is_one_inside_zero_outside_and_smooth_between():
    t = scimba.xp.array([-2.0, -1.25, -1.0, -0.5, 0.0, 0.5, 1.0, 1.25, 2.0])
    w = _pou_window_1d(t)
    assert np.allclose(w, [0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 0.5, 0.0, 0.0], atol=1e-12)
    # continuous at the joints: values match from both sides
    for edge in (-1.25, -0.75, 0.75, 1.25):
        left, right = (
            _pou_window_1d(scimba.xp.array(edge - 1e-9)),
            _pou_window_1d(scimba.xp.array(edge + 1e-9)),
        )
        assert abs(float(left) - float(right)) < 1e-6


def test_pou_basis_counts_patches_times_features_and_vanishes_far_from_a_patch():
    basis = RandomFeaturePOUBasis(
        dim=2,
        output_dim=1,
        centers=CENTERS,
        radii=0.3,
        n_features_per_patch=2,
        activation="tanh",
        key=KEY,
    )
    assert basis.nb_centers == 3 * 2  # patches x features per patch
    far = scimba.xp.array([5.0, 5.0])  # outside every patch window
    for i in range(basis.nb_centers):
        assert float(scimba.xp.max(scimba.xp.abs(basis(i, far)))) == 0.0
    assert (
        float(scimba.xp.max(scimba.xp.abs(basis(0, scimba.xp.asarray(CENTERS[0])))))
        > 0.0
    )


def test_deep_basis_has_one_output_per_basis_function_and_trains_its_network():
    basis = DeepBasis(
        dim=2, output_dim=1, n_basis=4, hidden_sizes=[3], key=KEY, basis_type="scalar"
    )
    values = scimba.xp.stack([basis(i, X) for i in range(4)])
    assert values.shape[0] == 4 and not np.allclose(values, values[0])
    assert _n_active(basis) > 0


def test_pou_weight_scale_scales_the_drawn_features():
    """``weight_scale`` multiplies the drawn ``k_nj`` and ``b_nj``, nothing else."""
    kwargs = dict(
        dim=2,
        output_dim=1,
        centers=CENTERS,
        radii=0.4,
        n_features_per_patch=4,
        key=KEY,
        basis_type="scalar",
    )
    plain = RandomFeaturePOUBasis(**kwargs)
    scaled = RandomFeaturePOUBasis(weight_scale=3.0, **kwargs)
    assert np.allclose(scaled.w, 3.0 * plain.w, atol=1e-14)
    assert np.allclose(scaled.b, 3.0 * plain.b, atol=1e-14)
    assert _n_active(scaled) == 0
    values = scimba.jit(scaled.all_values)(X)
    assert np.allclose(values, [scaled(i, X) for i in range(12)], atol=1e-14)


@pytest.mark.parametrize(
    "make",
    [
        lambda: KernelBasis(2, 1, GaussianKernel(), CENTERS, basis_type="scalar"),
        lambda: DeepBasis(2, 1, 3, hidden_sizes=[3], key=KEY, basis_type="scalar"),
        lambda: RandomFeaturesBasis(2, 1, CENTERS, key=KEY, basis_type="scalar"),
        lambda: RandomFeaturePOUBasis(2, 1, CENTERS, 0.4, 2, basis_type="scalar"),
    ],
)
def test_the_derivative_is_the_jacobian_of_the_value(make):
    """``_PointBasis.derivative``: one rule for the kernel and the random bases."""
    basis = make()
    for i in range(3):
        jac = scimba.jacfwd(lambda x, i=i: basis(i, x))(X)
        assert np.allclose(basis.derivative(i, X), jac, atol=1e-14)

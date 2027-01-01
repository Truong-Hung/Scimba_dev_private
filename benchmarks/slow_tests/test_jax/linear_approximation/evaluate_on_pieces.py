import numpy as np
from test_jax.linear_approximation.test_evaluate_on_pieces import (
    _interior,
    container,
    xp,
)

import scimba


def bench_a_set_of_points_per_patch_and_ragged_lists(container):
    variables = container.variables
    n_patches = len(container.schemes)
    per_patch = xp.stack([_interior(11, seed=p) for p in range(n_patches)])
    x, u = variables.evaluate_on_pieces(per_patch)
    xs_list, us_list = variables.evaluate_on_pieces(list(per_patch))
    for p in range(n_patches):
        np.testing.assert_allclose(np.asarray(xs_list[p]), np.asarray(x[p]))
        np.testing.assert_allclose(np.asarray(us_list[p]), np.asarray(u[p]))
    # lists of different lengths per patch, here the cell midpoints
    sets = variables.cell_sample_points(2)
    lengths = {int(s.shape[0]) for s in sets}
    assert len(sets) == n_patches and min(lengths) > 0
    ragged = [s[: 3 + p] for p, s in enumerate(sets)]
    xs, us = variables.evaluate_on_pieces(ragged)
    for p in range(n_patches):
        assert xs[p].shape[0] == us[p].shape[0] == 3 + p
    for p in (0, n_patches - 1):  # one compile per distinct length
        single = variables.evaluate_on_pieces(ragged[p])
        np.testing.assert_allclose(np.asarray(xs[p]), np.asarray(single[0][p]))
        np.testing.assert_allclose(np.asarray(us[p]), np.asarray(single[1][p]))


def bench_the_chunked_global_evaluate_is_the_same(container):
    points = container.variables.evaluate_on_pieces(_interior(10, seed=2))[0]
    points = xp.asarray(np.asarray(points).reshape(-1, 2))
    n = int(points.shape[0])
    whole = np.asarray(container.variables.evaluate(points, chunk=n))
    for chunk in (7, 64, None):
        part = container.variables.evaluate(points, chunk=chunk)
        np.testing.assert_allclose(np.asarray(part), whole, atol=1e-13)
    jitted = scimba.jit(lambda y: container.variables.evaluate(y, chunk=7))(points)
    np.testing.assert_allclose(np.asarray(jitted), whole, atol=1e-13)
    located = container.block_mesh.locate(points, chunk=5)
    reference = container.block_mesh.locate(points, chunk=n)
    for a, b in zip(located[:2], reference[:2]):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def bench_per_piece_equals_the_global_evaluate(container):
    variables = container.variables
    xi = _interior(40)
    x, u = variables.evaluate_on_pieces(xi)
    n_patches = len(container.schemes)
    assert x.shape == (n_patches, 40, 2) and u.shape == (n_patches, 40, 1)
    flat = np.asarray(x).reshape(-1, 2)
    reference = np.asarray(variables.evaluate(xp.asarray(flat)))
    np.testing.assert_allclose(np.asarray(u).reshape(-1, 1), reference, atol=1e-10)

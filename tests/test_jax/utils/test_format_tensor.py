"""Tests for the shaping of evaluation outputs before losses are formed.

``_normalize_shape`` gives an output its component axis, and ``_make_tuple``
splits it per equation.

The function pairs the left- and right-hand sides of a residual, so what it
must guarantee is that two spellings of the *same* quantity come out with the
same number of components and the same shape. A residual returning ``(N,)``
and one returning ``(N, 1)`` both describe one equation over N points, and an
``f_rhs`` returning a scalar per point yields ``(N,)`` while the residual it is
subtracted from yields ``(N, 1)``.

Regression guard: this used to be written with ``scimba.xp.atleast_2d``, which
*prepends* an axis, turning ``(N,)`` into ``(1, N)``. The split on the last
axis then produced N components of shape ``(1, 1)`` -- the batch axis had
become the component axis -- and everything past index ``size - 1`` was
silently dropped downstream. See scimba issue #470.
"""

import pytest

import scimba
from scimba_jax.utils.format_tensor import _make_tuple, _normalize_shape


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ((), (1, 1)),  # a bare scalar: one point, one component
        ((5,), (5, 1)),  # N points, one component
        ((0,), (0, 1)),  # empty sample
        ((5, 1), (5, 1)),  # already shaped
        ((5, 3), (5, 3)),  # N points, three components
        ((2, 5, 3), (2, 5, 3)),  # batched, left alone
    ],
)
def test_normalize_shape_adds_the_component_axis(given, expected):
    """Shapes are completed to at least 2-D, never beyond."""
    x = scimba.xp.zeros(given)

    assert _normalize_shape(x).shape == expected


def test_normalize_shape_keeps_the_batch_axis_first():
    """The added axis goes last, so the batch axis stays leading.

    This is the #470 regression in its simplest form: ``scimba.xp.atleast_2d`` would
    return ``(1, 5)`` here, turning N points into N components.
    """
    x = scimba.xp.arange(5.0)
    out = _normalize_shape(x)

    assert out.shape == (5, 1)
    assert scimba.xp.array_equal(out[:, 0], x)


def test_flat_input_is_one_component_not_one_per_point():
    """``(N,)`` is one equation over N points, not N equations.

    This is the #470 regression: ``atleast_2d`` used to return N components of
    shape ``(1, 1)`` here.
    """
    x = scimba.xp.arange(5.0)
    out = _make_tuple(x, True)

    assert len(out) == 1
    assert out[0].shape == (5, 1)
    assert scimba.xp.array_equal(out[0], x[:, None])


@pytest.mark.parametrize(
    "x",
    [scimba.xp.asarray(3.0)],
)
def test_single_loss_returns_the_input_untouched(x):
    """With ``one_loss_by_equation=False`` nothing is split or reshaped."""
    out = _make_tuple(x, False)

    assert len(out) == 1
    assert out[0].shape == x.shape
    assert scimba.xp.array_equal(out[0], x)


@pytest.mark.parametrize("one_loss_by_equation", [True])
def test_tuples_pass_through(one_loss_by_equation):
    """A caller that already split its output keeps control of it.

    ⚠ The elements are returned exactly as given, so this is the one spelling
    whose shapes are *not* normalised: a tuple of ``(N,)`` arrays stays ``(N,)``
    and will broadcast against a ``(N, 1)`` counterpart. Supplying a ``(N, k)``
    array is the sound way to give k components.
    """
    given = (scimba.xp.arange(5.0), scimba.xp.ones((5,)))
    out = _make_tuple(given, one_loss_by_equation)

    assert out is given

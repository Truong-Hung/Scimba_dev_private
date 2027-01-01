"""Finite-basis approximation spaces (FBPINNs): N sub-models blended by a window.

Window builders: :func:`make_cartesian_window_function` for a box grid,
:func:`make_mesh_window_function` for a macro-mesh, :func:`make_ball_window_function`.
"""

import itertools
from typing import Any, Callable

import scimba
from scimba_jax.mapping.macro_mesh import MacroMesh
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa: E501
    PARAMVEC_FUNC_TYPE,
    ApproximationSpace,
    default_post_processing,
    default_pre_processing,
    typed_variable,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam import ParamFunction
from scimba_jax.nonlinear_approximation.networks.scimba_module import ScimbaModule

__all__ = [
    "DEFAULT_OVERLAP",
    "FiniteBasisApproximationSpace",
    "NormalizedWindows",
    "default_window_function",
    "make_ball_window_function",
    "make_cartesian_window_function",
    "make_mesh_window_function",
    "make_ring_window_function",
]

DEFAULT_OVERLAP = 1.5


def _raised_cosine_bump(t: scimba.xp.ndarray, overlap: float) -> scimba.xp.ndarray:
    """Raised-cosine bump on the reference unit cell, zero outside the overlap."""
    center, width = 0.5, 0.5 * overlap
    in_support = (center - width < t) & (t < center + width)
    return (1.0 + scimba.xp.cos(scimba.xp.pi * (t - center) / width)) ** 2 * in_support


def default_window_function(x: scimba.xp.ndarray, i: int) -> scimba.xp.ndarray:
    """Placeholder window function, rejected by ``create_variables``.

    Args:
        x: A point (or batch of points), any shape.
        i: The subdomain index (unused).

    Returns:
        An array of ones, the same shape as ``x``.
    """
    return scimba.xp.ones_like(x)


class NormalizedWindows:
    """Partition-of-unity windows built from all raw bumps at once.

    ``windows(x, i)`` is window ``i`` (the window-function contract of the
    space); ``windows.each(x)`` and ``windows.all(x)`` give every window,
    normalized once, as a list or an array.

    Args:
        raw_windows: ``raw_windows(x) -> list``, every raw bump at the point.
    """

    def __init__(self, raw_windows: Callable):
        self.raw_windows = raw_windows

    def each(self, *args: Any) -> list[scimba.xp.ndarray]:
        """Every window at the point, as a list.

        Args:
            *args: The point, as the window function receives it.

        Returns:
            The ``n_subdomains`` normalized windows.
        """
        raw = self.raw_windows(*args)
        total = sum(raw)
        return [r / total for r in raw]

    def all(self, *args: Any) -> scimba.xp.ndarray:
        """Every window at the point, as an array.

        Args:
            *args: The point, as the window function receives it.

        Returns:
            The normalized windows, ``(n_subdomains, ...)``.
        """
        return scimba.xp.stack(self.each(*args))

    def __call__(self, *args: Any) -> scimba.xp.ndarray:
        """Window ``i`` at the point.

        Args:
            *args: The point, then the subdomain index ``i``.

        Returns:
            The normalized window ``i``.
        """
        *point, i = args
        return self.each(*point)[i]


class FiniteBasisApproximationSpace(ApproximationSpace):
    """An approximation space for FBPINNs: N per-subdomain models, window-blended.

    Each variable is ``sum_j model_j(*args) * window_function(*args, j)``; the
    window is not normalized here.

    Args:
        dims: A dictionary specifying the dimensions of input variables
            (e.g., {"x": 2, "t": 1, "mu": 0}).
        list_models: A list of tuples, each a list of per-subdomain models
            (same length for every variable), their shared type, and size.
        window_function: ``window_function(*args, i) -> array``, the weight
            of subdomain ``i`` at the point. Required.
        model_type: The type of the model (e.g., "x_mu").
        pre_processing: Pre-processing function(s). If only one is given, it is
            used for all models. Default to default_pre_processing.
        post_processing: Post-processing function(s). If only one is given, it is
            used for all models. Default to default_post_processing.
    """

    window_function: Callable = default_window_function

    def __init__(
        self,
        dims: dict[str, int] = {},
        list_models: list[tuple[ScimbaModule, str, int | None]] = [],
        window_function: Callable = default_window_function,
        model_type: str = "x_mu",
        pre_processing: Callable | list[Callable] = [default_pre_processing],
        post_processing: Callable | list[Callable] = [default_post_processing],
    ):
        super().__init__(
            dims,
            list_models,
            model_type,
            pre_processing,
            post_processing,
        )

        self.window_function = window_function

    def compute_ndof(self) -> int:
        """Total number of degrees of freedom.

        Returns:
            The total number of degrees of freedom.
        """
        return sum(m_i.ndof() for m in self.models for m_i in m)

    def _windows(self, *args: Any) -> Any:
        """Every window at the point, normalized once when the windows allow it."""
        if isinstance(self.window_function, NormalizedWindows):
            return self.window_function.each(*args)
        n = len(self.models[0])
        return [self.window_function(*args, j) for j in range(n)]

    def create_variables(self) -> tuple[PARAMVEC_FUNC_TYPE, ...]:
        """Construct the variables as ParamFunction of the models.

        Returns:
            The variables of the models.
        """
        assert self.window_function is not default_window_function, (
            "window_function must be provided to create variables in "
            + "FiniteBasisApproximationSpace"
        )

        nb_subdomains = len(self.models[0])
        assert all(len(m) == nb_subdomains for m in self.models), (
            "All models must have the same number of subdomains"
        )

        variables: tuple[ParamFunction, ...] = tuple()
        for i, (type_var, size) in enumerate(zip(self.types_models, self.size_models)):
            var = ParamFunction(
                self.dims,
                lambda space, *args, i=i: sum(
                    model(*args) * w
                    for model, w in zip(space.models[i], self._windows(*args))
                ),
                self.model_type,
            )
            pre, post = self.pre_processings[i], self.post_processings[i]
            variables += (typed_variable(var, pre, post, type_var, size),)

        return variables


def make_cartesian_window_function(
    bounds: list[tuple[float, float]],
    n_subdomains_per_axis: int,
    overlap: float = DEFAULT_OVERLAP,
):
    """Build FBPINN window functions on a tensor-product grid of subdomains.

    One normalized raised-cosine bump per grid cell, ``i`` in row-major order.

    Args:
        bounds: ``(low, high)`` per axis (a length-1 list in 1D).
        n_subdomains_per_axis: Number of equal subdomains along each axis.
        overlap: >1 widens each bump past its own cell, in cell widths.

    Returns:
        ``(window_function, n_subdomains)``; ``window_function(x, i)`` is
        pointwise, ``x`` a bare scalar in 1D and an array in 2D+, and
        ``window_function.all(x)`` gives every window.
    """
    dim = len(bounds)
    n = n_subdomains_per_axis
    n_subdomains = n**dim

    def _bump_1d(
        t: scimba.xp.ndarray, i: int, low: float, high: float
    ) -> scimba.xp.ndarray:
        width_domain = high - low
        center = low + (i + 0.5) / n * width_domain
        width = (width_domain / n) * overlap / 2
        in_subdomain = (center - width < t) & (t < center + width)
        return (
            1.0 + scimba.xp.cos(scimba.xp.pi * (t - center) / width)
        ) ** 2 * in_subdomain

    def raw_windows(x: Any) -> list[scimba.xp.ndarray]:
        # one 1D bump per (axis, cell), multiplied over i's row-major cells
        t = [x] if dim == 1 else [x[axis] for axis in range(dim)]
        bumps = [[_bump_1d(t[a], k, *bounds[a]) for k in range(n)] for a in range(dim)]
        raw = []
        for cell in itertools.product(*bumps):
            w = 1.0
            for b in cell:
                w = w * b
            raw.append(w)
        return raw

    window_function = NormalizedWindows(raw_windows)

    return window_function, n_subdomains


def make_mesh_window_function(mesh: MacroMesh, overlap: float = DEFAULT_OVERLAP):
    """Build FBPINN window functions from a :class:`MacroMesh`.

    One normalized raised-cosine bump per macro-cell, in a fixed affine local frame:
    the cell mapping's value and Jacobian at its reference center.

    Args:
        mesh: The macro-mesh whose cells become subdomains.
        overlap: >1 widens each bump past its cell's ``[0,1]^2`` reference square.

    Returns:
        ``(window_function, n_subdomains, all_windows)``; ``window_function(xy, i)``
        is pointwise, ``all_windows(xy)`` gives every window, ``(n_subdomains,)``.
    """
    n_subdomains = mesh.n_cells
    mappings = mesh.mappings
    ref_center = scimba.xp.array([0.5, 0.5])
    phys_centers = [m.forward(ref_center) for m in mappings]
    inv_jacs = [
        scimba.xp.linalg.inv(scimba.jacfwd(m.forward)(ref_center)) for m in mappings
    ]

    def _local_uv(i: int, xy: scimba.xp.ndarray) -> scimba.xp.ndarray:
        return ref_center + inv_jacs[i] @ (xy - phys_centers[i])

    def raw_window(xy: scimba.xp.ndarray, i: int) -> scimba.xp.ndarray:
        u, v = _local_uv(i, xy)
        return _raised_cosine_bump(u, overlap) * _raised_cosine_bump(v, overlap)

    window_function = NormalizedWindows(
        lambda xy: [raw_window(xy, j) for j in range(n_subdomains)]
    )
    return window_function, n_subdomains, window_function.all


def make_ring_window_function(
    edges: list[float] | None = None,
    quadrant_split: list[bool] | None = None,
    overlap: float = DEFAULT_OVERLAP,
):
    """Build FBPINN window functions on concentric rings of a disk.

    One raised-cosine bump per ring, in ``q = |x|^2``; a ring flagged in
    ``quadrant_split`` is split into four quadrant cells by raised-cosine
    bumps on each axis (two cells on ``(-radius, radius)``).

    Args:
        edges: Increasing radii, ``edges[0] = 0``: ring ``i`` spans
            ``[edges[i], edges[i + 1]]``. Default ``[0, 0.5, 1]``.
        quadrant_split: Per ring, whether to split it into four quadrant
            cells; ``None`` splits no ring.
        overlap: >1 widens each bump past its own cell, in cell widths.

    Returns:
        ``(window_function, n_subdomains)``; the quadrant cells of a split
        ring come in ``(sign(x), sign(y))`` order ``(-,-), (-,+), (+,-), (+,+)``.
    """
    edges = [0.0, 0.5, 1.0] if edges is None else list(edges)
    assert edges[0] == 0.0, "the innermost ring must start at the origin"
    assert all(e < f for e, f in zip(edges, edges[1:])), "edges must increase"
    n_rings = len(edges) - 1
    radius = edges[-1]
    if quadrant_split is None:
        quadrant_split = [False] * n_rings
    assert len(quadrant_split) == n_rings

    def _radial_bump(q: scimba.xp.ndarray, i: int) -> scimba.xp.ndarray:
        low, high = edges[i] ** 2, edges[i + 1] ** 2
        center = 0.5 * (low + high)
        width = 0.5 * (high - low) * overlap
        in_support = (center - width < q) & (q < center + width)
        return (1.0 + scimba.xp.cos(scimba.xp.pi * (q - center) / width)) ** 2 * (
            in_support
        )

    def _axis_bump(t: scimba.xp.ndarray, positive: bool) -> scimba.xp.ndarray:
        center = 0.5 * radius if positive else -0.5 * radius
        width = 0.5 * radius * overlap
        in_support = (center - width < t) & (t < center + width)
        return (1.0 + scimba.xp.cos(scimba.xp.pi * (t - center) / width)) ** 2 * (
            in_support
        )

    def raw_windows(x: Any) -> list[scimba.xp.ndarray]:
        q = x[0] ** 2 + x[1] ** 2
        raw = []
        for i, split in enumerate(quadrant_split):
            bump = _radial_bump(q, i)
            if not split:
                raw.append(bump)
            else:
                for sx in (-1.0, 1.0):
                    for sy in (-1.0, 1.0):
                        raw.append(
                            bump * _axis_bump(x[0], sx > 0) * _axis_bump(x[1], sy > 0)
                        )
        return raw

    window_function = NormalizedWindows(raw_windows)
    n_subdomains = len(raw_windows(scimba.xp.zeros(2)))
    return window_function, n_subdomains


def make_ball_window_function(
    radius: float = 1.0, inner: float = 0.5, overlap: float = DEFAULT_OVERLAP
):
    """Build FBPINN window functions on a 3D ball: 1 central cube + 6 caps.

    The caps join each cube face radially to its gnomonic projection on the sphere.

    Args:
        radius: Ball radius.
        inner: Half-side of the central cube (``0 < inner < radius``).
        overlap: >1 widens each bump past its cell's reference cube.

    Returns:
        ``(window_function, n_subdomains, all_windows)``, as
        :func:`make_mesh_window_function` (``n_subdomains = 7``).
    """
    axes = (0, 1, 2)

    def _cube_forward(t: scimba.xp.ndarray) -> scimba.xp.ndarray:
        return -inner + 2 * inner * t

    def _cap_forward(a: int, s: float, t: scimba.xp.ndarray) -> scimba.xp.ndarray:
        b, c = (ax for ax in axes if ax != a)
        p_in = scimba.at(
            scimba.at(scimba.at(scimba.xp.zeros(3))[a].set(s * inner))[b].set(
                -inner + 2 * inner * t[1]
            )
        )[c].set(-inner + 2 * inner * t[2])
        p_out = radius * p_in / scimba.xp.linalg.norm(p_in)
        return p_in + t[0] * (p_out - p_in)

    forwards = [_cube_forward] + [
        (lambda t, a=a, s=s: _cap_forward(a, s, t)) for a in axes for s in (-1.0, 1.0)
    ]
    n_subdomains = len(forwards)

    ref_center = scimba.xp.array([0.5, 0.5, 0.5])
    phys_centers = [f(ref_center) for f in forwards]
    inv_jacs = [scimba.xp.linalg.inv(scimba.jacfwd(f)(ref_center)) for f in forwards]

    def _local_coords(i: int, xyz: scimba.xp.ndarray) -> scimba.xp.ndarray:
        return ref_center + inv_jacs[i] @ (xyz - phys_centers[i])

    def raw_window(xyz: scimba.xp.ndarray, i: int) -> scimba.xp.ndarray:
        u, v, w = _local_coords(i, xyz)
        return (
            _raised_cosine_bump(u, overlap)
            * _raised_cosine_bump(v, overlap)
            * _raised_cosine_bump(w, overlap)
        )

    window_function = NormalizedWindows(
        lambda xyz: [raw_window(xyz, j) for j in range(n_subdomains)]
    )
    return window_function, n_subdomains, window_function.all

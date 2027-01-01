"""Two irregular planar domains shared by the FEM and neural-operator examples.

- ``lopsided_wall``: a lopsided D, flat on the left, with a notch at the
  bottom. Non-convex, of size about 2 by 3.6, centred near ``(2.9, 0.15)``.
- ``kidney_wall``: a pinched kidney of the same size and position.

Both return a closed polygon (first vertex not repeated, counter-clockwise),
read from a periodic cubic spline at equal arc length steps no longer than
``max_seg``. That is what ``macro_mesh_from_points`` expects: GMSH meshes the
polygon, so ``max_seg`` must stay below the mesh size for the wall to look
curved.
"""

import numpy as np
from scipy.interpolate import splev, splprep

# Key points of the lopsided D, counter-clockwise from the middle of the flat
# side. The notch is the dip between x = 2.6 and x = 2.9 at the bottom.
_LOPSIDED = np.array(
    [
        (1.9295, 0.0299),
        (1.9243, -0.2246),
        (1.9200, -0.4791),
        (1.9257, -0.7335),
        (1.9496, -0.9869),
        (2.0000, -1.2362),
        (2.0916, -1.4731),
        (2.2658, -1.6510),
        (2.4957, -1.5734),
        (2.6779, -1.3957),
        (2.9155, -1.3489),
        (3.1626, -1.3143),
        (3.3599, -1.1554),
        (3.5168, -0.9553),
        (3.6460, -0.7362),
        (3.7478, -0.5031),
        (3.8188, -0.2588),
        (3.8554, -0.0072),
        (3.8554, 0.2472),
        (3.8189, 0.4988),
        (3.7486, 0.7433),
        (3.6499, 0.9778),
        (3.5301, 1.2023),
        (3.3932, 1.4168),
        (3.2340, 1.6151),
        (3.0408, 1.7800),
        (2.8143, 1.8949),
        (2.5696, 1.9635),
        (2.3194, 1.9410),
        (2.1296, 1.7768),
        (2.0215, 1.5473),
        (1.9611, 1.3002),
        (1.9304, 1.0476),
        (1.9202, 0.7934),
        (1.9225, 0.5389),
        (1.9285, 0.2844),
    ]
)


def _resample(points: np.ndarray, max_seg: float) -> np.ndarray:
    """Equal arc length samples of the periodic cubic spline through ``points``.

    Args:
        points: closed polygon, first vertex not repeated.
        max_seg: the longest allowed segment.

    Returns:
        The resampled polygon, first vertex not repeated.
    """
    closed = np.vstack([points, points[:1]])
    tck, _ = splprep(closed.T, s=0.0, per=1)
    fine = np.linspace(0.0, 1.0, 4001)
    x, y = splev(fine, tck)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
    n = int(np.ceil(arc[-1] / max_seg))
    u = np.interp(np.linspace(0.0, arc[-1], n + 1)[:-1], arc, fine)
    return np.stack(splev(u, tck), axis=1)


def lopsided_wall(max_seg: float = 0.05) -> np.ndarray:
    """The lopsided D with a notch.

    Args:
        max_seg: the longest boundary segment.

    Returns:
        ``(n, 2)`` closed polygon, counter-clockwise.
    """
    return _resample(_LOPSIDED, max_seg)


def kidney_wall(max_seg: float = 0.05) -> np.ndarray:
    """A pinched kidney: an ellipse with a smooth dent on its left side.

    Args:
        max_seg: the longest boundary segment.

    Returns:
        ``(n, 2)`` closed polygon, counter-clockwise.
    """
    theta = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)
    dent = 0.45 * np.exp(-(((theta - np.pi) / 0.55) ** 2))
    x = 2.9 + (0.95 - dent) * np.cos(theta)
    y = 0.15 + 1.6 * np.sin(theta) * (1.0 - 0.15 * np.cos(theta))
    return _resample(np.stack([x, y], axis=1), max_seg)

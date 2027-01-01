"""Recolour the hero banner (``static/img/flow-field.webp``) to a new colormap.

The banner is the vorticity of the von Karman street of the Schaefer-Turek
example, rendered with a known colormap (``SOURCE``). Each pixel is sent back
to its position on that colormap (nearest of 1024 samples) and drawn again
with ``TARGET``, so changing the site palette does not need the flow run
again. Pixels that are not on the colormap (the anti-aliased edge of the
cylinder) are kept.

Usage::

    python website/recolor_banner.py            # SOURCE -> TARGET, in place
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

BANNER = Path(__file__).resolve().parent / "static" / "img" / "flow-field.webp"

# The colormap the banner was rendered with (2026-11-29): primary blue ->
# white -> teal -> warm orange on the positive vorticity.
SOURCE = ["#0f1530", "#233a9e", "#5d79e6", "#dfe6fa", "#c9efeb", "#18b4a8", "#d3811b"]
# The site palette without a third colour: the positive side ends in dark teal.
TARGET = ["#0f1530", "#233a9e", "#5d79e6", "#dfe6fa", "#c9efeb", "#18b4a8", "#0b6b63"]

N_SAMPLES = 1024
OFF_COLORMAP = 0.08  # RGB distance (in [0, 1]) beyond which a pixel is kept


def recolor(image: np.ndarray, source: list[str], target: list[str]) -> np.ndarray:
    """``image`` (``(h, w, 3)`` in [0, 1]) moved from ``source`` to ``target``.

    Args:
        image: The RGB image.
        source: The colour stops it was rendered with.
        target: The new colour stops.

    Returns:
        The recoloured image, same shape.
    """
    t = np.linspace(0.0, 1.0, N_SAMPLES)
    old = LinearSegmentedColormap.from_list("source", source)(t)[:, :3]
    new = LinearSegmentedColormap.from_list("target", target)(t)[:, :3]
    flat = image.reshape(-1, 3)
    index = np.empty(flat.shape[0], dtype=np.int64)
    distance = np.empty(flat.shape[0])
    for start in range(0, flat.shape[0], 200_000):  # bounded memory
        d = ((flat[start : start + 200_000, None, :] - old[None]) ** 2).sum(-1)
        index[start : start + 200_000] = d.argmin(1)
        distance[start : start + 200_000] = d.min(1)
    out = new[index]
    keep = np.sqrt(distance) > OFF_COLORMAP
    out[keep] = flat[keep]
    return out.reshape(image.shape)


def main() -> None:
    """Recolour the banner in place."""
    image = np.asarray(Image.open(BANNER).convert("RGB"), dtype=float) / 255.0
    out = recolor(image, SOURCE, TARGET)
    pixels = (out * 255.0).round().astype(np.uint8)
    Image.fromarray(pixels).save(BANNER, "WEBP", quality=90, method=6)
    print(f"recoloured {BANNER}")


if __name__ == "__main__":
    main()

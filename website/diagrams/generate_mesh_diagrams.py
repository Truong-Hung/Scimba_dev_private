#!/usr/bin/env python3
"""Generate the unstructured- and block-structured-mesh diagrams as plain SVG.

Unlike the tikz diagrams in ``website/tikz/``, these two are computed directly:
a real polar-warped grid for the unstructured mesh, a real transfinite
interpolation for the block-structured O-grid. Earlier hand-drawn tikz
versions of both had cell edges that did not actually line up with the
boundary they were meant to follow -- eyeballed bezier coordinates read fine
in the source and wrong once rendered. Computing the points removes that
failure mode entirely: what is drawn is what the geometry actually is.

Usage:
    python website/diagrams/generate_mesh_diagrams.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

OUT_DIR = Path(__file__).resolve().parent.parent / "static" / "img"

INK = "#1c2333"
MUTED = "#5b6378"
PRIMARY = "#3454d1"
PRIMARY_DARK = "#233a9e"
ACCENT = "#18b4a8"
ACCENT_DARK = "#0e8c82"
WARM = "#f0a430"
WARM_DARK = "#d3811b"
PANEL = "#f6f7fb"
BORDER = "#e3e6f0"

WIDTH, HEIGHT = 900, 460


def panel_header(title: str, subtitle: str) -> str:
    """The rounded background panel, title and subtitle shared by both diagrams.

    Args:
        title: The panel's bold heading.
        subtitle: One plain-language line under it.

    Returns:
        SVG markup.
    """
    return f'''  <rect x="14" y="14" width="{WIDTH - 28}" height="{HEIGHT - 28}" rx="14" fill="{PANEL}" stroke="{BORDER}"/>
  <text x="36" y="46" font-size="17" font-weight="700" fill="{INK}">{title}</text>
  <text x="36" y="66" font-size="12.5" fill="{MUTED}">{subtitle}</text>
'''


def info_box(x: int, y: int, width: int, rows: list[tuple[str, str, str]], title: str) -> str:
    """A small white box listing 2-3 labelled, coloured rows.

    Args:
        x: Left edge.
        y: Top edge.
        width: Box width.
        rows: ``(label, plain-language value, colour)`` per row.
        title: The box's bold heading.

    Returns:
        SVG markup.
    """
    height = 40 + 44 * len(rows)
    out = [f'  <rect x="{x}" y="{y}" width="{width}" height="{height}" rx="10" fill="#ffffff" stroke="{BORDER}"/>']
    out.append(f'  <text x="{x + 18}" y="{y + 30}" font-size="13" font-weight="700" fill="{INK}">{title}</text>')
    row_y = y + 30
    for label, value, colour in rows:
        row_y += 44
        out.append(
            f'  <rect x="{x + 18}" y="{row_y - 20}" width="{width - 36}" height="30" '
            f'rx="6" fill="{colour}" fill-opacity="0.10" stroke="{colour}"/>'
        )
        out.append(
            f'  <text x="{x + 30}" y="{row_y - 5}" font-size="11.5" '
            f'font-weight="700" fill="{colour}">{label}</text>'
        )
        out.append(f'  <text x="{x + 30}" y="{row_y + 9}" font-size="10.5" fill="{MUTED}">{value}</text>')
    return "\n".join(out)


def polygon_centroid(points: np.ndarray) -> np.ndarray:
    """The true area centroid of a (possibly trapezoidal) polygon.

    The average of the corners is only the visual centre for a parallelogram;
    a warped quad -- narrower on one side, curved on another -- has its area
    centroid pulled toward the wider side, and a label placed at the corner
    average reads as off-centre. This is the shoelace-formula centroid, exact
    for the straight-edged polygon through the given points.

    Args:
        points: ``(n, 2)`` polygon vertices, in order.

    Returns:
        The centroid, ``(2,)``.
    """
    x, y = points[:, 0], points[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cross = x * y1 - x1 * y
    area = cross.sum() / 2.0
    if abs(area) < 1e-9:
        return points.mean(axis=0)
    cx = ((x + x1) * cross).sum() / (6.0 * area)
    cy = ((y + y1) * cross).sum() / (6.0 * area)
    return np.array([cx, cy])


def polyline(points: np.ndarray, colour: str, width: float, closed: bool = False) -> str:
    """One ``<path>`` through a ``(n, 2)`` array of points.

    Args:
        points: The points, in order.
        colour: Stroke colour.
        width: Stroke width.
        closed: Append ``Z`` to close the path.

    Returns:
        SVG markup.
    """
    d = "M " + " L ".join(f"{x:.1f},{y:.1f}" for x, y in points) + (" Z" if closed else "")
    return f'    <path d="{d}" fill="none" stroke="{colour}" stroke-width="{width}"/>'


# ============================== Unstructured mesh ===============================


def build_unstructured() -> str:
    """A polar-warped quad mesh over a smooth, non-circular boundary.

    Real geometry, not decoration: cell ``(i, j)`` is bounded by two radii and
    two rings, so the picture is exactly what an ``UnstructuredMesh`` actually
    stores -- nodes, cells as 4 nodes each, faces where two cells touch.

    Returns:
        SVG markup for the whole panel.
    """
    cx, cy, scale = 245, 250, 150

    def radius(theta):
        return 1.0 + 0.16 * np.cos(3 * theta + 0.5) + 0.07 * np.sin(5 * theta - 0.3)

    n_theta = 16
    thetas = np.linspace(0, 2 * np.pi, n_theta + 1)
    # Non-uniform radial spacing -- thin near the boundary, coarse inside --
    # which is also how a real unstructured mesh behaves, not a decoration.
    radial_fractions = np.array([0.0, 0.32, 0.56, 0.75, 0.89, 1.0])
    points = np.zeros((len(radial_fractions), n_theta + 1, 2))
    for i, fraction in enumerate(radial_fractions):
        r = fraction * radius(thetas)
        points[i, :, 0] = cx + scale * r * np.cos(thetas)
        points[i, :, 1] = cy + scale * r * np.sin(thetas)

    svg = [panel_header("Unstructured mesh", "Quads that follow the boundary you actually have"), "  <g>"]
    boundary = " ".join(f"{x:.1f},{y:.1f}" for x, y in points[-1])
    svg.append(f'    <polygon points="{boundary}" fill="{PRIMARY}" fill-opacity="0.05"/>')
    for i in range(1, len(radial_fractions)):
        svg.append(polyline(points[i], PRIMARY, 0.6))
    for j in range(n_theta + 1):
        svg.append(polyline(points[:, j], PRIMARY, 0.6))

    # One highlighted cell K, its 4 corner nodes, and a leader line to a label.
    ring, sector = 3, 6
    quad = np.array(
        [points[ring, sector], points[ring, sector + 1], points[ring + 1, sector + 1], points[ring + 1, sector]]
    )
    kx, ky = polygon_centroid(quad)
    svg.append(polyline(quad, WARM_DARK, 1.6, closed=True).replace('fill="none"', f'fill="{WARM}" fill-opacity="0.35"'))
    for x, y in quad:
        svg.append(f'    <circle cx="{x:.1f}" cy="{y:.1f}" r="2.4" fill="{ACCENT_DARK}"/>')
    svg.append(f'    <text x="{kx:.1f}" y="{ky + 4:.1f}" font-size="12" font-weight="700" text-anchor="middle" fill="{WARM_DARK}">K</text>')
    svg.append(f'    <path d="M {kx + 14:.1f} {ky - 14:.1f} L {kx + 60:.1f} {ky - 60:.1f}" stroke="{WARM_DARK}" stroke-width="1.4" fill="none"/>')
    svg.append(f'    <text x="{kx + 64:.1f}" y="{ky - 62:.1f}" font-size="12" font-weight="700" fill="{INK}">one cell</text>')
    svg.append(f'    <text x="{kx + 64:.1f}" y="{ky - 47:.1f}" font-size="10.5" fill="{MUTED}">4 corner nodes, its own shape</text>')
    svg.append("  </g>")
    svg.append(
        f'  <text x="{cx}" y="{cy + scale * 1.32:.1f}" font-size="11.5" text-anchor="middle" fill="{MUTED}">'
        "cells shrink near tight curves, grow where the boundary is flat</text>"
    )

    rows = [
        ("nodes", "the corner points, in physical coordinates", PRIMARY),
        ("cells", "each quad, stored as its 4 nodes", ACCENT),
        ("faces", "the edges shared by two neighbouring cells", WARM),
    ]
    svg.append(info_box(560, 100, 320, rows, "What a mesh file holds"))
    box_bottom = 100 + 40 + 44 * len(rows)
    svg.append(f'  <text x="560" y="{box_bottom + 34}" font-size="11" fill="{MUTED}">Same recipe for a curved cell: only the</text>')
    svg.append(f'  <text x="560" y="{box_bottom + 50}" font-size="11" fill="{MUTED}">corner nodes move; the solver does not change.</text>')
    return "\n".join(svg)


# ============================== Block-structured mesh ============================


def transfinite(p00: np.ndarray, p10: np.ndarray, p11: np.ndarray, p01: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Bilinear interpolation of a quad patch from its 4 corners.

    Args:
        p00: Corner at ``(u, v) = (0, 0)``.
        p10: Corner at ``(1, 0)``.
        p11: Corner at ``(1, 1)``.
        p01: Corner at ``(0, 1)``.
        u: Sample parameters along the first direction, in ``[0, 1]``.
        v: Sample parameters along the second direction, in ``[0, 1]``.

    Returns:
        ``(len(u), len(v), 2)`` grid of points.
    """
    uu, vv = np.meshgrid(u, v, indexing="ij")
    return (
        (1 - uu)[..., None] * (1 - vv)[..., None] * p00
        + uu[..., None] * (1 - vv)[..., None] * p10
        + uu[..., None] * vv[..., None] * p11
        + (1 - uu)[..., None] * vv[..., None] * p01
    )


def edge_interp(p_a: np.ndarray, p_b: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Points linearly interpolated from ``p_a`` to ``p_b``.

    Args:
        p_a: Start point.
        p_b: End point.
        t: Parameters in ``[0, 1]``.

    Returns:
        ``(len(t), 2)`` points.
    """
    return p_a[None, :] * (1 - t)[:, None] + p_b[None, :] * t[:, None]


def build_block_structured() -> str:
    """A square centre patch plus four curved outer patches, an O-grid.

    Every patch is built by transfinite interpolation between its own two
    boundary curves, so two neighbouring patches share their edge EXACTLY --
    not approximately, the way eyeballed coordinates would.

    Returns:
        SVG markup for the whole panel.
    """
    cx, cy = 235, 245
    half_side = 55
    outer_radius = 175
    n_cells = 4
    n_arc_samples = 24

    cell_params = np.linspace(0, 1, n_cells + 1)
    arc_params = np.linspace(0, 1, n_arc_samples + 1)

    square = {
        "tl": np.array([cx - half_side, cy - half_side]),
        "tr": np.array([cx + half_side, cy - half_side]),
        "br": np.array([cx + half_side, cy + half_side]),
        "bl": np.array([cx - half_side, cy + half_side]),
    }

    def angle_of(p: np.ndarray) -> float:
        return np.arctan2(p[1] - cy, p[0] - cx)

    def arc(angle_a: float, angle_b: float, t: np.ndarray) -> np.ndarray:
        angles = angle_a + (angle_b - angle_a) * t
        return np.stack([cx + outer_radius * np.cos(angles), cy + outer_radius * np.sin(angles)], axis=1)

    patches = {"center": transfinite(square["tl"], square["tr"], square["br"], square["bl"], cell_params, cell_params)}
    outer_edges = {}  # name -> (fine inner edge, fine outer arc), for a smooth outline
    petal_edges = {
        "north": (square["tl"], square["tr"]),
        "east": (square["tr"], square["br"]),
        "south": (square["br"], square["bl"]),
        "west": (square["bl"], square["tl"]),
    }
    for name, (p_a, p_b) in petal_edges.items():
        angle_a, angle_b = angle_of(p_a), angle_of(p_b)
        if angle_b < angle_a:
            angle_b += 2 * np.pi
        inner_edge = edge_interp(p_a, p_b, cell_params)
        outer_edge = arc(angle_a, angle_b, cell_params)
        grid = np.zeros((n_cells + 1, n_cells + 1, 2))
        for j in range(n_cells + 1):
            grid[:, j] = edge_interp(inner_edge[j], outer_edge[j], cell_params)
        patches[name] = grid
        outer_edges[name] = (edge_interp(p_a, p_b, arc_params), arc(angle_a, angle_b, arc_params))

    def grid_lines(grid: np.ndarray, colour: str) -> list[str]:
        lines = [polyline(grid[i], colour, 0.7) for i in range(grid.shape[0])]
        lines += [polyline(grid[:, j], colour, 0.7) for j in range(grid.shape[1])]
        return lines

    def outline(grid: np.ndarray, colour: str, name: str) -> str:
        if name in outer_edges:
            fine_inner, fine_outer = outer_edges[name]
            ring = np.concatenate([fine_inner, fine_outer[::-1]])
        else:
            ring = np.concatenate([grid[0, :], grid[:, -1], grid[-1, ::-1], grid[::-1, 0]])
        path = polyline(ring, colour, 1.8, closed=True)
        return path.replace('fill="none"', f'fill="{colour}" fill-opacity="0.08"')

    fill_colours = {"center": PRIMARY, "north": WARM, "east": ACCENT, "south": WARM, "west": ACCENT}
    svg = [
        panel_header("Block-structured mesh", "A few simple grids, stitched together along shared edges"),
        "  <g>",
    ]
    for name, colour in fill_colours.items():
        svg.append(outline(patches[name], colour, name))
    for name, colour in fill_colours.items():
        svg.extend(grid_lines(patches[name], colour))

    svg.append(f'    <text x="{cx}" y="{cy + 4}" font-size="12" font-weight="700" text-anchor="middle" fill="{PRIMARY_DARK}">patch 0</text>')

    interface_point = patches["center"][-1, -1]
    svg.append(
        f'    <path d="M {interface_point[0] + 55:.1f} {interface_point[1] - 70:.1f} '
        f'L {interface_point[0] + 6:.1f} {interface_point[1] - 6:.1f}" '
        f'stroke="{INK}" stroke-width="1.4" fill="none" marker-end="url(#arrow)"/>'
    )
    svg.append(f'    <text x="{interface_point[0] + 60:.1f}" y="{interface_point[1] - 76:.1f}" font-size="12" font-weight="700" fill="{INK}">shared edge</text>')
    svg.append(f'    <text x="{interface_point[0] + 60:.1f}" y="{interface_point[1] - 61:.1f}" font-size="10.5" fill="{MUTED}">nodes line up exactly, patch to patch</text>')
    svg.append("  </g>")
    svg.append(
        f'  <text x="{cx}" y="{cy + outer_radius + 40}" font-size="11.5" text-anchor="middle" fill="{MUTED}">'
        "one square grid in the middle, four curved grids around it</text>"
    )

    rows = [
        ("one grid per patch", "each patch is a plain regular mesh", PRIMARY),
        ("edges match exactly", "no gap, no overlap, at a patch boundary", ACCENT),
        ("curved patches allowed", "so the outer boundary can be round", WARM),
    ]
    svg.append(info_box(560, 100, 320, rows, "Five grids, fitted like tiles"))
    return "\n".join(svg)


def wrap(body: str, defs: str = "") -> str:
    """The shared SVG document shell.

    Args:
        body: The panel's markup.
        defs: Optional ``<defs>`` markup (e.g. an arrowhead marker).

    Returns:
        A complete SVG document.
    """
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" '
        'font-family="-apple-system, Segoe UI, Roboto, Helvetica Neue, Arial, sans-serif">\n'
        f"{defs}"
        f'  <rect x="0" y="0" width="{WIDTH}" height="{HEIGHT}" fill="#ffffff"/>\n'
        f"{body}\n</svg>\n"
    )


def main() -> None:
    """Write both SVG files into ``website/static/img/``."""
    (OUT_DIR / "unstructured-mesh-diagram.svg").write_text(wrap(build_unstructured()))

    arrow_defs = (
        '  <defs>\n'
        '    <marker id="arrow" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto">\n'
        f'      <path d="M0,0 L6,3 L0,6 Z" fill="{INK}"/>\n'
        "    </marker>\n"
        "  </defs>\n"
    )
    (OUT_DIR / "block-structured-mesh-diagram.svg").write_text(wrap(build_block_structured(), arrow_defs))
    print(f"wrote {OUT_DIR / 'unstructured-mesh-diagram.svg'}")
    print(f"wrote {OUT_DIR / 'block-structured-mesh-diagram.svg'}")


if __name__ == "__main__":
    main()

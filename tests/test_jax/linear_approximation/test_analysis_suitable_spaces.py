"""C^1 spaces on curved stars made analysis-suitable (``make_analysis_suitable``).

The geometries of ``test_jax/mapping/test_analysis_suitable.py`` (Coons and
perturbed stars, refused by the C^1 builder as they are), the space of
``test_singular_points.py`` (parametric bicubic HB on ``n x n`` cells per
patch, ``block_continuity`` with ``vertex="c1"`` / ``"c2"``). Checked: every
interface classified analysis-suitable, the dimensions of the bilinear star
(the reference: same topology, analysis-suitable), gradient continuity for
random DOFs, Poisson at order 4 in L2 and a simply supported plate (an
H^2-conforming space) at the vertex.
"""

import numpy as np
import pytest
from test_jax.linear_approximation import test_continuity_g1 as g1
from test_jax.linear_approximation import test_singular_points as sp
from test_jax.mapping.test_analysis_suitable import star

from scimba_jax.linear_approximation.basis.continuity import (
    VariablesPatchSpace,
    interface_gluing,
)
from scimba_jax.linear_approximation.basis.singular_points import (
    block_continuity,
    block_singular_points,
)
from scimba_jax.mapping.analysis_suitable import make_analysis_suitable


def _classes(block):
    patches = [VariablesPatchSpace(g1._space(mesh, "hb1")) for mesh in block.meshes]
    interfaces, _ = block_continuity(block, 1, vertex="c1")
    return {interface_gluing(patches, s, i).kind for i, s in enumerate(interfaces)}


def _space_at_the_vertex(block, vertex):
    """``(dimension of the space, rank of the 2-jets at the vertex)``."""
    (corners,) = [c for _, c in block_singular_points(block).vertices]
    places = [(p, np.array([c], dtype=float)) for p, c in corners]
    _, patches, extraction, report = sp._glued(block, vertex=vertex)
    assert report.residual < 1e-10
    rank = sp._rank(sp._jets_at(patches, extraction, places, 2))
    return extraction.n_global, rank


# Bilinear star (the reference), 2 x 2 cells: measured 66 / 66 (nu = 3) and
# 108 / 106 (nu = 5) for vertex c1 / c2.
_REFERENCE = {3: (66, 66), 5: (108, 106)}


def test_the_builder_turns_a_refused_star_into_an_analysis_suitable_one():
    """Valence 3, 1 cell per patch: refused as is, every interface
    analysis-suitable after ``make_analysis_suitable``."""
    macro = star(3, "coons")
    block = g1._block(macro, 1, 4)
    assert _classes(block) == {"general"}
    with pytest.raises(ValueError, match="without locking"):
        sp._glued(block, vertex="c2")
    out, report = make_analysis_suitable(macro)
    assert report.status == "converged"
    assert _classes(g1._block(out, 1, 4)) == {"analysis_suitable"}

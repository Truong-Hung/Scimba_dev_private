"""``MassWeakForm`` on a vector element equals the scalar form ``u . v``.

A vector element (spline H(curl) / H(div), Raviart-Thomas, Nedelec) has one
equation per test function. ``MassWeakForm`` writes ``u * v``, componentwise;
the assembly used to keep its first component only, so the mass of the second
component was silently zero. It is now contracted over the components.
"""

import numpy as np
import pytest
import scipy.sparse as sp

import scimba
from scimba_jax.linear_approximation.basis.spline_multipatch import SplineDeRham
from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
    BlockStructuredMesh,
)
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.mapping.macro_mesh import MacroMesh
from scimba_jax.mapping.quad_mappings import FunctionQuadMapping
from scimba_jax.physical_models.abstract_weak_form import AbstractWeakForm
from scimba_jax.physical_models.classical_weakform.mass_weak_form import MassWeakForm

xp = scimba.xp


class _DotMass(AbstractWeakForm):
    def bilinear_form(self, u, v):
        return u.dot(v)

    def linear_form(self, v):
        return 0.0 * v.dot(v)


def _map(p, params):
    return xp.stack([p[0] + 0.2 * p[1] * p[1], p[1] + 0.1 * p[0]])


def _assembled(container):
    n = int(container.n_dofs)
    blocks = type(container).element_matrices(container, xp.zeros(n))
    v, r, c = type(container).coo_from_blocks(container, blocks)
    return sp.csr_matrix((np.asarray(v), (np.asarray(r), np.asarray(c))), shape=(n, n))


@pytest.mark.parametrize("kind", ["hcurl", "hdiv"])
def test_the_mass_of_a_vector_element_takes_every_component(kind):
    macro = MacroMesh.from_segments([FunctionQuadMapping(_map, np.zeros(1))], [])
    g = np.linspace(0.0, 1.0, 3)
    block = BlockStructuredMesh(
        macro, None, UnitSquareTensorized(dim=2, order=5), breaks=[(g, g)]
    )
    seq = SplineDeRham(block, 2)
    product = _assembled(seq.container(kind, MassWeakForm(dim=2), essential=False))
    dot = _assembled(seq.container(kind, _DotMass(dim=2), essential=False))
    assert np.abs(product - dot).max() < 1e-13 * np.abs(dot).max()
    assert np.linalg.eigvalsh(dot.toarray()).min() > 0.0

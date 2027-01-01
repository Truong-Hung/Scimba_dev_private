"""Derivatives with respect to the geometry through a weighted extraction (plan Q5).

The isoparametric HB mesh of S5 (2 x 2 warped elements, vertex frames with
scaling factors, plan 2.6): the same ``E`` maps the geometry DOFs ``X`` to
the element maps and the solution DOFs to the element fields, its weights
products of the betas. Here ``X`` and the betas depend on two parameters;
``E`` is rebuilt in the trace from the betas (``frame_weights``,
``ExtractionOperator.with_weights``: the topology of a reference geometry,
the weights and the left inverse values) and the container takes the new
``E`` and maps (``with_geometry``). Checked: the derivative of a functional
of the solution (implicit differentiation of the solve) against central
finite differences, and a batch of two geometries equal to the loop with no
compilation for new values (CLAUDE.md batch rule).
"""

import logging

import numpy as np
import pytest
from test_jax.linear_approximation import test_isoparametric_hb as iso
from test_jax.linear_approximation import test_solvers_through_extraction as s6

import scimba
from scimba_jax.linear_approximation.basis.extraction import ExtractionOperator
from scimba_jax.linear_approximation.basis.hermite_bezier import (
    HermiteBezierDofMap,
    hermite_bezier_basis,
)
from scimba_jax.linear_approximation.basis.vertex_extraction import (
    frame_weights,
    hermite_bezier_frame_extraction,
    isoparametric_patches,
)
from scimba_jax.linear_approximation.galerkin.fem.conforming_block_fe_scheme import (
    ConformingBlockStructuredFEscheme,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
    BlockStructuredMesh,
    physical_boundary_sides,
)
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers.newton import LinearSolve
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.mapping.macro_mesh import MacroMesh
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet

xp = scimba.xp

pytestmark = pytest.mark.skipif(
    scimba.get_backend() != "jax", reason="derivatives through the solve: JAX"
)


def _zero(x):
    return 0.0 * x[..., 0:1]


@pytest.fixture(scope="module")
def problem():
    """The reference geometry, its frame ``E``, the container and the perturbations."""
    cells, betas, directions, geometry = iso._mesh(2, 2, 1)
    frame = hermite_bezier_frame_extraction(cells, 1, betas, directions)
    patches = isoparametric_patches(frame, geometry)
    nodes = geometry[:: frame.n_per_vertex]
    macro = MacroMesh(
        nodes, cells, 1, [p.mapping for p in patches], ["frame"] * len(patches)
    )
    sides = [physical_boundary_sides(macro, p) for p in range(macro.n_cells)]
    every = tuple(sorted({s for patch in sides for s in patch}))
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form("main", LaplacianWeakForm(dim=2, f=s6._frame_source))
    for side in every:
        model.add_boundary_condition(side, Dirichlet(_zero))
    # no stored geometry: the maps are read in the trace
    block = BlockStructuredMesh(
        macro, 1, UnitSquareTensorized(dim=2, order=6), storage=False
    )
    spaces = [
        VariablesFE(
            basis=hermite_bezier_basis(mesh, 1, frame="parametric"),
            nb_variables=1,
            dof_map=HermiteBezierDofMap,
        )
        for mesh in block.meshes
    ]
    order = s6._variables_order(1)
    e = frame.extraction
    extraction = ExtractionOperator.from_matrices(
        [e.patch_matrix(p)[order] for p in range(e.n_patches)],
        None,
        n_global=e.n_global,
    )
    schemes = [
        EllipticFEscheme(
            model,
            v,
            boundary_scale=[1.0 if s in sides[p] else 0.0 for s in every],
            assembly="general",
        )
        for p, v in enumerate(spaces)
    ]
    container = ConformingBlockStructuredFEscheme(block, schemes, extraction=extraction)
    rng = np.random.default_rng(5)
    # per vertex and vertex direction: the constant ratio across each edge
    # is kept (both elements' factors at a vertex scale alike)
    scale = rng.uniform(-0.5, 0.5, (int(cells.max()) + 1, 2))
    delta = scale[cells[:, :, None], directions]  # (n_e, 4, 2)
    move = 0.03 * rng.standard_normal(geometry.shape)
    return {
        "frame": frame,
        "container": container,
        "order": order,
        "betas": xp.asarray(betas),
        "delta": xp.asarray(delta),
        "geometry": xp.asarray(geometry),
        "move": xp.asarray(move),
    }


def _geometry_of(problem, t):
    """The container at parameters ``t = (move of X, scaling of the betas)``."""
    frame, container = problem["frame"], problem["container"]
    betas = problem["betas"] * (1.0 + t[1] * problem["delta"])
    geometry = problem["geometry"] + t[0] * problem["move"]
    # the element maps: the frame E of these betas applied to X
    maps = frame.extraction.with_weights(frame_weights(frame, betas, 1))
    parts = maps.apply(geometry)
    # the container's E: the same weights in the patch spaces' local order
    reference = container.extraction
    extraction = reference.with_weights(
        frame_weights(
            frame, betas, 1, extraction=reference, local_order=problem["order"]
        )
    )
    return container.with_geometry(extraction=extraction, mappings=parts)


def _functional(problem, t):
    scheme = _geometry_of(problem, t)
    dofs, _ = type(scheme).solve_pure(scheme, solver=LinearSolve())
    return 0.5 * xp.sum(dofs * dofs)


def _compilations(fn):
    messages = []

    class Record(logging.Handler):
        def emit(self, record):
            messages.append(record.getMessage())

    logger = logging.getLogger("jax")
    handler, level = Record(), logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    try:
        with scimba.log_compiles(True):
            out = fn()
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)
    return out, sum(m.startswith("Compiling") for m in messages)


def test_at_the_reference_the_rebuilt_geometry_is_the_reference(problem):
    """At ``t = 0`` the traced ``E`` weights and maps are the container's."""
    container = problem["container"]
    rebuilt = _geometry_of(problem, xp.zeros(2))
    for p in range(container.extraction.n_patches):
        np.testing.assert_allclose(
            np.asarray(rebuilt.extraction.weights[p]),
            np.asarray(container.extraction.weights[p]),
            rtol=1e-14,
            atol=1e-14,
        )
    macro, new = container.block_mesh.macro, rebuilt.block_mesh.macro
    for old_map, new_map in zip(macro.mappings, new.mappings):
        np.testing.assert_allclose(
            np.asarray(new_map.coefficients),
            np.asarray(old_map.coefficients),
            rtol=1e-13,
            atol=1e-13,
        )

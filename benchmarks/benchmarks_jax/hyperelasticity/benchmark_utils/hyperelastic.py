"""The FEniCS 2D hyper-elasticity case on four discretisations, Newton-Krylov + MG.

The case of the example ``solve_2d_hyperelasticity_neo_hookean.py`` (the
tutorial's potential, neo-Hookean ``mu = 10 MPa``, ``lambda = 0``, block
``(0, 5)^2`` clamped at the bottom, pushed down on its top by ``t`` per
deformed length, own weight), discretised four ways:

- ``lagrange``: Q2 on one structured grid (the example's discretisation);
- ``unstructured``: Q2 on an ``UnstructuredMesh`` (isoparametric nodes),
  nested hierarchy by refinement;
- ``block``: Q2 on 2 x 2 patches sharing their interface DOFs
  (``ConformingBlockStructuredFEscheme``);
- ``splines``: C^1 quadratic B-splines on one grid.

Every one is solved by the user API: ``solve_pure`` with a ``NewtonKrylov``
(FGMRES) and a multigrid set up on each Newton Jacobian (``per_solve``,
Galerkin coarse levels). The load is a leaf of the model: one compiled solve
for the whole load path. The deformed configuration is a moved mesh
(``moved_mesh``) for all four; the top-centre displacement and the deformed
area are read off it.
"""

from __future__ import annotations

import time

import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.basis.dof_map import UnstructuredNodalDofMap
from scimba_jax.linear_approximation.basis.spline_multipatch import spline_derham_space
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
from scimba_jax.linear_approximation.meshes.mesh import Mesh, side_to_axis
from scimba_jax.linear_approximation.meshes.moved_mesh import moved_mesh
from scimba_jax.linear_approximation.meshes.unstructured_mesh import UnstructuredMesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers import NewtonKrylov, natural_continuation
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.preconditioners import per_solve
from scimba_jax.linear_approximation.solvers.smoothers import ChebyshevSmoother
from scimba_jax.linear_approximation.transfer.hierarchy import (
    build_hierarchy_nested,
    build_hierarchy_structured,
)
from scimba_jax.mapping.macro_mesh import macro_mesh_rectangle
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.mapping.mesh_hierarchy import unstructured_mesh_hierarchy
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.energy_weak_form import (
    EnergyBoundaryWeakForm,
    EnergyWeakForm,
)
from scimba_jax.physical_models.classical_weakform.hyperelasticity_weak_form import (  # noqa: E501
    NeoHookean,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet, Neumann
from scimba_jax.utils.functional_fields import ParametricField

xp = scimba.xp
DIM, ORDER = 2, 2
LENGTH = 5.0
MATERIAL = NeoHookean(10.0e6, 0.0)
RHO_0, GRAVITY = 200.0, (0.0, -10.0)
T_FIRST, T_MAX = 1.0e5, 3.5e5
DISCRETISATIONS = ("lagrange", "unstructured", "block", "splines")


def bulk_energy(params, x, u, grad):
    F = xp.eye(DIM) + grad  # noqa: N806
    return MATERIAL(F) - RHO_0 * xp.linalg.det(F) * xp.dot(xp.asarray(GRAVITY), u)


def top_energy(params, x, n, u, grad):
    F = xp.eye(DIM) + grad  # noqa: N806
    cofactor = xp.linalg.det(F) * xp.linalg.inv(F).T
    return xp.linalg.norm(cofactor @ n) * params["t"] * u[1]


def free(x):
    return xp.zeros(DIM)


def model(t: float, sides: dict) -> AbstractPhysicalWeakModel:
    """The tutorial's potential; ``sides`` maps a side key to its role."""
    m = AbstractPhysicalWeakModel(dim=DIM)
    m.weak_forms = {"interior": EnergyWeakForm(DIM, ParametricField(bulk_energy, {}))}
    conditions = {}
    for key, role in sides.items():
        if role == "south":
            conditions[key] = Dirichlet(free)
        elif role == "north":
            conditions[key] = EnergyBoundaryWeakForm(
                ParametricField(top_energy, {"t": t})
            )
        else:
            conditions[key] = Neumann(free, dim=DIM)
    m.boundary_conditions = conditions
    return m


ROLES = {s: s for s in ("south", "north", "west", "east")}


def with_load(scheme, t: float):
    """The scheme at another load: the ``t`` leaf replaced wherever it sits."""

    def swap(node):
        if isinstance(node, ParametricField) and "t" in node.params:
            return ParametricField(node.func, {"t": t})
        return node

    return scimba.tree_util.tree_map(
        swap, scheme, is_leaf=lambda n: isinstance(n, ParametricField)
    )


def _quad():
    return UnitSquareTensorized(dim=DIM, order=2 * ORDER + 1)


def to_block(y):
    return LENGTH * y


def from_block(x):
    return x / LENGTH


def _grid(n):
    return Mesh(
        dim=DIM,
        n_cells=(n, n),
        ref_quad=_quad(),
        mapping=Mapping([InvertibleFunction(to_block, from_block)]),
        is_identity_mapping=False,
    )


def _n_levels(n, coarse):
    return int(round(np.log2(n // coarse))) + 1


# ── The four discretisations: (hierarchy, finest scheme, read-out) ────────────


def _structured(n, spline):
    def factory(counts):
        mesh = _grid(int(counts[0]))
        space = (
            spline_derham_space(mesh, "h1", ORDER, out_dim=DIM)
            if spline
            else lagrange_space(mesh, ORDER, DIM, "field")
        )
        return EllipticFEscheme(model(0.0, ROLES), space, linearization="blocks")

    hierarchy = build_hierarchy_structured(
        factory, (n, n), _n_levels(n, 2), coarse_blocks="galerkin"
    )
    scheme = hierarchy.finest.scheme

    def read(dofs):
        space = scheme.variables
        space.dofsl = dofs
        moved = moved_mesh(space.mesh, space)
        top = np.asarray(moved.mapping.local_mapping(xp.asarray([[0.5, 1.0]])))[0]
        return top[1] - LENGTH, _area(moved)

    return hierarchy, scheme, read


def _label_sides(mesh):
    tol = 1e-9 * LENGTH
    mesh.label_boundary("south", lambda x: x[:, 1] < tol)
    mesh.label_boundary("north", lambda x: x[:, 1] > LENGTH - tol)
    mesh.label_boundary("west", lambda x: x[:, 0] < tol)
    mesh.label_boundary("east", lambda x: x[:, 0] > LENGTH - tol)


def _unstructured(n):
    coarse = UnstructuredMesh.from_macro_mesh(
        macro_mesh_rectangle((0.0, LENGTH), (0.0, LENGTH), (2, 2), order=ORDER),
        _quad(),
        storage=None,
    )
    _label_sides(coarse)
    meshes = unstructured_mesh_hierarchy(coarse, _n_levels(n, 2))

    def factory(mesh):
        return EllipticFEscheme(
            model(0.0, ROLES),
            lagrange_space(mesh, ORDER, DIM, "field", dof_map=UnstructuredNodalDofMap),
            linearization="blocks",
        )

    hierarchy = build_hierarchy_nested(factory, meshes, coarse_blocks="galerkin")
    scheme = hierarchy.finest.scheme
    mesh = scheme.variables.mesh
    nodes = np.asarray(mesh.nodes)
    top = int(np.argmin(np.linalg.norm(nodes - [0.5 * LENGTH, LENGTH], axis=1)))

    def read(dofs):
        space = scheme.variables
        space.dofsl = dofs
        moved = moved_mesh(mesh, space)
        return float(np.asarray(moved.nodes)[top, 1] - nodes[top, 1]), _area(moved)

    return hierarchy, scheme, read


def _patch_roles(macro, patch):
    """Each physical side of a patch, named by the side of the block it lies on."""
    mapping = macro.cell_mapping(patch).as_mapping()
    roles = {}
    for side in physical_boundary_sides(macro, patch):
        axis, is_max = side_to_axis(side)
        y = np.full(DIM, 0.5)
        y[axis] = float(is_max)
        x = np.asarray(mapping.local_mapping(xp.asarray(y[None])))[0]
        tol = 1e-9 * LENGTH
        roles[side] = (
            "south"
            if x[1] < tol
            else "north"
            if x[1] > LENGTH - tol
            else "west"
            if x[0] < tol
            else "east"
        )
    return roles


def _block(n):
    macro = macro_mesh_rectangle((0.0, LENGTH), (0.0, LENGTH), (2, 2), order=1)
    roles = [_patch_roles(macro, p) for p in range(macro.n_cells)]

    def factory(counts):
        block = BlockStructuredMesh(macro, int(counts[0]), _quad())
        schemes = [
            EllipticFEscheme(
                model(0.0, roles[p]),
                lagrange_space(mesh, ORDER, DIM, "field"),
                linearization="blocks",
            )
            for p, mesh in enumerate(block.meshes)
        ]
        return ConformingBlockStructuredFEscheme(block, schemes, order=ORDER)

    hierarchy = build_hierarchy_structured(
        factory, n // 2, _n_levels(n // 2, 1), coarse_blocks="galerkin"
    )
    scheme = hierarchy.finest.scheme
    block = scheme.block_mesh

    def read(dofs):
        fields = []
        for patch, patch_dofs in zip(scheme.schemes, scheme.split(dofs)):
            space = patch.variables
            space.dofsl = patch_dofs
            fields.append(space)
        moved = moved_mesh(block, fields)
        point = xp.asarray([[0.5 * LENGTH, LENGTH]])
        for before, after in zip(block.meshes, moved.meshes):
            y = before.mapping.local_inverse_mapping(point)
            back = np.asarray(before.mapping.local_mapping(y))
            if np.abs(back - np.asarray(point)).max() < 1e-9 * LENGTH:
                top = np.asarray(after.mapping.local_mapping(xp.asarray(y)))[0]
                return top[1] - LENGTH, _area(moved)
        raise RuntimeError("the top centre lies in no patch")

    return hierarchy, scheme, read


def _area(mesh):
    if isinstance(mesh, BlockStructuredMesh):
        return sum(_area(m) for m in mesh.meshes)
    return float(np.asarray(mesh.evaluate_mesh_weights_points()[0]).sum())


def build(discretisation, n):
    if discretisation == "lagrange":
        return _structured(n, spline=False)
    if discretisation == "splines":
        return _structured(n, spline=True)
    if discretisation == "unstructured":
        return _unstructured(n)
    if discretisation == "block":
        return _block(n)
    raise ValueError(discretisation)


def study(discretisation: str, n: int, n_steps: int = 10) -> dict:
    """A solve at ``t = 1e5`` from rest, then ``n_steps`` load steps to ``T_MAX``."""
    start = time.perf_counter()
    hierarchy, scheme, read = build(discretisation, n)
    setup_time = time.perf_counter() - start
    loaded = with_load(scheme, T_FIRST)
    at_rest = (
        loaded.residual(loaded._initial_dofs())
        if hasattr(loaded, "residual")
        else loaded.assembly_scheme()
    )
    rest = np.linalg.norm(np.asarray(at_rest))
    solver = NewtonKrylov(
        tol=1e-9 * float(rest),
        cg_solver="fgmres:30",
        preconditioner=per_solve(MG(hierarchy, ChebyshevSmoother(), setup=False)),
        rebuild_preconditioner=True,
        max_iter=25,
        max_iter_linear=500,
    )

    def solve(t, dofs=None):
        return type(scheme).solve_pure(
            with_load(scheme, t), dofsl_init=dofs, solver=solver
        )

    start = time.perf_counter()
    holder = {}
    first_compiles = scimba.count_compilations(
        lambda: holder.setdefault("r", scimba.block_until_ready(solve(T_FIRST))),
        match="run_flat",
    )
    dofs, report = holder["r"]
    first_time = time.perf_counter() - start
    u_top_first, _ = read(dofs)
    loads = np.linspace(0.0, T_MAX, n_steps + 1)[1:]
    paths = []

    def steps():
        # the n_steps equal loads exactly: each a stop, a refused step not split
        path = natural_continuation(
            solve,
            float(loads[0]),
            T_MAX,
            step=float(loads[0]),
            min_step=float(loads[0]),
            stops=tuple(float(t) for t in loads[1:-1]),
        )
        paths.append(path)
        return scimba.block_until_ready(path.dofsl[-1])

    start = time.perf_counter()
    holder.clear()
    step_compiles = scimba.count_compilations(
        lambda: holder.setdefault("d", steps()), match="run_flat"
    )
    steps_time = time.perf_counter() - start
    u_top, area = read(holder["d"])
    return dict(
        u_top_first_mm=1000.0 * u_top_first,
        u_top_mm=1000.0 * u_top,
        area=area,
        n_dofs=int(np.asarray(dofs).size),
        n_levels=int(hierarchy.n_levels),
        newton_first=int(report.n_iter),
        krylov_first=int(report.n_linear),
        newton_steps=paths[0].total("n_iter"),
        krylov_steps=paths[0].total("n_linear"),
        setup_time=setup_time,
        first_time=first_time,
        steps_time=steps_time,
        compiles_first=int(first_compiles),
        compiles_steps=int(step_compiles),
    )

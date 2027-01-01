"""A LEARNED coefficient on a multi-patch container.

⚠ Why this file exists. Every other test gives its container a STATIC
coefficient -- a plain function, which carries no pytree leaf at all. Nothing
is then duplicated, nothing is differentiated through, and the whole path a
parameter takes into a container goes unexercised. Measured on 2026-08-14: the
suite was green at 1805 tests while the inverse problem on a container returned
`nan` at the first epoch, because the shared model was flattened once per patch
and made the natural gradient's Gram exactly singular.

So the invariants here are not "it converges", they are arithmetic, and there
are two of them:

* a model shared by N patches must appear ONCE in the parameters, not N times;
* the static partition must leave the model active and NOTHING else -- the
  version that named the fields to freeze left the mesh trainable, and 1578
  reals were active for a network of 337.

Both are checked for DG **and** FEM: the two containers reached the same bug by
different routes, the DG one as a `nan` and the FEM one as a shape error.
"""

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_basis
from scimba_jax.linear_approximation.galerkin.dg.block_structured_dg_scheme import (
    BlockStructuredDGscheme,
)
from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
    EllipticDGscheme,
)
from scimba_jax.linear_approximation.galerkin.dg.flux import SIPGFlux
from scimba_jax.linear_approximation.galerkin.fem.block_structured_fe_scheme import (
    BlockStructuredFEscheme,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
    BlockStructuredMesh,
    physical_boundary_sides,
)
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.mapping.macro_mesh import MacroMesh
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa: E501
    ApproximationSpace,
)
from scimba_jax.nonlinear_approximation.approximation_spaces.dg_approximation_spaces import (  # noqa: E501
    DGEllipticApproximationSpace,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (
    auto_combine,
    auto_partition,
)
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.laplacian_inverse_linear_problem import (  # noqa: E501
    LaplacianReactionWeakFormLearnableCoeff,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet

ORDER = 1
N_PATCHES_PER_SIDE = 2


def _geometry_and_model(coefficient, k=N_PATCHES_PER_SIDE):
    """``k x k`` straight patches, and ONE model object for all of them."""
    xs = ys = np.linspace(0.0, 1.0, k + 1)
    nodes = np.array([[x, y] for x in xs for y in ys])
    ny = len(ys)
    cells = [
        [i * ny + j, i * ny + j + 1, (i + 1) * ny + j, (i + 1) * ny + j + 1]
        for i in range(k)
        for j in range(k)
    ]
    macro = MacroMesh.from_lagrange(nodes, np.array(cells), order=1)
    block = BlockStructuredMesh(macro, 1, UnitSquareTensorized(dim=2, order=2))

    sides = [physical_boundary_sides(macro, p) for p in range(macro.n_cells)]
    all_sides = tuple(sorted({s for patch in sides for s in patch}))
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form(
        "main",
        LaplacianReactionWeakFormLearnableCoeff(
            dim=2, c=coefficient, f=lambda x: scimba.xp.array(1.0)
        ),
    )
    for side in all_sides:
        model.add_boundary_condition(side, Dirichlet(lambda x: scimba.xp.zeros(1)))

    def basis(mesh):
        return lagrange_basis(mesh, ORDER)

    scale = [[1.0 if s in patch else 0.0 for s in all_sides] for patch in sides]
    return block, model, basis, scale


def _dg_container(coefficient, k=N_PATCHES_PER_SIDE):
    """The DG container; every patch is handed the SAME model object."""
    block, model, basis, scale = _geometry_and_model(coefficient, k=k)
    flux = SIPGFlux(sigma=10.0 * ORDER * (ORDER + 1), h=None)
    schemes = [
        EllipticDGscheme(
            model,  # ⚠ the SAME object for every patch: that is the point
            VariablesDG(basis=basis(mesh), nb_variables=1),
            flux,
            boundary_scale=scale[p],
        )
        for p, mesh in enumerate(block.meshes)
    ]
    return BlockStructuredDGscheme(block, schemes), len(schemes)


def _fem_container(coefficient, k=N_PATCHES_PER_SIDE):
    """The FEM container, sharing its model the same way."""
    block, model, basis, scale = _geometry_and_model(coefficient, k=k)
    flux = SIPGFlux(sigma=10.0 * ORDER * (ORDER + 1), h=None)
    schemes = [
        EllipticFEscheme(
            model,
            VariablesFE(basis=basis(mesh), nb_variables=1),
            boundary_scale=scale[p],
        )
        for p, mesh in enumerate(block.meshes)
    ]
    return BlockStructuredFEscheme(block, schemes, flux=flux), len(schemes)


CONTAINERS = {"dg": _dg_container, "fem": _fem_container}


def _network():
    net = MLP(in_size=2, out_size=1, hidden_sizes=[4], key=scimba.random.key(0))

    return ApproximationSpace({"x": 2}, [(net, "scalar", None)]), sum(
        int(scimba.xp.size(x)) for x in scimba.tree.leaves(net) if hasattr(x, "size")
    )


def _n_reals(tree):
    return sum(
        int(scimba.xp.size(x)) for x in scimba.tree.leaves(tree) if hasattr(x, "size")
    )


@pytest.mark.parametrize("kind", sorted(CONTAINERS))
def test_a_shared_model_is_one_parameter_not_one_per_patch(kind):
    """The invariant the `nan` came from."""
    build = CONTAINERS[kind]
    coefficient, n_weights = _network()
    container, n_patches = build(coefficient)
    reference, _ = build(lambda x: scimba.xp.array([1.0]))
    # The dynamic container costs the network ONCE on top of the static one.
    extra = _n_reals(container) - _n_reals(reference)
    assert extra == n_weights, (
        f"the shared model is counted {extra / n_weights:.0f} times "
        f"for {n_patches} patches; a pytree flattens a shared object once per "
        f"reference, which makes the natural gradient's Gram singular"
    )


@pytest.mark.parametrize("kind", sorted(CONTAINERS))
def test_the_partition_leaves_the_model_active_and_nothing_else(kind):
    """The mesh is geometry, not a parameter.

    ⚠ The count is the whole test. Naming the fields to freeze -- ``dofsl`` and
    ``connectivity`` -- left the nodes, the face quadrature and the geometry
    active, reachable from ``variables.trial_basis.mesh`` and named nowhere: 1578
    reals for a network of 337. The optimiser then deforms the MESH to fit the
    data and leaves the coefficient where it started.
    """
    coefficient, n_weights = _network()
    container, _ = CONTAINERS[kind](coefficient)
    space = DGEllipticApproximationSpace(
        dims={"x": 2, "dofsl": 1}, list_assemblers=[container], model_type="x_dofsl"
    )

    # ⚠ `auto_partition`, plus `assemblers_static_partition` : la regle
    # remplace la liste. Une liste ne gele que ce a quoi on a pense ; la regle
    # gele tout sauf les champs DECLARES `trainable`, donc le maillage ne peut
    # plus se glisser dans les actifs par un chemin qu'on aurait oublie.
    active, frozen = auto_partition(space)
    assert _n_reals(active) == n_weights, (
        f"{_n_reals(active)} active reals for a network of {n_weights}; "
        "everything a scheme carries but its `pde` is discretisation"
    )

    # And the round trip gives the model back where the assembly reads it.
    rebuilt = auto_combine(active, frozen)
    (assembler,) = rebuilt.assemblers
    weak_form = assembler.schemes[0].pde.weak_forms["main"]
    assert weak_form.c is coefficient


@pytest.mark.parametrize("kind", sorted(CONTAINERS))
def test_the_gradient_through_a_container_is_finite_and_nonzero(kind):
    """Differentiated where the optimiser does: through the partition.

    ⚠ Not ``scimba.grad`` on the container itself. That is not the path the code
    takes, and it cannot be: a nodal container holds an INTEGER cell-to-DOF
    table, so ``scimba.grad`` refuses the whole object outright ("got int64") --
    which is the FEM half of why the partition exists at all.

    ⚠ And NOT at the initial DOFs. The coefficient enters through ``c * u * v``,
    so at ``u = 0`` its derivative is exactly zero and the test passes on any
    coefficient whatsoever. The version that differentiated the whole container
    read a nonzero total there -- from the MESH leaves, never from ``c``.

    For "dg", a SINGLE patch (unlike the two invariant tests above, which
    need >= 2 to exercise model sharing) is enough: the coefficient reaches
    the assembly through the volumic reaction term, not through any interior
    flux, so a 1-patch container -- boundary flux only -- checks the same
    path at a fraction of the compile cost (measured locally: ~1.3s instead
    of ~2.7s of test-body time). "fem" cannot shrink the same way: at
    ``ORDER=1`` every dof of a single patch sits on a corner of the unit
    square, so strong Dirichlet lifting pins ALL of them to 0 and the test
    degenerates into exactly the ``u=0`` trap the docstring warns about
    (checked: the gradient comes back all-zero). "fem" therefore keeps >= 2
    patches, so the shared centre node stays a genuine interior dof.
    """
    coefficient, _ = _network()
    k = 1 if kind == "dg" else N_PATCHES_PER_SIDE
    container, _ = CONTAINERS[kind](coefficient, k=k)
    cls = type(container)
    dofs = container._initial_dofs() + 1.0
    space = DGEllipticApproximationSpace(
        dims={"x": 2, "dofsl": 1}, list_assemblers=[container], model_type="x_dofsl"
    )
    active, frozen = auto_partition(space)

    def residual_norm(models):
        (assembler,) = auto_combine(models, frozen).assemblers
        return scimba.xp.sum(cls._assembly_scheme_pure(assembler, dofs) ** 2)

    # ⚠ `scimba.grad` alone still evaluates the forward+backward pass in EAGER
    # mode -- every op in `_assembly_scheme_pure`'s vmapped assembly compiles
    # its own one-op XLA kernel, the "eager JAX arithmetic" trap in
    # CLAUDE.md. Wrapping the whole `grad` in one outer `scimba.jit` traces the
    # graph ONCE instead: measured (CPU) 6.5s -> 1.4s for "dg", 5.8s -> 0.7s
    # for "fem", for a drift of 0.0 ("fem") / 8.9e-16 ("fem"'s own worst
    # leaf; "dg" bit-exact) -- machine precision, far below anything this
    # test checks. Verified separately that this does NOT hit the
    # `boundary_scale`/`boundary_conditions`-dict-reordering trap flagged in
    # `test_block_structured_scheme.py`: `_geometry_and_model` builds
    # `all_sides` via `sorted(...)` already, so the boundary conditions are
    # inserted in the same (alphabetical) order JAX's own dict-pytree
    # flattening would reorder them to -- a jit round-trip is a no-op on
    # that ordering here.
    grad = scimba.jit(scimba.grad(residual_norm))(active)
    leaves = [x for x in scimba.tree.leaves(grad) if hasattr(x, "shape")]
    assert leaves, "the coefficient reached the assembly with no parameter at all"
    assert all(bool(scimba.xp.all(scimba.xp.isfinite(x))) for x in leaves)
    assert sum(float(scimba.xp.sum(scimba.xp.abs(x))) for x in leaves) > 0.0

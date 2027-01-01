"""A BATCH of PDEs solved at once, and the uncertainty read off it (1D advection-diffusion).

    -d/dx (A du/dx) + b(x) du/dx = f    on [0, 1],   u(0) = u(1) = 0

The diffusion ``A`` and the source ``f`` are the same for every member; the
transport field ``b`` changes from one PDE to the next -- and these are truly
different FUNCTIONS (``1+x``, ``1+x^2``, ``1+sin(pi x/2)``, ...), each with its
own shape. They are all solved in **a single
compiled program**, then the mean and the standard deviation of the solutions
are read: the simplest uncertainty quantification there is, and above all a
check -- if the batching machinery is wrong somewhere, the variance shows it
before any test does.

How a batch of PDEs is built
----------------------------
Two building blocks, which come from the neural operators and work as they are
on the weak-form side:

* :class:`~scimba_jax.utils.functional_fields.AbstractFunctionalField` turns a
  FUNCTION into a pytree leaf. It stores the function in a class registry and
  keeps only its index, an integer; the call becomes a ``lax.switch`` on that
  index. This is what lets ``b`` vary from one PDE to the next, which a bare
  callable does not allow;
* :meth:`~scimba_jax.physical_models.abstract_physical_weak_model.AbstractPhysicalWeakModel.create_batch`
  stacks the leaves of a list of models into ONE batched model.

⚠ **What varies must be a LEAF.** A coefficient left as a bare callable stays
in the ``aux_data``, and the stacking then keeps the one of the FIRST model and
drops the others, **without raising anything**. The functional field is
exactly what avoids this trap.

⚠ **Why not ``scimba.vmap(EllipticFEscheme.solve)``.** ``Galerkin.solve`` ends
with ``self.variables.dofsl = ...``, a Python mutation, incompatible with
tracing. The PURE building blocks are used instead -- ``Galerkin.factorise``
and ``Galerkin._make_back_solve_fn`` -- as in
``solve_2d_helmholtz_robin_unstructured_disk_batched_sources.py``.

⚠ **But here the OPERATOR changes**, in addition to the right-hand side. In
the Helmholtz example only the source varied, so the factorisation was shared
and taken out of the ``vmap``; here ``b`` is in the bilinear form, so each PDE
has its own matrix and the factorisation goes INTO the ``vmap``. In 1D this is
the right tool -- a few hundred DOFs, a dense LU per member is free. In 2D/3D
it will be a preconditioned Krylov, and that is the only line to change.

What it costs (measured, CPU M3, Q2, 8 PDEs)
--------------------------------------------
⚠ Three things must be told apart, which the first draft of this file mixed
up: building the space and TRACING, COMPILING, and solving. Without that one
reads hundreds of milliseconds where the arithmetic is worth one, and believes
the batch is slow while measuring a trace ::

      cells   DOFs   trace+compile   SOLVE 8 PDEs   Python loop
        64     129        0.83 s          1.0 ms       4.08 s
       128     257        0.65 s          3.3 ms       4.14 s
       256     513        0.67 s         16.8 ms       4.13 s
       512    1025        0.72 s         86.5 ms       4.30 s

The solve follows the dense factorisation, so it climbs fast with the DOFs;
the tracing does not depend on the size -- it is the same graph. And the two
solutions agree to 8.8e-15.

⚠ **The "Python loop" column is FLAT**, and that is the most instructive thing
about it: 4.1 s whatever the resolution. It does not measure solves, it
measures eight compilations. The gain of the batch is therefore one
compilation instead of B -- and it vanishes the day the problem is large
enough for the arithmetic to dominate.

⚠ **The registry of the functional fields is global to the process and never
shrinks**, and this is the one thing to know before using it seriously.
``function_registry`` is a CLASS attribute: every field built adds an entry
to it for good. Yet ``__call__`` does a ``lax.switch`` over ALL the registered
branches -- the ones of the batch and every other -- and ``lax.switch`` under
``vmap`` degenerates into ``select_n``, so it runs them all. The cost per
evaluation therefore follows the number of functions EVER registered.
Measured, batch fixed at B=4, growing only the registry with functions the
batch does not use: 566 ms at 8 entries, 627 at 20, 765 at 68, 800 at 132.

Three ways out, from the least to the most clean:

* a **throwaway subclass per batch** (fresh registry, width = B) -- checked,
  the registry stays at 4 when the example's goes up to 16. In exchange, a new
  class is a new pytree type, so no executable is shared from one batch to the
  next: good for ONE batch, bad for a loop over batches;
* if the family is **parametric** (a single form, one coefficient that
  varies), do not go through the registry at all: an array leaf
  (``scimba.xp``) gives a single branch and full sharing of the executable.
  This is not the case here, where the forms really differ;
* **tabulate**: a weak form only ever reads ``b`` at the quadrature points,
  and those are FIXED by the mesh. The ``b`` of each member can therefore be
  evaluated once, outside the batch, and only an array ``(B, n_points)``
  carried -- no more registry, no more ``switch``, "different functions"
  becomes "different data". ⚠ This is precisely what separates this case from
  the neural operators: a PINN redraws its collocation points at each epoch,
  so the function must stay callable; a FEM quadrature does not move. Not
  implemented here.
"""

from __future__ import annotations

import copy
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.diffusion_advection_reaction_weak_form import (  # noqa: E501
    EllipticWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet
from scimba_jax.utils.functional_fields import AbstractFunctionalField

ORDER = 2
N_CELLS = 512
DIFFUSION = 0.05


class TransportField(AbstractFunctionalField):
    """``b(x)``, stored in a registry to become a pytree leaf.

    The pattern of the API: a subclass that redeclares ``function_registry``
    and ``branches``. This is no redundancy -- they are CLASS attributes, and
    redeclaring them is what keeps two fields of different kinds from sharing
    a registry and handing each other's functions back.

    The function is stored in the registry, the field keeps only its index
    (an integer, hence a leaf), and the call becomes a ``lax.switch`` on that
    index. This is what lets ``b`` vary from one PDE to the next, which a bare
    callable does not allow: it would stay in the ``aux_data``.
    """

    label: str = "transport"
    function_registry: list = []
    branches: list = []


# ⚠ A TIGHT family, and this is what makes the UQ say something. The eight
# transports are all 1 at x=0 and 2 at x=1: same global behaviour, different
# interior shapes. With widely spread transports (x against x^2 against 1+x),
# the standard-deviation band covers almost the whole figure and only measures
# the extent of the catalogue -- a choice of the user, with nothing to say
# about the problem. Kept tight, the standard deviation says what it is meant
# to say: how much the solution moves when the shape of the transport is only
# known approximately.
TRANSPORTS = {
    "1 + x": lambda x: scimba.xp.array([1.0 + x[0]]),
    "1 + x^2": lambda x: scimba.xp.array([1.0 + x[0] ** 2]),
    "1 + x^3": lambda x: scimba.xp.array([1.0 + x[0] ** 3]),
    "1 + x(3-x)/2": lambda x: scimba.xp.array([1.0 + x[0] * (3.0 - x[0]) / 2.0]),
    "1 + sin(pi x/2)": lambda x: scimba.xp.array(
        [1.0 + scimba.xp.sin(0.5 * scimba.xp.pi * x[0])]
    ),
    "1 + (1-cos(pi x))/2": lambda x: scimba.xp.array(
        [1.0 + 0.5 * (1.0 - scimba.xp.cos(scimba.xp.pi * x[0]))]
    ),
    "1 + tanh(2x)/tanh(2)": lambda x: scimba.xp.array(
        [1.0 + scimba.xp.tanh(2.0 * x[0]) / scimba.xp.tanh(2.0)]
    ),
    "1 + (e^x-1)/(e-1)": lambda x: scimba.xp.array(
        [1.0 + (scimba.xp.exp(x[0]) - 1.0) / (np.e - 1.0)]
    ),
}


# ⚠ The fields are built ONCE, here, and reused. Building them in
# `make_model` -- what this file used to do -- registers the SAME functions
# again at every call: measured, the registry goes from 8 to 16, 24, 32 over
# four builds of the same batch, while there were only ever 8 functions. And
# it matters: every registry entry adds **2 `select_n` to the traced graph,
# for good, whether it is used or not** -- measured 137 for a registry of 16,
# 377 for 136, perfectly linear. Reusing the objects freezes the registry (+0
# over four passes) without changing anything in the mechanism.
TRANSPORT_FIELDS = {name: TransportField(fn) for name, fn in TRANSPORTS.items()}


def make_model(transport: TransportField) -> AbstractPhysicalWeakModel:
    """The variational model of ONE of the PDEs of the batch.

    Args:
        transport: The transport field, taken from :data:`TRANSPORT_FIELDS`.
            ⚠ A FIELD already built: building one here would register the
            same function again at every call.

    Returns:
        The model, ready to be stacked with its peers.
    """
    form = EllipticWeakForm(
        dim=1,
        A=lambda _x: scimba.xp.eye(1) * DIFFUSION,
        # ⚠ The ONLY wrapped coefficient: it is the only one that varies.
        # Wrapping `A` or `f` as well would work, but would add branches to the
        # switch for functions identical from one member to the next.
        b=transport,
        c=lambda _x: scimba.xp.array(0.0),
        f=lambda _x: scimba.xp.ones(()),
    )
    model = AbstractPhysicalWeakModel(dim=1)
    model.add_weak_form("main", form)
    for side in ("west", "east"):
        model.add_boundary_condition(side, Dirichlet(lambda _x: scimba.xp.zeros(1)))
    return model


def make_scheme(model: AbstractPhysicalWeakModel) -> EllipticFEscheme:
    """The FEM space, built ONCE and shared by the whole batch.

    The mesh, the basis and the numbering do not depend on ``b``: rebuilding
    them per PDE would pay B times for an identical geometry, and would keep
    the batch from fitting in a single compiled program.

    Args:
        model: A model of the batch, any of them.

    Returns:
        The reference scheme.
    """
    mesh = Mesh(
        dim=1,
        n_cells=(N_CELLS,),
        ref_quad=UnitSquareTensorized(dim=1, order=2 * ORDER + 2),
        mapping=Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)]),
    )
    return EllipticFEscheme(model, lagrange_space(mesh, ORDER, by_logical=False))


def compile_batch(models: list[AbstractPhysicalWeakModel]):
    """Prepare the batch: the FEM space, the stacked model, and the jitted callable.

    ⚠ The callable is RETURNED, so that the caller can keep it. A fresh jitted
    function has an empty cache: rebuilding it at every solve retraces the
    whole residual, which makes one read hundreds of milliseconds where the
    arithmetic is worth one.

    Args:
        models: The models, one per PDE.

    Returns:
        ``(scheme, run, batched)`` -- ``run(batched)`` returns ``(B, n_dofs, 1)``.
    """
    reference = make_scheme(models[0])
    batched = type(models[0]).create_batch(models)
    back_solve = EllipticFEscheme._make_back_solve_fn()
    start = reference._initial_dofs()

    def solve_one(pde):
        # ⚠ `copy.copy` of the reference scheme: THE SAME space is wanted, with
        # another model -- exactly what `_with_pde` does in the multi-patch
        # containers.
        scheme = copy.copy(reference)
        scheme.pde = pde
        factorisation = EllipticFEscheme.factorise(scheme, start)
        return back_solve(scheme, start, factorisation.lu, factorisation.pivots)

    return reference, scimba.jit(scimba.vmap(solve_one)), batched


def nodal_positions(scheme: EllipticFEscheme) -> np.ndarray:
    """Abscissae of the DOFs, to plot without evaluating the basis again.

    Args:
        scheme: The scheme.

    Returns:
        ``(n_dofs,)``.
    """
    return np.linspace(0.0, 1.0, scheme.variables.n_nodes_total)


if __name__ == "__main__":
    build_start = time.perf_counter()
    models = [make_model(field) for field in TRANSPORT_FIELDS.values()]
    build_seconds = time.perf_counter() - build_start
    print(f"{len(models)} PDEs: {', '.join(TRANSPORTS)}")
    print(
        f"registry: {len(TransportField.function_registry)} functions, "
        f"hence {2 * len(TransportField.function_registry)} select_n in the graph"
    )

    # ── The batch, step by step ──────────────────────────────────────────
    # ⚠ The jitted callable is KEPT between the two calls. Calling
    # `solve_batch` again would measure a new trace every time instead of the
    # arithmetic -- a mistake made while writing this file, which made one
    # read 0.6 s where the solve is worth 1 ms.
    start = time.perf_counter()
    scheme, run, batched = compile_batch(models)
    trace_seconds = time.perf_counter() - start

    start = time.perf_counter()
    dofs = scimba.block_until_ready(run(batched))
    cold_seconds = time.perf_counter() - start

    start = time.perf_counter()
    for _ in range(20):
        warm = run(batched)
    scimba.block_until_ready(warm)
    warm_seconds = (time.perf_counter() - start) / 20

    # ── The reference: a Python loop over the same PDEs ──────────────────
    reference = make_scheme(models[0])
    back_solve = EllipticFEscheme._make_back_solve_fn()
    zero = reference._initial_dofs()
    start = time.perf_counter()
    loop = []
    for model in models:
        one = copy.copy(reference)
        one.pde = model
        factorisation = EllipticFEscheme.factorise(one, zero)
        loop.append(back_solve(one, zero, factorisation.lu, factorisation.pivots))
    loop = scimba.block_until_ready(scimba.xp.stack(loop))
    loop_seconds = time.perf_counter() - start

    print(f"\n{'step':34s} {'seconds':>10s}")
    print("-" * 45)
    print(f"{'building the models':34s} {build_seconds:10.2f}")
    print(f"{'FEM space + trace of the batch':34s} {trace_seconds:10.2f}")
    print(f"{'compilation (1st call)':34s} {cold_seconds:10.2f}")
    print(f"{'SOLVE of the 8 PDEs (arithmetic)':34s} {warm_seconds:10.4f}")
    print(f"{'Python loop, same result':34s} {loop_seconds:10.2f}")
    print(
        f"{'gap batch / loop':34s} {float(scimba.xp.max(scimba.xp.abs(dofs - loop))):10.2e}"
    )

    values = np.asarray(dofs[:, :, 0])
    mean, std = values.mean(axis=0), values.std(axis=0)
    # ⚠ The check that matters. Had the stacking kept the first model and
    # dropped the others -- the aux_data trap -- all the columns would be
    # equal and the standard deviation would be zero, which LOOKS like a
    # result instead of raising.
    print(f"{'max std (non-degenerate)':28s} {std.max():9.2e}")

    x = nodal_positions(scheme)
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    for (label, _), row in zip(TRANSPORTS.items(), values):
        axes[0].plot(x, row, lw=1.0, alpha=0.8, label=label)
    axes[0].set(title=f"{len(models)} PDEs, a single vmap", xlabel="x", ylabel="u")
    axes[0].legend(fontsize=7, ncol=2)
    axes[0].grid(alpha=0.25)

    axes[1].fill_between(x, mean - std, mean + std, alpha=0.3, label="mean ± std")
    axes[1].plot(x, mean, lw=2, label="mean")
    axes[1].set(
        title="uncertainty on the shape of the transport", xlabel="x", ylabel="u"
    )
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    output = Path(__file__).with_name("uq_batched_transport_1d.png")
    figure.savefig(output, dpi=110)
    print(f"\nfigure: {output}")
    plt.show()

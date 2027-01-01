"""Worked example of doc_dev/guide_preconditioner.html.

A block-Jacobi preconditioner of consecutive DOFs, written the scimba way:

* the structure (which COO triplets fall in a block, and where) is read once
  on the host;
* the values (the inverted blocks) are array computations on the operator's
  triplets, traceable, so the same code runs inside a solve, in a batch and
  in a one-jit refresh;
* the action carries its transpose, for the adjoint of an implicit gradient.
"""

# --8<-- [start:imports]
import logging
from typing import Any, Callable

import jax
import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.solvers.newton import LinearKrylov
from scimba_jax.linear_approximation.solvers.preconditioners import (
    AbstractPreconditioner,
    per_solve,
)
from scimba_jax.linear_approximation.transfer.hierarchy import level_from_scheme
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.diffusion_advection_reaction_weak_form import (  # noqa: E501
    EllipticWeakForm,
)
from scimba_jax.utils.functional_fields import ParametricField
from scimba_jax.utils.scimba_pytree import ScimbaPytree

# --8<-- [end:imports]


# --8<-- [start:preconditioner]
class BlockPlan(ScimbaPytree):
    """The STRUCTURE of a block-Jacobi: where each triplet goes. Host, once.

    Index tables are device arrays (children): numpy tables would be constants
    of every compiled program that reads them. Sizes are Python ints (static).
    """

    def __init__(self, keep, slot, pad, n_blocks: int, block: int, n_dofs: int):
        self.keep = scimba.xp.asarray(keep)  # triplets inside a diagonal block
        self.slot = scimba.xp.asarray(slot)  # their flat place in (n_blocks, b, b)
        self.pad = scimba.xp.asarray(pad)  # diagonal places of the padded tail
        self.n_blocks, self.block, self.n_dofs = n_blocks, block, n_dofs


def block_plan(rows, cols, n_dofs: int, block: int) -> BlockPlan:
    """Read the pattern of the operator (numpy, concrete even under a trace)."""
    rows, cols = np.asarray(rows), np.asarray(cols)
    inside = rows // block == cols // block
    r, c = rows[inside], cols[inside]
    slot = (r // block) * block * block + (r % block) * block + c % block
    n_blocks = -(-n_dofs // block)
    tail = np.arange(n_dofs, n_blocks * block)  # a last, partial block
    pad = (tail // block) * block * block + (tail % block) * (block + 1)
    return BlockPlan(np.flatnonzero(inside), slot, pad, n_blocks, block, n_dofs)


def block_inverses(plan: BlockPlan, values):
    """VALUES: scatter the triplets into blocks, invert. Array work, traceable."""
    flat = scimba.xp.zeros(plan.n_blocks * plan.block**2, dtype=values.dtype)
    flat = scimba.at(flat)[plan.slot].add(values[plan.keep])  # duplicates add
    flat = scimba.at(flat)[plan.pad].add(1.0)  # identity on the padded tail
    return scimba.xp.linalg.inv(flat.reshape(plan.n_blocks, plan.block, plan.block))


class BlockJacobiAction:
    """``M^-1`` as a Krylov solver receives it, with its transpose (the adjoint)."""

    def __init__(self, inverses, n_dofs: int):
        self.inverses, self.n_dofs = inverses, n_dofs

    def _apply(self, r, spec: str):
        n_blocks, block, _ = self.inverses.shape
        padded = scimba.xp.concatenate(
            [r, scimba.xp.zeros(n_blocks * block - self.n_dofs, dtype=r.dtype)]
        )
        out = scimba.xp.einsum(spec, self.inverses, padded.reshape(n_blocks, block))
        return out.reshape(-1)[: self.n_dofs]

    def __call__(self, r):
        """``M^-1 r``."""
        return self._apply(r, "cij,cj->ci")

    def transpose(self, r):
        """``M^-T r``: what the adjoint solve ``J^T lam = rhs`` applies."""
        return self._apply(r, "cji,cj->ci")


class BlockJacobi(AbstractPreconditioner):
    """Block Jacobi on consecutive DOFs, set up in each solve on the solved operator.

    Configuration only (a Python int): nothing to store, nothing to refresh.
    ``sets_up_on_solved_scheme``: ``build`` reads the operator it is given, so a
    batch of solves gets one preconditioner per member (``per_solve`` returns
    it unchanged).
    """

    wants_operator = True  # NewtonKrylov._precond hands the operator as 5th arg
    sets_up_on_solved_scheme = True

    def __init__(self, block: int):
        self.block = int(block)

    def build(self, scheme_pytree, dofsl, residual_fn=None, jvp_fn=None, operator=None):
        triplets = None if operator is None else operator.coo()
        if triplets is None:
            raise ValueError("BlockJacobi needs an operator with assembled blocks.")
        values, rows, cols = triplets
        plan = block_plan(rows, cols, int(np.prod(operator.shape)), self.block)
        return BlockJacobiAction(block_inverses(plan, values), plan.n_dofs)

    def freeze(self, operator) -> "FrozenBlockJacobi":
        """Set up once, outside any solve; the result is a pytree preconditioner."""
        values, rows, cols = operator.coo()
        plan = block_plan(rows, cols, int(np.prod(operator.shape)), self.block)
        return FrozenBlockJacobi(plan, block_inverses(plan, values))


@scimba.jit
def _refreshed_inverses(plan: BlockPlan, values):
    """One compiled program per STRUCTURE (the plan's treedef), any new values."""
    return block_inverses(plan, values)


class FrozenBlockJacobi(ScimbaPytree):
    """The same preconditioner with its arrays as children: an argument of the solve.

    New values on the same structure do not recompile the solve
    (``refreshed``), and the plan is kept for that refresh.
    """

    wants_operator = True
    builds_from_operator = True  # build reads self (and an operator) only

    def __init__(self, plan: BlockPlan, inverses):
        self.plan, self.inverses = plan, inverses

    def build(self, scheme_pytree=None, dofsl=None, residual_fn=None, jvp_fn=None,
              operator=None):  # fmt: skip
        return BlockJacobiAction(self.inverses, self.plan.n_dofs)

    def refreshed(self, operator) -> "FrozenBlockJacobi":
        """New operator values, same pattern: one jit, no recompilation."""
        return FrozenBlockJacobi(
            self.plan, _refreshed_inverses(self.plan, operator.coo()[0])
        )


# --8<-- [end:preconditioner]


def _conductivity(params, x):
    return scimba.xp.diag(
        scimba.xp.stack([scimba.xp.ones(()), params[0]])
    )  # diag(1, kappa)


def _one(x):
    return scimba.xp.ones(())


def _zero(x):
    return scimba.xp.zeros(1)


def _scheme(kappa: float, n: int = 12):
    mesh = cartesian_mesh((n, n), quad_order=3)
    form = EllipticWeakForm(
        dim=2, A=ParametricField(_conductivity, scimba.xp.asarray([kappa])), f=_one
    )
    model = AbstractPhysicalWeakModel.from_weak_form(form, dirichlet=_zero)
    return EllipticFEscheme(
        model, lagrange_space(mesh, 1, by_logical=False, value_equal=True)
    )


class _CountCompilations(logging.Handler):
    def __init__(self):
        super().__init__()
        self.count = 0

    def emit(self, record):
        if record.getMessage().startswith("Compiling "):
            self.count += 1


def _compilations(fn: Callable) -> tuple[Any, int]:
    """``(fn(), number of XLA compilations it triggered)``; 0 on torch (no count)."""
    if scimba.get_backend() != "jax":
        return fn(), 0
    counter = _CountCompilations()
    logger = logging.getLogger("jax._src.interpreters.pxla")
    logger.addHandler(counter)
    previous = jax.config.jax_log_compiles
    jax.config.update("jax_log_compiles", True)
    try:
        out = fn()
        scimba.block_until_ready(out)
    finally:
        jax.config.update("jax_log_compiles", previous)
        logger.removeHandler(counter)
    return out, counter.count


# --8<-- [start:tests]
def _solve(scheme, preconditioner):
    solver = LinearKrylov(tol=1e-10, cg_solver="lax", preconditioner=preconditioner)
    return EllipticFEscheme.solve_pure(scheme, solver=solver)


def test_block_jacobi_helps_cg_and_does_not_change_the_solution():
    # strong coupling along the last axis: a block of one grid line (13 DOFs)
    scheme = _scheme(100.0)
    plain, report_plain = _solve(scheme, None)
    precond, report_block = _solve(scheme, BlockJacobi(13))
    np.testing.assert_allclose(precond, plain, atol=1e-8)
    assert int(report_block.n_linear) < int(report_plain.n_linear)
    assert per_solve(BlockJacobi(13)).__class__ is BlockJacobi  # set up per member


def test_the_transpose_is_the_adjoint_of_the_action():
    # a NON symmetric operator: M^-T must differ from M^-1 and be its transpose
    rng = np.random.default_rng(0)
    a = rng.normal(size=(10, 10)) + 4 * np.eye(10)
    rows, cols = np.nonzero(np.ones_like(a))
    plan = block_plan(rows, cols, 10, 4)  # blocks 4 + 4 + 2 (padded tail)
    action = BlockJacobiAction(
        block_inverses(plan, scimba.xp.asarray(a[rows, cols])), 10
    )
    x, y = rng.normal(size=10), rng.normal(size=10)
    forward = float(scimba.xp.dot(scimba.xp.asarray(y), action(scimba.xp.asarray(x))))
    backward = float(
        scimba.xp.dot(action.transpose(scimba.xp.asarray(y)), scimba.xp.asarray(x))
    )
    assert abs(forward - backward) < 1e-12
    assert (
        float(
            scimba.xp.linalg.norm(
                action(scimba.xp.asarray(x)) - action.transpose(scimba.xp.asarray(x))
            )
        )
        > 1e-3
    )


def test_refresh_is_a_fresh_set_up_and_compiles_once_for_all_values():
    first, second, third = _scheme(1.0), _scheme(5.0), _scheme(0.2)
    frozen = BlockJacobi(13).freeze(level_from_scheme(first).matvec)
    refreshed, n_first = _compilations(
        lambda: frozen.refreshed(level_from_scheme(second).matvec)
    )
    fresh = BlockJacobi(13).freeze(level_from_scheme(second).matvec)
    np.testing.assert_allclose(refreshed.inverses, fresh.inverses, rtol=1e-12)
    assert n_first <= 1
    _, n_later = _compilations(
        lambda: frozen.refreshed(level_from_scheme(third).matvec)
    )
    assert n_later == 0  # new values, same structure
    # the frozen object is an argument of the solve: new values, no recompilation
    _solve(second, frozen)
    _, n_solve = _compilations(
        lambda: _solve(third, refreshed.refreshed(level_from_scheme(third).matvec))
    )
    assert n_solve == 0


def test_the_set_up_batches_under_vmap():
    first, second = _scheme(1.0), _scheme(3.0)
    plan = block_plan(*level_from_scheme(first).matvec.coo()[1:], 169, 13)
    stacked = scimba.xp.stack(
        [level_from_scheme(s).matvec.coo()[0] for s in (first, second)]
    )
    batched = scimba.vmap(lambda v: block_inverses(plan, v))(stacked)
    for k in range(2):
        np.testing.assert_allclose(
            batched[k], block_inverses(plan, stacked[k]), rtol=1e-12
        )


def test_a_misspelt_attribute_or_a_wrong_operator_declaration_is_an_error():
    import pytest

    from scimba_jax.linear_approximation.solvers.newton import preconditioner_jvp
    from scimba_jax.linear_approximation.solvers.preconditioners import (
        AbstractPreconditioner,
    )

    with pytest.raises(TypeError, match="did you mean 'wants_operator'"):

        class Typo(AbstractPreconditioner):
            want_operator = True

            def build(self, scheme_pytree, dofsl, residual_fn, jvp_fn=None):
                return lambda r: r

    with pytest.raises(TypeError, match="operator=None"):

        class Undeclared(AbstractPreconditioner):  # takes `operator`, not declared
            def build(
                self, scheme_pytree, dofsl, residual_fn, jvp_fn=None, operator=None
            ):
                return lambda r: r

    with pytest.raises(TypeError, match="has no `operator` parameter"):

        class NoOperator(AbstractPreconditioner):
            wants_operator = True

            def build(self, scheme_pytree, dofsl, residual_fn, jvp_fn=None):
                return lambda r: r

    assert AbstractPreconditioner.wants_operator is False  # explicit defaults
    assert AbstractPreconditioner.builds_from_operator is False

    # the two JVP conventions: (scheme, dofsl, v) for the solver, (dofsl, v) bound
    bound = preconditioner_jvp(lambda scheme, x, v: scheme + x * v, 1.0)
    assert bound(2.0, 3.0) == 7.0
    with pytest.raises(TypeError, match="solver-side convention"):
        bound("scheme", 2.0, 3.0)
    with pytest.raises(TypeError, match="preconditioner-side"):
        preconditioner_jvp(lambda x, v: x * v, 1.0)


# --8<-- [end:tests]

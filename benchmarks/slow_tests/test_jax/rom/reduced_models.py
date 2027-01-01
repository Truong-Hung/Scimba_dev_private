"""Slow runs moved from tests/test_jax/rom/test_reduced_models.py (each over 10 s cold); run by hand, not by pytest."""

import time

import numpy as np
import pytest
from test_jax.rom.test_reduced_models import (  # noqa: F401
    DG_FLUX,
    DG_SPACE,
    DIM,
    FEM_RANGE,
    FEM_SPACE,
    PRESSURE,
    SMALL_DG,
    SMALL_FEM,
    VELOCITY,
    Reaction,
    Velocity,
    _anisotropic,
    _assembly_errors,
    _jitted_assembly,
    _one,
    _ramp,
    _relative,
    _rom_error,
    _uniform,
    _zero1,
    build_nonlinear,
    build_small_fem,
    build_stokes,
    dg_case,
    fem_problem,
    stokes_case,
)

import scimba
from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
    EllipticDGscheme,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.solvers.newton import LinearSolve
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.diffusion_advection_reaction_weak_form import (  # noqa: E501
    EllipticWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import (
    Dirichlet,
    Neumann,
    Robin,
)
from scimba_jax.rom.basis import POD
from scimba_jax.rom.detect import detect
from scimba_jax.rom.hyperreduction import OperatorEIM
from scimba_jax.rom.inner_product import InnerProduct
from scimba_jax.rom.linear import LinearROM
from scimba_jax.rom.problem import (
    ParametricProblem,
)
from scimba_jax.rom.supremizer import inf_sup_constant, supremizer_enrichment


def bench_fem_assembly_from_pointwise_tangents():
    model = AbstractPhysicalWeakModel(dim=DIM)
    form = EllipticWeakForm(
        dim=DIM, A=_anisotropic, b=Velocity([0.3, 0.7]), c=Reaction([0, 1.5]), f=_one
    )
    model.add_weak_form("main", form)
    model.add_boundary_condition("west", Dirichlet(_ramp))
    model.add_boundary_condition("east", Robin(2.0, _ramp))
    model.add_boundary_condition("north", Neumann(_ramp))
    op, columns, res, kinds = _assembly_errors(EllipticFEscheme(model, SMALL_FEM))
    print(f"\n[fem] operator {op:.1e}, columns {columns:.1e}, residual {res:.1e}")
    assert kinds == ["cells", "boundary_faces", "boundary_faces"]
    assert max(op, columns, res) < 1e-13
    # a nonlinear form: the tangent at a nonzero state
    op, _, res, _ = _assembly_errors(build_nonlinear(None, scimba.xp.ones(3)))
    print(f"[fem nonlinear] operator {op:.1e}, residual {res:.1e}")
    assert max(op, res) < 1e-13


def bench_dg_assembly_from_pointwise_tangents():
    model = AbstractPhysicalWeakModel(dim=DIM)
    form = EllipticWeakForm(
        dim=DIM, A=_anisotropic, b=Velocity([2.5, 0.7]), c=Reaction([0, 1.5]), f=_one
    )
    model.add_weak_form("main", form)
    for side in ("west", "south", "north"):
        model.add_boundary_condition(side, Dirichlet(_ramp))
    model.add_boundary_condition("east", Robin(2.0, _ramp))
    op, columns, res, kinds = _assembly_errors(
        EllipticDGscheme(model, SMALL_DG, DG_FLUX)
    )
    print(f"\n[dg] operator {op:.1e}, columns {columns:.1e}, residual {res:.1e}")
    assert kinds == ["cells", "interior_faces", "boundary_faces", "boundary_faces"]
    assert max(op, columns, res) < 1e-13


def bench_stokes_assembly_and_vmap_in_mu():
    op, _, res, kinds = _assembly_errors(build_stokes(None, scimba.xp.ones(3)))
    print(f"\n[stokes] operator {op:.1e}, residual {res:.1e}")
    # momentum: cells and its east face; continuity: cells
    assert kinds == ["cells", "boundary_faces", "cells"]
    assert max(op, res) < 1e-13
    problem = ParametricProblem(build_stokes)
    mus = _uniform(0, [0.5, 0.5, 0.2], [2.0, 2.0, 0.8], 2)
    problem.prepare(mus[0])
    batch = scimba.jit(lambda p, m: p.pointwise_batch(m))(problem, mus)
    for j in range(2):
        one = problem.pointwise(mus[j])
        for a, b in zip(
            scimba.tree_util.tree_leaves(batch.values),
            scimba.tree_util.tree_leaves(one.values),
        ):
            np.testing.assert_allclose(np.asarray(a[j]), np.asarray(b), atol=1e-13)


def bench_dg_rom_parametric_velocity_galerkin_and_lspg(dg_case):
    problem, mus, test_mus, train, test = dg_case
    structure = detect(problem, mus)
    for k in structure.kinds:
        if k.n_varying:
            s = " ".join(f"{v:.0e}" for v in k.singular_values[:8])
            print(
                f"\n[dg detect] {k.kind}/{k.part}: rank {k.rank}, "
                f"affine {k.affine}: {s}"
            )
    ranks = [4]
    out = {"galerkin": [], "lspg": []}
    for r in ranks:
        basis = POD(r=r, space=DG_SPACE).build(train)
        roms = {
            p: LinearROM.build(
                problem,
                basis,
                mus,
                projection=p,
                structure=structure,
                residual_norm=True,
            )
            for p in out
        }
        for p, rom in roms.items():
            out[p].append(_rom_error(rom, basis, test_mus, test))
        # LSPG minimises the residual norm over the span: never above Galerkin's
        for mu in test_mus:
            norms = {
                p: float(rom.residual_norm(rom.solve_pure(mu)[0], mu))
                for p, rom in roms.items()
            }
            assert norms["lspg"] <= norms["galerkin"] * (1.0 + 1e-10)
        projection = float(
            np.max(np.asarray(basis.projection_error(test.values, True)))
        )
        print(
            f"[dg rom] r={r}: galerkin {out['galerkin'][-1]:.1e}, lspg "
            f"{out['lspg'][-1]:.1e}, projection {projection:.1e}, terms D "
            f"{roms['lspg'].interpolation.n_terms('D')}"
        )
    for p in out:
        # the decrease with r is a study: rom_convergence
        assert out[p][-1] < 0.3


def bench_stokes_with_and_without_supremizers(stokes_case):
    problem, mus, test_mus, structure, train, test = stokes_case
    assert structure.linear and structure.lifting_parametric
    assert structure.kind("cells", "D").affine  # the viscosity
    assert not structure.kind("cells", "N").affine  # the moving bump
    energy = InnerProduct.energy(build_stokes(None, mus[0]), space=0)
    results = {}
    for ranks in [(2, 4)]:
        basis = POD(r=ranks, space=[VELOCITY, PRESSURE]).build(train)
        enriched = supremizer_enrichment(problem, basis, mus[:1], inner_product=energy)
        for name, b in (("plain", basis), ("supremizers", enriched)):
            rom = LinearROM.build(
                problem,
                b,
                mus,
                structure=structure,
                hyper_reduction=OperatorEIM(m={("cells", "N"): 12}),
            )
            error = _rom_error(rom, b, test_mus, test)
            beta = float(inf_sup_constant(rom, test_mus[0], velocity_product=energy))
            results[(ranks, name)] = (error, beta)
            print(
                f"\n[stokes] {ranks} {name} {b.ranks}: error {error:.1e}, "
                f"beta {beta:.2e}"
            )
    (e_plain, b_plain), (e_sup, b_sup) = (
        results[((2, 4), "plain")],
        results[((2, 4), "supremizers")],
    )
    assert b_plain < 1e-2 and b_sup > 0.2
    assert e_sup < 1e-2 < e_plain


@pytest.mark.parametrize("family", ["fem", "dg"])
def bench_boundary_conditions_out_of_key_order(family):
    """Eager tangents assembled in a jit (the scheme a jit argument).

    A pytree round trip rebuilds the conditions' dict in sorted key order;
    the boundary groups index the conditions (FEM) or batches (DG) by
    position, so both orders must agree. Before the fix the boundary data
    landed on the wrong sides (measured 1.6 relative, FEM and DG) and
    ``LinearROM`` was wrong for any basis (found by the thermal-block example).
    """
    from scimba_jax.linear_approximation.galerkin.pointwise import pointwise
    from scimba_jax.rom.reduced_solve import scheme_residual

    model = AbstractPhysicalWeakModel(dim=DIM)
    model.add_weak_form(
        "main",
        EllipticWeakForm(
            dim=DIM,
            A=_anisotropic,
            b=Velocity([2.5, 0.7]),
            c=Reaction([0, 1.5]),
            f=_one,
        ),
    )
    # insertion order north, south, east, west: not the sorted order
    model.add_boundary_condition("north", Dirichlet(_ramp))
    model.add_boundary_condition("south", Neumann(_ramp))
    model.add_boundary_condition("east", Robin(2.0, _ramp))
    if family == "fem":
        model.add_boundary_condition("west", Neumann(_zero1))
        scheme = EllipticFEscheme(model, SMALL_FEM)
    else:
        # two Dirichlet sides in one DG batch, inserted out of order
        model.add_boundary_condition("west", Dirichlet(_zero1))
        scheme = EllipticDGscheme(model, SMALL_DG, DG_FLUX)
    n = int(scheme._initial_dofs().size)
    rng = np.random.default_rng(0)
    u = scimba.xp.asarray(rng.normal(size=n))
    v = scimba.xp.asarray(rng.normal(size=n))
    residual, jvp = scimba.linearize(scheme_residual(scheme), u)
    tangents = pointwise(scheme, u)
    flux, operator = _jitted_assembly(scheme, tangents, u, v)
    errors = (_relative(flux, residual), _relative(operator, jvp(v)))
    print(f"\n[{family} key order] residual {errors[0]:.1e}, operator {errors[1]:.1e}")
    assert max(errors) < 1e-13


def bench_linear_rom_exact_for_a_full_basis():
    problem = ParametricProblem(build_small_fem, solver=LinearSolve())
    mus = _uniform(4, *FEM_RANGE, 8)
    test_mus = _uniform(5, *FEM_RANGE, 3)
    free = np.asarray(problem.prepare(mus[0]).free(mus[0]))
    n_free = int(free.sum())
    # every free DOF in the span: r = number of free DOFs
    basis = POD(r=n_free, space=SMALL_FEM).build(scimba.xp.asarray(np.diag(free)))
    test = problem.snapshots(test_mus)
    for projection in ("galerkin", "lspg"):
        rom = LinearROM.build(problem, basis, mus, projection=projection)
        error = _rom_error(rom, basis, test_mus, test)
        print(f"\n[full basis {projection}] r = {n_free}: error {error:.1e}")
        assert error < 1e-10


def bench_fem_rom_error_decreases_with_r(fem_problem):
    problem, mus, structure = fem_problem
    train = problem.snapshots(mus)
    test_mus = _uniform(6, *FEM_RANGE, 5)
    test = problem.snapshots(test_mus)
    ranks, errors, projections = [1, 8], [], []
    for r in ranks:
        basis = POD(r=r, space=FEM_SPACE).build(train)
        start = time.perf_counter()
        rom, report = LinearROM.build(
            problem, basis, mus, structure=structure, return_report=True
        )
        offline = time.perf_counter() - start
        assert report["exact"] == {
            ("cells", "D"): True,
            ("boundary_faces", "D"): True,
            ("cells", "N"): True,
            ("boundary_faces", "N"): True,
        }
        errors.append(_rom_error(rom, basis, test_mus, test))
        projections.append(
            float(np.max(np.asarray(basis.projection_error(test.values, True))))
        )
        print(
            f"\n[fem rom] r={r}: error {errors[-1]:.1e}, projection "
            f"{projections[-1]:.1e}, offline {offline:.2f} s"
        )
    # measured 8.0e-02 (r=1) to 9.5e-05 (r=8); the ranks 2 and 4 are a benchmark
    assert np.all(np.diff(errors) < 0) and errors[-1] < 1e-2 * errors[0]
    # Galerkin is quasi-optimal: within a small factor of the projection
    assert np.all(np.asarray(errors) < 3.0 * np.asarray(projections))

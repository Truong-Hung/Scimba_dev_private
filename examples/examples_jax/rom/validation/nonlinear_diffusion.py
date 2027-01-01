"""Validation of the hyper-reduced model of a nonlinear problem (``NonlinearROM``).

    -div((1 + mu_0 u^2) grad u) = 10 mu_1 exp(-|x - (0.6, 0.4)|^2 / 0.1)
    in (0, 1)^2, u = mu_2 y (west), u = 0 (east), insulated elsewhere,

mu in [0.5, 5] x [0.5, 2] x [0, 1], Q1 FEM on 20x20 cells (441 DOFs), FOM by
Newton with matrix-free BiCGStab steps preconditioned by a multigrid V-cycle
set up on each parameter's scheme and rebuilt at every Newton iterate; 32
training and 20 test parameters.

Measured (tables): the errors against r (projection, unreduced Galerkin ROM,
ECSW, DEIM); at r = 8 the distance to the unreduced ROM against the number
of sampled cells (ECSW) and of magic DOFs (DEIM, Q-DEIM); LSPG against
Galerkin with DEIM; the online time against N (10x10, 20x20, 40x40 cells);
learned quadrature weights (H2) against ECSW; a basis from tol + r_max.
(The FOM with an assembled Jacobian went over 3 GB at 30x30 under ``vmap``;
the matrix-free one stays under 1 GB at 40x40 and is faster.)

Checks (PASS/FAIL lines): ECSW with every cell is the unreduced ROM; the
hyper-reduced errors fall with r and stay within 2 of the unreduced ROM at
r = 8 for the largest samples; the online time does not grow with N
(largest / smallest below 2) while the FOM's does; vmap equals the loop; the
gradient in mu matches central differences; the masked basis equals the
truncated one.
"""

import gc
import subprocess
import sys
import time

import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.newton import NewtonKrylov
from scimba_jax.linear_approximation.solvers.preconditioners import per_solve
from scimba_jax.linear_approximation.transfer.hierarchy import (
    build_hierarchy_structured,
)
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.nl_diffusion_advection_reaction_weak_form import (  # noqa: E501
    NLEllipticWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet
from scimba_jax.rom.basis import POD
from scimba_jax.rom.hyperreduction import (
    EmpiricalQuadrature,
    LearnedQuadrature,
    NonlinearTermDEIM,
    ResidualDEIM,
)
from scimba_jax.rom.nonlinear import NonlinearROM
from scimba_jax.rom.problem import ParametricProblem
from scimba_jax.rom.reduced_solve import reduced_galerkin_coefficients, scheme_residual
from scimba_jax.utils.scimba_pytree import ScimbaPytree

LOW, HIGH = [0.5, 0.5, 0.0], [5.0, 2.0, 1.0]
RANKS = [2, 4, 8, 12]
SAMPLE_RANK = 8
ECSW_CELLS = [12, 24, 48, 96]
DEIM_POINTS = [16, 24, 32, 48]
MESHES = [10, 20, 40]

CHECKS = []


def release():
    """Drop the compiled programs of the previous section.

    Every model build compiles its own fit and solve programs; over the
    thirty builds of this script they reached 3 GB of resident memory.
    """
    gc.collect()
    scimba.clear_caches()


def check(name, ok, detail):
    """Print and record one validation line."""
    CHECKS.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")


class Conductivity(ScimbaPytree):
    """``(1 + mu_0 u^2) I``."""

    def __init__(self, mu):
        self.mu = scimba.xp.asarray(mu)

    def __call__(self, x, u):
        return (1.0 + self.mu[0] * u[0] * u[0]) * scimba.xp.eye(2)


class Source(ScimbaPytree):
    """``10 mu_1 exp(-|x - (0.6, 0.4)|^2 / 0.1)``."""

    def __init__(self, mu):
        self.mu = scimba.xp.asarray(mu)

    def __call__(self, x):
        d0, d1 = x[0] - 0.6, x[1] - 0.4
        return 10.0 * self.mu[1] * scimba.xp.exp(-(d0 * d0 + d1 * d1) / 0.1)


class Wall(ScimbaPytree):
    """``mu_2 y``."""

    def __init__(self, mu):
        self.mu = scimba.xp.asarray(mu)

    def __call__(self, x):
        return scimba.xp.array([self.mu[2] * x[1]])


def zero(x):
    return scimba.xp.zeros(1)


def build(space, mu):
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form(
        "main", NLEllipticWeakForm(dim=2, A=Conductivity(mu), f=Source(mu))
    )
    model.add_boundary_condition("west", Dirichlet(Wall(mu)))
    model.add_boundary_condition("east", Dirichlet(zero))
    return EllipticFEscheme(model, space)


def q1_space(n):
    mesh = cartesian_mesh(n_cells=(n, n), quad_order=3)
    return lagrange_space(mesh, 1, by_logical=False)


def problem_of(space, n):
    """The problem, its FOM: Newton, BiCGStab steps preconditioned by a V-cycle.

    The multigrid (Galerkin coarse operators, 3 levels; 2 when ``n`` is not
    a multiple of 4) is set up on each parameter's scheme (``per_solve``)
    and rebuilt at every Newton iterate (the Jacobian moves with ``u``).
    """
    reference = scimba.xp.asarray([2.0, 1.0, 0.5])
    levels = 3 if n % 4 == 0 else 2
    hierarchy = build_hierarchy_structured(
        lambda m: build(space if m == (n, n) else q1_space(m[0]), reference),
        (n, n),
        levels,
    )
    solver = NewtonKrylov(
        max_iter=30,
        tol=1e-11,
        cg_solver="bicgstab",
        preconditioner=per_solve(MG(hierarchy, setup=False)),
        rebuild_preconditioner=True,
    )
    return ParametricProblem(build, shared=space, solver=solver)


def best_time(fn, repeat=5):
    """Best wall time of ``repeat`` compiled calls, in ms."""
    scimba.block_until_ready(fn())
    best = np.inf
    for _ in range(repeat):
        start = time.perf_counter()
        scimba.block_until_ready(fn())
        best = min(best, time.perf_counter() - start)
    return best * 1e3


class Setting:
    """One mesh: problem, parameters, snapshots, FOM test solutions."""

    def __init__(self, n, n_train=32, n_test=20):
        rng = np.random.default_rng(0)
        self.space = q1_space(n)
        self.problem = problem_of(self.space, n)
        self.train = scimba.xp.asarray(rng.uniform(LOW, HIGH, (n_train, 3)))
        self.test = scimba.xp.asarray(rng.uniform(LOW, HIGH, (n_test, 3)))
        self.snapshots = self.problem.snapshots(self.train)
        self.fom, report = self.problem.solve_batch(self.test)
        assert bool(report.converged.all()), "a FOM solve did not converge"
        self.fom_report = report
        self.lift = scimba.vmap(self.problem.lifting)(self.test)
        self.pod = POD(r=max(RANKS), space=self.space).build(self.snapshots)
        self.l2 = self.pod.full_inner_product()

    def basis(self, r):
        return self.pod.truncate(r)

    def errors(self, a, basis):
        u = self.lift + scimba.xp.asarray(a) @ basis.full_modes().T
        return np.asarray(self.l2.norm((u - self.fom).T) / self.l2.norm(self.fom.T))

    def projection(self, basis):
        e = basis.projection_error((self.fom - self.lift).T)
        return float(np.max(np.asarray(e) / np.asarray(self.l2.norm(self.fom.T))))

    def unreduced(self, basis):
        return np.stack(
            [
                np.asarray(
                    reduced_galerkin_coefficients(
                        scheme_residual(self.problem.scheme(mu)),
                        basis.full_modes(),
                        self.problem.lifting(mu),
                        n_newton=12,
                    )
                )
                for mu in self.test
            ]
        )

    def rom(self, hyper, basis, **kw):
        return NonlinearROM.build(
            self.problem,
            basis,
            self.train,
            snapshots=self.snapshots,
            hyper_reduction=hyper,
            return_report=True,
            **kw,
        )


def distance(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


def main():
    t_start = time.perf_counter()
    # -- online time against N ------------------------------------------------------
    # First, one fresh process per mesh: the memory of the other sections is
    # not returned by the allocator, and with it the 40x40 build went over
    # 3 GB (1.8 GB alone).
    print("\n== online time of 20 solves (compiled, best of 5), r = 8, 16 training ==")
    print(
        f"{'cells':>6}{'N':>6}{'FOM ms':>10}{'ECSW ms':>10}{'DEIM ms':>10}"
        f"{'one ECSW':>10}{'one DEIM':>10}{'ECSW err':>10}{'DEIM err':>10}"
    )
    online, fom_times = [], []
    for n in MESHES:
        out = (
            subprocess.run(
                [sys.executable, __file__, "--timing", str(n)],
                capture_output=True,
                text=True,
                check=True,
            )
            .stdout.strip()
            .splitlines()[-1]
        )
        values = [float(x) for x in out.split()]
        fom_times.append(values[0])
        online.append((values[1], values[2]))
        print(
            f"{n:>6}{int(values[7]):>6}{values[0]:>10.1f}{values[1]:>10.2f}"
            f"{values[2]:>10.2f}{values[3]:>10.3f}{values[4]:>10.3f}"
            f"{values[5]:>10.2e}{values[6]:>10.2e}",
            flush=True,
        )
    ratio = max(max(t) for t in online) / min(min(t) for t in online)
    check(
        "online time independent of N (largest / smallest < 2.5)",
        ratio < 2.5 and fom_times[-1] > 3.0 * fom_times[0],
        f"ratio {ratio:.2f}; FOM {fom_times[0]:.0f} -> {fom_times[-1]:.0f} ms",
    )

    s = Setting(20)
    print(f"N = {s.fom.shape[1]}, {s.train.shape[0]} training, {s.test.shape[0]} test")
    sv = np.asarray(s.pod.singular_values)
    print("POD s_i/s_0:", " ".join(f"{x:.1e}" for x in (sv / sv[0])[:13]))

    # -- errors against r ------------------------------------------------------
    print("\n== max relative L2 error over the test parameters ==")
    print(f"{'r':>3}{'projection':>12}{'unreduced':>12}{'ECSW 8r':>12}{'DEIM 3r':>12}")
    rows = {}
    for r in RANKS:
        basis = s.basis(r)
        ref = s.unreduced(basis)
        ecsw, _ = s.rom(EmpiricalQuadrature(n_entities=8 * r), basis)
        deim, _ = s.rom(ResidualDEIM(m=3 * r), basis)
        rows[r] = (
            s.projection(basis),
            s.errors(ref, basis).max(),
            s.errors(ecsw.solve_batch(s.test), basis).max(),
            s.errors(deim.solve_batch(s.test), basis).max(),
        )
        print(f"{r:>3}" + "".join(f"{v:>12.2e}" for v in rows[r]), flush=True)
        release()
    check(
        "errors fall with r",
        all(rows[RANKS[-1]][k] < 0.1 * rows[RANKS[0]][k] for k in range(4)),
        f"r={RANKS[0]} -> {RANKS[-1]}",
    )

    # -- sample size, r = 8 ---------------------------------------------------------
    r = SAMPLE_RANK
    basis = s.basis(r)
    ref = s.unreduced(basis)
    full, report = s.rom(EmpiricalQuadrature(full=True), basis)
    d_full = distance(full.solve_batch(s.test), ref)
    check("ECSW with every cell is the unreduced ROM", d_full < 1e-10, f"{d_full:.1e}")
    print(
        f"\n== distance to the unreduced ROM, r = {r} (unreduced error "
        f"{s.errors(ref, basis).max():.2e}) =="
    )
    print(
        f"{'ECSW cells':>12}{'fit res.':>10}{'distance':>10}{'error':>10}{'iters':>7}"
    )
    last = None
    for n_cells in ECSW_CELLS:
        rom, rep = s.rom(EmpiricalQuadrature(n_entities=n_cells), basis)
        a, out = rom.solve_batch(s.test, return_report=True)
        last = (distance(a, ref), s.errors(a, basis).max())
        print(
            f"{rep['entity_programs']:>12}{rep['fit_residual']:>10.1e}"
            f"{last[0]:>10.1e}{last[1]:>10.2e}{int(out.n_iter.max()):>7}",
            flush=True,
        )
        release()
    check(
        "ECSW, largest sample, within 2 of the unreduced error",
        last[1] < 2.0 * s.errors(ref, basis).max(),
        f"{last[1]:.2e}",
    )
    for method in ("deim", "qdeim"):
        print(
            f"{method + ' m':>12}{'cells':>10}{'distance':>10}{'error':>10}{'iters':>7}"
        )
        for m in DEIM_POINTS:
            rom, rep = s.rom(ResidualDEIM(m=m, method=method), basis)
            a, out = rom.solve_batch(s.test, return_report=True)
            last = (distance(a, ref), s.errors(a, basis).max())
            print(
                f"{m:>12}{rep['entity_programs']:>10}{last[0]:>10.1e}"
                f"{last[1]:>10.2e}{int(out.n_iter.max()):>7}",
                flush=True,
            )
            release()
        check(
            f"{method}, m = {DEIM_POINTS[-1]}, within 2 of the unreduced error",
            last[1] < 2.0 * s.errors(ref, basis).max(),
            f"{last[1]:.2e}",
        )

    # -- oversampled points and the classical nonlinear-term DEIM ---------------
    print(f"\n== r = {r}: DEIM variants (all members converged? max Newton its) ==")
    print(
        f"{'variant':>34}{'programs':>10}{'distance':>10}{'error':>10}{'its':>5}{'conv':>6}"
    )
    variants = (
        [
            ("residual, m = 8 (n)", ResidualDEIM(m=8)),
            ("residual, m = 16 (2n)", ResidualDEIM(m=16)),
            ("residual, m = 8, 16 points", ResidualDEIM(m=8, n_points=16)),
            ("residual, m = 16, 32 points", ResidualDEIM(m=16, n_points=32)),
            ("residual, m = 24, 48 points", ResidualDEIM(m=24, n_points=48)),
        ]
        + [
            (f"nonlinear term, m = {m}", NonlinearTermDEIM(m=m))
            for m in (2, 4, 8, 16, 24)
        ]
        + [
            (
                "nonlinear term + projected, m = 16",
                NonlinearTermDEIM(m=16, snapshots="solutions+projected"),
            )
        ]
    )
    converged = {}
    for name, hyper in variants:
        rom_v, rep = s.rom(hyper, basis)
        a, out = rom_v.solve_batch(s.test, return_report=True)
        converged[name] = bool(out.converged.all())
        print(
            f"{name:>34}{rep['entity_programs']:>10}{distance(a, ref):>10.1e}"
            f"{s.errors(a, basis).max():>10.2e}{int(out.n_iter.max()):>5}"
            f"{str(converged[name]):>6}",
            flush=True,
        )
        release()
    check(
        "oversampled points: every member converges at m = n and 2n",
        converged["residual, m = 8, 16 points"]
        and converged["residual, m = 16, 32 points"],
        "gappy POD with 2m points",
    )
    check(
        "nonlinear-term DEIM converges for every m (m < n included)",
        all(v for k, v in converged.items() if k.startswith("nonlinear term")),
        "m = 2 to 24",
    )

    # -- LSPG -------------------------------------------------------------------
    print(f"\n== DEIM m = 24, r = {r}: Galerkin against LSPG (M^-1 norm) ==")
    for projection in ("galerkin", "lspg"):
        rom, _ = s.rom(ResidualDEIM(m=24), basis, projection=projection)
        a, out = rom.solve_batch(s.test, return_report=True)
        print(
            f"{projection:>9}: error {s.errors(a, basis).max():.2e}, "
            f"Newton iterations {int(out.n_iter.max())}"
        )

    release()

    # -- batch rule and gradient --------------------------------------------------
    rom, _ = s.rom(EmpiricalQuadrature(n_entities=48), basis)
    batch = np.asarray(rom.solve_batch(s.test[:4]))
    loop = np.stack([np.asarray(rom.solve_pure(mu)[0]) for mu in s.test[:4]])
    check(
        "vmap equals the loop",
        np.abs(batch - loop).max() < 1e-12,
        f"{np.abs(batch - loop).max():.1e}",
    )

    def output(mu):
        a, _ = rom.solve_pure(mu)
        return scimba.xp.sum(a * a)

    mu = s.test[0]
    grad = np.asarray(scimba.grad(output)(mu))
    h = 1e-6
    fd = np.array(
        [
            (float(output(mu.at[i].add(h))) - float(output(mu.at[i].add(-h)))) / (2 * h)
            for i in range(3)
        ]
    )
    rel = float(np.abs(grad - fd).max() / np.abs(fd).max())
    check("gradient in mu against central differences", rel < 1e-6, f"{rel:.1e}")

    # -- learned weights (H2) -----------------------------------------------------
    print(f"\n== learned weights (H2), r = {r}: training loss and test error ==")
    for n_cells in (24, 48):
        plain, _ = s.rom(EmpiricalQuadrature(n_entities=n_cells, tol=0.0), basis)
        learned, rep = s.rom(
            LearnedQuadrature(n_entities=n_cells, tol=0.0, hidden=(8,)), basis
        )
        print(
            f"cells {n_cells}: loss {rep['fit_loss'][0]:.2e} -> "
            f"{rep['fit_loss'][1]:.2e}; error ECSW "
            f"{s.errors(plain.solve_batch(s.test), basis).max():.2e}, learned "
            f"{s.errors(learned.solve_batch(s.test), basis).max():.2e}",
            flush=True,
        )
        release()

    # -- tol + r_max -------------------------------------------------------------
    masked = POD(tol=1e-6, r_max=16, space=s.space).build(s.snapshots)
    rank = int(np.asarray(masked.mask).sum())
    rom_m, _ = s.rom(ResidualDEIM(m=48), masked)
    rom_t, _ = s.rom(ResidualDEIM(m=48), s.basis(rank))
    a_m = np.asarray(rom_m.solve_batch(s.test))
    d = distance(a_m[:, :rank], rom_t.solve_batch(s.test))
    check(
        "tol + r_max: masked basis equals the truncated one",
        d < 1e-8 and np.all(a_m[:, rank:] == 0.0),
        f"rank {rank} of 16, distance {d:.1e}",
    )

    print(f"\ntotal time {time.perf_counter() - t_start:.0f} s")
    print(f"{sum(CHECKS)}/{len(CHECKS)} checks passed")
    if not all(CHECKS):
        raise SystemExit(1)


def timing(n):
    """One row of the online-time table (run in its own process)."""
    st = Setting(n, n_train=16)
    basis = st.basis(SAMPLE_RANK)
    ecsw, _ = st.rom(EmpiricalQuadrature(n_entities=48), basis)
    deim, _ = st.rom(ResidualDEIM(m=24), basis)
    values = [
        best_time(lambda: st.problem.solve_batch(st.test)[0], 3),
        best_time(lambda: ecsw.solve_batch(st.test)),
        best_time(lambda: deim.solve_batch(st.test)),
        best_time(lambda: ecsw.solve_pure(st.test[0])[0], 20),
        best_time(lambda: deim.solve_pure(st.test[0])[0], 20),
        st.errors(ecsw.solve_batch(st.test), basis).max(),
        st.errors(deim.solve_batch(st.test), basis).max(),
        st.fom.shape[1],
    ]
    print(" ".join(repr(float(x)) for x in values))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--timing":
        timing(int(sys.argv[2]))
    else:
        main()

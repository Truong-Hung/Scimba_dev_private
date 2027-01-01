# Recipes: minimal scripts with the current API

Each skeleton was run once on CPU at the small sizes shown (JAX backend, float64) and is adapted from the
cited example or test. Put plots and printing around them as needed; run with `MPLBACKEND=Agg`.
Rule reminder (`README.md`): schemes, solvers, projectors and error functions come from the library, no
hand-written loops.

## a. FEM Poisson with an MG-preconditioned solve

Source: `examples/examples_jax/fem/solve/classical_approach/laplacian/solve_2d_splines_nitsche_robin_mg.py` (same hierarchy and solver, spline space) and `.../general_elliptic/uq_batched_transport_1d_mg.py` (Lagrange space with `by_logical=False`). Tested: Q2, 32 x 32, 3 levels, relative L2 about 8e-6, 5 CG iterations (a check run for this page, no benchmark).

```python
import numpy as np
import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.error_analysis import l2_error
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import EllipticFEscheme
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.newton import LinearKrylov
from scimba_jax.linear_approximation.solvers.smoothers import ChebyshevSmoother
from scimba_jax.linear_approximation.transfer.hierarchy import build_hierarchy_structured
from scimba_jax.physical_models.abstract_physical_weak_model import AbstractPhysicalWeakModel
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import LaplacianWeakForm
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet

xp = scimba.xp
ORDER, N, LEVELS = 2, 32, 3

def u_exact(x):
    return xp.reshape(xp.sin(np.pi * x[0]) * xp.sin(np.pi * x[1]), (1,))

def source(x):
    return 2.0 * np.pi**2 * u_exact(x)[0]

def scheme_on(n_cells):
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form("main", LaplacianWeakForm(dim=2, f=source))
    model.add_boundary_condition("boundary", Dirichlet(u_exact))
    mesh = cartesian_mesh(tuple(int(n) for n in n_cells), quad_order=ORDER + 2)
    return EllipticFEscheme(model, lagrange_space(mesh, ORDER, by_logical=False))

hierarchy = build_hierarchy_structured(scheme_on, (N, N), LEVELS, coarse_blocks="galerkin")
scheme = hierarchy.finest.scheme
solver = LinearKrylov(tol=1e-10, preconditioner=MG(hierarchy, ChebyshevSmoother()))
dofs, report = EllipticFEscheme.solve_pure(scheme, solver=solver)
scheme.variables.dofsl = dofs
print(float(l2_error(scheme, u_exact, relative=True)), int(report.n_linear))
```

Knobs:
- `ORDER`: Lagrange degree; for B-splines replace `lagrange_space(mesh, ORDER, by_logical=False)` by `spline_derham_space(mesh, "h1", ORDER)` (`basis/spline_multipatch.py`).
- `LEVELS`: number of hierarchy levels (the coarsest mesh is `N / 2**(LEVELS-1)` cells per side; the spline example uses `log2(n) - 1`).
- Smoother: `ChebyshevSmoother()` or `DampedJacobiSmoother(omega)` (`solvers/smoothers.py`), `nu_pre` / `nu_post` of `MG`.
- Non-symmetric operator: use `NewtonKrylov` / `bicgstab` through `linear_solve` instead of CG (see `uq_batched_transport_1d_mg.py`).
- Nonlinear problem: swap `LinearKrylov` for `NewtonKrylov(tol=, max_iter=, cg_solver="lax", preconditioner=MG(...))` and the weak form for `NLEllipticWeakForm` (`general_elliptic/solve_2d_cubic_reaction_splines.py`).
- Unstructured mesh: build the hierarchy with `unstructured_mesh_hierarchy` (`mapping/mesh_hierarchy.py`), see `elasticity/solve_2d_hyperelasticity_neo_hookean.py`.
- Check iteration counts at two refinements: they should be flat in h (README rule on optimality).


## b. DG Poisson (SIPG), one Newton step

Source: `examples/examples_jax/dg/classical_approach/laplacian/solve_2d_laplacian_boundary_conditions.py` (Taylor basis, SIPG flux). Tested: Q2, 8 x 8, relative L2 about 3e-4. For advection, replace the weak form and flux as in `examples/examples_jax/dg/time_dependent/1d_transport_equation.py` (`ConservationLawWeakForm1D` + `LocalLaxFriedrichsFlux`, wrapped by `TimeDiscreteDGscheme(..., scheme_cls=PeriodicEllipticDGscheme)`).

```python
import numpy as np
import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import local_taylor_basis
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.error_analysis import l2_error
from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import EllipticDGscheme
from scimba_jax.linear_approximation.galerkin.dg.flux import SIPGFlux
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.physical_models.abstract_physical_weak_model import AbstractPhysicalWeakModel
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import LaplacianWeakForm
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet

xp = scimba.xp
DIM, ORDER, N = 2, 2, 8

def u_exact(x):
    return xp.reshape(xp.sin(np.pi * x[0]) * xp.sin(np.pi * x[1]), (1,))

def source(x):
    return 2.0 * np.pi**2 * u_exact(x)[0]

def taylor(coords, i, mesh):
    return local_taylor_basis(coords, i, mesh, order=ORDER, out_dim=1)

model = AbstractPhysicalWeakModel(dim=DIM)
model.add_weak_form("interior", LaplacianWeakForm(dim=DIM, f=source))
model.add_boundary_condition("boundary", Dirichlet(u_exact))
mesh = cartesian_mesh((N, N), quad_order=ORDER + 2)
basis = AnalyticBasis(nb_basis=(ORDER + 1) ** DIM, out_dim=1, mesh=mesh,
                      local_basis=taylor, basis_type="scalar")
scheme = EllipticDGscheme(model, VariablesDG(basis=basis, nb_variables=1),
                          SIPGFlux(sigma=ORDER * (ORDER + 1) * DIM, h=1.0 / N))
solved = EllipticDGscheme.solve(scheme, max_iter=1)
print(float(l2_error(solved, u_exact, relative=True)))
```

Knobs:
- `ORDER`, `N`, `quad_order` (use `ORDER + 2` or more).
- `sigma` of `SIPGFlux`: the examples use `ORDER * (ORDER + 1) * DIM`; leave `h=None` on a nonuniform or mapped mesh so each face reads its own `h` (the example passes `h=1/N` on a uniform mesh).
- Boundary conditions per side name: `Dirichlet(g)`, `Neumann(g)`, `Robin(beta, g)` (`physical_models/weak_boundary_conditions.py`); in DG a Dirichlet datum is the ghost state seen by the flux.
- Other fluxes: `galerkin/dg/flux.py` (`NIPGFlux`, `UpwindFlux`, `HelmholtzSIPGFlux`, `StokesDGFlux`...).
- Preconditioning for larger problems: `NewtonKrylov` with MG or Schwarz as in `dg/classical_approach/stokes/solve_stokes_dg_block_preconditioners_2d.py`.


## c. PINN with a `Projector` and the natural-gradient optimiser

Source: `examples/examples_jax/pinns/stationary_pdes/elliptic_pdes/laplacian_2d_square.py` (weak-BC branch). Tested with `N_EPOCHS = 5` only to check the API; the example uses 50 epochs of ENG.

```python
import scimba
from scimba_jax.domains.meshless_domains.domains_2d import Square2D
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import ApproximationSpace
from scimba_jax.nonlinear_approximation.integration.monte_carlo import DomainSampler, TensorizedSampler
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import Projector
from scimba_jax.physical_models.elliptic_pde.laplacians import LaplacianDirichletND

xp = scimba.xp
N_COLLOC, N_BC_COLLOC, N_EPOCHS = 1000, 2000, 5
key = scimba.random.key(0)

def f_rhs(xy):
    return 2 * xp.pi**2 * xp.sin(xp.pi * xy[0:1]) * xp.sin(xp.pi * xy[1:2])

domain = Square2D([(-1.0, 1.0), (-1.0, 1.0)], is_main_domain=True)
sampler = TensorizedSampler([DomainSampler(domain)], bc=True)
model = LaplacianDirichletND(domain, f_rhs, bc="weak", model_type="x")
key, k_net = scimba.random.split(key)
net = MLP(in_size=2, out_size=1, hidden_sizes=[32, 32], key=k_net)
space = ApproximationSpace({"x": 2}, [(net, "scalar", None)], model_type="x")
pinn = Projector(model, space, sampler, optimizer="ENG",
                 weights={"interior": [1.0], "boundary": [40.0]})
key, pinn = pinn.project(key, space, N_EPOCHS, N_COLLOC, n_bc_colloc=N_BC_COLLOC)
print(pinn.best_loss)
```

Knobs:
- `bc="weak"` with `weights` per label (boundary weight 40 here) or `bc="strong"` with a `post_processing=` on the `ApproximationSpace` and `TensorizedSampler(..., bc=False)` (the strong branch of the same example).
- `optimizer`: `"ENG"` (default), `"Adam"`, `"SS-BFGS"` (examples use 1000 and 100 epochs for Adam and SS-BFGS against 50 for ENG).
- `hidden_sizes`, `N_COLLOC`, `N_BC_COLLOC`; `scan_chunk` and `resample` arguments of `project`.
- Parametric problems: add `UniformParametricSampler([(lo, hi)])` to the sampler and use `model_type="x_mu"` (`laplacian_2d_square_parametric_dirichlet_neumann.py`).
- Time-dependent: add `UniformTimeSampler((t0, t1))`, `model_type="t_x"`, initial residuals (`pinns/time_dependent_pdes/parabolic_pdes/heat_1d.py`).
- A new PDE: subclass `InteriorResidual` and write `construct_residual(*vars)` as a `ParamFunction` expression (`pinns/inverse_problems/helmholtz_inverse_nu.py`).


## d. Fit a network to data with a `Projector` and a data residual

Source: `tests/test_jax/nonlinear_approximation/numerical_solvers/test_projectors.py` (helper `_data_fit`) and `examples/examples_jax/pinns/inverse_problems/helmholtz_inverse_nu.py` (data residual next to a physics residual). Tested: 256 points, 20 Adam epochs, loss 4e-1 to 1e-1.

```python
import scimba
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import ApproximationSpace
from scimba_jax.nonlinear_approximation.integration.data_sampler import DataSampler
from scimba_jax.nonlinear_approximation.integration.monte_carlo import TensorizedSampler
from scimba_jax.nonlinear_approximation.integration.monte_carlo_parameters import UniformParametricSampler
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import Projector
from scimba_jax.physical_models.abstract_physical_model import AbstractPhysicalModel
from scimba_jax.physical_models.data_residuals import CollocDataResidual

xp = scimba.xp
key = scimba.random.key(0)
key, k_data, k_net = scimba.random.split(key, 3)
x = scimba.random.uniform(k_data, (256, 1), minval=0.0, maxval=1.0)
data = (x, xp.sin(3 * x))

model = AbstractPhysicalModel(time_domain=(0.0, 1.0))
model.add_data_residual("data", CollocDataResidual(1, "x", data=data, batchable_args=True))
sampler = TensorizedSampler([UniformParametricSampler([(0.0, 1.0)])], model_type="x",
                            bc=False, ic=False, domain_vars=[],
                            data_samplers={"data": DataSampler(data)})
net = MLP(in_size=1, out_size=1, hidden_sizes=[16, 16], key=k_net)
space = ApproximationSpace({"x": 1}, [(net, "scalar", None)], model_type="x")
projector = Projector(model, space, sampler, optimizer="Adam")
key, projector = projector.project(key, space, 20, 0, 0, 0, 128)
print(projector.best_loss)
```

Knobs:
- Positional arguments of `project`: `key, space, n_epochs, n_colloc, n_bc_colloc, n_ic_colloc, n_dl_colloc` (here only `n_dl_colloc = 128` data points per epoch).
- `batchable_args=True` marks data that differ across a batch of models; leave it `False` for one fixed dataset (as in `helmholtz_inverse_nu.py`).
- Add physics: put residuals in `model.physical_residuals` and sample the domain (`DomainSampler`), with `weights={"data": [50.0], ...}`.
- A function `f(x)` instead of a table: `FunctionApproximator(main_domain, size, model_type, f_rhs)` (`examples/examples_jax/projection/projection_with_features.py`).
- Components measured only: `CollocComponentsDataResidual`. Features or periodic embeddings: `MLP(..., embedding="periodic"|"fourier", ...)`.
- Operator learning on arrays instead of points: `DiscreteBatchedProjector` (`examples/examples_jax/neural_operators/discrete_no/fno_source_to_solution.py`).


## e. Time-dependent CG-FEM solve (implicit Euler)

Source: `examples/examples_jax/fem/solve/time_dependent/2d_heat_equation_unstructured_disk.py` (disk, `UnstructuredMesh`); here on a Cartesian mesh. Tested: Q2, 16 x 16, 10 steps; the result matches the discrete implicit-Euler decay of the first mode. DG counterpart: `examples/examples_jax/dg/time_dependent/1d_transport_equation.py`.

```python
import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.galerkin.fem.time_discrete_fe_scheme import TimeDiscreteFEscheme
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import LaplacianWeakForm
from scimba_jax.time_discrete.butcher_tableau import build_implicit_euler_tableau

xp = scimba.xp
ORDER, N, DT, NT = 2, 16, 0.01, 10

def u0(x):
    return xp.sin(xp.pi * x[0]) * xp.sin(xp.pi * x[1])

mesh = cartesian_mesh((N, N), quad_order=ORDER + 2)
scheme = TimeDiscreteFEscheme(
    spatial_weak_form_factory=LaplacianWeakForm(dim=2, f=lambda x: xp.zeros(())),
    variables=lagrange_space(mesh, ORDER, by_logical=False),
    butcher_tableau=build_implicit_euler_tableau(),
    dt=DT,
    dirichlet=lambda x: xp.zeros(1),
)
dofs0 = scheme.initialize(u0)
dofs, history = scheme.solve(dofs0, t0=0.0, nt=NT, no_tqdm=True, keep_history=False)
print(float(dofs.max()), float(xp.exp(-2 * xp.pi**2 * DT * NT)))
```

Knobs:
- `butcher_tableau`: `build_implicit_euler_tableau`, `build_crank_nicolson_tableau`, `build_pareschi_russo_tableau`, `build_rk4_tableau`, `build_ssprk3_tableau`... (`time_discrete/butcher_tableau.py`); IMEX tableaux are refused by `TimeDiscreteFEscheme`.
- `dt`, `nt`; `keep_history=True` returns every state; `observe=` records quantities per step.
- Time-dependent boundary data: `dirichlet_factory=g` with `g(t)` returning the datum function instead of `dirichlet=` (`2d_heat_moving_dirichlet_splines.py`).
- Stage solver: the default is Newton-Krylov with CG; pass `solver=` with an MG preconditioner for large systems (`fem/solve/classical_approach/navier_stokes/solve_cylinder_schaefer_turek_unsteady_2d.py`), or `FastDiagonalisationPreconditioner` on spline spaces (`2d_heat_moving_dirichlet_splines.py`).
- Explicit DG: `ExplicitTimeDiscreteDGscheme` stores cell-mass inverses once (`dg/time_dependent/2d_euler_cylindrical_explosion.py`).


## f. Batched parameters: a batch of FEM solves in one program

Source: `examples/examples_jax/fem/solve/classical_approach/general_elliptic/thermal_block_splines_batch_and_gradient.py` (B-splines, `solve_pure_batch`, `per_solve` MG). Tested: 16 x 16 cells, p = 2, batch of 8 conductivities, 10 to 11 CG iterations per member. The same file differentiates a quantity of interest through the solve with `scimba.grad` and checks that a new batch compiles nothing.

```python
import numpy as np
import scimba
from scimba_jax.linear_approximation.basis.spline_multipatch import spline_derham_space
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import EllipticFEscheme
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.newton import LinearKrylov
from scimba_jax.linear_approximation.solvers.preconditioners import per_solve
from scimba_jax.linear_approximation.transfer.hierarchy import build_hierarchy_structured
from scimba_jax.physical_models.abstract_physical_weak_model import AbstractPhysicalWeakModel
from scimba_jax.physical_models.classical_weakform.diffusion_advection_reaction_weak_form import EllipticWeakForm
from scimba_jax.utils.scimba_pytree import ScimbaPytree

xp = scimba.xp
N, P = 16, 2

class Stripes(ScimbaPytree):
    """mu_k I on the vertical stripe k of three."""
    def __init__(self, mu):
        self.mu = xp.asarray(mu)
    def __call__(self, x):
        k = xp.clip(xp.floor(3 * x[0]), 0, 2).astype(int)
        return self.mu[k] * xp.eye(2)

def _one(x):
    return xp.ones(())

def _zero(x):
    return xp.zeros(1)

SPACES = {n: spline_derham_space(cartesian_mesh((n, n), quad_order=P + 2), "h1", P)
          for n in (N, N // 2, N // 4)}

def thermal(n, mu):
    form = EllipticWeakForm(dim=2, A=Stripes(mu), f=_one)
    model = AbstractPhysicalWeakModel.from_weak_form(form, dirichlet=_zero)
    return EllipticFEscheme(model, SPACES[n])

def build(_shared, mu):
    return thermal(N, mu)

hierarchy = build_hierarchy_structured(
    lambda n: thermal(int(n[0]), xp.asarray([1.0, 1.0, 1.0])), (N, N), 2,
    coarse_blocks="galerkin")
solver = LinearKrylov(tol=1e-10, preconditioner=per_solve(MG(hierarchy, setup=False)))

@scimba.jit
def batch(mus):
    return EllipticFEscheme.solve_pure_batch(build, None, mus, solver=solver)

mus = xp.asarray(10.0 ** np.random.default_rng(0).uniform(-1, 1, (8, 3)))
dofs, report = batch(mus)
print(dofs.shape, np.asarray(report.n_linear))
```

Knobs:
- Parameters must be array leaves of the model (here `Stripes.mu`), never Python floats; `ScimbaPytree` fields holding `scimba.xp` arrays are batched by `create_batch`.
- Build mesh, spaces and hierarchy outside the jitted function; only `build(shared, item)` and the solve are batched (`uq_batched_transport_1d_mg.py` documents why).
- `per_solve(MG(hierarchy, setup=False))` builds the Galerkin coarse operators of each member inside the solve; a shared `MG` is legitimate only when the members' operators are close (diffusion dominated), see the docstring of `uq_batched_transport_1d_mg.py`.
- Count compilations with `scimba.count_compilations(fn)`; a second batch of the same shape should give 0.
- Other batched tools: `solve_pure_batch` for DG time schemes (`dg/time_dependent/1d_heat_equation_parametric.py`, `vmap` over 2000 diffusivities), `ContinuousBatchedProjector` / `DiscreteBatchedProjector` for learning over many models, ROM online solves (`rom/thermal_block.py`).




## g. Heat equation with a multigrid-preconditioned implicit stage (time-dependent default)

Sources: `examples/examples_jax/fem/solve/time_dependent/2d_heat_equation_unstructured_disk.py` (disk mesh), `.../advanced_examples/2d_anisotropic_diffusion_disk.py` (stage probe; coloured Jacobi there), `examples/examples_jax/fem/solve/classical_approach/elasticity/solve_2d_hyperelasticity_neo_hookean.py` (nested hierarchy `unstructured_mesh_hierarchy` + `build_hierarchy_nested`), `TimeDiscreteFEscheme.stage_probe` (`src/scimba_jax/linear_approximation/galerkin/fem/time_discrete_fe_scheme.py`). Script run for this page (scratch, not in the repository): exact mode `u = exp(-j01^2 t) J0(j01 r)`, Dirichlet 0 on the unit disk, isoparametric Q3, Crank-Nicolson, MG built on the stage probe, `rtol = 1e-3 dt^2`.

```python
import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.basis.dof_map import UnstructuredLagrangeDofMap
from scimba_jax.linear_approximation.error_analysis import l2_error
from scimba_jax.linear_approximation.galerkin.fem.time_discrete_fe_scheme import TimeDiscreteFEscheme
from scimba_jax.linear_approximation.meshes.unstructured_mesh import UnstructuredMesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.newton import LinearKrylov
from scimba_jax.linear_approximation.solvers.smoothers import ChebyshevSmoother
from scimba_jax.linear_approximation.transfer.hierarchy import build_hierarchy_nested
from scimba_jax.mapping.macro_mesh import macro_mesh_ogrid_disk
from scimba_jax.mapping.mesh_hierarchy import unstructured_mesh_hierarchy
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import LaplacianWeakForm
from scimba_jax.time_discrete.butcher_tableau import build_crank_nicolson_tableau

xp = scimba.xp
ORDER, N0, LEVELS, DT, NT, P = 3, 2, 3, 0.01, 20, 2   # P = time order of the scheme
J = 2.404825557695773                                 # first zero of J0

def j0(z):  # scimba.xp has no Bessel function: power series, exact to rounding for z <= 3
    q = z**2 / 4
    term = tot = xp.ones_like(q)
    for k in range(1, 25):
        term = -term * q / k**2
        tot = tot + term
    return tot

u0 = lambda x: j0(J * xp.sqrt(x[0]**2 + x[1]**2))
u_exact = lambda x: xp.exp(-J**2 * DT * NT) * u0(x)
wf = LaplacianWeakForm(dim=2, f=lambda x: xp.zeros(()))
tableau = build_crank_nicolson_tableau()

def time_scheme(mesh, solver=None):
    space = lagrange_space(mesh, ORDER, dof_map=UnstructuredLagrangeDofMap)
    return TimeDiscreteFEscheme(spatial_weak_form_factory=wf, variables=space,
        butcher_tableau=tableau, dt=DT, dirichlet=lambda x: xp.zeros(1), solver=solver)

macro = macro_mesh_ogrid_disk(radius=1.0, n=N0, order=ORDER)
coarse = UnstructuredMesh(nodes=macro.nodes, cells=macro.cells,
    ref_quad=UnitSquareTensorized(dim=2, order=2 * ORDER + 2), order=ORDER)
meshes = unstructured_mesh_hierarchy(coarse, LEVELS)            # nested 1-to-4 levels
hierarchy = build_hierarchy_nested(lambda m: time_scheme(m).stage_probe(), meshes,
                                   coarse_blocks="galerkin")   # levels = stage operators
solver = LinearKrylov(rtol=1e-3 * DT**P, tol=1e-14, max_iter_linear=100,
                      preconditioner=MG(hierarchy, ChebyshevSmoother()))
scheme = time_scheme(meshes[LEVELS - 1], solver)
dofs, _ = scheme.solve(scheme.initialize(u0), t0=0.0, nt=NT, no_tqdm=True, keep_history=False)
scheme.variables.dofsl = dofs
print(float(l2_error(scheme, u_exact)))
# iterations per step: scheme.solve(..., observe=lambda rec: rec.reports[0].n_linear)
```

Measured (Apple M3 Pro, CPU, float64, one implicit stage per CN step, fixed `dt = 0.01`, 20 steps to `t = 0.2`; recorded memory is peak RSS of the process):

| levels | cells | DOFs | CG its per step | L2 error | set-up | first solve (compile) | warm solve (20 steps) | RSS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | 320 | 2929 | 11 | 6.44e-5 | 4.3 s | 0.72 s | 0.05 s | 0.68 GB |
| 4 | 1280 | 11617 | 12-13 | 6.48e-5 | 6.1 s | 1.0 s | 0.17 s | 1.06 GB |

Iterations stay flat under 4x more DOFs. The error is the Crank-Nicolson time error (same 9e-5 order with `dt = 0.01` and a coarse mesh, `models/heat/log.md`); it does not move with the mesh: refine `dt` or switch to SDIRK2 for more accuracy.

Knobs:
- `ORDER` (2 or 3), `N0` and `LEVELS`: the coarse O-grid has `5 N0^2` cells (N0 = 2: 20 cells); each level splits cells 1-to-4. Use at least 3 levels.
- Time scheme: `build_crank_nicolson_tableau()` (A-stable, order 2), or an SDIRK tableau of `time_discrete/butcher_tableau.py`; keep `P` equal to its order. `stage_probe` reads the first nonzero implicit diagonal `a_ii`, so every stage of an SDIRK shares the operator.
- `rtol = 1e-3 dt^P` of `LinearKrylov` (rule of `methods/time_integration.md` section 6) with `tol=1e-14` as absolute floor; `max_iter_linear` caps the CG.
- Smoother: `ChebyshevSmoother()` or `DampedJacobiSmoother(omega)`; `nu_pre` / `nu_post` of `MG`.
- The probe is exact only at fixed `dt`: if `dt` changes, rebuild the hierarchy. A non-symmetric stage (advection) needs `cg_solver="bicgstab"` or GMRES in `LinearKrylov`.
- Variable coefficients or a time-dependent form: build the probe at a representative `t` and `dofsl`; MG then acts as a preconditioner only.

Gap noted: none blocking. The pieces (`stage_probe`, `build_hierarchy_nested`, `MG`) compose directly; the only non-obvious step is passing a lambda returning `stage_probe()` as the hierarchy's `scheme_factory`, and no example shows it for a time-dependent problem.


## h. Helmholtz with a source and absorbing walls (CSL multigrid)

Sources: `examples/examples_jax/fem/solve/classical_approach/helmholtz/solve_helmholtz_shifted_laplacian_precond_heterogeneous_hard.py` (same factory, solver and boundary condition; its `sample_complex_solution` uses the private `mesh._unit_hypercube_to_cell`, avoid it), `shifted_laplacian_solver` in `src/scimba_jax/linear_approximation/solvers/helmholtz.py`, `HelmholtzWeakForm` in `src/scimba_jax/physical_models/classical_weakform/helmholtz_weak_form.py`. Unit square, `k = 40`, Gaussian source (sigma 0.02) at the centre, `Sommerfeld(k)` on the four sides, Q1 vector space `(Re, Im)`.

```python
import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import EllipticFEscheme
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.solvers import shifted_laplacian_solver
from scimba_jax.physical_models.abstract_physical_weak_model import AbstractPhysicalWeakModel
from scimba_jax.physical_models.classical_weakform.helmholtz_weak_form import HelmholtzWeakForm
from scimba_jax.physical_models.weak_boundary_conditions import Sommerfeld

xp = scimba.xp
K, SIGMA, N = 40.0, 0.02, 120

def f_source(x):                      # ONE point x of shape (2,); returns [f_Re, f_Im]
    r2 = xp.sum((x - 0.5) ** 2)
    return xp.array([xp.exp(-r2 / (2 * SIGMA**2)) / (2 * xp.pi * SIGMA**2), 0.0])

def kappa_of_x(x): return K**2 + 0.0 * x[0]     # kappa = k^2, one point
def eps_of_x(x):   return 2.0 * K + 0.0 * x[0]  # CSL shift 2k, one point

def factory(n_cells, shift=0.0):      # shift = 0: the real problem; shift = eps: the preconditioner's operator
    n = n_cells[0] if isinstance(n_cells, tuple) else n_cells
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form("main", HelmholtzWeakForm(dim=2, kappa=kappa_of_x, f=f_source, kappa_im=shift))
    for side in ("west", "east", "south", "north"):
        model.add_boundary_condition(side, Sommerfeld(K))
    mesh = cartesian_mesh((n, n), quad_order=4)
    return EllipticFEscheme(model, lagrange_space(mesh, 1, 2, basis_type="vec", by_logical=False))

solver = shifted_laplacian_solver(factory, (N, N), shift=eps_of_x, tol=1e-8, max_iter=100,
                                  n_levels=2, omega=0.5)       # BiCGStab + CSL multigrid
sol, rep = EllipticFEscheme.solve(factory((N, N)), solver=solver, return_report=True)
pts = xp.array([[0.7, 0.5], [0.5, 0.8], [0.2, 0.3], [0.9, 0.9]])
values = sol.variables.evaluate(pts)                           # (4, 2): columns Re u, Im u
print(int(rep.n_linear), float(rep.residual), bool(rep.converged), values)
```

Contracts (checked by tracing `f_source` in this run: it saw only shape `(2,)`):
- `f` (the source of `HelmholtzWeakForm`), `kappa` and `kappa_im` / `shift` callables all take ONE point of shape `(dim,)` and are vmapped by the library. The source returns `[f_Re, f_Im]` (shape `(2,)`). The heterogeneous example writes `x - X0` with `X0` of shape `(1, 2)` and `axis=1` sums: that works on one point by broadcasting and is no batched contract. A callable written for `(N, 2)` input gives a wrong source silently.
- `kappa` is `k^2`, not `k`. `kappa_im` is the damping of the preconditioner's operator; `scheme_factory(n_cells, shift)` receives it (0 for the real problem). `Sommerfeld(K)` takes the wavenumber.
- `f` and the callables are part of the compile key: use module-level functions, not lambdas created per call.

Measured (Apple M3 Pro, CPU, float64, N = 120, 29282 DOFs, run for this page, scratch script): set-up (hierarchy and LU) 2.7 s, solve 1.4 s including compile, 7 BiCGStab iterations, residual 6.2e-10, converged; peak RSS 2.97 GB.

Knobs:
- `shift` (CSL damping): 2k as here; `n_levels` (2 here); `omega` (smoother damping, 0.5); `tol`, `max_iter`; `krylov="bicgstab"` (default) or `"gmres"`.
- Memory warning: the coarsest level is factorised densely, so memory grows fast with `N` and a coarse level that is too large dominates. N = 120 with 2 levels peaks at 3 GB; N = 240 with the same set-up took 12 GB (newcomer run, not repeated here). Keep `n_levels` large enough that the coarse level stays small, and check RSS before raising `N`.
- Heterogeneous medium: `kappa` as `x -> k(x)^2`, see the cited example (`k` up to 150 locally).
- Point values: `sol.variables.evaluate(points)`, `(N, dim) -> (N, 2)`.

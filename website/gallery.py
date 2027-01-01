"""Curated showcase of the website gallery: one card per scimba_jax example.

Each card has a short description, a result image under
``static/img/gallery/<id>.webp``, a simplified code snippet in
``gallery_snippets/<id>.py`` (problem set-up and solve only: no plotting,
timing or file output) and a link to the full example in the repository.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from markupsafe import Markup
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import PythonLexer

SNIPPETS_DIR = Path(__file__).resolve().parent / "gallery_snippets"
SOURCE_URL = "https://gitlab.inria.fr/sciml/scimba/-/blob/double_backend/"

# Category order of the gallery page.
CATEGORIES = [
    "FEM",
    "DG",
    "Finite volumes",
    "PINNs",
    "Neural operators",
    "ROM",
    "ODE / inverse problems",
]


@dataclass(frozen=True)
class GalleryCard:
    """One showcase card."""

    id: str  # image and snippet file name
    category: str
    title: str
    description: str
    source: str  # example path relative to the repository root
    featured: bool = False  # also shown on the home page

    @property
    def img(self) -> str:
        """Image path relative to the site root."""
        return f"static/img/gallery/{self.id}.webp"

    @property
    def source_url(self) -> str:
        """Link to the full example in the repository."""
        return SOURCE_URL + self.source

    @property
    def code(self) -> Markup:
        """The simplified snippet, highlighted."""
        text = (SNIPPETS_DIR / f"{self.id}.py").read_text(encoding="utf-8")
        return Markup(highlight(text, PythonLexer(), HtmlFormatter(nowrap=True)))


_EX = "examples/examples_jax/"
_NO = _EX + "neural_operators/"
_DPINN = _EX + "time_discrete_neural_methods/discrete_pinns/"
_FEM = _EX + "fem/solve/classical_approach/"
_DG = _EX + "dg/"
_PINN = _EX + "pinns/stationary_pdes/"

GALLERY_CARDS: list[GalleryCard] = [
    # FEM
    GalleryCard(
        "hyperelasticity",
        "FEM",
        "Nonlinear hyperelasticity with load continuation",
        "A neo-Hookean tunnel with a circular hole, compressed from the top in "
        "several load steps. Each Newton-Krylov solve starts from the previous "
        "one and is preconditioned by a geometric multigrid.",
        _FEM + "elasticity/solve_2d_hyperelasticity_neo_hookean.py",
        featured=True,
    ),
    GalleryCard(
        "octet",
        "FEM",
        "Octet truss lattice homogenisation",
        "Periodic homogenisation of an octet-truss unit cell on hexahedra. The "
        "six cell problems are solved in one batch by multigrid-preconditioned "
        "CG, and give the homogenised stiffness matrix.",
        _FEM + "elasticity/solve_3d_homogenisation_octet_truss.py",
    ),
    GalleryCard(
        "cylinder",
        "FEM",
        "Von Karman vortex street",
        "Unsteady Navier-Stokes flow past a cylinder at Re = 100 (Schaefer-Turek "
        "benchmark), with Taylor-Hood elements on a curved mesh, a TR-BDF2 time "
        "scheme and a block preconditioner with multigrid.",
        _FEM + "navier_stokes/solve_cylinder_schaefer_turek_unsteady_2d.py",
    ),
    GalleryCard(
        "stokes",
        "FEM",
        "Stokes problem on spline spaces",
        "The Stokes equations with the spline Taylor-Hood pair (C1 cubic "
        "velocity, C1 quadratic pressure). The saddle-point system is solved "
        "by FGMRES with a block preconditioner, with an iteration count that "
        "does not depend on the mesh.",
        _FEM + "stokes/solve_stokes_splines_block_schur_2d.py",
    ),
    GalleryCard(
        "laplacian",
        "FEM",
        "Laplacian on irregular domains",
        "The Poisson equation on curved unstructured quadrilateral meshes from "
        "Gmsh (a lopsided domain and a kidney), with isoparametric Lagrange "
        "elements, compared with discontinuous Galerkin.",
        _FEM + "laplacian/solve_laplacian_unstructured_2d.py",
    ),
    GalleryCard(
        "magnetostatics",
        "FEM",
        "Magnetostatics with a magnet and a pole piece",
        "The vector potential of a permanent magnet next to a high-permeability "
        "pole piece, with the three regions as named parts of the mesh. The "
        "result is checked against a reference solution.",
        _FEM + "multi_materials/solve_2d_magneto_static_3mat.py",
    ),
    GalleryCard(
        "scattering",
        "FEM",
        "Electromagnetic scattering by a conducting disk",
        "Time-harmonic Maxwell scattering of a plane wave at ten wavelengths "
        "across the domain, with Nedelec elements and a multigrid "
        "preconditioner on the shifted operator. The result is compared with "
        "the exact Mie series.",
        _FEM + "maxwell/scattering_pec_disk_mg.py",
        featured=True,
    ),
    GalleryCard(
        "helmholtz",
        "FEM",
        "High-frequency Helmholtz scattering with Schwarz methods",
        "Scattering by a sound-soft disk at wavenumbers up to k = 40, solved by "
        "optimized Schwarz domain decomposition with impedance transmission "
        "conditions on 64 subdomains.",
        _FEM + "helmholtz/solve_helmholtz_scattering_annulus_schwarz.py",
    ),
    GalleryCard(
        "wave_sphere",
        "FEM",
        "Waves on the sphere",
        "A pressure pulse spreading over a sphere, solved by continuous finite "
        "elements on a cubed-sphere surface mesh and a Crank-Nicolson scheme, "
        "and compared with a Legendre series.",
        _EX + "fem/solve/time_dependent/2d_wave_sphere.py",
    ),
    GalleryCard(
        "heat_inverse_1d",
        "FEM",
        "Recovering a variable diffusivity in the heat equation",
        "Inverse problem for du/dt - (k(x) u_x)_x = 0: the diffusivity k(x) is a small "
        "network, read from noisy measurements of u at ten times. The implicit-Euler FEM "
        "time loop is differentiated through (one adjoint solve per step) and the fit is "
        "done by L-BFGS. The relative error on k is 3e-2 on [0.1, 0.9]."
,        _EX + "fem/solve/time_dependent/1d_heat_inverse_variable_coefficient.py",
    ),
    GalleryCard(
        "fem_inverse_reaction_disk",
        "FEM",
        "Recovering a reaction field on a disk",
        "-Delta u + c(x) u = f on the unit disk, with u observed at 200 scattered points "
        "and c unknown. The coefficient is a network held by the Q2 finite element scheme "
        "on a curved mesh, and the gradient goes through the implicit differentiation of "
        "the linear solve. The figure shows the true field, the reconstructed one and "
        "the error (2.4e-2 relative, against 0.35 for the best constant)."
,        _EX + "fem/learnable_approach/inverse_reaction_disk_fem_2d.py",
    ),
    GalleryCard(
        "splines_hiptmair",
        "FEM",
        "Curl-curl on B-spline spaces with the Hiptmair-Xu preconditioner",
        "The H(curl) problem u + curl curl u = f on a three-patch unit square, in the "
        "multipatch B-spline de Rham space of degree 2. The conjugate gradient is "
        "preconditioned by the auxiliary space (Hiptmair-Xu) preconditioner built on two "
        "spline multigrids: 6 iterations at every refinement, and an L2 error that "
        "decreases as h^3."
,        _FEM + "divdiv_curlcurl/solve_curlcurl_splines_hiptmair_2d.py",
    ),
    GalleryCard(
        "supg_closure",
        "FEM",
        "A learned SUPG coefficient, fine-tuned through the solver",
        "Convection-dominated advection-diffusion on a coarse Q1 mesh, over a "
        "family of flow directions and diffusions. The SUPG coefficient is a "
        "small network of the cell Peclet number and the flow direction, "
        "fitted offline to the classical formula, then trained end to end "
        "through the FEM solve as a neural operator. It learns the larger "
        "stabilisation that oblique flows need. Made a function of the "
        "discrete solution as well (nonlinear SUPG, solved by Newton), it "
        "divides the held-out error of the classical scheme by 5.",
        _EX + "fem/learnable_approach/supg_learned_tau_closure.py",
    ),
    # DG
    GalleryCard(
        "dg_gray_scott",
        "DG",
        "Gray-Scott reaction-diffusion",
        "A stiff coupled system on a periodic square, solved by discontinuous "
        "Galerkin with an L-stable implicit Runge-Kutta scheme, and compared "
        "with a finite-difference reference.",
        _DG + "time_dependent/2d_gray_scott_reaction_diffusion.py",
    ),
    GalleryCard(
        "shallow_water",
        "DG",
        "Well-balanced shallow water",
        "A rotating steady vortex over a bump. The DG basis is enriched with a "
        "physics-informed network prior, so that the discrete scheme keeps the "
        "steady state almost exactly.",
        _DG + "enriched_approach/2d_shallow_water.py",
    ),
    GalleryCard(
        "dg_euler_explosion",
        "DG",
        "Cylindrical explosion, 2D Euler",
        "Sod's shock tube on a disc, solved by discontinuous Galerkin with an "
        "HLLC flux, SSP Runge-Kutta and a modal artificial viscosity that acts "
        "on the shock cells only, and compared with a 1D radial reference.",
        _DG + "time_dependent/2d_euler_cylindrical_explosion.py",
    ),
    GalleryCard(
        "dg_euler_riemann",
        "DG",
        "2D Riemann problem",
        "Lax-Liu configuration 3, four shocks meeting at the centre of the "
        "unit square, solved by Q1 discontinuous Galerkin with an HLLC flux, "
        "SSP Runge-Kutta, the Zhang-Shu positivity limiter, a modal artificial "
        "viscosity on the shock cells and transmissive boundaries.",
        _DG + "time_dependent/2d_euler_riemann.py",
    ),
    GalleryCard(
        "dg_mapping_1d",
        "DG",
        "Learning the mesh for a boundary layer",
        "For -eps u'' + u' = 1 with a layer of width eps = 0.02 at x = 1, a DG space on "
        "12 cells cannot see the layer. The mesh mapping, one parameter, is trained on "
        "the PDE residual alone: the cells move into the layer without being told "
        "where it is, and cannot fold."
,        _DG + "learnable_approach/dgelliptic_mapping_1d.py",
    ),
    # Finite volumes
    GalleryCard(
        "naca",
        "Finite volumes",
        "Transonic flow around an airfoil",
        "Steady Euler flow around a NACA0012 airfoil at Mach 0.8, with a "
        "first-order HLLC scheme on a graded Gmsh mesh, showing the shock on "
        "the upper surface.",
        _EX + "vf/hyperbolic/euler_naca0012_2d.py",
        featured=True,
    ),
    GalleryCard(
        "rayleigh_taylor",
        "Finite volumes",
        "Rayleigh-Taylor instability",
        "The test of Liska and Wendroff: a heavy fluid on a light one under "
        "gravity, the interface slightly perturbed, solved to t = 8.5 on "
        "100 x 400 cells with second-order MUSCL finite volumes (least-squares "
        "gradients, MC limiter, HLLC flux, SSPRK2) and gravity as a "
        "state-dependent source. Left, the first-order scheme on the same "
        "mesh; centre, MUSCL; right, the rho = 1.5 contour (mirrored about "
        "x = 1/6, the mushroom centred)."
        " 32 580 steps, 5 min on a laptop CPU.",
        _EX + "vf/hyperbolic/euler_rayleigh_taylor_2d.py",
        featured=True,
    ),
    # PINNs
    GalleryCard(
        "pinn_domains",
        "PINNs",
        "Poisson equation on level-set domains",
        "One small PINN per domain for -Delta u = 1 with a weak Dirichlet "
        "condition, on a squircle, an annulus, a flower, a heart, a star and a "
        "batman shape defined by level sets, with no mesh.",
        "examples/how_to_jax/pinns/laplacian_2d_example_domains.py",
    ),
    GalleryCard(
        "pinn_helmholtz",
        "PINNs",
        "Parametric Helmholtz with a periodic embedding",
        "A PINN for the Helmholtz equation, parametrized by mu, whose network "
        "takes Fourier features of the coordinates, so that the periodic "
        "boundary conditions hold exactly. The L2 norm of the error is 5.6e-5.",
        _PINN + "elliptic_pdes/helmholtz_2d_square_with_features.py",
    ),
    GalleryCard(
        "fbpinn_disk",
        "PINNs",
        "Domain-decomposition PINN on a disk",
        "A finite-basis PINN: the disk is split into the five cells of an O-grid "
        "mesh, each with its own network, glued by window functions. With the "
        "budget of the example, a single network does not converge (error norm "
        "0.93 after 150 epochs, left), while the FBPINN reaches an error norm "
        "of 4.5e-6 after 300 epochs (centre: solution, right: error).",
        _EX + "fbpinns/laplacian_2d_fbpinn_disk.py",
    ),
    GalleryCard(
        "pinn_lid_driven",
        "PINNs",
        "Lid-driven cavity at Re = 2000",
        "A PINN for the stationary Navier-Stokes equations, with the boundary "
        "conditions enforced exactly by a hard-constraint output layer.",
        _PINN + "elliptic_systems/navier_stokes_2d_lid_driven.py",
    ),
    GalleryCard(
        "pinn_aneurysm_3d",
        "PINNs",
        "3D aneurysm flow from wall and slice data",
        "Stationary 3D Navier-Stokes at Re = 100 in a fusiform aneurysm, "
        "reconstructed by a PINN that knows neither the inflow nor the "
        "outflow: only the no-slip on the wall and velocity measurements on "
        "slices, as in phase-contrast MRI. One 5 x 16 network (1220 "
        "parameters) trained with natural gradient (ENG). Streamlines from "
        "the same seeds and the toroidal recirculation in the bulge "
        "(w = -0.005; FEM above, PINN below): velocity error 2.7e-3 against "
        "a 3D Taylor-Hood FEM reference, 7e-2 from 20 % of the slices with "
        "15 % noise.",
        _PINN + "elliptic_systems/navier_stokes_3d_aneurysm.py",
        featured=True,
    ),
    GalleryCard(
        "gresho",
        "PINNs",
        "Low-Mach Gresho vortex with a discrete PINN",
        "The multiscale Euler equations at Mach 0.05, advanced in time by a "
        "discrete PINN with implicit and implicit-explicit (IMEX) Euler "
        "schemes, on a vortex that is an exact steady state.",
        _EX + "time_discrete_neural_methods/discrete_pinns/2d_multiscale_euler.py",
    ),
    GalleryCard(
        "dp_euler",
        "PINNs",
        "Sod shock tube with a discrete PINN",
        "The 1D Euler equations with a smoothed Sod initial state, advanced by "
        "implicit Euler steps, each trained as a small network. The figure shows "
        "density, velocity and pressure at t = 0.2, with the rarefaction, the "
        "contact and the shock (no reference curve is drawn in this example).",
        _DPINN + "1d_euler.py",
    ),
    GalleryCard(
        "dp_burgers",
        "PINNs",
        "Viscous Burgers with explicit and implicit schemes",
        "The same discrete PINN with RK4 and with DIRK(4,5), on a manufactured "
        "solution. Both reach an L2 error of about 1e-5 at t = 1.",
        _DPINN + "1d_viscous_burgers_with_source.py",
    ),
    GalleryCard(
        "fine_tuning_boundary_layer",
        "PINNs",
        "Fine-tuning a parametric PINN to a thin boundary layer",
        "A network (x, log eps) is pre-trained on layers of width 0.03 to 0.3, then "
        "specialised to eps = 0.015, outside the range, by training low-rank adapters "
        "(PiSSA, 650 weights) instead of all 2273. The relative L2 error goes from "
        "6.9e-2 to 1.1e-4 in 100 epochs; a small PINN from scratch needs 500 epochs "
        "for the same accuracy."
,        _EX + "fine_tuning/boundary_layer_specialisation.py",
    ),
    # Neural operators
    GalleryCard(
        "neural_operator",
        "Neural operators",
        "Geo-FNO on a disk",
        "A Fourier neural operator for the Poisson equation on a disk with a "
        "moving Gaussian source, trained on finite element solutions. A map "
        "straightens the disk onto a square, where the spectral layers work. The "
        "figure shows the reference and the error of three choices of map.",
        _EX + "neural_operators/physic_no/laplacian_2d_disk_geofno.py",
    ),
    GalleryCard(
        "no_graph",
        "Neural operators",
        "Graph neural operator on an unseen mesh",
        "A graph operator with kernel messages over balls of a physical radius, "
        "on a non-convex domain. It learns the transport and diffusion of a "
        "Gaussian on a coarse mesh and is read on a four times finer mesh it "
        "never saw: the relative L2 error is 0.077 on the training mesh and "
        "0.085 on the finer one (0.89 for the identity baseline). With the mesh "
        "edges as neighbourhood (1000 epochs), the same test gives 0.14 and 0.52.",
        _NO + "graph_based/gnn_lopsided_advection_diffusion.py",
    ),
    GalleryCard(
        "no_time_stepper",
        "Neural operators",
        "U-Net as a learned time stepper",
        "A U-Net learns one step of an implicit finite element solver for the "
        "heat equation with a random source, (u^n, f) to u^(n+1), and is then "
        "applied to its own output. The rollout from u = 0 over 16 steps has a "
        "relative L2 error of 2.0e-2 against the finite element solution. The "
        "figure shows the reference, the rollout and the difference at t = 0.32.",
        _NO + "discrete_no/unet_time_stepper_from_fem.py",
    ),
    GalleryCard(
        "no_physics_informed",
        "Neural operators",
        "Physics-informed Fourier neural operator",
        "An FNO for the Poisson equation, trained on data at sensor points and "
        "then with a strong residual -Delta u = f at collocation points. The sine "
        "basis imposes u = 0 on the boundary exactly. The test error is 2.2e-2 "
        "with data only and 1.25e-2 with the physics term. The figure shows the "
        "exact solution, the prediction and the error for one test source. "
        "The test solutions are sine series, "
        "which favours the sine basis.",
        _NO + "physic_no/laplacian_2d_strong_residual_fno.py",
    ),
    GalleryCard(
        "fine_tuning_fno",
        "Neural operators",
        "Physics fine-tuning of a pre-trained FNO",
        "A Fourier neural operator for the Poisson equation is pre-trained on 128 "
        "(source, solution) pairs. On a new source outside the training "
        "distribution it has a relative error of 1.8; training only 320 "
        "spectral adapter weights on the strong residual -Delta u = f, with no "
        "solution given, brings the error down to 1e-14 in 30 ENG epochs "
        "(a few seconds). The figure shows the exact solution, the pre-trained "
        "prediction and the fine-tuned one.",
        _EX + "fine_tuning/fno_pretrain_then_physics.py",
    ),
    # ROM
    GalleryCard(
        "rom_thermal_block",
        "ROM",
        "Reduced model of a thermal block",
        "A parametric diffusion problem with nine conductivities, reduced by "
        "POD and Galerkin projection. The reduced solution is compared with the "
        "full finite element solution.",
        _EX + "rom/thermal_block.py",
    ),
    GalleryCard(
        "rom_elasticity",
        "ROM",
        "Reduced model of linear elasticity",
        "A parametric plane elasticity problem (Young modulus and Poisson "
        "ratio), reduced with one POD basis shared by both displacement "
        "components.",
        _EX + "rom/elasticity.py",
    ),
    GalleryCard(
        "rom_allen_cahn",
        "ROM",
        "Gradient-flow reduced model of Allen-Cahn",
        "The 2D Allen-Cahn equation is the gradient flow of an energy. The reduced "
        "model keeps this structure: a reduced energy, obtained as the potential "
        "of the hyper-reduced residual, and a reduced field equal to its negative "
        "gradient, stepped by the explicit Euler and RK4 flows of ode_approx. The "
        "reduced energy decreases at every step, and the error on unseen "
        "parameters falls from about 2.5e-3 to 9e-6 between 2 and 6 modes. The "
        "figure shows the field at three times for the full-order model and the "
        "ROM with 6 modes, the error in time and the energy decay.",
        _EX + "rom/allen_cahn_gradient_flow.py",
        featured=True,
    ),
    GalleryCard(
        "rom_learned_closure",
        "ROM",
        "Learned closure of a POD-Galerkin model",
        "Viscous Burgers equation with a steepening front, reduced by POD to "
        "4 modes. A network closure is added to the Galerkin dynamics, fitted "
        "first offline on the projected missing term, then end to end through "
        "the reduced implicit Euler steps, the reduced model being a neural "
        "operator trained over the simulations. Relative error on the "
        "trajectories (train / held-out): Galerkin 3.9e-2 / 3.9e-2, offline "
        "closure 1.5e-2 / 1.7e-2, fine-tuned 9.4e-3 / 1.6e-2, the projection "
        "error of the basis being 1.0e-2 / 1.6e-2. The reduced step is four "
        "times the full-order one, and only the end-to-end stage sees its "
        "error.",
        _EX + "rom/burgers_learned_closure.py",
    ),
    GalleryCard(
        "rom_cnn_autoencoder",
        "ROM",
        "Convolutional autoencoder ROM in three stages",
        "The same Burgers problem with a latent space of dimension 3: a "
        "convolutional autoencoder on the finite element nodes and a learned "
        "latent vector field advanced by RK4. The autoencoder is fitted first "
        "inside the neural operator with an identity propagator, then the latent "
        "field outside on "
        "the encoded trajectories, then all of it end to end on the decoded "
        "trajectories. Relative error on the decoded trajectories (train / "
        "held-out): 1.0e-2 / 1.7e-2 after the second stage (the autoencoder "
        "reconstruction error), 7.6e-3 / 1.3e-2 after the third.",
        _EX + "rom/burgers_cnn_autoencoder_rom.py",
    ),
    # ODE
    GalleryCard(
        "sir_identification",
        "ODE / inverse problems",
        "Identification of the SIR contact rate",
        "The contact rate beta of an epidemic model is recovered from "
        "trajectories, by training a Runge-Kutta flow whose vector field has "
        "beta as its only parameter. Single-step and multi-step rollout "
        "supervision are compared, and both recover beta = 0.5 from a starting "
        "guess of 1.0. The figure shows S, I and R over time for the data, the "
        "initial guess and the identified rate, with the loss and the "
        "identified values.",
        _EX + "ode/sir_beta_identification.py",
    ),
]


def gallery_groups() -> list[tuple[str, list[GalleryCard]]]:
    """The cards grouped by category, in ``CATEGORIES`` order (empty ones dropped)."""
    groups = [
        (name, [card for card in GALLERY_CARDS if card.category == name])
        for name in CATEGORIES
    ]
    return [(name, cards) for name, cards in groups if cards]

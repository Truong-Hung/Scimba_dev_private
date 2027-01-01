#!/usr/bin/env python3
"""Build the Scimba showcase website (static HTML) into an output directory.

This is a small, dependency-light static site generator: Jinja2 templates in
``website/templates/`` are rendered to standalone HTML pages, static assets
(CSS/JS/images) are copied as-is, and the example/tutorial thumbnails already
the gallery is a curated list (``website/gallery.py``) with its images under
``website/static/img/gallery/``: no Node toolchain.

The website is now the main site: it is written into the site root, with
its home page as ``index.html`` (``HOME_PAGE``). The Sphinx documentation is
built into a ``docs/`` subfolder, and links from the website to the documentation
are relative to ``DOCS_ROOT``. All links are relative, so the site works under
a path prefix (``https://scimba.gitlab.io/scimba/``).

Usage:
    python website/build.py [--out public]
"""

from __future__ import annotations

import argparse
import shutil
from datetime import date
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape
from markupsafe import Markup
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import PythonLexer

from gallery import GALLERY_CARDS, gallery_groups

WEBSITE_DIR = Path(__file__).resolve().parent
REPO_ROOT = WEBSITE_DIR.parent
TEMPLATES_DIR = WEBSITE_DIR / "templates"
STATIC_SRC_DIR = WEBSITE_DIR / "static"

# Output name of the website home page: the website is now the main site.
HOME_PAGE = "index.html"
# Path of the Sphinx documentation root relative to the website pages ("docs/" for a docs/ subfolder).
DOCS_ROOT = "docs/"

PAGES = [
    "index.html",
    "code.html",
    "domains-and-meshes.html",
    "samplers.html",
    "nonlinear-approx.html",
    "physical-models.html",
    "mesh-based-solvers.html",
    "fem-solver.html",
    "dg-solver.html",
    "finite-volumes.html",
    "multigrid.html",
    "basis-functions.html",
    "nonlinear-solvers.html",
    "inverse-problems.html",
    "collocation-methods.html",
    "pinns.html",
    "neural-operators.html",
    "applications.html",
    "math-of-sciml.html",
    "gallery.html",
    "team.html",
    "projects.html",
]

ACTIVE_TAB = {
    "index.html": "home",
    "code.html": "code",
    "domains-and-meshes.html": "code",
    "samplers.html": "code",
    "nonlinear-approx.html": "code",
    "physical-models.html": "code",
    "mesh-based-solvers.html": "code",
    "fem-solver.html": "code",
    "dg-solver.html": "code",
    "finite-volumes.html": "code",
    "multigrid.html": "code",
    "basis-functions.html": "code",
    "nonlinear-solvers.html": "code",
    "inverse-problems.html": "code",
    "collocation-methods.html": "code",
    "pinns.html": "code",
    "neural-operators.html": "code",
    "applications.html": "applications",
    "math-of-sciml.html": "course",
    "gallery.html": "gallery",
    "team.html": "team",
    "projects.html": "projects",
}


# Code snippets rendered (server-side, via Pygments) on /domains-and-meshes.html.
DOMAINS_AND_MESHES_SNIPPETS: dict[str, str] = {
    "domain": """\
from scimba_jax.domains.meshless_domains.domains_2d import (
    Square2D,
    Disk2D,
)

bounds_outer = [(-1.0, 1.0), (-1.0, 1.0)]
bounds_inner = [(-0.7, 0.3), (-0.25, 0.25)]

outer = Square2D(
    bounds_outer, is_main_domain=True, label_str="outer"
)
inner = Square2D(
    bounds_inner, is_main_domain=False, label_str="inner"
)
hole = Disk2D(
    (0.55, 0.0), 0.2, is_main_domain=False, label_str="hole"
)

outer.add_subdomain(inner)
outer.add_hole(hole)""",
    "levelset": """\
import jax.numpy as jnp
from scimba_jax.domains.sdf import SignedDistance
from scimba_jax.domains.meshless_domains.base import VolumetricDomain
from scimba_jax.domains.domain_mapping import DomainMapping as Mapping


class Disk2DSignedDistance(SignedDistance):
    def __init__(self, center, radius):
        super().__init__(dim=2, threshold=0.0)
        self.center = center
        self.radius = radius

    def _sdf_pointwise(self, x):
        return (jnp.linalg.norm(x - self.center, axis=0) - self.radius)[None]


disk = VolumetricDomain(
    domain_type="Disk2D",
    dim=2,
    sdf=Disk2DSignedDistance(jnp.array([0.0, 0.0]), 1.0),
    bounds=[(-1.0, 1.0), (-1.0, 1.0)],
    is_main_domain=True,
)

disk.set_mapping(
    Mapping.rot_2d(angle=jnp.pi / 6.0, center=jnp.array([0.0, 0.0])),
    [(-1.5, 1.5), (-1.5, 1.5)],
)""",
    "mapping": """\
import jax.numpy as jnp
from scimba_jax.domains.domain_mapping import (
    DomainMapping as Mapping,
)

outer.set_mapping(
    Mapping.rot_2d(
        angle=jnp.pi / 3.0, center=jnp.array([0.0, 0.0])
    ),
    [(-2.0, 2.0), (-2.0, 2.0)],
)""",
    "boundary": """\
import jax.numpy as jnp
from scimba_jax.domains.meshless_domains.domains_2d import (
    ArcCircle2D,
)

# split the circular boundary of the hole into two named arcs
disk_up = ArcCircle2D(
    (0.55, 0.0), 0.2, (0.0, jnp.pi), label_str="bc hole north"
)
disk_down = ArcCircle2D(
    (0.55, 0.0),
    0.2,
    (jnp.pi, 2 * jnp.pi),
    label_str="bc hole south",
)

hole.add_bc_domain(disk_up)
hole.add_bc_domain(disk_down)""",
    "mesh": """\
import jax.numpy as jnp
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import (
    UnitSquareTensorized,
)
from scimba_jax.mapping.mapping import (
    InvertibleFunction,
    Mapping,
)

physical_dim = 2
quad_order = 3
n_cells = 40
# a quarter annulus, theta in [0, pi / 2]
r_min, r_max = 0.25, 0.8


# [0, 1]^2 -> (r, theta) -> (x, y), and its inverse
def to_sector(x):
    r = r_min + x[0] * (r_max - r_min)
    theta = x[1] * jnp.pi / 2.0
    return jnp.array([r * jnp.cos(theta), r * jnp.sin(theta)])


def from_sector(y):
    r = jnp.sqrt(y[0] ** 2 + y[1] ** 2)
    theta = jnp.arctan2(y[1], y[0])
    return jnp.array(
        [(r - r_min) / (r_max - r_min), theta / (jnp.pi / 2.0)]
    )


mesh = Mesh(
    dim=physical_dim,
    n_cells=(n_cells, n_cells),
    ref_quad=UnitSquareTensorized(
        dim=physical_dim, order=quad_order
    ),
    mapping=Mapping(
        mappings=[InvertibleFunction(to_sector, from_sector)]
    ),
    # curved cells: faces use the mapping
    is_identity_mapping=False,
)""",
    "unstructured": """\
import numpy as np
from scimba_jax.linear_approximation.meshes.unstructured_mesh import (
    UnstructuredMesh,
)
from scimba_jax.linear_approximation.quad.gauss_quad import (
    UnitSquareTensorized,
)
from scimba_jax.mapping.macro_mesh import macro_mesh_from_points

# Requires: pip install scimba[mesh]
# Gmsh closes this ordered boundary and fills it with curved
# Q_p cells.
boundary = np.array(
    [
        [-1.0, -0.7],
        [0.8, -0.9],
        [1.2, 0.1],
        [0.2, 1.0],
        [-0.9, 0.6],
    ]
)
macro = macro_mesh_from_points(
    boundary, order=3, mesh_size=0.18, smooth=True
)

mesh = UnstructuredMesh.from_macro_mesh(
    macro,
    UnitSquareTensorized(dim=2, order=5),
)""",
    "block_mesh": """\
from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
    BlockStructuredMesh,
)
from scimba_jax.linear_approximation.quad.gauss_quad import (
    UnitSquareTensorized,
)
from scimba_jax.mapping.macro_mesh import macro_mesh_ogrid_disk

# Five macro-patches: a square centre plus four curved outer
# patches.
macro = macro_mesh_ogrid_disk(
    radius=1.0, inner=0.45, n=1, order=3
)
quad = UnitSquareTensorized(dim=2, order=5)

# One structured 12 x 12 mesh in every patch.
mesh = BlockStructuredMesh(
    macro, n_cells=(12, 12), ref_quad=quad
)

# Per-patch counts are also valid, e.g. [(8, 8), (16, 16), ...].""",
    "tensor_mesh": """\
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.meshes.tensor_mesh import (
    tensor_mesh,
)
from scimba_jax.linear_approximation.quad.gauss_quad import (
    UnitSquareTensorized,
)
from scimba_jax.mapping.mapping import (
    InvertibleFunction,
    Mapping,
)


def _line(n_cells, length, order=3):
    physical = InvertibleFunction(
        lambda x: length * x, lambda y: y / length
    )
    return Mesh(
        dim=1,
        n_cells=(n_cells,),
        ref_quad=UnitSquareTensorized(dim=1, order=order),
        mapping=Mapping(mappings=[physical]),
    )


# 1D mesh in x times 1D mesh in t: a 2D space-time slab,
# without time stepping.
# The product is a `Mesh` (the least structured factor),
# usable by DG/FEM schemes.
mesh_x, mesh_t = _line(32, length=1.0), _line(12, length=0.1)
slab = tensor_mesh(mesh_x, mesh_t, names=("x", "t"))""",
}

# Code snippets rendered (server-side, via Pygments) on /samplers.html.
# Continues the `outer` / `inner` / `hole` domain built on the
# /domains-and-meshes.html page (§1).
SAMPLERS_SNIPPETS: dict[str, str] = {
    "reject": """\
import jax
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    VolumetricSampler,
)

# sample() draws points in domain.bounds, keeps those with
# domain.is_inside(x),
# repeats until n points are accepted, then maps them through
# domain.mapping
vsampler = VolumetricSampler(outer)
key, pts = vsampler.sample(jax.random.key(0), 2000)""",
    "interior": """\
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
)

sampler = DomainSampler(outer)
key, samples = sampler.sample(jax.random.key(0), 2000)

list(samples.keys())
# ['outer', 'inner']: one label for the main domain and one
# per subdomain
# (holes are not sampled)

samples["outer"]
# (Array of shape (n_outer, 2),), always a 1-tuple""",
    "tensorized": """\
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
    TensorizedSampler,
)

sampler = TensorizedSampler([DomainSampler(outer)], bc=True)

# one call samples the interior and the boundary, merged into
# a single dict
key, sample_dict = sampler.sample(
    jax.random.key(0), 2000, 2000
)

list(sample_dict.keys())
# ['outer', 'inner', 'boundary']: (points,) for the interior
# labels,
# (points, normals) for the boundary label""",
    "groups": """\
from scimba_jax.domains.meshless_domains.domains_2d import Square2D
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
    TensorizedSampler,
)

domain_x = Square2D([[0.0, 1.0], [0.0, 1.0]], is_main_domain=True)
domain_x.set_boundaries_dict(
    {
        "bc N": ["bc north"],  # Neumann on the north edge
        "bc D": ["bc east", "bc south", "bc west"],  # Dirichlet elsewhere
    }
)

sampler = TensorizedSampler([DomainSampler(domain_x)], bc=True)
key, sample_dict = sampler.sample(key, N_COLLOC, N_BC_COLLOC)
# sample_dict.keys() -> ['interior', 'bc N', 'bc D']

weights = {"interior": [1.0], "bc N": [30.0], "bc D": [30.0]}""",
    "shape": """\
SAMPLE_TYPE = dict[str, tuple[jnp.ndarray, ...]]

# DomainSampler.sample(key, n)     -> {label:       (points,)}
# DomainSampler.bc_sample(key, n)  -> {group_label: (points,
# normals)}

# TensorizedSampler(...).sample(key, n, n_bc) merges both, for
# the Projector:
# {label: (points,), ..., group_label: (points, normals), ...}""",
    "custom": """\
from scimba_jax.nonlinear_approximation.integration.monte_carlo_box import (
    BoxSampler,
)


class UniformTimeSampler:
    def __init__(self, bounds: tuple[float, float]):
        self.bounds = bounds
        self.base_sampler = BoxSampler([self.bounds])

    def sample(self, key, n):
        return self.base_sampler.sample(key, n)

    def build_sample_func(self, n):
        return self.base_sampler.build_sample_func(n)""",
}

# Code snippets rendered (server-side, via Pygments) on /physical-models.html.
PHYSICAL_MODELS_SNIPPETS: dict[str, str] = {
    "anatomy": """\
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamScalarFunction,
)

# u(x; theta) = model(x), where theta are the (nonlinear)
# network parameters
u = ParamScalarFunction(
    {"x": 2}, fn=lambda model, x: model(x), f_type="x"
)

# stop gradient w.r.t. theta (the model)
u_frozen = u.freeze()
# linear variables only: stop gradient w.r.t. the DOFs
u_frozen = u.freeze("dofsl")""",
    "algebra": """\
# elementwise algebra builds a new ParamFunction, without
# evaluating it
residual = u - u_exact  # __sub__
scaled = 2.0 * u  # __rmul__
ratio = u / v  # __truediv__

# composition: h(*args) = f(g(*args))
h = f << g  # __lshift__

# matrix-vector product (ParamFieldFunction /
# ParamMatrixFunction only)
diffusion_flux = A @ grad_u  # __matmul__""",
    "diff": """\
# jax.grad(u, argnums=argnums["x"])  -> ParamFieldFunction
grad_u = u.gradient_x()
# trace(hessian(u, x))                -> ParamScalarFunction
lap_u = u.laplacian_x()
# trace(jacobian(q, x))               -> ParamScalarFunction
div_q = q.divergence_x()
# jax.jacrev(u, argnums=argnums["t"])  -> ParamScalarFunction
dt_u = u.d_t()
# full Jacobian                        -> ParamFieldFunction
J = u.jacobian_x()""",
    "family": """\
u = ParamScalarFunction(
    {"x": 2}, fn=lambda model, x: model(x), f_type="x"
)
n = ParamFieldFunction(
    {"x": 2},
    fn=lambda *a: normal(a[1]),
    f_type="x",
    main_var="x",
)
w = ParamVecFunction(
    3, {"x": 2}, fn=lambda model, x: model(x), f_type="x"
)

# Jacobian of the model w.r.t. theta, built in evaluators.py
J = ParamMatrixFunction(func.dims, jacrev_theta, func.f_type)""",
    "residual": """\
class AbstractResidual(ScimbaPytree):
    @abstractmethod
    def construct_residual(
        self, *rho: PARAM_FUNC_TYPE, precomputed: dict | None = None
    ) -> PARAM_FUNC_TYPE:
        \"\"\"Build the residual from the model's outputs.

        Evaluated later, vmapped over sampled collocation points.
        \"\"\"


class DirichletResidual(BoundaryResidual):
    def construct_residual(self, *vars):
        rho = vars[0]
        return rho  # compared with f_rhs = g(x) in the loss


class NeumannResidual(BoundaryResidual):
    def construct_residual(self, *vars):
        rho = vars[0]
        grad_x_rho = rho.gradient_x()
        n_model = ParamFieldFunction(rho.dims, lambda *args: args[rho.argnums["n"]], rho.f_type)
        return grad_x_rho.dot(n_model)  # d(u)/dn""",
    "model": """\
class Projection(AbstractPhysicalModel):
    def __init__(self, main_domain, size, model_type, f_rhs):
        super().__init__(main_domain=main_domain)
        self.physical_residuals = {
            "interior": IdResidual(domain=main_domain, size=1, model_type="x_mu", f_rhs=f_rhs),
        }
        # boundary residuals use the sampler labels ("bc N", "bc D", ...,
        # see Samplers, §4); the Projector looks up each residual by label""",
    "weakform_abstract": """\
class AbstractLinearWeakForm(ScimbaPytree):
    def __init__(self, dim: int): ...

    @abstractmethod
    def bilinear_form(
        self, u: list[PARAM_FUNC_TYPE], v: list[PARAM_FUNC_TYPE]
    ) -> PARAM_FUNC_TYPE:
        \"\"\"Compute the bilinear form a(u, v).\"\"\"

    @abstractmethod
    def linear_form(self, v: list[PARAM_FUNC_TYPE]) -> PARAM_FUNC_TYPE:
        \"\"\"Compute the linear form l(v).\"\"\"""",
    "res_laplacian": """\
class LaplacianResidual(InteriorResidual):
    def __init__(self, domain, f_rhs=None, model_type="x"):
        super().__init__(
            domain=domain,
            size=1,
            model_type=model_type,
            f_rhs=f_rhs,
        )

    def construct_residual(self, *vars):
        rho = vars[0]
        return -rho.laplacian_x()""",
    "res_elliptic": """\
class GeneralEllipticResidual(InteriorResidual):
    def __init__(
        self,
        domain,
        model_type="x",
        f_rhs=None,
        A=None,
        b=None,
        c=None,
    ):
        super().__init__(
            domain=domain,
            size=1,
            model_type=model_type,
            f_rhs=f_rhs,
        )
        self.A, self.b, self.c = A, b, c

    def construct_residual(self, *vars):
        rho = vars[0]
        result = rho.anisotropic_laplacian_x(self.A)
        if self.b is not None:
            result = result + rho.advection_x(self.b)
        if self.c is not None:
            result = result + rho * self.c
        return result""",
    "res_navier_stokes": """\
class NavierStokesResidual(InteriorResidual):
    def __init__(
        self,
        domain,
        dim=2,
        nu=1.0,
        mode="vec",
        f_rhs=None,
        model_type="x",
    ):
        super().__init__(
            domain=domain,
            size=dim + 1,
            model_type=model_type,
            f_rhs=f_rhs,
        )
        self.nu, self.dim, self.mode = nu, dim, mode

    def construct_residual(self, *vars):
        u, p = _extract_u_p(vars, self.mode, self.dim)
        lap_u = u.laplacian_x()
        momentum = [
            u.component(i).advection_x(u)
            - self.nu * lap_u.component(i)
            + p.partial_derivative_x(i)
            for i in range(self.dim)
        ]
        return ParamVecFunction.cat(
            momentum + [u.divergence_x()]
        )""",
    "res_wave": """\
class WaveResidual(InteriorResidual):
    def __init__(
        self, domain, time_domain, model_type="t_x", f_rhs=None
    ):
        super().__init__(
            domain=domain,
            size=1,
            model_type=model_type,
            f_rhs=f_rhs,
            time_domain=time_domain,
        )

    def construct_residual(self, *vars):
        rho = vars[0]
        return rho.d_tt() - rho.laplacian_x()""",
    "res_euler": """\
class SteadyEulerResidual1D(InteriorResidual):
    def __init__(
        self,
        domain,
        time_domain,
        gamma=1.4,
        f_rhs=None,
        model_type="x",
    ):
        super().__init__(
            domain=domain,
            size=domain.dim + 2,  # (rho, q, E)
            model_type=model_type,
            f_rhs=f_rhs,
            time_domain=time_domain,
        )
        self.gamma = gamma

    def construct_residual(self, *vars):
        rho, q, e = vars[0].components()
        u = q / rho
        p = (self.gamma - 1) * (e - 0.5 * rho * u**2)
        flux_rho = q.gradient_x()
        flux_q = (rho * u**2 + p).gradient_x()
        flux_e = (u * (e + p)).gradient_x()
        return ParamVecFunction.cat((flux_rho, flux_q, flux_e))""",
    "weak_laplacian": """\
class LaplacianWeakForm(EllipticWeakForm):
    def __init__(self, dim, f=None):
        super().__init__(
            dim=dim,
            A=lambda x: jnp.eye(dim),
            b=lambda x: jnp.zeros(dim),
            c=lambda x: jnp.zeros(()),
            f=f,
        )

    def bilinear_form(self, u, v):
        return u.gradient_x().dot(v.gradient_x())

    # linear_form(v) = f * v is inherited from EllipticWeakForm""",
    "weak_diffadvreact": """\
class EllipticWeakForm(AbstractLinearWeakForm):
    def __init__(self, dim, A=None, b=None, c=None, f=None):
        super().__init__(dim=dim)
        self.A, self.b, self.c, self.f = A, b, c, f

    def bilinear_form(self, u, v):
        fields = self.get_fields()
        grad_u, grad_v = u.gradient_x(), v.gradient_x()
        diffusion = grad_v.dot(fields["A"] @ grad_u)
        advection = grad_u.dot(fields["b"]) * v
        reaction = fields["c"] * u * v
        return diffusion + advection + reaction

    def linear_form(self, v):
        return self.get_fields()["f"] * v


# A(x) can be any dim x dim matrix, e.g. anisotropic and time-
# independent:
# A = lambda x: jnp.eye(2) * (2.0 + jnp.sin(x[0]))""",
}

# Code snippets rendered (server-side, via Pygments) on /fem-solver.html.
FEM_SNIPPETS: dict[str, str] = {
    "hello": """\
import jax.numpy as jnp
from scimba_jax.linear_approximation.basis.analytic_bases import local_lagrange_basis
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)

order = 2
mesh = Mesh(
    dim=2,
    n_cells=(24, 24),
    ref_quad=UnitSquareTensorized(dim=2, order=2 * order + 1),
    mapping=Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)]),
)
basis = AnalyticBasis(
    nb_basis=(order + 1) ** 2,
    out_dim=1,
    mesh=mesh,
    local_basis=lambda y, i, m: local_lagrange_basis(y, i, m, order=order, out_dim=1),
    basis_type="scalar",
)
# One value per node, shared between cells: the matrix is sparse and symmetric.
variables = VariablesFE(basis=basis, nb_variables=1)


def source(x):  # so that u(x, y) = sin(pi x) sin(pi y)
    return 2 * jnp.pi**2 * jnp.sin(jnp.pi * x[0]) * jnp.sin(jnp.pi * x[1])


pde = LaplacianWeakForm(dim=2, f=source)
model = AbstractPhysicalWeakModel.from_weak_form(pde, dirichlet=lambda x: jnp.zeros(1))
scheme = EllipticFEscheme(model, variables)
scheme = EllipticFEscheme.solve(scheme, matrix_free=True, tol=1e-10)
# Q2 on 24x24 cells: 1.8e-05 relative L2 error against the manufactured solution.""",
    "newton": """\
from scimba_jax.physical_models.classical_weakform.nl_diffusion_advection_reaction_weak_form import (
    NLEllipticWeakForm,
)
from scimba_jax.linear_approximation.solvers.newton import NewtonSolver

# Nonlinear diffusion coefficient A(u) = 1 + 10 u^2 (see Nonlinear solvers).
pde = NLEllipticWeakForm(dim=2, A=lambda x, u: (1.0 + 10.0 * u**2) * jnp.eye(2), f=source)
model = AbstractPhysicalWeakModel.from_weak_form(pde, dirichlet=lambda x: jnp.zeros(1))
scheme = EllipticFEscheme(model, variables)
scheme, report = EllipticFEscheme.solve(
    scheme, solver=NewtonSolver(max_iter=20, tol=1e-10), return_report=True
)
# 6 Newton iterations, residual 6.4e-11.""",
    "time": """\
from scimba_jax.linear_approximation.galerkin.fem.time_discrete_fe_scheme import (
    TimeDiscreteFEscheme,
)
from scimba_jax.time_discrete.butcher_tableau import build_implicit_euler_tableau

# du/dt - u_xx = 0, u(., 0) = sin(pi x). TimeDiscreteFEscheme solves the
# same elliptic weak form at every stage of a Butcher tableau.
mesh_1d = Mesh(
    dim=1,
    n_cells=(16,),
    ref_quad=UnitSquareTensorized(dim=1, order=4),
    mapping=Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)]),
)
basis_1d = AnalyticBasis(
    nb_basis=2,
    out_dim=1,
    mesh=mesh_1d,
    local_basis=lambda y, i, m: local_lagrange_basis(y, i, m, order=1, out_dim=1),
    basis_type="scalar",
)
spatial_pde = LaplacianWeakForm(dim=1, f=lambda x: jnp.zeros(()))
scheme = TimeDiscreteFEscheme(
    spatial_weak_form_factory=spatial_pde,
    variables=VariablesFE(basis=basis_1d, nb_variables=1),
    butcher_tableau=build_implicit_euler_tableau(),
    dt=0.1 / 8,
    dirichlet=lambda x: jnp.zeros(1),
)
dofsl_init = scheme.initialize(lambda x: jnp.sin(jnp.pi * x))
dofsl_final, history = scheme.solve(dofsl_init, t0=0.0, nt=8)
# Implicit Euler: unconditionally stable, first order. 8 steps to t=0.1,
# 16 P1 cells: 5.5e-02 relative L2 error (dominated by the coarse mesh).""",
}

# Code snippets rendered (server-side, via Pygments) on /dg-solver.html.
DG_SNIPPETS: dict[str, str] = {
    "hello": """\
import jax.numpy as jnp
from scimba_jax.linear_approximation.basis.analytic_bases import local_lagrange_basis
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
    EllipticDGscheme,
)
from scimba_jax.linear_approximation.galerkin.dg.flux import SIPGFlux
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)

order = 2
mesh = Mesh(
    dim=2,
    n_cells=(24, 24),
    ref_quad=UnitSquareTensorized(dim=2, order=2 * order + 1),
    mapping=Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)]),
)
basis = AnalyticBasis(
    nb_basis=(order + 1) ** 2,
    out_dim=1,
    mesh=mesh,
    local_basis=lambda y, i, m: local_lagrange_basis(y, i, m, order=order, out_dim=1),
    basis_type="scalar",
)
# One block of DOFs per cell, not shared between cells: the jumps across
# faces are controlled by the flux term.
variables = VariablesDG(basis=basis, nb_variables=1)


def source(x):  # same manufactured solution as the FEM page
    return 2 * jnp.pi**2 * jnp.sin(jnp.pi * x[0]) * jnp.sin(jnp.pi * x[1])


pde = LaplacianWeakForm(dim=2, f=source)
model = AbstractPhysicalWeakModel.from_weak_form(pde, dirichlet=lambda x: jnp.zeros(1))
# Continuity is enforced by a penalty, whose strength scales like 1/h.
flux = SIPGFlux(sigma=10.0 * order * (order + 1))
scheme = EllipticDGscheme(model, variables, flux, use_scan_quad=False)
scheme = EllipticDGscheme.solve(scheme, matrix_free=True, tol=1e-10)
# Same problem, order and mesh as the FEM page: 1.7e-05 relative L2 error.""",
    "flux": """\
class AbstractFlux(ScimbaPytree):
    \"\"\"Interface of a DG numerical flux.\"\"\"

    def __call__(self, varL, varR):
        \"\"\"Contributions of both sides on an interior face.\"\"\"
        raise NotImplementedError

    def boundary_call(
        self, var_interior, n_interior, dirichlet_val
    ):
        \"\"\"Contribution of the interior side on a boundary face.\"\"\"
        raise NotImplementedError


# SIPGFlux is consistent, symmetric (the operator stays SPD)
# and penalised by
# a local sigma/h, which is required on non-uniform meshes.

# An upwind flux uses the same interface, for advection terms.""",
    "time": """\
from scimba_jax.linear_approximation.basis.analytic_bases import local_taylor_basis
from scimba_jax.linear_approximation.galerkin.dg.time_discrete_dg_scheme import (
    TimeDiscreteDGscheme,
)
from scimba_jax.time_discrete.butcher_tableau import build_implicit_euler_tableau

# Same heat equation as on the FEM page. The penalty makes the explicit Euler
# time step ~5x smaller than for FEM, so implicit Euler is used here.
n_cells, order = 16, 1
mesh_1d = Mesh(
    dim=1,
    n_cells=(n_cells,),
    ref_quad=UnitSquareTensorized(dim=1, order=4),
    mapping=Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)]),
)
basis_1d = AnalyticBasis(
    nb_basis=order + 1,
    out_dim=1,
    mesh=mesh_1d,
    local_basis=lambda y, i, m: local_taylor_basis(y, i, m, order=order, out_dim=1),
    basis_type="scalar",
)
scheme = TimeDiscreteDGscheme(
    spatial_weak_form_factory=LaplacianWeakForm(dim=1, f=lambda x: jnp.zeros(())),
    variables=VariablesDG(basis=basis_1d, nb_variables=1),
    flux=SIPGFlux(sigma=(order + 1) * (order + 2), h=1.0 / n_cells),
    butcher_tableau=build_implicit_euler_tableau(),
    dt=0.1 / 8,
    dirichlet=lambda x: jnp.zeros(1),
)
dofsl_init = scheme.initialize(lambda x: jnp.sin(jnp.pi * x))
dofsl_final, history = scheme.solve(dofsl_init, t0=0.0, nt=8)
# Same 8 steps, order-1 Taylor basis: 5.5e-02 relative L2 error, as for FEM
# with the same order and mesh.""",
}

# Code snippets rendered (server-side, via Pygments) on /finite-volumes.html.
FINITE_VOLUME_SNIPPETS: dict[str, str] = {
    "hello": """\
import jax
import jax.numpy as jnp
from scimba_jax.linear_approximation.finite_volume import (
    EllipticFVScheme,
    TPFADiffusionFlux,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.variables.variables_fv import VariablesFV
from scimba_jax.nonlinear_approximation.model_class.funcparam_matrix import (
    ParamMatrixFunction,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam_scalar import (
    ParamScalarFunction,
)
from scimba_jax.physical_models.abstract_conservative_pde import (
    AbstractConservativePDE,
)
from scimba_jax.physical_models.abstract_physical_conservative_model import (
    AbstractPhysicalConservativeModel,
)


class Poisson2D(AbstractConservativePDE):
    \"\"\"``-div(grad u) = f``, written as a conservation law: div(flux) = source.\"\"\"

    def __init__(self):
        super().__init__(dim=2)

    def construct_A(self, u):  # the diffusion tensor multiplying grad(u)
        return ParamMatrixFunction(u.dims, lambda _sp, _x: jnp.eye(2), f_type=u.f_type)

    def construct_f(self):  # the source, one value per cell
        return ParamScalarFunction(
            {"x": 2, "mu": 0},
            lambda _sp, x: 2.0 * (x[0] * (1.0 - x[0]) + x[1] * (1.0 - x[1])),
            f_type="x",
        )

    def construct_F(self, u):
        return None  # no first-order (advective) flux here

    def construct_R(self, u):
        return None  # no reaction term here


mesh = cartesian_mesh([32, 32], quad_order=3)
model = AbstractPhysicalConservativeModel.from_pde(
    Poisson2D(), dirichlet=lambda x: jnp.zeros(1)
)
# TPFA: flux through a face = (u_right - u_left) / distance, times A.
scheme = EllipticFVScheme(
    model,
    VariablesFV(mesh, projection="average"),
    TPFADiffusionFlux(),
    assemble_first_order=False,
    assemble_reaction=False,
)
scheme = EllipticFVScheme.solve(scheme)
# RMS error against x(1-x)y(1-y): 3.7e-05 at 32x32 cells.""",
    "flux": """\
class AbstractFVFlux(ScimbaPytree):
    \"\"\"A finite volume flux implements up to four methods on a face.\"\"\"

    def first_order(self, model, u_left, u_right, context):
        \"\"\"Advective flux density leaving the left cell (a Riemann solver).\"\"\"
        return jnp.zeros_like(u_left)

    def second_order(self, model, u_left, u_right, context):
        \"\"\"Diffusive flux density leaving the left cell (e.g. two-point flux).\"\"\"
        return jnp.zeros_like(u_left)

    def boundary_first_order(self, model, u_inside, boundary_condition, context):
        \"\"\"Same as first_order on a boundary face, with context.point instead of u_right.\"\"\"
        return jnp.zeros_like(u_inside)

    def boundary_second_order(self, model, u_inside, boundary_condition, context):
        \"\"\"Diffusive counterpart of boundary_first_order.\"\"\"
        return jnp.zeros_like(u_inside)


# TPFADiffusionFlux only overrides the diffusive methods. RusanovFlux only overrides
# first_order (local Lax-Friedrichs flux, with a bound on the wave speed).
from scimba_jax.linear_approximation.finite_volume.hyperbolic import RusanovFlux

flux = RusanovFlux(wave_speed=lambda _model, u, _context: jnp.abs(u[0]))
# {F(uL)+F(uR)}/2 - alpha/2 (uR - uL), alpha = max wave speed on the face.""",
    "time": """\
from scimba_jax.linear_approximation.finite_volume import (
    FiniteVolumeScheme,
    TimeDiscreteFVscheme,
)
from scimba_jax.linear_approximation.finite_volume.hyperbolic import RusanovFlux
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.variables.variables_fv import VariablesFV
from scimba_jax.nonlinear_approximation.model_class.funcparam_scalar import (
    ParamScalarFunction,
)
from scimba_jax.physical_models.abstract_conservative_pde import AbstractConservativePDE
from scimba_jax.physical_models.abstract_physical_conservative_model import (
    AbstractPhysicalConservativeModel,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet
from scimba_jax.time_discrete.butcher_tableau import build_explicit_euler_tableau


# Burgers: du/dt + d(u^2/2)/dx = 0, with a Riemann problem (u_L=1, u_R=-0.25) that
# forms a shock. FiniteVolumeScheme gives the right-hand side of the time scheme.
class BurgersPDE(AbstractConservativePDE):
    def __init__(self):
        super().__init__(dim=1)

    def construct_F(self, u):
        return ParamScalarFunction(u.dims, lambda sp, x: 0.5 * u(sp, x) ** 2, f_type=u.f_type)

    def construct_A(self, u):
        return None

    def construct_R(self, u):
        return None


model = AbstractPhysicalConservativeModel(BurgersPDE())
model.add_boundary_condition("west", Dirichlet(lambda _x: jnp.array([1.0])))
model.add_boundary_condition("east", Dirichlet(lambda _x: jnp.array([-0.25])))
flux = RusanovFlux(wave_speed=lambda _model, u, _context: jnp.abs(u[0]))
spatial_scheme = FiniteVolumeScheme(
    model,
    VariablesFV(cartesian_mesh([40], quad_order=2)),
    flux,
    assemble_second_order=False,
    assemble_reaction=False,
    assemble_source=False,
)
scheme = TimeDiscreteFVscheme(spatial_scheme, build_explicit_euler_tableau(), dt=0.4 / 40)
initial = scheme.initialize(
    lambda x: jnp.where(x[0] < 0.5, jnp.array([1.0]), jnp.array([-0.25]))
)
final, history = scheme.solve(initial, t0=0.0, nt=20)
# Explicit Euler with dt <= CFL h / max wave speed. 40 cells, CFL=0.4, t=0.2:
# the mass is exactly conserved (0.46875), without overshoot.""",
    "muscl": """\
from scimba_jax.linear_approximation.finite_volume import (
    FiniteVolumeScheme,
    MUSCLReconstruction,
    TimeDiscreteFVscheme,
    VenkatakrishnanLimiter,
)
from scimba_jax.linear_approximation.finite_volume.hyperbolic import EulerHLLCFlux
from scimba_jax.physical_models.conservative_pde.euler import EulerPDE
from scimba_jax.time_discrete.butcher_tableau import build_rk2_tableau

# Euler with gravity: S(W) = (0, rho g, rho v.g) enters as the reaction term.
model = AbstractPhysicalConservativeModel(
    EulerPDE(dim=2, gamma=1.4, gravity=(0.0, -0.1)))

# Second order on any mesh: least-squares gradients, a slope limiter,
# primitive variables, first-order fallback where positivity would be lost.
scheme = FiniteVolumeScheme(
    model, VariablesFV(mesh, nb_variables=4), EulerHLLCFlux(1.4),
    assemble_second_order=False, assemble_source=False,
    reconstruction=MUSCLReconstruction(VenkatakrishnanLimiter(),
                                       variables="primitive"))
stepper = TimeDiscreteFVscheme(scheme, build_rk2_tableau(), dt=dt)  # SSPRK2""",
}

# Code snippets rendered (server-side, via Pygments) on /multigrid.html.
MULTIGRID_SNIPPETS: dict[str, str] = {
    "hierarchy": """\
from scimba_jax.linear_approximation.transfer.hierarchy import (
    build_hierarchy_structured,
)
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.smoothers import DampedJacobiSmoother
from scimba_jax.linear_approximation.solvers.newton import LinearKrylov


def make_scheme(n_cells):
    # FEM scheme from the FEM page, at the resolution requested by the
    # hierarchy (one call per level, coarsest first).
    ...
    return EllipticFEscheme(model, variables)


# 4 levels, 64x64 down to 8x8, same discretization at each resolution.
hierarchy = build_hierarchy_structured(make_scheme, (64, 64), n_levels=4)
mg = MG(hierarchy, DampedJacobiSmoother(omega=2.0 / 3.0), nu_pre=2, nu_post=2)

# The multigrid is used as a preconditioner of the usual Krylov solver.
scheme = hierarchy.finest.scheme
solver = LinearKrylov(tol=1e-10, cg_solver="lax", preconditioner=mg)
scheme, report = EllipticFEscheme.solve(scheme, solver=solver, return_report=True)
# 10 CG iterations to 1e-10, independently of the mesh size (an
# unpreconditioned CG needs O(1/h) iterations).""",
    "helmholtz": """\
from scimba_jax.linear_approximation.solvers import shifted_laplacian_solver
from scimba_jax.physical_models.classical_weakform.helmholtz_weak_form import (
    HelmholtzWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Sommerfeld


def scheme_factory(n_cells, shift=0.0):
    # A single factory: the problem for shift=0, the preconditioner operator
    # -Delta - (k^2 + i shift) for shift=eps (kappa and shift may be x -> float).
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form("main", HelmholtzWeakForm(2, K**2, f, kappa_im=shift))
    for side in ("west", "east", "south", "north"):
        model.add_boundary_condition(side, Sommerfeld(K))  # d_n u - i k u = 0
    return EllipticFEscheme(model, make_variables(n_cells))


# Two levels, Jacobi omega=0.5, V(1,1), BiCGSTAB and shift 2k, as in the paper.
solver = shifted_laplacian_solver(scheme_factory, (160, 160), shift=2 * K)
scheme, report = EllipticFEscheme.solve(
    scheme_factory((160, 160)), solver=solver, return_report=True
)
# k = 100, 51 842 dofs: 35 iterations to 1e-8 (plain BiCGSTAB stalls).
# For a batch of sources, use solve_pure under jax.vmap with a shared multigrid.""",
}

# Code snippets rendered (server-side, via Pygments) on /basis-functions.html.
BASIS_SNIPPETS: dict[str, str] = {
    "lagrange": """\
from scimba_jax.linear_approximation.basis.analytic_bases import local_lagrange_basis

# Nodal basis: 1 at its own node, 0 at the other nodes of the cell, so a DOF
# is a point value. Default choice for FEM and DG.
basis = AnalyticBasis(
    nb_basis=(order + 1) ** 2,  # Q_p tensor-product
    out_dim=1,
    mesh=mesh,
    local_basis=lambda y, i, m: local_lagrange_basis(y, i, m, order=order, out_dim=1),
    basis_type="scalar",
)""",
    "taylor": """\
from scimba_jax.linear_approximation.basis.analytic_bases import local_taylor_basis

# Modal basis: powers of (x - x_center) / h, without nodes, so DG only.
# Mode 0 gives the cell average, mode 1 the gradient, and so on.
basis = AnalyticBasis(
    nb_basis=(order + 1) ** 2,
    out_dim=1,
    mesh=mesh,
    local_basis=lambda y, i, m: local_taylor_basis(y, i, m, order=order, out_dim=1),
    basis_type="scalar",
)
# The powers use repeated multiplications, since x ** p with a traced p
# gives nan under vmap (derivative of 0 ** 0).""",
    "spline": """\
from scimba_jax.linear_approximation.basis.analytic_bases import (
    local_bspline_basis,
)

# B-spline basis: degree p, continuity r across cells (r = 0
# gives Lagrange Q_p).
# A DOF is a spline coefficient, read on a sliding window of
# cells.
basis = AnalyticBasis(
    nb_basis=(order + 1) ** 2,
    out_dim=1,
    mesh=mesh,
    local_basis=lambda y, i, m: local_bspline_basis(
        y, i, m, order=order, regularity=order - 1, out_dim=1
    ),
    spline_regularity=order - 1,
    basis_type="scalar",
)""",
}

# Code snippets rendered (server-side, via Pygments) on /nonlinear-solvers.html.
NONLINEAR_SOLVERS_SNIPPETS: dict[str, str] = {
    "fixedpoint": """\
# Fixed point: A is evaluated at the previous iterate, and a
# linear problem is solved:
#   u_{k+1} = solve(-div(A(u_k) grad u) = f)

# There is no separate class in scimba_jax: Newton (below)
# uses the same
# linear solve at each step, and converges quadratically.

# Fixed point does not differentiate A(u), which helps if A is
# only known numerically.""",
    "newton": """\
from scimba_jax.linear_approximation.solvers.newton import (
    NewtonSolver,
)

# Exact linearisation: solve J(u_k) delta = -F(u_k), where the
# Jacobian J
# is computed by differentiating A(u).
solver = NewtonSolver(max_iter=20, tol=1e-10)
scheme, report = EllipticFEscheme.solve(
    scheme, solver=solver, return_report=True
)
# 6 iterations to 1e-10. A fixed point loop can need dozens of
# iterations,
# or diverge, depending on how strongly A varies with u.""",
    "newtonmg": """\
from scimba_jax.linear_approximation.solvers.multigrid import (
    newton_krylov_relinearised,
)

# The linear solve of each Newton step is preconditioned by the multigrid,
# updated at every step since the operator changes.

# Only what depends on the Jacobian is recomputed (smoother diagonal, coarse
# operator); the meshes, transfers and colouring are reused.
dofsl, n_newton, n_krylov, residual = newton_krylov_relinearised(
    scheme, dofsl_init, mg, tol=1e-10, max_iter=20, every=1
)
# 64x64 mesh, 3 levels: 9 Newton steps, 30 CG iterations, 0.4 s, against
# 46 s (33 800 CG iterations) for a multigrid that is never updated.""",
    "fas": """\
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.newton import NewtonSolver
from scimba_jax.linear_approximation.solvers.smoothers import DampedJacobiSmoother

# A linear multigrid transfers a correction (assuming A(u+e) = Au + Ae), while
# FAS transfers the solution and corrects the coarse RHS with Brandt's "tau" term.
mg = MG(
    hierarchy,
    DampedJacobiSmoother(omega=0.6, nonlinear=True),
    nu_pre=2,
    nu_post=2,
    fas=True,
    coarse_solver=NewtonSolver(max_iter=30, tol=1e-13),
)
zeros = scheme._initial_dofs()
dofsl, n_cycles, residual = mg.solve(jnp.zeros(zeros.size), tol=1e-9, relinearise=True)
# 14 FAS cycles, 1.3 s, mostly spent in the nonlinear smoother and coarsest solve.

# `relinearise=True` makes the smoother use A(u_k) at the current iterate;
# without it, the iterations diverge to nan on this problem.""",
}

# Code snippets rendered (server-side, via Pygments) on /inverse-problems.html.
INVERSE_PROBLEMS_SNIPPETS: dict[str, str] = {
    "hello": """\
import jax
from scimba_jax.linear_approximation.solvers import LinearSolve
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (
    ApproximationSpace,
)
from scimba_jax.nonlinear_approximation.approximation_spaces.dg_approximation_spaces import (
    DGEllipticApproximationSpace,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.physical_models.classical_weakform.laplacian_inverse_linear_problem import (
    LaplacianReactionWeakFormLearnableCoeff,
)


# u observed at a few points, c unknown (mesh, model and variables from the FEM page).
# c(x) = softplus(MLP(x)) is an ApproximationSpace, and softplus keeps c positive.
def positive(*args):
    return jax.nn.softplus(args[0])


coefficient = ApproximationSpace(
    {"x": 2},
    [(MLP(in_size=2, out_size=1, hidden_sizes=[16, 16], key=key), "scalar", None)],
    post_processing=positive,
)
model.add_weak_form(
    "main", LaplacianReactionWeakFormLearnableCoeff(dim=2, c=coefficient, f=f_source)
)
# The forward solve is the same linear system as on the FEM page.
scheme = EllipticFEscheme(model, variables)
space = DGEllipticApproximationSpace(
    dims={"x": 2, "dofsl": 1},
    list_assemblers=[scheme],
    model_type="x_dofsl",
    newton_kwargs={"solver": LinearSolve(tol=1e-7)},
)
# 89 DOFs, 40 observations, 20 ENG epochs: loss 5.7e-07, relative L2 error
# on c of 8.0e-02, against 0.36 for the best constant c.""",
    "projector": """\
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
    TensorizedSampler,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import Projector
from scimba_jax.physical_models.abstract_physical_model import AbstractPhysicalModel
from scimba_jax.physical_models.data_residuals import CollocDataResidual


# Data loss: compares u_h with the measurements at the observation points.
class DataFittingModel(AbstractPhysicalModel):
    def __init__(self, domain, data):
        super().__init__(main_domain=domain)
        self.data_residuals["data"] = CollocDataResidual(
            size=1, model_type="x_dofsl", data=data
        )


model = DataFittingModel(domain, data=(points, observations))
sampler = TensorizedSampler(
    [DomainSampler(domain)], bc=False, data_samplers=model.data_residuals
)
# ENG is needed here: c -> u is smoothing, so with plain gradient descent,
# the loss decreases while c stays far from the exact coefficient.
projector = Projector(model, space, sampler, optimizer="ENG", matrix_regularization=1e-6)
key, projector = projector.project(key, space, n_epochs=20, n_dl=len(points))
# `matrix_regularization` is required: the Gram matrix is rank deficient (some
# directions are not seen by the data), so Cholesky gives nan without it.""",
}


# Code snippets rendered (server-side, via Pygments) on /collocation-methods.html.
COLLOCATION_SNIPPETS: dict[str, str] = {
    "kernel": """\
from scimba_jax.linear_approximation.basis.kernel_basis import KernelBasis
from scimba_jax.linear_approximation.basis.kernel_function import GaussianKernel
from scimba_jax.linear_approximation.collocation.collocation_elliptic import (
    EllipticCollocationScheme,
)
from scimba_jax.linear_approximation.variables.collocation_variables import (
    CollocationVariables,
)

# One basis function per sampled point: the centers are the collocation
# points, where the PDE is enforced.
basis = KernelBasis(
    dim=2,
    output_dim=1,
    kernel_function=GaussianKernel(sigma=0.5),
    centers=interior_points,  # (n_points, 2), drawn by a DomainSampler
    learnable_center_bool=False,  # fixed centers: only the linear weights are computed
    basis_type="scalar",
)
variables = CollocationVariables(basis=basis, nb_variables=1)
scheme = EllipticCollocationScheme(
    pde=pde,
    variables=variables,
    collocation_points=interior_points,
    bc_collocation_points=boundary_points,
)
scheme = EllipticCollocationScheme.solve(scheme)
# 600 interior + 80 boundary points, sigma=0.5: 3.0e-06 relative L2 error
# against sin(pi x) sin(pi y) on the unit square.

# Other kernels only require changing kernel_function. Values for two points 0.5 apart:
#   GaussianKernel(sigma=0.5)            -> 0.6065
#   Matern32Kernel(sigma=0.5)            -> 0.4834
#   Matern52Kernel(sigma=0.5)            -> 0.5240
#   ExponentialKernel(sigma=0.5)         -> 0.3679  (C0 only, sharp at r=0)
#   FundamentalSolutionKernel(dim=2)     -> -0.1103 (Green's function log(r)/2pi)""",
    "random_features": """\
from scimba_jax.linear_approximation.basis.random_network_basis import (
    RandomFeaturesBasis,
)

# Same collocation scheme with a nonlinear basis: (W_j, b_j) are drawn once
# and fixed, as in extreme learning machines.
basis = RandomFeaturesBasis(
    dim=2,
    output_dim=1,
    centers=interior_points,
    scale=0.5,
    activation="tanh",
    learnable_center_bool=False,  # default: fixed centers
    learnable_features_bool=False,  # default: fixed features
)
variables = CollocationVariables(basis=basis, nb_variables=1)
scheme = EllipticCollocationScheme(
    pde=pde,
    variables=variables,
    collocation_points=interior_points,
    bc_collocation_points=boundary_points,
)
scheme = EllipticCollocationScheme.solve(scheme)
# Same problem as above: 1.4e-08 relative L2 error, more accurate than the
# kernel basis here, but the PRNG key has to be kept.""",
    "pou": """\
from scimba_jax.linear_approximation.basis.random_network_basis import (
    RandomFeaturePOUBasis,
)

# Random Feature Method (Chen, Chi, E & Yang, 2022): features localised on patches
# by a partition of unity, which gives a sparse system without a mesh.
basis = RandomFeaturePOUBasis(
    dim=2,
    output_dim=1,
    centers=patch_centers,  # (n_patches, 2)
    radii=0.6,  # shared, or (n_patches, 2) for anisotropic patches
    n_features_per_patch=8,
    activation="tanh",
)""",
}

# Code snippets rendered (server-side, via Pygments) on /pinns.html.
PINNS_SNIPPETS: dict[str, str] = {
    "hello": """\
from scimba_jax.domains.meshless_domains.domains_2d import Square2D
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (
    ApproximationSpace,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
    TensorizedSampler,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import Projector
from scimba_jax.physical_models.elliptic_pde.laplacians import LaplacianDirichletND

domain = Square2D([(-1.0, 1.0), (-1.0, 1.0)], is_main_domain=True)
sampler = TensorizedSampler([DomainSampler(domain)], bc=False)

nn = MLP(in_size=2, out_size=1, hidden_sizes=[16, 16], key=key)
# post_processing strongly enforces the BC: u_h = 0 on the boundary,
# for any network weights.
space = ApproximationSpace(
    {"x": 2},
    [(nn, "scalar", None)],
    model_type="x",
    post_processing=lambda approx, xy: approx * (1 - xy[0] ** 2) * (1 - xy[1] ** 2),
)
model = LaplacianDirichletND(domain, lambda x: source(x), bc="strong", model_type="x")

# A PINN is optimized by a Projector, like every approximation space in scimba_jax.
pinn = Projector(model, space, sampler)  # default optimizer: see below
key, pinn = pinn.project(key, space, n_epochs=200, n_colloc=1000)
# ENG, 200 epochs: loss 95.2 -> 5.5e-09.""",
    "optimizer": """\
# Values of the `optimizer=` argument of the `Projector`:
# "ENG"          Energy Natural Gradient (default), metric
# induced by the PDE energy
# "MFENG"        Matrix-free ENG, without assembling the Gram
# matrix
# "Adam"         Usual deep learning optimizer, when the ENG
# Gram matrix is too costly
# "AdamW"        Adam with decoupled weight decay (Loshchilov
# & Hutter)
#   "Muon"         Sets every singular value of the update to 1
#   "L-BFGS"       Quasi-Newton, second order without a Hessian
# "SS-BFGS"      Self-scaled BFGS variant, tuned for PINN
# losses
#   "SS-Broyden"   Same family, with Broyden's update
#   "ANaGRAM"      Natural gradient method for large networks
#   "RATATAM"      Levenberg-Marquardt-type PINN optimizer

# Changing the optimizer does not change the model, the space
# or the sampler.
pinn = Projector(model, space, sampler, optimizer="Adam")
key, pinn = pinn.project(
    key, space, n_epochs=1000, n_colloc=1000
)
# a dict, one entry per residual plus "total"
print(pinn.best_loss["total"])
# Adam, 1000 epochs: loss 95.2 -> 0.32, against 5.5e-09 for
# ENG in 200 epochs.
# The best optimizer depends on the problem.""",
}

# Code snippets rendered (server-side, via Pygments) on /neural-operators.html.
NEURAL_OPERATOR_SNIPPETS: dict[str, str] = {
    "data": """\
from scimba_jax.neural_operator.physic_no.abstract_deeponet import AbstractDeepONet
from scimba_jax.nonlinear_approximation.approximation_spaces.physic_no_approximation_spaces import (
    PhysicNOApproximationSpace,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.physic_no_projectors import (
    PhysicNOProjector,
)
from scimba_jax.physical_models.ode.anti_derivative import AntiDerivative1DWithData


# A DeepONet learns the map f -> F, and each training example is a physical model.
# pre_encoder gives the f of a model to the branch network.
class DeepONetAntiDerivative(AbstractDeepONet):
    def pre_encoder_size(self):
        return self.grid_size

    def pre_encoder(self, physical_model):
        return physical_model.data_residuals["interior"].data_vals[0][..., 0]


no = DeepONetAntiDerivative(grid_size=20)
space = PhysicNOApproximationSpace(dims={"x": 1}, list_models=[no], model_type="x")
# Training on data: each pde has its own (f, F) pair, and only_data=True
# turns off the physics terms.
projector = PhysicNOProjector(pdes, space, sampler, only_data=True, weights=custom_weights)
key, projector = projector.project(key, space, n_epochs=20, batch_size=4, n_dl=20)
# 4 antiderivative instances, grid of 20, 20 epochs: loss 0.18 -> 0.048.""",
    "physics": """\
from scimba_jax.physical_models.ode.anti_derivative import AntiDerivative1D

# Same architecture: pre_encoder now reads f as a function, and the physical
# model contains the ODE residual u' - f (no data on F).
pdes = [AntiDerivative1D(main_domain=domain_x, f_rhs=f_i) for f_i in sampled_fs]
projector = PhysicNOProjector(pdes, space, sampler)  # only_data defaults to False
key, projector = projector.project(
    key, space, n_epochs=20, batch_size=4, n_colloc=50, n_bc_colloc=1
)
# Same 4 instances, 20 epochs, with collocation: loss 0.70 -> 0.50. The loss
# decreases more slowly than with data, but no solution F is needed.""",
    "batching": """\
from scimba_jax.physical_models.model_sampler import (
    ModelSampler,
)

# N simulations = N physical models of one class, each with
# its own f.
pdes = [
    AntiDerivative1D(main_domain=domain_x, f_rhs=f_i)
    for f_i in sampled_fs
]

# Stacked once (create_batch): each array leaf gets a leading
# axis of length N,
# and the domain and residual definitions are stored once.
sampler = ModelSampler(pdes)
# A mini-batch is a slice of the stack (one pytree with 4
# models). A new stack
# would give a new treedef, and thus a compilation at each step.
key, mini_batch, idx = sampler.sample(key, batch_size=4)

# At each step, the collocation points are shared and the
# residual is vmapped over f:
# vmap(residual, in_axes=(None, None, 0))(space, points,
# mini_batch)

# PhysicNOProjector does all of this from the list of models.
projector = PhysicNOProjector(pdes, space, sampler_x)
key, projector = projector.project(
    key, space, n_epochs=20, batch_size=4, n_colloc=50
)""",
    "graph": """\
from scimba_jax.neural_operator.data_for_no.mesh_data import (
    MeshData,
)
from scimba_jax.neural_operator.layers.graph_based import (
    GraphNetwork,
    GraphOperator,
)

# The geometry (mesh edges, balls B(x_i, r)) is computed once
# and stored.
# Cell centres are the nodes, and cell measures the quadrature
# weights.
graph = MeshData(2, mesh, ball_radii=(0.13,))

# "gnn": average over the mesh edges.
# "gno": Riemann sum over the ball, weighted by the cell
# measures.
gnn = GraphNetwork(
    2, 1, 1, 16, 4, "gnn", 0.13, "kernel", "mlp", key=key
)
gno = GraphNetwork(
    2, 1, 1, 16, 4, "gno", 0.13, "kernel", "mlp", key=key
)

# same (u, mu) call as the other discrete operators
operator = GraphOperator(gno, graph)
projector = NOProjector(operator, (u0_train, uT_train))
_, projector = projector.project(
    key, operator, 1000, batch_size=16
)

# Evaluation with the same weights on the nested mesh (4x
# finer),
# with its own balls and measures.
finer = MeshData(2, refined_mesh, ball_radii=(0.13,))
uT_fine = GraphOperator(projector.operator.network, finer)(
    u0_fine
)
# gnn kernel: 1.47e-1 on the training mesh, 4.78e-1 on the
# finer one.
# gno kernel: 2.00e-1                     -> 1.49e-1; r = 0.2:
# 8.3e-2 -> 4.7e-2.""",
}

# Code snippets rendered (server-side, via Pygments) on /nonlinear-approx.html.
NONLINEAR_APPROX_SNIPPETS: dict[str, str] = {
    "mlp": """\
import jax
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.networks.resnet_mlp import ResNet

key = jax.random.key(0)

# Standard MLP: 2D input -> 1D output, two hidden layers of width 64, tanh
net = MLP(in_size=2, out_size=1, hidden_sizes=[64, 64], activation="tanh", key=key)

# MLP without bias on the last layer
net_no_bias = MLP(
    in_size=2, out_size=1, hidden_sizes=[64, 64], activation="tanh", final_bias=False, key=key
)

# ResNet: input/output projections + 3 residual MLP blocks of width 64
net_res = ResNet(
    in_size=2,
    out_size=1,
    block_class=MLP,
    block_kwargs={"in_size": 64, "out_size": 64, "hidden_sizes": [64], "activation": "tanh"},
    n_blocks=3,
    key=key,
)

print(net.ndof())  # total number of learnable parameters""",
    "icnn": """\
import jax
from scimba_jax.nonlinear_approximation.networks.icnn import ICNN
from scimba_jax.nonlinear_approximation.networks.scalar_param import ScalarParam

key = jax.random.key(0)

# ICNN: output convex in x (Amos et al., 2017), with a convex and
# non-decreasing activation (softplus, relu, ...)
icnn = ICNN(in_size=2, out_size=1, hidden_sizes=[32, 32], activation="softplus", key=key)

# ScalarParam: a single trainable scalar, for unknown PDE coefficients
nu = ScalarParam(init=1.0)  # e.g. unknown viscosity in an inverse problem
print(nu.ndof())  # 1""",
    "embeddings": """\
import jax
import jax.numpy as jnp
from scimba_jax.nonlinear_approximation.networks.embeddings import (
    FourierEmbedding,
    PeriodicEmbedding,
    NeumannEmbeddingOnSquare,
    ComposedEmbedding,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP

key = jax.random.key(0)

# Fourier features: learnable Gaussian frequencies -> sin/cos pairs
# (2,) input -> (2 + 2*32,) = (66,) output, then passed to MLP
fourier = FourierEmbedding(key=key, in_size=2, n_features=32, std=1.0)
net = MLP(
    in_size=2,
    out_size=1,
    hidden_sizes=[64, 64],
    activation="tanh",
    embedding="fourier",
    n_features=32,
    std=1.0,
    key=key,
)

# Periodic embedding: fixed harmonics k=1..3, exact periodicity
periodic = PeriodicEmbedding(
    key=key,
    in_size=2,
    periods=jnp.array([1.0, 1.0]),
    axes=(0, 1),
    n_periodic_features=3,
)

# Neumann boundary embedding: maps x through 3x^2-2x^3, whose derivative
# vanishes at the boundary (strong zero-flux BC)
neumann = NeumannEmbeddingOnSquare(
    key=key,
    in_size=2,
    domain_bounds=((0.0, 1.0), (0.0, 1.0)),
)

# Chain embeddings: apply Neumann map then lift with Fourier features
composed = ComposedEmbedding(neumann, fourier)""",
    "approx_space": """\
import jax
import jax.numpy as jnp
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (
    ApproximationSpace,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamScalarFunction,
)

key = jax.random.key(0)
dims = {"x": 2}

net_u = MLP(in_size=2, out_size=1, hidden_sizes=[64, 64], key=key)
net_q = MLP(in_size=2, out_size=2, hidden_sizes=[64, 64], key=key)


# Pre-processing: polar coordinate change
# The network receives (r, theta) instead of (x, y).
def polar_pre(x):
    r = jnp.linalg.norm(x, axis=-1, keepdims=True)
    theta = jnp.arctan2(x[..., 1:2], x[..., 0:1])
    return (jnp.concatenate([r, theta], axis=-1),)


space = ApproximationSpace(
    dims=dims,
    list_models=[
        (net_u, "scalar", None),  # -> ParamScalarFunction
        (net_q, "vec", 2),  # -> ParamVecFunction (size 2)
    ],
    model_type="x",
    pre_processing=polar_pre,
)
u_raw, q = space.create_variables()

# Post-processing: strong Dirichlet BC with ParamFunction algebra
# phi(x) = 1 - |x|^2 vanishes on the unit circle => u = phi * net satisfies u=0
phi = ParamScalarFunction(
    dims,
    fn=lambda model, x: 1.0 - jnp.sum(x**2, keepdims=True),
    f_type="x",
)
u = phi * u_raw  # u = 0 on |x| = 1 for *any* network weights


# Alternatively: post_processing function of the space (output transform only)
def enforce_positivity(out):
    return jnp.abs(out)


space2 = ApproximationSpace(
    dims=dims,
    list_models=[(net_u, "scalar", None)],
    model_type="x",
    post_processing=enforce_positivity,
)
(u_pos,) = space2.create_variables()

# All returned objects support the full ParamFunction algebra:
grad_u = u.gradient_x()  # ParamFieldFunction
lap_u = u.laplacian_x()  # ParamScalarFunction
div_q = q.divergence_x()  # ParamScalarFunction""",
}

_PYGMENTS_FORMATTER = HtmlFormatter(nowrap=True)


def _without_blank_lines(code: str) -> str:
    """The snippet without its empty lines, to keep the code blocks compact."""
    return "\n".join(line for line in code.splitlines() if line.strip()) + "\n"


def highlighted_snippets(snippets: dict[str, str]) -> dict[str, Markup]:
    """Pygments-highlight a dict of Python source snippets for template use."""
    return {
        key: Markup(
            highlight(_without_blank_lines(code), PythonLexer(), _PYGMENTS_FORMATTER)
        )
        for key, code in snippets.items()
    }


FEATURED_GALLERY = [card for card in GALLERY_CARDS if card.featured]


def render_pages(env: Environment, out_dir: Path) -> None:
    context_common = {
        "year": date.today().year,
        "home_page": HOME_PAGE,
        "docs_root": DOCS_ROOT,
    }
    page_context: dict[str, dict] = {
        "domains-and-meshes.html": {
            "code": highlighted_snippets(DOMAINS_AND_MESHES_SNIPPETS)
        },
        "samplers.html": {"code": highlighted_snippets(SAMPLERS_SNIPPETS)},
        "physical-models.html": {
            "code": highlighted_snippets(PHYSICAL_MODELS_SNIPPETS)
        },
        "fem-solver.html": {"code": highlighted_snippets(FEM_SNIPPETS)},
        "dg-solver.html": {"code": highlighted_snippets(DG_SNIPPETS)},
        "finite-volumes.html": {"code": highlighted_snippets(FINITE_VOLUME_SNIPPETS)},
        "multigrid.html": {"code": highlighted_snippets(MULTIGRID_SNIPPETS)},
        "basis-functions.html": {"code": highlighted_snippets(BASIS_SNIPPETS)},
        "nonlinear-solvers.html": {
            "code": highlighted_snippets(NONLINEAR_SOLVERS_SNIPPETS)
        },
        "inverse-problems.html": {
            "code": highlighted_snippets(INVERSE_PROBLEMS_SNIPPETS)
        },
        "collocation-methods.html": {
            "code": highlighted_snippets(COLLOCATION_SNIPPETS)
        },
        "pinns.html": {"code": highlighted_snippets(PINNS_SNIPPETS)},
        "neural-operators.html": {
            "code": highlighted_snippets(NEURAL_OPERATOR_SNIPPETS)
        },
        "nonlinear-approx.html": {"code": highlighted_snippets(NONLINEAR_APPROX_SNIPPETS)},
    }
    for page in PAGES:
        template = env.get_template(page)
        html = template.render(
            active=ACTIVE_TAB[page],
            gallery_groups=gallery_groups(),
            featured_gallery=FEATURED_GALLERY,
            **context_common,
            **page_context.get(page, {}),
        )
        out_file = out_dir / (HOME_PAGE if page == "index.html" else page)
        out_file.write_text(html, encoding="utf-8")
        print(f"  wrote {out_file}")


def copy_static_assets(out_dir: Path) -> None:
    static_out = out_dir / "static"
    shutil.copytree(STATIC_SRC_DIR, static_out, dirs_exist_ok=True)

    print(f"  copied static assets to {static_out}")


def build(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    env = Environment(
        loader=FileSystemLoader(str(TEMPLATES_DIR)),
        autoescape=select_autoescape(["html"]),
    )
    print(f"Building Scimba showcase website into {out_dir} ...")
    render_pages(env, out_dir)
    copy_static_assets(out_dir)
    print("Done.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "public",
        help="Output directory (becomes the site root). Default: ./public",
    )
    args = parser.parse_args()
    build(args.out.resolve())


if __name__ == "__main__":
    main()

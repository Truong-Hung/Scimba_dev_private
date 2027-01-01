# Elasticity, CG-FEM

The Timoshenko-Goodier cantilever: a 2D elasticity case whose exact solution is a polynomial, so convergence is measured against a closed form.

| file | problem | element |
|---|---|---|
| `solve_2d_linear_elasticity_cantilever.py` | cantilever under end shear, plane stress | Lagrange $\mathbb Q_1$, $\mathbb Q_2$ |
| `solve_2d_hyperelasticity_neo_hookean.py` | FEniCS solid tutorial "2D Hyper-elasticity": neo-Hookean block under its top load and weight, load steps by continuation (adaptive), Newton-Krylov + multigrid, deformed mesh by `moved_mesh` | Lagrange $\mathbb Q_2$ |
| `solve_2d_tire_contact.py` | toy tires (smooth, grooved) pressed on a rigid floor, Saint-Venant Kirchhoff, frictionless contact (penalty or Nitsche), continuation, Newton-Krylov + multigrid, plots of the mesh and the solution | Lagrange $\mathbb Q_2$ |
| `solve_3d_homogenisation_octet_truss.py` | periodic homogenisation of an octet-truss cell (EasyFEA `Homog5`), 6x6 Mandel stiffness | Lagrange $\mathbb Q_1$ on hexahedra |
| `solve_3d_hyperelasticity_liver.py` | a liver from its surface mesh (OBJ): Gmsh tetrahedra split into hexahedra, compressible neo-Hookean, held on a disc of its lower face, pushed by a Gaussian surface force; load steps, Newton-Krylov + multigrid (P1 on the tetrahedra, $\mathbb Q_1$, $\mathbb Q_2$) | Lagrange $\mathbb Q_2$ ($\mathbb Q_1$ option) on hexahedra |

## Problem

On $\Omega=(0,L)\times(-\tfrac D2,\tfrac D2)$, $L=8$, $D=1$:

$$
\left\{
\begin{aligned}
-\nabla\cdot\sigma(\mathbf u)&=\mathbf 0 &&\text{in }\Omega,\\
\mathbf u&=\mathbf u_{\text{exact}} &&\text{on the west end } x=0,\\
\sigma(\mathbf u)\,\mathbf n&=\sigma(\mathbf u_{\text{exact}})\,\mathbf n &&\text{on the east end } x=L\ \text{(parabolic shear, resultant } P=1),\\
\sigma(\mathbf u)\,\mathbf n&=\mathbf 0 &&\text{on the long faces } y=\pm\tfrac D2 .
\end{aligned}
\right.
$$

Plane stress, $E=10^3$, $\nu=0.3$:

$$
\sigma(\mathbf u)=2\mu\,\varepsilon(\mathbf u)+\lambda^{*}\operatorname{tr}\varepsilon(\mathbf u)\,I,
\qquad
\varepsilon(\mathbf u)=\tfrac12\big(\nabla\mathbf u+\nabla\mathbf u^{T}\big),
\qquad
\mu=\frac{E}{2(1+\nu)},\quad \lambda^{*}=\frac{E\nu}{1-\nu^2}.
$$

The west datum is a `Dirichlet`, the three traction conditions are `Neumann`.

The exact displacement ($I=D^3/12$) is cubic in $x$ and in $y$:

$$
u_x=-\frac{P\,y}{6EI}\Big[(6L-3x)\,x+(2+\nu)\big(y^{2}-\tfrac{D^{2}}{4}\big)\Big],
\qquad
u_y=\frac{P}{6EI}\Big[3\nu\,y^{2}(L-x)+(4+5\nu)\frac{D^{2}x}{4}+(3L-x)\,x^{2}\Big].
$$

## Method

**Weak form** (`LinearElasticityWeakForm`). Find $\mathbf u_h\in V_h$, equal to the exact trace on the west side, such that

$$
a(\mathbf u_h,\mathbf v)=l(\mathbf v)\qquad\forall\mathbf v\in V_h^0,
$$

with

$$
a(\mathbf u,\mathbf v)=\int_\Omega\sigma(\mathbf u):\varepsilon(\mathbf v)\,dx,\qquad l(\mathbf v)=\int_{\Gamma_{\text{east}}}\mathbf t\cdot\mathbf v\,ds .
$$


* One equation per component: testing with $\varphi\,\mathbf e_k$ gives $\big(\sigma(\mathbf u_h)\nabla\varphi\big)_k$, since $\sigma$ is symmetric.
* Space: $\mathbb Q_k$ Lagrange, one scalar component per direction (the Stokes velocity space), on $8n_y\times n_y$ square cells, $n_y=1,2,4$.
* The reference stress is $\sigma(\mathbf u_{\text{exact}})$ by autodiff, never written by hand; the script checks $\nabla\cdot\sigma=0$ and the free faces before solving.
* Linear and SPD: one Newton step with the assembled Jacobian, cross-checked by matrix-free CG. CG applies because Dirichlet is imposed by lifting, which keeps the operator symmetric.

## Results

Expected $L^2$ rates are 2 ($\mathbb Q_1$) and 3 ($\mathbb Q_2$); the script prints the table, no figures are recorded in the file. On the $32\times4$ $\mathbb Q_2$ run, the stress error sits on the mesh lines ($|\delta\sigma_{xy}|\approx0.08$ on edges, $0.03$ mid-cell), as expected for the gradient of a $C^0$ field.

## Hyperelasticity (`solve_2d_hyperelasticity_neo_hookean.py`)

The case of the FEniCS solid tutorial (2DNonlinearElasticity): $\Omega=(0,5)^2$, clamped at $y=0$, the tutorial's total potential

$$
\Pi(\mathbf u)=\int_\Omega W(F)-\rho_0 J\,\mathbf b\cdot\mathbf u\,dx+\int_{y=5}|\operatorname{cof}(F)N|\,\mathbf g\cdot\mathbf u\,ds,
\qquad W(F)=\tfrac\mu2\big(|F|^2-2-2\ln J\big),
$$

$F=I+\nabla\mathbf u$, $J=\det F$, $\mu=E/2=10$ MPa ($\lambda=\nu=0$), $\rho_0=200$, $\mathbf b=(0,-10)$, $\mathbf g=(0,t)$. The weak form is the first variation of $\Pi$ (`EnergyWeakForm`, `EnergyBoundaryWeakForm`; $J$ and $\operatorname{cof}F$ in the loads are differentiated too, as FEniCS's `derivative` does).

* Space: $\mathbb Q_2$ on a $32\times32$ grid (8 450 DOFs).
* Solver (user API): `EllipticFEscheme.solve_pure`, `NewtonKrylov` (FGMRES) preconditioned by a geometric multigrid set up on every Newton Jacobian (`per_solve`, `rebuild_preconditioner=True`, Galerkin coarse levels, Chebyshev smoother); the tutorial's linear model by `LinearKrylov` (CG, multigrid set up once).
* Load path: 100 warm-started steps $t\in[0,3.5\cdot10^5]$; the load is a leaf of the model (`ParametricField`), so the steps compile nothing.
* Output: largest DOF value at $t=10^5$, $u_y(2.5,5)$ against $t$ (mm) for both models, the deformed block (a moved mesh, `moved_mesh`) coloured by the Cauchy von Mises stress, and the check $|\Omega_t|=\int_\Omega J\,dx$.

Measured (32x32, laptop CPU): 3 Newton iterations and 19 FGMRES at $t=10^5$ from rest, then 2 Newton per load step; 100 steps (both models) in 6.4 s; top centre $-87.3$ mm (neo-Hooke) and $-88.8$ mm (linear) at $t=3.5\cdot10^5$; $|\Omega_t|$ and $\int J$ agree to $4\cdot10^{-15}$. The tutorial prints $0.0923$ on its own (unpublished) mesh, the largest entry of its DOF vector; on the $5\times5$ block the vertical displacement at $t=10^5$ is $-0.027$ (1D estimate $tL/E=0.025$), so that figure is not reproducible here.

The same case on four discretisations (Q2 structured, Q2 unstructured, Q2 on conforming patches, $C^1$ quadratic splines) is the benchmark `benchmarks/benchmarks_jax/hyperelasticity` (deformed mesh by `moved_mesh` in all four). Measured at 64 cells per direction, 10 load steps: the three Q2 discretisations give the same discrete solution ($u_y(2.5,5)=-87.303$ mm, 3 Newton / 19 FGMRES at $t=10^5$, 30 Newton / 183 FGMRES over the steps); the splines reach $-87.291$ mm with 8 712 DOFs against 33 282, at more Newton iterations (98 over the steps). Every row compiles its solve once.

## Liver (`solve_3d_hyperelasticity_liver.py`)

The input is a closed triangulated surface, `liver/liver.obj` (MeshLab OBJ, 9 202 vertices, 18 400 triangles, millimetres; not in the repository). `gmsh_hex_from_surface` checks that it is closed, reparametrises it (`classifySurfaces`, `createGeometry`) so that Gmsh remeshes it at the volume size, fills it with tetrahedra and splits each tetrahedron into four hexahedra (`split_simplices`; Gmsh's own `refine` moves the new nodes and folded 45 of 7 492 cells here). With `--geometry 2` (default) Gmsh first makes the tetrahedra quadratic (edge nodes on the surface, its high-order optimisation keeping them valid) and the split follows their maps (`curve_split`): hexahedra of degree 2 with curved boundary faces.

Find $\mathbf u$, $\mathbf u=0$ on $\Gamma_D$, stationary for

$$
\Pi(\mathbf u)=\int_\Omega W(F)-s\,\rho\mathbf g\cdot\mathbf u\,dx-\int_{\Gamma_N}s\,\mathbf t\cdot\mathbf u\,ds,
\qquad W(F)=\tfrac\mu2\big(|F|^2-3-2\ln J\big)+\tfrac\lambda2(\ln J)^2,
$$

$$
\mathbf t(\mathbf x)=F_{\text{total}}\,\mathbf d\,\frac{g(\mathbf x)}{\int_{\Gamma_N}g},\qquad g(\mathbf x)=e^{-|\mathbf x-\mathbf x_0|^2/(2\sigma^2)},
$$

$s\in[0,1]$ the load factor, the loads dead (reference configuration). $\Gamma_N$: the boundary faces within $4\sigma$ of $\mathbf x_0$; $\Gamma_D$: those within $r$ of $\mathbf x_D$ (both by `label_boundary`). $\int_{\Gamma_N}g$ is read off the scheme's load vector (minus the residual at rest, summed over the DOFs, is the resultant), and the resultant of the applied traction is checked the same way.

**Placeholders** (block "Inputs" at the top of the script, or the options): $F_{\text{total}}=0.15$ N (`--force`), $\sigma=15$ mm (`--sigma`), $\mathbf x_0$ the highest surface point along `--up` (default $z$; `--centre`), $\mathbf d$ the inward normal there (`--direction`), $\mathbf x_D$ the centre of the lower face: the area-weighted centroid of the input triangles facing down ($\mathbf n\cdot\mathbf{up}<-\cos45^\circ$), brought back on them (`--fix-centre`), $r=30$ mm (`--fix-radius`), gravity off (`--gravity`: $\rho=1060$ kg/m$^3$). Material: $E=5$ kPa, $\nu=0.45$ (`--young` in MPa, `--poisson`).

* Space: $\mathbb Q_2$ (`--order 1`: $\mathbb Q_1$) on the hexahedra, `--mesh-size` the tetrahedra's edge (20 mm).
* Solver: `natural_continuation` in $s$, the whole load in one step (a refused step is halved; the load a leaf of the model, one compiled solve), `NewtonKrylov` (FGMRES, Eisenstat-Walker forcing) preconditioned by a multigrid set up on every Newton Jacobian (`per_solve`): P1 on the tetrahedra under $\mathbb Q_1$ under $\mathbb Q_2$ on the same cells, the coarse operators Galerkin products computed inside the solve (`simplex_galerkin_hierarchy`), a dense LU on P1, V(3,3) Chebyshev.
* Output (`--out`): `liver.vtu` (displacement, $|\mathbf u|$, the regions; rotate it in ParaView), `liver.npz`, `liver_views.png` (six views: at rest with the regions, deformed coloured by $|\mathbf u|$ over the rest shape as a grey wireframe; `--overlay` adds the input surface) and, with plotly installed (optional, `--no-plotly` to skip), `liver.html`: interactive, default view the deformed surface over the translucent rest shape, buttons for x2 and x5, arrows, the rest coloured by $|\mathbf u|$, the set-up, and the input surface as an overlay, $|\mathbf u|$ on hover.

Measured (laptop CPU, defaults): 1 873 tetrahedra, 7 492 hexahedra of degree 2, 200 499 DOFs; levels 1 740 / 28 701 / 200 499 DOFs; scaled Jacobian min 0.05 to 0.07 (Gmsh's high-order optimisation is not bit-reproducible from run to run), no folded cell; resultant 0.15 N to $2\cdot10^{-16}$. One load step, 10 Newton iterations, 64 FGMRES, 12.4 s; the whole script 25 to 30 s (mesh 3.4 to 4.0 s, set-up 9.4 to 10.4 s, plots included), 3.2 GB. Largest displacement 22.3 mm, 20.9 mm at the load centre.

**Shape.** Distances between the input surface and the mesh boundary (sampled on the curved faces), volume against the surface's:

| tetrahedra | geometry | OBJ to mesh, mean / 99 % / max | mesh to OBJ, mean / max | volume |
|---|---|---|---|---|
| 20 mm | straight | 0.89 / 6.8 / 11.6 mm | 0.59 / 7.3 mm | -2.67 % |
| 20 mm | curved (default) | 0.35 / 6.0 / 12.1 mm | 0.13 / 7.1 mm | -0.72 % |
| 12 mm | straight | 0.35 / 2.5 / 6.9 mm | 0.26 / 5.5 mm | -1.00 % |
| 12 mm | curved | 0.10 / 1.1 / 6.7 mm | 0.04 / 5.2 mm | -0.10 % |
| 8 mm | straight | 0.19 / 1.3 / 2.6 mm | 0.13 / 2.4 mm | -0.47 % |

The straight faces gave the faceted ("pointy") look; the curved ones at 20 mm are as close on average as straight cells at 12 mm (three times the cells). The maxima sit on thin edges and tips narrower than the cells, which a 20 mm mesh cuts. Moving the boundary nodes one by one onto the surface was tried and dropped: it folded 38 (straight) and 263 (curved) cells.

**Cost** (before, after; same mesh, load and support, the same solution: max $|\mathbf u|$ 20.97 mm, 20.31 mm at the load centre, 0.05 N): 4 load steps of 4 Newton iterations, 406 FGMRES, 28.0 s for the solve, 39.2 s in all; one step, Eisenstat-Walker forcing, 11 Newton, 54 FGMRES, 10.5 s, 23.6 s in all. Kept linearisations (`chord_steps=3`) took 53 s, a constant forcing 0.9 did not converge, rebuilding the multigrid once per step instead of per Newton step changed nothing. Per Newton step: $\mathbb Q_2$ blocks 0.44 s, multigrid set-up 0.62 s, one cycle 0.05 s. A vertex-star Schwarz smoother on $\mathbb Q_2$ would need 9.2 GB of patch inverses (306 DOFs per star on average, 2 085 at most): not tried.

**Element** (current defaults, 0.05 N): $\mathbb Q_2$ 6.80 mm (6.38 at the load centre), 25 s; $\mathbb Q_1$ 4.92 mm (4.61), 21 s. Earlier, at 0.1 N, the support at the lowest point and straight cells, against the size of the tetrahedra:

| | 30 mm | 20 mm | 12 mm |
|---|---|---|---|
| $\mathbb Q_1$ (DOFs) | 34.6 mm (14 457) | 36.4 mm (28 701) | 47.3 mm (87 549) |
| $\mathbb Q_2$ (DOFs) | 49.6 mm (99 363) | 50.9 mm (200 499) | |

$\mathbb Q_1$ at 20 mm is 28 % too stiff (locking, below), $\mathbb Q_2$ changes by 2.5 % from 30 to 20 mm.

**Near-incompressibility.** Liver tissue is close to incompressible ($\nu\approx0.45$ to $0.49$). Pure-displacement $\mathbb Q_1$ locks as $\nu\to\tfrac12$ ($\lambda/\mu=9$ at 0.45, 49 at 0.49): too stiff a response (28 % at 0.45 here, above), and a worse conditioned system. Linear tetrahedra (P1, scimba has none) lock more than $\mathbb Q_1$. $\mathbb Q_2$ (the default) delays it; the robust treatments are a mixed displacement-pressure formulation ($\mathbb Q_2/\mathbb Q_1$, Taylor-Hood, as `StokesWeakForm` and `EllipticSaddleScheme` do for Stokes) or $\bar F$ / selective reduced integration of the volumetric term. scimba has the saddle-point machinery but no mixed hyperelastic weak form yet.

## See also

* `../stokes/`: the same vector Lagrange space, as the velocity.
* `../divdiv_curlcurl/`: vector fields where the element must conform to $H(\mathrm{div})$ or $H(\mathrm{curl})$.

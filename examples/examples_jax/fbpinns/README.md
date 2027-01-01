# Finite-basis PINNs (FBPINNs)

The domain is covered by overlapping subdomains, each with its own small network, blended by a partition of unity. Each case trains a classical PINN first and then an FBPINN on the same Poisson problem, so that the two can be compared.

| file | domain | subdomains | windows |
|---|---|---|---|
| `laplacian_1d_fbpinn.py` | $(0,1)$ | 4 intervals | `make_cartesian_window_function` |
| `laplacian_2d_fbpinn.py` | $(-1,1)^2$ | $3\times3$ grid | `make_cartesian_window_function` |
| `laplacian_2d_fbpinn_disk.py` | unit disk | 5: O-grid (square + 4 petals) | `make_mesh_window_function` |
| `laplacian_2d_fuse_pinn.py` | $(0,1)^2$ | 25: vertices of a $4\times4$ triangulation | `make_unit_square_overlap_windows` |
| `laplacian_3d_fbpinn_ball.py` | unit ball | 7: cube + 6 caps | `make_ball_window_function` |
| `laplacian_2d_fbpinn_disk_decompositions.py` | unit disk | 4 quadrants; 2 (centre + ring); 5 (centre + 4 quadrant rings) | `make_cartesian_window_function`, `make_ring_window_function` |
| `anisotropic_diffusion_2d_fbpinn_disk.py` | unit disk | same three decompositions | same |
| `anisotropic_diffusion_2d_fbpinn_disk_overlap.py` | unit disk | 2 (centre + ring), overlap swept | `make_ring_window_function` |
| `gmsh_subdomains_exploration.py` | square, L-shape, disk, flower, annulus | GMSH macro-meshes | `make_mesh_window_function`, no training |

## Common setting

**Problem.** $-\Delta u=f$ in $\Omega$, $u=0$ on $\partial\Omega$, $f$ manufactured from an exact solution. The Dirichlet condition is strong: $u=\varphi\,\tilde u$ with $\varphi=0$ on $\partial\Omega$.

**FBPINN ansatz** (`FiniteBasisApproximationSpace`). With $N_j$ the network of subdomain $j$,

$$
\tilde u(\mathbf x)=\sum_{j=1}^{J}w_j(\mathbf x)\,N_j(\mathbf x),
\qquad
w_j=\frac{b_j}{\sum_kb_k},
\qquad
b_j(\mathbf x)=\prod_{a}\big(1+\cos(\pi(t_a-c_a)/\ell)\big)^2\,\mathbf 1_{|t_a-c_a|<\ell}.
$$

$b_j$ is a raised-cosine bump in local coordinates $t$ of subdomain $j$: the grid coordinates on a box, or the reference coordinates of the macro-cell (its mapping linearised at the cell centre) otherwise. With `overlap=1.5`, the half-width $\ell$ is $1.5$ times the cell's half-width, so neighbouring bumps overlap and the normalised windows $w_j$ sum to 1.

**Training.** ENG with Armijo line search, 1000 to 2000 collocation points. On a Cartesian grid, `block_diagonal_preconditioning=True` keeps only the diagonal blocks of the Gram matrix, one per subdomain. The disk and ball cases use the full Gram matrix.

---

## 1. 1D Poisson

`laplacian_1d_fbpinn.py`

**Problem.** $-u''=\pi^2\sin(\pi x)$ on $(0,1)$, $u=\sin(\pi x)$, $\varphi=x(1-x)$.

**Method.** PINN: MLP $[32,32]$. FBPINN: 4 subdomains, one MLP $[16,16]$ each, block-diagonal preconditioning. 50 epochs each.

**Results.** None recorded; the FBPINN solution, its error and its Gram matrix are plotted.

---

## 2. 2D Poisson on the square

`laplacian_2d_fbpinn.py`

**Problem.** $(-1,1)^2$, $u=\sin(\pi x_1)\sin(\pi x_2)$, $\varphi=(1-x_1^2)(1-x_2^2)$.

**Method.** PINN: MLP $[32,32]$. FBPINN: 3 subdomains per axis, tensorised into 9, one MLP $[16,16]$ each, block-diagonal preconditioning. 50 epochs each.

**Results.** None recorded; the windows and their sum, both solutions with their errors, and the FBPINN Gram matrix are plotted.

---

## 3. 2D Poisson on the disk

`laplacian_2d_fbpinn_disk.py`

**Problem.** Unit disk, $u=\sin(\pi(x_1^2+x_2^2))$, $\varphi=1-x_1^2-x_2^2$.

**Method.** The subdomains are the 5 cells of the O-grid macro-mesh of the disk (`macro_mesh_ogrid_disk`, central square of half-side 0.5 and four curved petals). PINN: MLP $[32,32]$, 150 epochs. FBPINN: one MLP $[16,16]$ per cell, 300 epochs.

**Results.** None recorded; the windows, both solutions with their errors, and the Gram matrix are plotted.

---

## 4. 3D Poisson on the ball

`laplacian_3d_fbpinn_ball.py`

**Problem.** Unit ball, $u=\sin(\pi|\mathbf x|^2)$, $\varphi=1-|\mathbf x|^2$.

**Method.** 7 subdomains, the 3D analogue of the O-grid: a central cube of half-side 0.5 and six caps, each joining a cube face radially to the sphere. No macro-mesh is built: `make_ball_window_function` writes each cell mapping directly, since a window only needs its value and Jacobian at the reference centre. PINN: MLP $[24]\times3$, 150 epochs. FBPINN: one MLP $[16]\times3$ per cell, 300 epochs; 2000 points.

**Results.** None recorded; the windows, the exact solution and both errors are plotted on the slices $x=0$, $y=0$, $z=0$, with the losses and the Gram matrix.

---

## 5. Subdomains from GMSH macro-meshes

`gmsh_subdomains_exploration.py`

**Problem.** Build FBPINN subdomains on domains that are not boxes: no training.

**Method.**

* Each domain is meshed by GMSH into a few quadrilateral macro-cells, from its own boundary curves: straight segments for polygons, exact circles (`ExactCircle`) for circular boundaries, splines otherwise. The disk also gets the O-grid, with an exact cell count $5n^2$.
* For each shape, three mesh sizes give an increasing number of subdomains; `mesh_covers_domain` compares the mesh area with the domain area.
* Windows are built by `make_mesh_window_function` and their sum is checked against 1 on the true domain (masked with `domain.is_outside`, not with the mesh).

**Results.** The partitions and windows are saved as images in `gmsh_subdomains_exploration_output/`.

⚠ Where a coarse mesh does not reach the true boundary, every window can vanish at once and the normalisation is undefined. On the annulus, a spline boundary left a 4.5% area gap and 42 undefined points out of 8856; exact circles bring it to 0.32% and 0 points. The flower has no exact primitive: its coarsest mesh is clean, its finer ones keep a few dozen undefined points out of about 9200.

---

## 6. 2D Poisson with a FEM-NN (Fuse-PINN)

`laplacian_2d_fuse_pinn.py`

**Problem.** $(0,1)^2$, $u=\sin(k\pi x_1)\sin(k\pi x_2)$ with the tunable frequency `FREQ` (default $k=1$), $\varphi=x_1(1-x_1)x_2(1-x_2)$.

**Method.** The FEM-NN / Fuse-PINN formulation of arXiv:2611.18409 (stationary form): the square is split into a $4\times4$ lattice, each cell in two triangles, and one network lives at each of the 25 vertices. The windows are the paper's A.3.2 nodal overlap weights (barycentric/median distances through a flat $C^\infty$ step), a traced function of the point on this regular lattice, so the space is a `FiniteBasisApproximationSpace` like every other file here. Per-node ENGD: ENG with `block_diagonal_preconditioning=True`, one Gram block per node. **The comparison is dof-matched and inventory-matched**: one MLP $[28,28]$ (925 params) against TWO 25-network spaces carrying 25 MLPs $[4,4]$ ($25\times37=925$ params) -- the FBPINN (raised-cosine Cartesian windows, $5\times5$ subdomains) and the Fuse-PINN (nodal triangle windows) differ ONLY in their windows. 300 epochs each, 2000 points, `project_scan` throughout, plain Armijo with the default Gram damping at $k=1$.

**Results.** On this problem (CPU, 2026-11-22, full power, 300 epochs each): PINN 0.43 s / $5.5\times10^{-10}$; FBPINN 12.6 s / $8.0\times10^{-7}$; Fuse-PINN 10.4 s / $2.3\times10^{-6}$. Same epoch budget and 925 dofs each: the single network dominates on one device (its Gram and Jacobian cost is bounded by its parameter count, the nodal spaces pay it per block), while among the two nodal decompositions the triangle weights are slightly FASTER than the Cartesian raised-cosine windows at $k=1$ -- their flat saturation gives exact-zero window regions the traced path can exploit, while the everywhere-overlapping cosine bumps cannot -- and both land in the same accuracy class. This is the expected shape of the paper's trade on one device: the nodal networks are independent local blocks whose value appears when each block runs on its own device (not exercised here). Both solutions and their errors are plotted, next to the per-window reach and the active-window count. The end-to-end smoke test of the path (windowed space, ENG scan, FE lattice oracle) is in `tests/test_jax/nonlinear_approximation/approximation_spaces/test_fuse_pinn_poisson.py`; the window mathematics is tested in `test_nodal_overlap_windows.py`.

**Raising `FREQ` (recorded, not the default path).** At $k\ge2$ the residual carries $(k\pi)^2$ and the fixed default Gram damping stalls BOTH nodal spaces at their initial loss (every Armijo step rejected); `adaptive_matrix_regularization=True` (x10 on a rejected Armijo step, x0.5 on an accepted full step) restores the descent at no measurable cost. At $k=2$ the fixed-dof topology advice then flips to coarse-but-fat: 9 blocks of 105 params ($2\times2$ lattice, MLPs $[8,8]$) converge orders further in half the wall of 25 blocks of 37 params, on BOTH window families (same datum in the FBPINN family: $3\times3\times[8,8]$ vs $5\times5\times[4,4]$) -- per node, the block Gauss-Newton solve of a $[8,8]$ net is far better informed than the one of a $[4,4]$ net. De-refine the lattice if you raise the frequency. Optimiser note: beyond `adaptive_matrix_regularization`, no ENG knob swept beat the defaults -- strong-wolfe stalls far worse at $9\times$ the wall, faster damping-shrink rates (x0.25 to x0.01 per accepted full step) win on some seeds and lose averaged over seeds, and `relative`/`diag` Gram scalings do not cross the stall at all.

---

## 7. 2D Poisson on the disk: three decompositions of a localized blob

`laplacian_2d_fbpinn_disk_decompositions.py`

**Problem.** Unit disk, $u=(1-q)(x_1^2-x_2^2)e^{-16q}$, $q=x_1^2+x_2^2$: a centre-localized two-lobed blob, $\varphi=1-q$. The rhs is the closed form $4Ne^{-aq}\,(a^2q^2-a(a+5)q+3(a+1))$, $a=$ `DECAY`, checked against autodiff.

**Method.** Four dof-matched spaces (1185 to 1348 parameters): a PINN $[32,32]$ and three FBPINN decompositions, one MLP per subdomain -- 4 quadrant boxes of the bounding box ($[16,16]$ each); a central disk of radius 0.5 plus its ring ($[22,22]$ each); that disk plus the ring split into four quadrant cells ($[14,14]$ each, `make_ring_window_function`). Overlap 1.5, 1000 points, plain ENG (Armijo stalls on the ring decompositions) with `matrix_regularization=1e-8` (the default 1e-6 over-damps the FBPINN Grams, a factor 4 in error; 1e-10 diverges on the 5-subdomain ring). Per-method epochs under 20 s each, the FBPINNs getting more than the PINN (900-1300 against 800): no loss has plateaued at that budget.

**Results.** (CPU, 2026-11-29): PINN 11.0 s / $4.2\times10^{-5}$; 4 quadrants 18.6 s / $1.5\times10^{-4}$; centre + ring 18.9 s / $5.0\times10^{-5}$; centre + 4 ring quadrants 18.6 s / $1.1\times10^{-4}$. The windows, the four solutions with their errors and the losses are plotted.

**Recorded.** Sharpening the Gaussian ($a=6\to16$, at fixed dofs and under 20 s per method) degrades every method but narrows the PINN's lead over the best FBPINN from $\approx7\times$ to $1.2\times$ (centre + ring, the closest follower at $a=16$). A smaller central disk (radius 0.35) is worse: the subdomain should match the source's extent, not its core.

---

## 8. 2D nonlinear anisotropic diffusion on the disk

`anisotropic_diffusion_2d_fbpinn_disk.py`

**Problem.** Unit disk, $-\operatorname{div}(k(u)\nabla u)=f$ with $k(u)=R(\pi/4+5u)\operatorname{diag}(1,0.2)R(\pi/4+5u)^T$: a 5:1 anisotropy whose axis rotates with the solution value ($\approx0.5$ rad inside the blob). Manufactured from $u=(1-q)x_1e^{-16q}$, $\varphi=1-q$; $f$ by automatic differentiation of $u_{ex}$ (checked against finite differences).

**Method.** The residual is `rho.anisotropic_laplacian("x", k_of_rho)` with $k$ a `ParamMatrixFunction` of the trial value, so the divergence differentiates through the $u$-dependence of $k$. Same four dof-matched spaces as section 7, plain ENG, per-method epochs under 20 s each, and Gram damping OPPOSITE to the linear example (the nonlinear residual wants more): `matrix_regularization=1e-6` everywhere but `1e-5` on the centre + ring (1e-6 diverges there; 1e-8 everywhere).

**Results.** (CPU, 2026-11-29): PINN 18.0 s / $7.2\times10^{-5}$; 4 quadrants 17.7 s / $1.9\times10^{-4}$; centre + ring 18.0 s / $4.2\times10^{-4}$; centre + 4 ring quadrants 17.3 s / $5.3\times10^{-4}$. The anisotropy axis over $u_{ex}$, the windows, the four solutions with their errors and the losses are plotted.

**Recorded.** Doubling the rotation ($\gamma=10$) stalls every decomposition at $a=6$; $\gamma=5$ keeps the full 5:1 ratio and converges everywhere. `adaptive_matrix_regularization` with Armijo pulls the line search out of its stall but stays $\approx10\times$ behind plain ENG, and leaves the centre + ring crawling (its failed steps keep raising its own damping).

---

## 9. 2D nonlinear anisotropic diffusion on the disk: overlap sweep

`anisotropic_diffusion_2d_fbpinn_disk_overlap.py`

**Problem.** Same as section 8.

**Method.** One decomposition, the centre + ring of section 8 (one MLP $[22,22]$ each), swept over the admissible range of the overlap parameter against the same PINN $[32,32]$ (dof-matched). The overlap widens each raised-cosine window past its own cell, in cell widths (here $[0,0.25]$ and $[0.25,1]$ in $q=|x|^2$); the admissible range is $[1,2]$: below 1 the raw window sum vanishes on open sets around the interface and the normalised windows are NaN there, at 1 the windows just tile their cells (no blending region), at 2 each bump already spans its own cell plus the neighbour. Same budgets and Gram damping as section 8, 1000 points.

**Results.** (CPU, 2026-11-30, 17-22 s each): PINN $7.2\times10^{-5}$; overlap 1 $2.9\times10^{-1}$; 1.25 $1.2\times10^{-3}$; 1.5 $4.2\times10^{-4}$; 1.75 $4.2\times10^{-4}$; 2 $4.7\times10^{-4}$. The radial window profiles along the sweep, the six solutions with their errors and the losses are plotted. Overlap 1 is the outlier: with no blending region the subnetwork solutions meet through a jump on the interface circle, so the residual (sampled away from it) stays low while the error concentrates in the ring. From 1.25 on the error improves mildly and saturates near 1.5-2, still behind the single PINN at these budgets.

---

## See also

* `../pinns/stationary_pdes/elliptic_pdes/`: Poisson problems with a single network.
* `scimba_jax.nonlinear_approximation.approximation_spaces.finite_basis_approximation_spaces`: the space and the window builders.

# Hyperbolic problems, finite volumes

Conservative cell-centred finite volumes, `FiniteVolumeScheme` with a numerical flux written in the frame of the face normal (`finite_volume.hyperbolic`), advanced in time by `TimeDiscreteFVscheme` (explicit Runge-Kutta) or marched to a steady state by `march_to_steady_state`. First order by default; `reconstruction=MUSCLReconstruction(...)` makes the scheme second order in space on any mesh.

| file | problem | space, flux | time | checks |
|---|---|---|---|---|
| `burgers_1d.py` | Burgers, Riemann problem $u_L=1$, $u_R=-0.25$ | P0, Rusanov / HLL / exact Godunov | explicit Euler | shock speed $0.375$ |
| `transport_rotating_gaussian_2d.py` | linear transport, rotating Gaussian on a disk | P0, upwind; Gmsh quads and five-patch O-grid | explicit Euler | exact rotated Gaussian |
| `euler_sod_1d.py` | Euler, Sod shock tube | P0, Rusanov / HLL / HLLC / Roe; `--muscl`: MUSCL (MC) | explicit Euler; SSPRK2 | exact Riemann solution |
| `euler_cylindrical_explosion_2d.py` | Euler 2D, cylindrical explosion | P0, four fluxes; `--muscl`: MUSCL (Barth-Jespersen) | explicit Euler; SSPRK2 | 1D radial reference, isotropy |
| `euler_naca0012_2d.py` | steady Euler, NACA0012 at $M=0.8$, $\alpha=1.25^\circ$ | P0, HLLC on a graded Gmsh mesh; `--muscl`: MUSCL (Venkatakrishnan) | local pseudo-time march, Newton-Krylov finish | $C_L$, $C_D$ against Vassberg-Jameson |
| `euler_rayleigh_taylor_2d.py` | Euler with gravity, Rayleigh-Taylor instability (Liska-Wendroff) | MUSCL (MC, primitive variables), HLLC, walls | SSPRK2 | mirrored density and $\rho=1.5$ contour |

## Discretisation, common to all

**Cell balance.** With $\bar u_K$ the cell averages, the semi-discrete scheme is

$$
|K|\,\frac{d\bar u_K}{dt}=-\sum_{f\subset\partial K}\sum_q w_q\,\hat F\big(u_K^-(x_q),u^+(x_q),n_q\big)-|K|\,R(\bar u_K),
$$

where $\hat F$ is the numerical flux and $R$ the reaction (a state-dependent source, such as gravity). A boundary face sees a ghost state: the Dirichlet value, the mirror state of a wall, the trace itself for a transmissive side.

**Second order (MUSCL).** The face states are $u_K^-(x_q)=\bar u_K+\phi_K\nabla u_K\cdot(x_q-x_K)$, with $x_K$ the centroid. $\nabla u_K$ is a least-squares gradient over the face neighbours and the boundary ghost cells (exact on linear fields on any mesh), and $\phi_K$ comes from a slope limiter. Barth-Jespersen and Venkatakrishnan work on any mesh; minmod, MC and van Leer work axis by axis on Cartesian cells. The reconstruction runs in primitive or conserved variables. A cell whose face states lose positivity falls back to first order, and the scheme stays conservative. In time: Heun's method (SSPRK2) at CFL $\le 1/2$.

## Measured (laptop CPU)

| case | first order | MUSCL |
|---|---|---|
| Sod, $N=200$, $L^1(\rho)$, HLLC / Roe | 9.6e-3 / 9.3e-3 | 2.6e-3 / 2.4e-3 |
| Sod, script (4 fluxes) | 2.9 s | 3.7 s |
| explosion, $200^2$, $L^1(\rho)$ on the axis, HLLC / Roe | 1.9e-2 / 1.8e-2 | 3.3e-3 / 3.1e-3 |
| explosion, time per flux | 0.9-1.4 s | 8-12 s |
| NACA0012, $M=0.8$, $\alpha=1.25^\circ$, 5 700 cells, $C_L$ / $C_D$ (reference 0.3541 / 0.0223) | 0.252 / 0.049 (8 s) | not recorded |
| NACA0012, 21 700 cells, $C_L$ / $C_D$ | 0.310 / 0.034 (21 s) | not recorded |
| Rayleigh-Taylor, $100\times400$, $t=8.5$ | no roll-up | mushroom, 32 580 steps, 314 s |

**Rayleigh-Taylor.** A heavy fluid ($\rho=2$) lies on a light one ($\rho=1$) under gravity $g=0.1$, with the interface $y=1/2+0.01\cos(6\pi x)$, on $(0,1/6)\times(0,1)$ with walls. The pressure is hydrostatic with $p=2.4$ at $y=1$: Liska and Wendroff do not state the reference pressure, and this value is the one Ramani and Shkoller use for the same test. The figure mirrors the solution about $x=1/6$. `--quick` runs $50\times200$ cells; `--first-order` runs the first-order scheme for comparison.

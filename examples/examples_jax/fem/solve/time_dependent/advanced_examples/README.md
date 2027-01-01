# Advanced time-dependent problems, CG-FEM

Field-aligned transport on the disk, time-stepped by `TimeDiscreteFEscheme` with preconditioned stage solves. The comparisons (stage preconditioners, time schemes, the 3D pollution study) are a benchopt benchmark (see below).

| file | problem | element, mesh | time scheme | measures |
|---|---|---|---|---|
| `2d_anisotropic_diffusion_disk.py` | purely parallel diffusion, circular field | $\mathbb Q_2$, Gmsh disk and O-grid | Pareschi-Russo, RK4 reference | snapshots, $L^2$ gap to RK4 |

## Shared

The stage equation is the one of the parent page. One addition: the mass form carries per-component weights, $m(u,v)=\sum_k w_k\,(u_k,v_k)$. A weight $w_k=0$ makes row $k$ algebraic (a constraint with no time derivative), which only an implicit stage can advance. An explicit stage ($a_{ii}=0$) inverts the consistent mass $M$, or its row-sum lump $M_L$ with `mass_lumping=True`. The implicit tableaux of the anisotropic cases are SDIRK: Pareschi-Russo with $\gamma=1-\sqrt2/2$ and $b=(1-\gamma,\gamma)$, and, in the benchmark, DIRK(4,5) with $\gamma=1/4$. For a linear problem at fixed $\Delta t$, every implicit stage therefore solves the same operator $M+\gamma\Delta t\,K$, so a preconditioner built once is exact for the whole run.

---

## 1. Rotational anisotropic diffusion on the disk

`2d_anisotropic_diffusion_disk.py`

**Problem.** Case 5.3 of the HAL benchmark hal-01020955: diffusion along circles only,

$$
\partial_tT=\nabla\cdot(\mathbf b\mathbf b^{T}\nabla T),\qquad
\mathbf b=\frac{(-y,\,x)}{\max(r,\,r_{\min})}.
$$

Unit disk, $T=0.1$ on the circle, $T_0=0.1+10\,e^{-((x-0.6)^2+y^2)/0.02}$, $r_{\min}=10^{-3}$, $T_{\rm final}=1.5$. Any radial spreading is discretisation error.

**Method.**

* Isoparametric $\mathbb Q_2$, 6 Gauss points per direction, on two meshes: unstructured Gmsh disk ($h=0.15$, 207 cells) and O-grid ($n=6$, 180 cells).
* Weak form: find $T_h$ such that, for all $v$,

$$
(\partial_tT_h,v)+a(T_h,v)=0,\qquad a(T,v)=(\mathbf b\mathbf b^T\nabla T,\nabla v).
$$

* Pareschi-Russo at $\Delta t=5\cdot10^{-3}$. Each stage is one linear solve of $M+\gamma\Delta t\,K$ (`LinearKrylov`, no Newton loop) by CG with the exact Jacobi diagonal, tol $10^{-10}$, built once from `stage_scheme`.
* Reference: RK4 on the same consistent mass (each stage a CG solve on $M$), at $\Delta t=0.8\times2.7853/\lambda_{\max}(M^{-1}K)$. $\lambda_{\max}$ comes from 30 matrix-free power iterations with an inner CG on $M$; the smaller of the two meshes' values is used.
* Output: snapshots at $t=0$, $0.3$ and $1.5$, one row per (mesh, scheme), and $\lVert T_{\rm PR}-T_{\rm RK4}\rVert_{L^2}$ at $t=1.5$ per mesh.

**Results** (one run, CPU, 42 s in total, measured 2026-09-25):

| mesh | $\lambda_{\max}(M^{-1}K)$ | $L^2$ gap PR / RK4 at $t=1.5$ |
|---|---|---|
| Gmsh disk | $1.10\cdot10^{4}$ | $6.0\cdot10^{-7}$ |
| O-grid | $9.64\cdot10^{3}$ | $6.2\cdot10^{-7}$ |

RK4 therefore runs 7 426 steps of $2.02\cdot10^{-4}$. On a finer Gmsh disk ($h=0.1$, 424 cells) the estimate gave $\Delta t\approx1.2\cdot10^{-4}$; a separate bisection found RK4 stable at $1.35\cdot10^{-4}$ and divergent at $1.4\cdot10^{-4}$.

⚠ A hand-picked $\Delta t=5\cdot10^{-4}$ was unstable for RK4. With the consistent mass, $T$ reached about $10^{58}$ even though every stage solve converged. The explicit $\Delta t$ must therefore come from the operator actually solved.

⚠ The reference uses the consistent mass, not the lump $M_L$ (`mass_lumping=True`, one division per DOF). The lump is a different spatial discretisation: with a lumped RK4 reference the gap of the implicit schemes stopped shrinking under refinement, on both meshes.

---

## See also

* [`../README.md`](../README.md): the time-dependent folder, which gives the Runge-Kutta stage equation and the stage solve these cases build on.
* `benchmarks/benchmarks_jax/anisotropic_diffusion` (benchopt): on the disk (`disk_2d`), Pareschi-Russo and DIRK(4,5) on finer nested meshes with four stage preconditioners (none, Jacobi, 2-level V(2,2) multigrid with damped Jacobi or Schwarz), time and $L^2$ gap to RK4; in 3D (`circular_field_3d`), $D_\parallel/D_\perp=1000$ and $50$ on $[-1,1]^3$, the variance excess $\mathrm{Var}_r$ (numerical perpendicular diffusion, $O(h^2)$), the exact $\mathrm{Var}_z$ check and the azimuthal coherence. Its `benchmark_utils` docstring keeps the measurements of the former examples.

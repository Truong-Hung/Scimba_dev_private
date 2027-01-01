# Multi-material magnetostatics, DG-SIPG

2D magnetostatic problems whose coefficient jumps across material interfaces, which a broken DG space follows without special treatment.

| file | materials | mesh | extra |
|---|---|---|---|
| `solve_2d_magneto_static.py` | vacuum + magnet | $50^2$ | batch of 100 magnetisations, `jit(vmap)` |
| `solve_2d_magneto_static_3mat.py` | vacuum + magnet + polar piece | $60^2$ | |

## Common setting

The potential $u$ solves, as coded in `MagnetoStaticWeakForm`,

$$
\left\{
\begin{aligned}
-\nabla\cdot\big(\nu(\mathbf x)\,\nabla u\big)&=-\nabla\cdot\mathbf M &&\text{in }\Omega=(0,1)^2,\\
u&=0 &&\text{on }\partial\Omega,
\end{aligned}
\right.
\qquad \nu=1/\mu_r ,
$$

with $\nu$ piecewise constant and $\mathbf M=B_c\,\mathbf e_y$ in the magnet $\Omega_m=(0.3,0.5)\times(0.3,0.6)$, zero elsewhere.

**Weak form** (`EllipticWeakForm` in the cells, `MagnetoStaticSIPGFlux` on the faces). Find $u_h\in V_h$ such that

$$
a_h(u_h,v)=l_h(v)\qquad\forall v\in V_h,
$$

with, $[w]=w^--w^+$, $\{w\}=\tfrac12(w^-+w^+)$, $\mathbf n$ from $K^-$ to $K^+$, and on a boundary face $[w]=w$, $\{w\}=w$:

$$
\begin{aligned}
a_h(u,v)&=\sum_K\int_K\nu\,\nabla u\cdot\nabla v-\sum_{F}\int_F\Big(\{\nu\nabla u\}\cdot\mathbf n\,[v]+\{\nu\nabla v\}\cdot\mathbf n\,[u]\Big)+\sum_F\int_F\frac{\sigma\{\nu\}}{h}[u][v],\\
l_h(v)&=\sum_{F\ \text{interior}}\int_F[\mathbf M]\cdot\mathbf n\,\{v\}.
\end{aligned}
$$

The source lives on the faces only: $\mathbf M$ is constant in each cell, and $[\mathbf M]\cdot\mathbf n=\pm B_c$ on the horizontal edges of the magnet, zero on its vertical ones. $\nu$ and $\mathbf M$ are evaluated $10^{-6}$ inside each cell, so each side of an interface sees its own material. The SIPG penalty is scaled by $\mathbf n^T\{\nu\}\mathbf n=\{\nu\}$.

**Discretisation.** Taylor basis $\mathbb Q_1$ (4 functions per cell, centred on the cell), Cartesian mesh, Gauss quadrature of order 4, $\sigma=p(p+1)=2$, $h=1/n$. The problem is linear: one Newton-Krylov step, JVP only.

---

## 1. Magnet in vacuum

`solve_2d_magneto_static.py`

**Problem.** $\nu=1/1.01$ in $\Omega_m$, $1$ in the vacuum; $B_c=1$.

**Method.**

* $50^2$ cells, Newton tolerance $10^{-6}$.
* Validation against the FEM reference of `pinns/stationary_pdes/elliptic_pdes/Magneto_bi_validation.csv`: $L^2$ and $L^\infty$ errors, absolute and relative, and the $L^2$ error in the magnet and in the vacuum separately.
* A batch of 100 values $B_c\in[0.4,1.04]$: per member, $b=-F(0)$, a dense Jacobian $K$ and `jnp.linalg.solve`, under `jax.jit(jax.vmap(...))`. The members are then evaluated on the cut $y=0.6$ (the magnet's upper edge) by a pure, vmapped evaluator, giving mean $\pm$ standard deviation.

**Results.** None recorded; the script prints the errors to the CSV reference and the batched solve time, and plots $u_h$, its gap to the reference and the cut.

---

## 2. Magnet and polar piece

`solve_2d_magneto_static_3mat.py`

**Problem.** Three materials, the magnet touching the polar piece along $x=0.5$:

| region | domain | $\mu_r$ | $\mathbf M$ |
|---|---|---|---|
| vacuum $\Omega_v$ | $(0,1)^2\setminus(\Omega_m\cup\Omega_p)$ | 1 | 0 |
| magnet $\Omega_m$ | $(0.3,0.5)\times(0.3,0.6)$ | 1.01 | $B_c\,\mathbf e_y$, $B_c=1$ |
| polar piece $\Omega_p$ | $(0.5,0.6)\times(0.2,0.7)$ | 2000 | 0 |

**Method.** The weak form of the common setting, written in the file (`MagnetoStaticWeakForm3Mat`, a subclass of `EllipticWeakForm`) with $\nu=1/\mu_r$ over the three regions; $60^2$ cells, Newton tolerance $10^{-7}$. Validation against the reference `Magneto_tri_validation.csv`, with the $L^2$ error split by region.

**Results.** None recorded; the script prints the global and per-region errors and plots $u_h$ against the reference.

---

## See also

* `pinns/stationary_pdes/elliptic_pdes/magnetostatic_2d.py`, `magnetostatic_2d_tri_material.py`: the same problems by PINNs, validated on the same CSV files.
* `../general_elliptic/`: the SIPG scheme on other diffusion problems.
* `../laplacian/`: SIPG convergence on a polynomial solution, and the boundary conditions.

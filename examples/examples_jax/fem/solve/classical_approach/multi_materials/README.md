# Multi-material magnetostatics, CG-FEM

The two DG magnetostatic cases of `dg/classical_approach/multi_materials/`, same geometry and constants, in continuous finite elements. The materials are **named regions of the mesh**, and the weak form reads its coefficients per region.

| file | materials | mesh |
|---|---|---|
| `solve_2d_magneto_static.py` | vacuum + magnet | $50^2$ |
| `solve_2d_magneto_static_3mat.py` | vacuum + magnet + pole piece | $60^2$ |
| `solve_2d_magneto_static_nmat.py` | vacuum + 5 magnets + 4 pole pieces on $(0,2)\times(0,1)$ | $80^2$ |

## Common setting

$$
\left\{
\begin{aligned}
-\nabla\cdot\big(\nu\,\nabla u\big)&=-\nabla\cdot\mathbf M &&\text{in }\Omega=(0,1)^2,\\
u&=0 &&\text{on }\partial\Omega,
\end{aligned}
\right.
\qquad \nu=1/\mu_r ,
$$

with $\mathbf M=B_c\,\mathbf e_y$ in the magnet $\Omega_m=(0.3,0.5)\times(0.3,0.6)$ ($\mu_r=1.01$), zero elsewhere; the pole piece $\Omega_p=(0.5,0.6)\times(0.2,0.7)$ has $\mu_r=2000$.

**Weak form.** Find $u_h\in V_h^0$ such that

$$
a(u_h,v)=l(v)\qquad\forall v\in V_h^0,
$$

with

$$
a(u,v)=\int_\Omega\nu\,\nabla u\cdot\nabla v,\qquad l(v)=\int_\Omega\mathbf M\cdot\nabla v .
$$

Integrating $-\nabla\cdot\mathbf M$ by parts puts the magnetisation in the volume; DG has to carry it as the jump $[\mathbf M]\cdot\mathbf n$ on the interfaces.

---

## Materials as regions

**Method.**

* `mesh.label_cells("magnet", predicate)` names the cells whose centre lies in the magnet; the grid resolves every material edge, so the region is exact.
* In the weak form, `self.per_region({"magnet": 1 / 1.01, "polar": 1 / 2000}, default=1.0)` reads $\nu$ at the cell being assembled, and the same call with vectors gives $\mathbf M$.
* One read per cell, no coordinate test: a third material is one more `label_cells` and one more dictionary entry.

**Results.** Relative $L^2$ error against the reference solutions `Magneto_bi_validation.csv` / `Magneto_tri_validation.csv`, Q1 elements:

| case | CG-FEM (regions) | DG-SIPG |
|---|---|---|
| 2 materials, $50^2$ | $1.04\times10^{-2}$ | $1.04\times10^{-2}$ |
| 3 materials, $60^2$ | $1.01\times10^{-2}$ | $1.08\times10^{-2}$ |

Each FEM run takes about 3 s.

**Nine materials** (`solve_2d_magneto_static_nmat.py`): $\mu_r$ and $B_c$ of the magnets are drawn at random (unseeded, a new sample per run, exported to CSV), with alternating signs of $B_c$. On a fixed draw, Q1 and Q2 differ by $5.6\times10^{-3}$ and the DG-SIPG solution of the same draw by $4.2\times10^{-3}$ (relative $L^2$ on the exported grid).

---

## See also

* `../../../../dg/classical_approach/multi_materials/`: the DG version, interface source through the flux.
* `tests/test_jax/linear_approximation/test_cell_regions.py`: `per_region` against the same coefficient written with `jnp.where`, in FEM and DG.

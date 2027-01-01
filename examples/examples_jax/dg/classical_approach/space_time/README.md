# Space-time folder, DG

One stationary 1D Poisson problem with SIPG: despite the folder and file names, nothing here depends on time.

| file | problem | checks |
|---|---|---|
| `solve_1d_laplacian_time.py` | $-u''=\sin(\pi x)$, Dirichlet, $\mathbb P_1$ | $L^2$, $H^1$, $L^\infty$ errors on one mesh |

## Common setting

The weak form is the SIPG Laplacian of `../laplacian/README.md` (`LaplacianWeakForm` + `SIPGFlux`): find $u_h\in V_h$, discontinuous $\mathbb P_p$ per cell, such that

$$
a_h(u_h,v)=l_h(v)\qquad\forall v\in V_h,
$$

with

$$
a_h(u,v)=\sum_K\int_K u'\,v'+\sum_F\Big(-\{u'\}\,[\![v]\!]-\{v'\}\,[\![u]\!]+\frac\sigma h[\![u]\!][\![v]\!]\Big)(x_F),
\qquad
l_h(v)=\int_0^1f\,v ,
$$

the Dirichlet data entering at the two end points through the ghost state $u_R=g$. In 1D a face is a single point, so the face integrals are point values.

---

## 1. 1D Poisson, one mesh

`solve_1d_laplacian_time.py`

**Problem.**

$$
\left\{
\begin{aligned}
-u''&=\sin(\pi x) &&\text{in }(0,1),\\
u(0)=u(1)&=0,
\end{aligned}
\right.
\qquad u=\frac{\sin(\pi x)}{\pi^2}.
$$

**Method.** Taylor $\mathbb P_1$, 20 cells, 3 Gauss points, $\sigma=p(p+1)=2$, $h=1/20$; default Newton-Krylov solve. The loops over meshes (`n_cells_list = [20]`) and degrees (`[1]`) are the skeleton of a convergence study, cut down to a single run.

**Results.** It prints the absolute $L^2$, $H^1$-seminorm and $L^\infty$ errors; no numbers are recorded. ⚠ "time" in the file name refers to the wall-clock timers left commented out in the loop, not to a time variable; the $1\times3$ figure it creates for convergence curves is never filled nor shown.

---

## See also

* `../laplacian/`: the same SIPG form with every boundary condition.
* `../../time_dependent/`: the time-dependent DG examples (heat, transport, Sod, Gray-Scott).
* `benchmarks/benchmarks_jax/heat_time_convergence`: Runge-Kutta in time, FEM or DG in space, on the heat equation (benchopt).
* `benchmarks/benchmarks_jax/dg_convergence`: DG convergence on the Laplacian, Lagrange against Taylor (benchopt).

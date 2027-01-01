# Well-balanced DG with enriched bases

Approximately well-balanced DG: the local basis is enriched with a PINN approximation of the steady state (Franck, Michel-Dansac, Navoret, [arXiv:2310.14754](https://arxiv.org/abs/2310.14754)).

| file | problem | prior | enrichment |
|---|---|---|---|
| `1d_linear_advection.py` | $u_t+u_x=au+bu^2$ | PINN on $u$, $\mu=(a,b,u_0)$ | multiplicative |
| `1d_shallow_water.py` | shallow water, bump, moving steady state | PINN on $h$, $\mu=(z_{max},\sigma)$; exact $q_0$ | multiplicative |
| `2d_shallow_water.py` | shallow water, rotating vortex | PINN on $(h,u)$, $\mu=(\alpha,\gamma,r_0)$ | mixed |

## Common setting

**Balance law and scheme.** $\partial_t w+\nabla\cdot F(w)=S(w,x)$, integrated by parts once per cell: find $w_h(t)\in V_h$ such that

$$
(\partial_t w_h,v)+\sum_K\int_K a(w_h,v)\,dx+\sum_F\int_F\hat F(w_h^-,w_h^+,n)\cdot[v]\,ds=0\qquad\forall v\in V_h,
$$

with

$$
a(w,v)=-F(w):\nabla v-S(w,x)\cdot v,\qquad
\hat F=\tfrac12\big(F(w^-)+F(w^+)\big)\cdot n-\tfrac{\alpha}{2}\,(w^+-w^-),\quad \alpha=\max\big(\lambda(w^-),\lambda(w^+)\big).
$$

The local Lax-Friedrichs flux (`LocalLaxFriedrichsFlux`) takes a wave-speed bound $\lambda$; on the boundary $w^+$ is the exact steady state (weak Dirichlet). Time: explicit RK4 (`TimeDiscreteDGscheme`), $\Delta t$ from a CFL condition.

**Enrichment** (`enriched_basis.py`). $T_0,\dots,T_N$ is the per-cell Taylor $\mathbb Q_p$ basis, scaled by the cell size, with $T_0\equiv1$ and $T_N$ the top mode. The prior $g$ is the PINN frozen at the solved $\mu$:

$$
\text{additive: }\ \varphi_k=T_k\ (k<N),\ \ \varphi_N=g;
\qquad
\text{multiplicative: }\ \varphi_k=T_k\,g;
\qquad
\text{mixed: multiplicative on chosen components, additive on the others.}
$$

Additive replaces the top mode, never $T_0$: a prior close to zero in place of $T_0$ would make the local mass matrix singular. Multiplicative gives the space $g\,\mathbb Q_p$, which contains $g$. It is only safe for a component whose prior stays away from zero over the whole parameter box.

**Well-balancedness.** The scheme starts from the $L^2$ projection of the steady state $w^\star$ and runs to $T$. Each script prints the relative distance

$$
e(t)=\frac{\|w_h(t)-w^\star\|_{\ell^2}}{\|w^\star\|_{\ell^2}}
$$

on a grid, at $t=0$ and $t=T$.

A plain polynomial basis cannot represent $w^\star$, so flux and source do not cancel and $w_h$ drifts. The enriched basis nearly contains $w^\star$, and the remaining drift comes from the error of the prior. With the exact steady state as prior, the scheme is exactly well balanced.

**Prior.** An MLP (tanh) trained once on the steady residual over the whole parameter box, with ENG and an Armijo line search (`Projector`). The boundary values are hard-constrained.

---

## 1. Linear advection with a reaction source: `1d_linear_advection.py`

**Problem.** $c=1$, $\mu=(a,b,u_0)=(0.75,0.75,0.15)$:

$$
\left\{
\begin{aligned}
\partial_t u+c\,\partial_x u&=au+bu^2 &&\text{in }(0,1),\\
u(t,0)&=u_0,
\end{aligned}
\right.
\qquad
u^\star(x)=\frac{a\,u_0}{(a+bu_0)\,e^{-ax}-bu_0}.
$$

**Method.**
* PINN $u_\theta=u_0+x\,N_\theta(x,\mu)$ on the residual $c\,u'-(au+bu^2)$, $\mu\in[0.5,1]^2\times[0.1,0.2]$; $2\times16$ neurons, 500 epochs, 2000 points.
* `AdvectionReactionWeakForm`: $a(u,v)=-c\,u\,\partial_xv-(au+bu^2)\,v$. With $\alpha=|c|$ the flux is exactly upwind.
* Multiplicative enrichment of $\mathbb P_1$, 40 cells, $\Delta t=0.2\,h/(2p+1)$, $T=0.5$.

**Results.** None recorded.

⚠ The multiplicative choice is safe because $u^\star$, and therefore its prior, stays positive over the whole box.

---

## 2. Shallow water over a bump: `1d_shallow_water.py`

**Problem.** $g=1$, $Z(x)=z_{max}\,e^{-(x-1/2)^2/(2\sigma^2)}$, $(z_{max},\sigma)=(0.2,0.1)$:

$$
\left\{
\begin{aligned}
\partial_t h+\partial_x q&=0 &&\text{in }(0,1),\\
\partial_t q+\partial_x\Big(\frac{q^2}{h}+\frac12gh^2\Big)&=-gh\,Z'(x).
\end{aligned}
\right.
$$

The moving steady state has $q\equiv q_0=0.3$ and

$$
\frac{q_0^2}{2h^2}+g\,(h+Z)=C,
$$

with $C$ fixed by $h(0)=H_{up}=1$. The subcritical root of this cubic in $h$ is found by 30 Newton iterations started at $H_{up}$ ($\mathrm{Fr}\le0.51$ at the apex over the box).

**Method.**
* PINN $h_\theta=H_{up}\exp\big(x(1-x)\,N_\theta(x,\mu)\big)$ on the residual $\partial_x\big(q_0^2/h+\tfrac12gh^2\big)+gh\,Z'$, $\mu\in[0.15,0.25]\times[0.08,0.12]$; $2\times16$ neurons, 1000 epochs. The prior is $(h_\theta,q_0)$.
* `ShallowWaterWeakForm1D`: $a(w,v)=-q\,\partial_xv_h-\big(q^2/h+\tfrac12gh^2\big)\partial_xv_q+gh\,Z'\,v_q$. $Z'$ comes from autodiff, and $\lambda=|q/h|+\sqrt{gh}$.
* Multiplicative on both components, $\mathbb P_1$, 40 cells, $\Delta t=0.2\,h/(1.5\,(2p+1))$, $T=1$.

**Results.** None recorded; $e$ is printed for $h$ and $q$ separately.

⚠ Additive enrichment at degree 1 would replace the linear mode of $q$ by a second constant.

---

## 3. Rotating vortex in 2D: `2d_shallow_water.py`

**Problem.** $\Omega=[-3,3]^2$, $g=1$, $Z=\gamma\,e^{\alpha(r_0^2-r^2)}$, $(\alpha,\gamma,r_0)=(0.5,0.25,0.875)$:

$$
\left\{
\begin{aligned}
\partial_t h+\nabla\cdot Q&=0,\\
\partial_t Q+\nabla\cdot\Big(\frac{Q\otimes Q}{h}+\frac12gh^2\,\mathrm{Id}\Big)&=-gh\,\nabla Z,
\end{aligned}
\right.
\qquad
h^\star=2-Z-\frac{\alpha}{8g}Z^4,\quad Q^\star=(x_2,-x_1)\,h^\star u^\star,\quad u^\star=\alpha Z^2.
$$

**Method.**
* The PINN predicts $(h,u)$, and $Q=(x_2,-x_1)\,hu$ is rebuilt from them. With $\rho=r^2/L^2$, the closed form is imposed exactly at $r=0$ and $r=L$:

$$
h=(1-\rho)\,h^\star|_{0}+\rho\,h^\star|_{L}+\rho(1-\rho)N_1,\qquad
\log u=(1-\rho)\log u^\star|_{0}+\rho\log u^\star|_{L}+\rho(1-\rho)N_2 .
$$

* Residual (`SteadyShallowWater2D`) $\nabla\cdot(Q\otimes Q/h)+\nabla(\tfrac12gh^2)+gh\,\nabla Z$, $\mu\in[0.25,0.75]\times[0.1,0.4]\times[0.5,1.25]$; $3\times16$ neurons, 1000 epochs, 4000 points.
* Mixed basis: multiplicative on $h$, additive on $q_x,q_y$, whose priors cross zero on the symmetry axes. $\mathbb Q_1$, $24\times24$ cells.
* Normal flux $F(w)\cdot n$, $\lambda=|Q|/h+\sqrt{gh}$. $\Delta t=0.2\,h/(1.1\sqrt g\,(2p+1))$, $T=1$, Krylov capped at one iteration per Newton step.

**Results.** None recorded; $e$ is printed for $h$ and for $Q$ as one vector, on a $50\times50$ grid.

⚠ Trained without these anchors, the network converged to $u\approx0$ and an arbitrary constant $h$.

---

## See also

* `benchmarks/benchmarks_jax/dg_enriched_well_balanced` (benchopt): plain, additive and multiplicative bases; the exact-prior oracle and spatial orders (`linear_advection`); Lagrange basis, DIRK(4,5), perturbed steady states and parametric studies in one `jax.vmap` (`shallow_water_1d`, `shallow_water_2d`); the vortex on a curved unstructured disk.
* Reference implementation (torch): [github.com/Victor-MichelDansac/DG-PINNs](https://github.com/Victor-MichelDansac/DG-PINNs).
* `../learnable_approach/`: DG with a learned basis, flux, mapping or post-processing.

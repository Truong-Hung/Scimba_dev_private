# General elliptic problems, CG-FEM

Linear diffusion-advection problems written with the generic weak-form interface: a batch of 1D problems with an uncertain transport field.

| file | problem | solver |
|---|---|---|
| `uq_batched_transport_1d.py` | 1D advection-diffusion, 8 transports | batched dense LU |
| `uq_batched_transport_1d_mg.py` | same batch | batched BiCGStab + multigrid |

## The general linear elliptic problem

The classical second-order linear problem, with a matrix diffusion $A$, an advection field $\mathbf b$ and a reaction $c$:

$$
\left\{
\begin{aligned}
-\nabla\cdot(A\nabla u)+\mathbf b\cdot\nabla u+c\,u&=f &&\text{in }\Omega,\\
u&=g_D &&\text{on }\Gamma_D,\\
(A\nabla u)\cdot\mathbf n&=g_N &&\text{on }\Gamma_N .
\end{aligned}
\right.
$$

**Weak form** (`EllipticWeakForm(dim, A, b, c, f)`). Find $u_h\in V_h$, $u_h=g_D$ on $\Gamma_D$, such that

$$
a(u_h,v)=l(v)\qquad\forall v\in V_h^0,
$$

with

$$
a(u,v)=\int_\Omega(A\nabla u)\cdot\nabla v+(\mathbf b\cdot\nabla u)\,v+c\,u\,v,
\qquad
l(v)=\int_\Omega f\,v+\int_{\Gamma_N}g_N\,v .
$$

$A$, $\mathbf b$, $c$, $f$ are functions of $x$. The problem is well posed (Lax-Milgram) when $A$ is uniformly elliptic and $c-\tfrac12\nabla\cdot\mathbf b\ge0$. With $\mathbf b\neq0$ the matrix is not symmetric: BiCGStab or GMRES, not CG.

The cases below are instances of it: one equation whose transport $\mathbf b$ is random, solved as a batch.

---

## 1. Batched uncertainty quantification, direct solver

`uq_batched_transport_1d.py`

**Problem.** Eight problems solved at once, one per transport field $b_k$:

$$
-(A\,u_k')'+b_k(x)\,u_k'=1\ \text{on }(0,1),\qquad u_k(0)=u_k(1)=0 .
$$

Data: $A=0.05$; $b_k\in\{1+x,\ 1+x^2,\ 1+x^3,\ 1+\tfrac{x(3-x)}2,\ 1+\sin\tfrac{\pi x}2,\ 1+\tfrac{1-\cos\pi x}2,\ 1+\tfrac{\tanh 2x}{\tanh 2},\ 1+\tfrac{e^x-1}{e-1}\}$, all equal to 1 at $x=0$ and 2 at $x=1$, equally weighted; output: pointwise mean and standard deviation.

**Method.**
* Continuous $\mathbb Q_2$ on 512 cells (1 025 DOFs), `EllipticWeakForm` with no reaction.
* $b_k$ becomes a pytree leaf through an `AbstractFunctionalField` (integer index, `lax.switch`); `create_batch` stacks the eight models.
* One shared space; per member, dense Jacobian, LU and back-substitution inside `jax.jit(jax.vmap(...))`.

**Results** (CPU M3, 8 members; batch and loop agree to 8.8e-15):

| cells | trace + compile | batched solve | Python loop |
|---|---|---|---|
| 64 | 0.83 s | 1.0 ms | 4.08 s |
| 256 | 0.67 s | 16.8 ms | 4.13 s |
| 512 | 0.72 s | 86.5 ms | 4.30 s |

⚠ What varies must be a leaf: a bare callable stays in `aux_data` and `create_batch` silently keeps the first model's, which the nonzero standard deviation rules out.

---

## 2. Batched uncertainty quantification, Krylov and multigrid

`uq_batched_transport_1d_mg.py`

**Problem.** Same eight models and space as case 1, whose batched LU is the reference.

**Method.**
* Only the solve is vmapped: BiCGStab (tolerance $10^{-10}$) on $J_k\,\delta=-F_k(0)$, $J_k$ as a JVP of member $k$'s residual.
* Preconditioner: one V(2,2)-cycle, 2 levels, damped Jacobi $\omega=2/3$.
* Shared multigrid built on the first member (the diagonals of the eight differ by 4.1e-6), or one per member, built outside and stacked.

**Results** (CPU M3, 512 cells, 8 members):

| solver | batched solve | gap to the LU |
|---|---|---|
| dense LU | 85 ms | |
| BiCGStab alone | 98 ms | 1.1e+02 (no convergence) |
| BiCGStab + shared MG | 13.9 ms | 4.5e-10 |

⚠ Build the multigrid outside the `vmap`: built inside it fails, or worse, only fails once a `bicgstab` loop forces the values.

---

## See also

* `dg/classical_approach/general_elliptic/`: coupled 2D diffusion-advection systems (one vector space, two spaces). The CG-FEM versions were removed: they paired unknowns on meshes of different refinements or geometries, which the multi-space scheme no longer allows (one mesh per domain, the other unknown read in the same cell).
* `../helmholtz/`: a batch where only the source varies, so the factorisation is shared.

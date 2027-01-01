# Stationary Stokes

One manufactured Stokes problem, used to show the inf-sup condition, to precondition the saddle point, and to test spline pairs.

| file | question | spaces | solver |
|---|---|---|---|
| `solve_stokes_saddle_2d.py` | stable vs unstable pair | $\mathbb Q_2/\mathbb Q_1$, $\mathbb Q_1/\mathbb Q_1$ | MINRES |
| `solve_stokes_block_preconditioners_2d.py` | iterations flat in $h$ | $\mathbb Q_2/\mathbb Q_1$ | MINRES / FGMRES, block preconditioners |
| `solve_stokes_splines_2d.py` | inf-sup on spline pairs | $S^{p,r}$ B-splines | MINRES |

## Common setting

$$
\left\{
\begin{aligned}
-\nu\,\Delta\mathbf u+\nabla p&=\mathbf f &&\text{in }\Omega=(0,1)^2,\\
\nabla\cdot\mathbf u&=0 &&\text{in }\Omega,\\
\mathbf u&=0 &&\text{on }\partial\Omega,
\end{aligned}
\right.
\qquad \nu=1 .
$$

**Weak form** (`StokesWeakForm`). Find $(\mathbf u_h,p_h)\in V_h\times Q_h$ such that

$$
a\big((\mathbf u_h,p_h),(\mathbf v,q)\big)=(\mathbf f,\mathbf v)\qquad\forall(\mathbf v,q)\in V_h^0\times Q_h,
$$

with

$$
a\big((\mathbf u,p),(\mathbf v,q)\big)=\nu\,(\nabla\mathbf u,\nabla\mathbf v)-(p,\nabla\cdot\mathbf v)-(\nabla\cdot\mathbf u,q).
$$

The matrix and its Schur complement:

$$
\begin{pmatrix}A & B^{T}\\ B & 0\end{pmatrix},\qquad S=-BA^{-1}B^{T}.
$$

The minus sign on the continuity term makes the matrix symmetric indefinite: MINRES, not CG.

**Manufactured solution**, divergence-free with a mean-free pressure ($\mathbf f$ by autodiff):

$$
\mathbf u=\pi\begin{pmatrix}\sin^2(\pi x)\sin(\pi y)\cos(\pi y)\\ -\sin^2(\pi y)\sin(\pi x)\cos(\pi x)\end{pmatrix},\qquad p=\cos(\pi x)\sin(\pi y).
$$

**Inf-sup condition.** A pair is stable when

$$
\inf_{q\in Q_h}\ \sup_{\mathbf v\in V_h^0}\ \frac{(q,\nabla\cdot\mathbf v)}{\|q\|_0\,\|\nabla\mathbf v\|_0}\ \ge\ \beta>0 \quad\text{uniformly in }h .
$$

A pair that fails it still solves; the velocity error does not show it, the pressure error does.

---

## 1. Stable and unstable pairs

**Problem.** The setting above on $n\times n$ meshes, $n=4,8,16$.

**Method.**

* Taylor-Hood $\mathbb Q_2/\mathbb Q_1$ (stable) and equal-order $\mathbb Q_1/\mathbb Q_1$ (unstable, checkerboard pressure mode).
* MINRES to $10^{-11}$, no preconditioner.
* A second part rebuilds the same grid as an `UnstructuredMesh` and checks it gives the Cartesian errors.

**Results.** It prints $L^2$ errors and the pressure rate. With $\mathbb Q_1/\mathbb Q_1$ the velocity still converges and the pressure stagnates about two orders above Taylor-Hood; the unstructured run matches the Cartesian one to solver tolerance.

---

## 2. Block preconditioners, iterations flat in $h$

**Problem.** Taylor-Hood on $8^2$ to $64^2$, Krylov tolerance $10^{-8}$.

**Method.** The pressure mass matrix is spectrally equivalent to the Schur complement, $S\sim-M_p/\nu$, so `BlockSchurPreconditioner` builds

$$
P_D=\begin{pmatrix}A&0\\0&M_p/\nu\end{pmatrix}\ \text{(MINRES)},\qquad
P_T=\begin{pmatrix}A&B^{T}\\0&-M_p/\nu\end{pmatrix}\ \text{(FGMRES)},
$$

and a block LU sweep $[\mathbf u,p,\mathbf u]$.

* $\hat A^{-1}$: one V(2,2)-cycle on the velocity, Galerkin coarse levels, damped Jacobi.
* $\hat M_p^{-1}$: eight Jacobi-Chebyshev steps on Wathen's bound $[1/4,9/4]$.

**Results.**

| DOFs | 659 | 2 467 | 9 539 |
|---|---|---|---|
| MINRES, no preconditioner | 271 | 686 | 1 365 |

With the block preconditioners: 32 MINRES or 18 FGMRES iterations, flat from 659 to 37 507 DOFs.

⚠ The BiCGStab counts in the file's docstring (85, 580, 1 336) were measured with the former non-symmetric sign; on the current symmetric form BiCGStab hits the 20 000 cap from $16^2$ on.

---

## 3. Stokes on spline spaces

**Problem.** The same setting on tensor B-splines $S^{p,r}$ (degree $p$, continuity $C^r$), $n=4,8,16$.

**Method.**

* Isogeometric Taylor-Hood pairs $(S^{2,1})^2/S^{1,0}$ and $(S^{3,2})^2/S^{2,1}$.
* Equal order $(S^{2,1})^2/S^{2,1}$.
* MINRES to $10^{-11}$; $\|\nabla\cdot\mathbf u_h\|$ computed by autodiff of the discrete field.

**Results.** Both Taylor-Hood pairs converge in both fields. The equal-order pair keeps a converging pressure with a constant about 100 times worse: maximal continuity removes the checkerboard mode of $\mathbb Q_1/\mathbb Q_1$.

---

## See also

* `../navier_stokes/`: the nonlinear case, same element and preconditioners.
* `benchmarks/benchmarks_jax/navier_stokes_preconditioners` (benchopt): Schur approximations compared.
* `benchmarks/benchmarks_jax/fem_convergence`: the spline $H(\mathrm{div})$ spaces.

# Grad-div and curl-curl: Raviart-Thomas and Nédélec

The coercive model problems of $H(\mathrm{div})$ and $H(\mathrm{curl})$, solved on a curved unstructured disk where the Piola transforms and the face orientations are genuinely exercised.

| file | problems | elements |
|---|---|---|
| `solve_hdiv_hcurl_unstructured_disk_2d.py` | grad-div, curl-curl | $RT_k$, Nédélec$_k$, $k=0,1$ |
| `solve_curlcurl_splines_hiptmair_2d.py` | curl-curl | multipatch B-spline $H(\mathrm{curl})$, degree 2, PCG with the Hiptmair-Xu auxiliary space preconditioner |

## Problem

$$
\mathbf u-\nabla(\nabla\cdot\mathbf u)=\mathbf f,\quad \mathbf u\cdot\mathbf n=0
\qquad\qquad
\mathbf u+\operatorname{curl}\operatorname{curl}\mathbf u=\mathbf f,\quad \mathbf u\cdot\mathbf t=0
$$

In 2D, $\operatorname{curl}\mathbf u=\partial_x u_y-\partial_y u_x$ (a scalar) and $\operatorname{curl}s=(\partial_y s,-\partial_x s)$. Unit disk, manufactured solution $\mathbf u=(1-r^2)\,(\cos y,\ \sin x)$: it vanishes on the circle, so both traces do, and it is not polynomial. The sources are obtained by autodiff.

## Method

**Weak forms.** Find $\mathbf u_h$ in $RT_k$ (resp. Nédélec$_k$) with zero normal (resp. tangential) trace such that

$$
a(\mathbf u_h,\mathbf v)=(\mathbf f,\mathbf v)\qquad\forall\mathbf v,
$$

with, for `HdivWeakForm` and `HcurlWeakForm`,

$$
a_{\mathrm{div}}(\mathbf u,\mathbf v)=(\mathbf u,\mathbf v)+(\nabla\cdot\mathbf u,\nabla\cdot\mathbf v),
\qquad
a_{\mathrm{curl}}(\mathbf u,\mathbf v)=(\mathbf u,\mathbf v)+(\operatorname{curl}\mathbf u,\operatorname{curl}\mathbf v).
$$

Both are SPD on one space, solved by CG in one Newton step.

**Spaces.**

* $RT_k=\mathbb Q_{k+1,k}\times\mathbb Q_{k,k+1}$ on the reference square; DOFs are the $k+1$ moments of the outward $\hat{\mathbf v}\cdot\hat{\mathbf n}$ on each face against shifted Legendre polynomials, plus $2k(k+1)$ interior moments. Nédélec$_k$ is $RT_k$ rotated a quarter turn, $(a,b)\mapsto(-b,a)$: face fluxes become edge circulations.
* The whole idea is which Piola transform maps the reference functions, with $J$ the Jacobian of the curved cell map:

$$
\mathbf v=\frac{1}{\det J}\,J\,\hat{\mathbf v}\ \ (RT,\ \text{keeps } \mathbf v\cdot\mathbf n),
\qquad
\mathbf v=J^{-T}\hat{\mathbf v}\ \ (\text{Nédélec, keeps } \mathbf v\cdot\mathbf t).
$$

* Mesh: O-grid disk, $5n^2$ curved cells of geometric degree 2 (error $O(h^3)$, does not cap the orders), read as an unstructured mesh; DOFs glued through its stored face list (`UnstructuredFaceDofMap`).
* The boundary DOFs are set to zero: a DOF is a moment, so only a homogeneous datum is imposed (a nonzero one is refused).

⚠ Face signs must come from the stored faces, not from the $(-1,+1,-1,+1)$ pattern of a Cartesian grid: a neighbour turned by a quarter turn then adds its flux instead of cancelling it. A square grid described as unstructured passed at $10^{-14}$ with this bug; on the disk, RT stopped converging.

## Results

Relative $L^2$ error [observed order], O-grid $n=2,4,8$ (20, 80, 320 cells; 44 to 2 592 DOFs), CPU; expected order $k+1$.

| element | 20 cells | 80 cells | 320 cells |
|---|---|---|---|
| $RT_0$, grad-div | 2.17e-01 | 1.02e-01 [1.09] | 5.00e-02 [1.03] |
| $RT_1$, grad-div | 4.07e-02 | 1.09e-02 [1.90] | 2.84e-03 [1.94] |
| Nédélec$_0$, curl-curl | 1.85e-01 | 7.83e-02 [1.24] | 3.67e-02 [1.09] |
| Nédélec$_1$, curl-curl | 3.27e-02 | 8.59e-03 [1.93] | 2.25e-03 [1.93] |

The whole table takes 52 s, mostly compilation: each refinement is a new mesh, hence new shapes.

## See also

* `benchmarks/benchmarks_jax/fem_convergence` (benchopt): the same elements on the Cartesian square, with $RT_2$ and the spline de Rham spaces.

## Splines and the Hiptmair-Xu preconditioner

`solve_curlcurl_splines_hiptmair_2d.py` solves $\mathbf u+\operatorname{curl}\operatorname{curl}\mathbf u=\mathbf f$ on the unit square cut into three affine patches (a T-junction), in the multipatch B-spline $H(\mathrm{curl})$ space of the de Rham sequence (`SplineDeRham`, degree 2). The solver is PCG preconditioned by `spline_auxiliary_space`: a spline smoother plus one H1 multigrid on the potential (through the discrete gradient) and one on the vector field (through the commuting interpolation). Measured on CPU for $n=4,8,16$ cells per patch direction (220, 684, 2380 DOFs): 6, 6, 6 PCG iterations (relative $10^{-8}$) and relative $L^2$ errors $3.6\cdot10^{-4}$, $4.5\cdot10^{-5}$, $5.4\cdot10^{-6}$ (order 3).

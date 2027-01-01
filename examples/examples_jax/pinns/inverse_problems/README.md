# Inverse problems, PINNs

Identifying a coefficient of the PDE from observations, by training it together with the solution.

| file | unknown | data | optimizer |
|---|---|---|---|
| `helmholtz_inverse_nu.py` | reaction coefficient $\nu$ | 300 point values of $u$ | ENG |

---

## 1. Reaction coefficient of a Helmholtz problem

`helmholtz_inverse_nu.py`

**Problem.** Find $(u,\nu)$ with, on $(0,1)^2$,

$$
-\Delta u+\nu u=f,\qquad u=0\text{ on }\partial\Omega,\qquad u(\mathbf x_i)=u^{\text{obs}}_i,\ i=1,\dots,300,
$$

where $u^{\text{obs}}$ and $f=(8\pi^2+\nu_{\text{true}})\,u$ come from $u=\sin(2\pi x)\sin(2\pi y)$ and $\nu_{\text{true}}=2$.

**Method.**

* $\nu$ is a second variable of the `ApproximationSpace`: a `ScalarParam` (one trainable value, initialised at 1) next to the MLP $[20,20,20]$ for $u$. `Projector` optimises both jointly.
* Loss: PDE residual (weight 1, 2000 points), Dirichlet residual (weight 10, 500 points), `CollocDataResidual` on the observations (weight 50); 200 epochs.

**Results.** None recorded; the script prints $\nu$ recovered and its error, and plots $u$, its error and the loss history.

---

## See also

* `dg/learnable_approach/dgelliptic_inverse_reaction_coeff.py`: an inverse reaction-coefficient problem by DG.

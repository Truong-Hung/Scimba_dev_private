# ODEs, PINNs

The smallest PINN of the collection: a scalar ODE in time, with the residuals written in the file.

| file | problem | initial condition | optimizer |
|---|---|---|---|
| `malthus_equation.py` | $u'=u$ on $(0,1)$ | weak | ENG |

---

## 1. Malthus equation

`malthus_equation.py`

**Problem.**

$$
u'(t)=u(t)\quad\text{on }(0,1),\qquad u(0)=1,\qquad u=e^t .
$$

**Method.**

* `MalthusEquation` holds two residuals, both written in the file: `MalthusResidual` ($u'-u$, interior) and `InitialValueResidual` ($u(t_0)-a$, one point).
* MLP $[8,8]$ on $t$, 150 collocation points, 150 ENG epochs.

**Results.** None recorded; the loss, the solution against $e^t$ and the error are plotted.

---

## See also

* `../time_dependent_pdes/parabolic_pdes/`: space-time PINNs, where the initial condition is a residual in the same way.

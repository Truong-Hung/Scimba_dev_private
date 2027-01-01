# Optimal transport, PINNs

Density-to-density transport maps $T=\nabla u$, with $u$ a convex potential learned by an input-convex network (ICNN) from the Monge-Ampère equation, then inverted to move a mesh.

| file | domain, target $g$ | boundary condition | variant |
|---|---|---|---|
| `density_transport_2d.py` | $(0,1)^2$, spiral | weak | direct MA against Picard MA |
| `density_transport_2d_strong_bc.py` | $(0,1)^2$, ring | strong | boundary post-processing in the residual |
| `density_transport_2d_composed.py` | $(0,1)^2$, spiral | weak | $T=\nabla u_2\circ\nabla u_1$ |
| `density_transport_2d_circle_weak_bc.py` | unit disk, three rings | weak | mesh by `Mapping` |
| `density_transport_2d_circle_strong_bc.py` | unit disk, three rings | strong | mesh by `Mapping` |

## Common setting

**Problem.** Given a source density $f=1$ and a target $g$ (normalised by Monte-Carlo to mass $|\Omega|$), find a convex $u$ such that $T=\nabla u$ maps $\Omega$ onto itself and pushes $f$ to $g$:

$$
g(\nabla u)\,\det\nabla^2u=f\quad\text{in }\Omega,\qquad \nabla u(\partial\Omega)=\partial\Omega .
$$

**Boundary condition.** *Weak* (`MongeAmpere2D(bc="weak")`): the residual $\nabla u\cdot\mathbf n-\mathbf x\cdot\mathbf n$ on $\partial\Omega$, weight 6. *Strong*: the map is corrected near each boundary piece $\{\phi_i=0\}$,

$$
T_{\text{post}}(\mathbf x)=T(\mathbf x)-\sum_ie^{-\phi_i(\mathbf x)/\varepsilon}\,(\mathbf n_i\otimes\mathbf n_i)\big(T(\mathbf x)-\mathbf x\big),
$$

so that $T_{\text{post}}\approx\mathbf x$ in the normal direction on $\partial\Omega$; the residual becomes $g(T_{\text{post}})\det J_{T_{\text{post}}}-f$, with no boundary term.

**Pipeline.**

1. ICNN (softplus) pre-trained to $\tfrac12|\mathbf x|^2$, the identity map, on a larger square.
2. Monge-Ampère training (ENG, 6000 to 8000 points).
3. Inverse map: an MLP $v$ with $v(T_{\text{post}}(\mathbf x))=\mathbf x$ (`InverseFlowMongeAmpere2D`, 500 epochs).
4. `InvertibleNetBasedICNN` assembles $T$ and its inverse: $T^{-1}$ is 5 Newton steps on $\nabla u$ started from $v$.

The targets are taken from Bahari et al.: a ring $1+5e^{-100|\,|\mathbf y-\mathbf c|^2-0.09|}$; a spiral centred at $(0.7,0.5)$ (their Eq. 5.7); three rings on the disk (Eq. 5.8); two $\operatorname{sech}$ rings (Eq. 5.9, `TEST_CASE="sech"`).

---

## 1. Direct against Picard Monge-Ampère

`density_transport_2d.py`

**Problem.** Spiral target on $(0,1)^2$ (`TEST_CASE="ring"` for the ring).

**Method.** Two ICNNs $[12]\times5$, 1200 epochs each:

* A, direct: the residual $g(\nabla u)\det\nabla^2u-f$;
* B, Picard (`MongeAmperePicard2D`, Eq. 4.3 of Bahari et al.): $-\Delta u+\varepsilon u+G(u^*)$ with $\varepsilon=10^{-8}$, $G(v)=\big((\Delta v)^2+f/g(\nabla v)-\det\nabla^2v\big)^{1/2}$ and $u^*$ a frozen copy of $u$.

**Results.** None recorded; the target, the potential, the two transported meshes, the losses, $|T_A-T_B|$ and the round trip $T_A^{-1}(T_A(\mathbf x))$ are plotted.

---

## 2. Strong boundary condition on the square

`density_transport_2d_strong_bc.py`

**Problem.** Ring target on $(0,1)^2$.

**Method.** $T_{\text{post}}$ inside the residual, four level sets ($x$, $1-x$, $y$, $1-y$), $\varepsilon=0.012$; ICNN $[16]\times3$, 6000 points, 800 epochs.

**Results.** None recorded; source and target densities and the transported meshes are plotted.

---

## 3. Composition of two maps

`density_transport_2d_composed.py`

**Problem.** Spiral target on $(0,1)^2$, reached in two steps.

**Method.**

* $u_1$ (ICNN $[16]\times3$) trained on the Monge-Ampère equation, 500 epochs, then frozen.
* $u_2$ trained on the composed residual, 500 epochs:

$$
g\big(\nabla u_2(\nabla u_1(\mathbf x))\big)\,\det\nabla^2u_2(\nabla u_1(\mathbf x))\,\det\nabla^2u_1(\mathbf x)-f(\mathbf x)=0 .
$$

* Inverse map of $T=\nabla u_2\circ\nabla u_1$, then assembly as above.

**Results.** None recorded; source and target densities and the transported meshes are plotted.

---

## 4. Transport on the disk

`density_transport_2d_circle_weak_bc.py`, `density_transport_2d_circle_strong_bc.py`

**Problem.** Unit disk, three-ring target (`TEST_CASE="sech"` for Example 5.6 of Bahari et al.).

**Method.**

* Weak: ICNN $[12]\times5$, 8000 interior and 4000 boundary points, 800 epochs; $\varepsilon=0.05$ for the post-processing used by the inverse map.
* Strong: one level set $\phi=1-|\mathbf x|$; ICNN $[16]\times5$, 1000 epochs.
* Mesh: a squircle map sends a Cartesian mesh of the square onto the disk, composed with the learned map through `Mapping([sq_to_disk, T])`.

**Results.** None recorded; source and target densities and the transported meshes are plotted.

---

## See also

* `dg/classical_approach/general_elliptic/solve_2d_monge_ampere_picard.py`: the Picard iteration for Monge-Ampère by DG.

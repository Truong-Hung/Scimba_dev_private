# Graph-based operators on the lopsided domain

Graph networks on cell graphs of the lopsided domain of `../../mesh/irregular_domains.py`, in two modes: message passing along the mesh edges (GNN) or kernel integrals over physical balls with quadrature weights (GNO). The question each example asks is whether the trained network still works on a finer or a different mesh.

| file | operator | problem | read on |
|---|---|---|---|
| `gnn_lopsided_advection_diffusion.py` | `GraphNetwork`, GNN and GNO | $u_0\mapsto u(T)$, advected and diffused Gaussian | level 0, then level 1 |
| `gnn_unet_lopsided_laplacian.py` | `GraphUNet`, GNN and GNO | $f\mapsto u$, Poisson | levels 0-3, then 1-4 |
| `gno_unet_lopsided_perturbed_meshes.py` | `GraphUNet`, GNO | $f\mapsto u$, Poisson | jittered copies of the mesh |
| `lopsided_hierarchy.py` | helper | nested hierarchy of meshes of the lopsided domain | |
| `lopsided_laplacian_data.py` | helper | sources, batched P1 solve, error | |

## Common setting

**Meshes** (`lopsided_hierarchy.py`). Gmsh meshes the lopsided domain once, at the coarsest level; every finer level is an exact 1-to-4 split, so parent maps between levels are exact. The meshes are cached next to the file. Fields live at cell centres.

**Two modes.** A layer aggregates a message $\varphi$ over a neighbourhood, then applies a pointwise update $\gamma$ (residual MLP):

* `"gnn"`: the neighbourhood is the mesh edges. Its reach is a number of edges, so it shrinks when the mesh is refined: nothing makes it survive a change of mesh.
* `"gno"`: the neighbourhood is the ball $B(\mathbf x_i,r)$, and the sum is weighted by the cells' measures, a quadrature of $\int_{B}\kappa\,u$. The radius is physical, so the same weights apply on a finer mesh.

**Training.** Adam on 128 training and 32 test samples; relative $L^2$ errors are printed.

---

## 1. Advection-diffusion of a Gaussian

`gnn_lopsided_advection_diffusion.py`

**Problem.** A Gaussian of random centre, amplitude ($[0.5,1.5]$) and width ($\sigma_0\in[0.10,0.18]$), advected at $\mathbf v=(0.15,0.10)$ and diffused with $D=0.005$ for $T=1$, stays a Gaussian as long as it does not reach the wall (guaranteed by the draw of the centre):

$$
u(\mathbf x,T)=\frac{A\,\sigma_0^2}{\sigma_0^2+2DT}\exp\Big(-\frac{|\mathbf x-\mathbf x_0-\mathbf vT|^2}{2(\sigma_0^2+2DT)}\Big).
$$

The map $u_0\mapsto u(T)$ is a convolution with a shifted Gaussian: an exact, cheap first test of the graph layers.

**Method.** Every message type in both modes, width 16, 4 blocks, ball radius 0.13 (about as many neighbours as the edges on level 0), 1000 epochs; trained on level 0, then read on level 1 (four times finer). A wider GNO ($r=0.2$, 2000 epochs) is trained last.

**Results.** None recorded; a table gives, for each mode and message, the parameter count, the training time and the errors on levels 0 and 1, next to the identity predictor $u(T)=u_0$.

---

## 2. A four-level graph U-Net for the Laplacian

`gnn_unet_lopsided_laplacian.py`

**Problem.** $-\Delta u=f$ in the lopsided domain, $u=0$ on the wall, $f$ a mixture of 3 Gaussians, $u$ from a batched P1 finite-element solve; the data of `../discrete_no/gino_lopsided_laplacian.py`.

**Method.** `GraphUNet`: residual layers at every level, pooling down, unpooling up with skips. The inverse of $-\Delta$ is global, and the coarse levels give it a reach a chain of local layers would need a large depth for.

* `"gnn"`: edges in the layers, parenthood in the pooling.
* `"gno"`: balls in the layers, a spatial ball in the pooling, the radius doubling at each coarser level.

Trained on levels (0, 1, 2, 3), 400 epochs with cosine decay, then the same weights are read on levels (1, 2, 3, 4), each four times finer and never seen; the reference there is a finite-element solve on the finest mesh.

**Results** (recorded in the file; relative $L^2$ on the 32 test sources). ⚠ Measured on an earlier domain of similar size and shape, before the switch to the lopsided domain: to be rerun.

| levels | mode | training time | trained levels | one level finer |
|---|---|---|---|---|
| 4 | gnn | 93 s | 4.15e-01 | 4.28e-01 |
| 4 | gno | 333 s | 7.11e-02 | 9.95e-02 |
| 3 | gnn | 78 s | 2.56e-01 | 5.45e-01 |
| 3 | gno | 279 s | 1.99e-01 | 2.86e-01 |

The mean predictor is at 4.4e-01. The GNO holds under the change of mesh; the GNN stays at the level of the mean predictor. For comparison, the GINO of `gino_lopsided_laplacian.py` reached 2.3e-02 with 2.3M parameters, against 143k here.

---

## 3. One training mesh, a batch of perturbed meshes

`gno_unet_lopsided_perturbed_meshes.py`

**Problem.** The Poisson problem of section 2.

**Method.** The GNO U-Net of section 2 (levels 0-3) is trained on one mesh, then read on 4 copies whose interior nodes are jittered by up to 0.15 times the cell size (the wall does not move). Same topology, different geometry: `MeshData(capacity=...)` pads every mesh to the same sizes (padded nodes have zero measure), so all meshes and test sources are evaluated in one jitted `vmap`. The reference on each jittered mesh is its own P1 solve.

**Results.** None recorded; the error on each mesh is printed, and the padded and unpadded training meshes are checked to give the same output.

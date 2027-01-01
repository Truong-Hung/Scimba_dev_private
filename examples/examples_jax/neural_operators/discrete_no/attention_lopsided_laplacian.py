r"""Attention neural operators on the lopsided domain, as networks and as operators.

    -Delta u = f    in the lopsided domain,    u = 0 on its boundary

The domain is the lopsided D of ``mesh/irregular_domains.py`` and ``f`` a
random mixture of three Gaussians, the data of ``gino_lopsided_laplacian.py``
(a P1 finite-element solve, read at any point). Three architectures learn
``f |-> u``:

* the transformer neural operator (continuum self attention over the whole
  cloud, arXiv 2406.06486 sec. 4.2);
* its patched version (continuum patched attention, sec. 4.3): the patches are
  the macro-cells of a scimba macro-mesh of the domain, each sampled at the
  same Gauss-Legendre nodes of the reference square;
* Transolver (physics attention over learnt slices, arXiv 2402.02366).

Each is trained twice, in ``mode="nn"`` (every sum over points has one weight
per point, the networks of the papers) and in ``mode="no"`` (every sum is a
quadrature with the weights of the discretisation: the attention softmax,
the patch inner products, the slice averages and the instance norms).

All six are trained on one discretisation (49 macro-cells, 4x4 nodes each) and
then evaluated, without retraining, on two others:

* the same macro-cells with 6x6 nodes each (finer, other Gauss weights);
* another macro-mesh of the same domain (finer cells), for the two cloud
  networks only.

Only the ``"no"`` operators see the same integrals on all of them; the
``"nn"`` networks see sums whose meaning changes with the discretisation.

⚠ The patch transformer is not evaluated on the other macro-mesh: its
patches are part of the operator (attention runs between them), so a model
trained on one partition is not transferred to another one. What it may
change is the discretisation inside each patch, the 6x6 case.

Run:  python attention_lopsided_laplacian.py
"""

import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree

import scimba
from scimba_jax.mapping.macro_mesh import MacroMesh, macro_mesh_from_points
from scimba_jax.neural_operator.data_for_no.macro_patch_data import MacroPatchData
from scimba_jax.neural_operator.discrete_no.pointcloud_based.attention_no import (
    PatchTransformerNeuralOperator,
    TransformerNeuralOperator,
    Transolver,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.no_projectors import (
    NOProjector,
)
from scimba_jax.nonlinear_approximation.optimizers.schedules import CosineDecay

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parents[1] / "mesh"))
sys.path.insert(0, str(_HERE.parent / "graph_based"))
from irregular_domains import lopsided_wall  # noqa: E402
from lopsided_hierarchy import lopsided_arrays  # noqa: E402
from lopsided_laplacian_data import (  # noqa: E402
    FiniteElementSolver,
    draw_sources,
)

N_TRAIN, N_TEST = 1024, 64
BATCH_SIZE, LEARNING_RATE = 16, 3e-3
# Optimisation steps (one minibatch each, what ``project`` counts), with the
# cosine decay spanning them. The full transformer costs 0.6 s a step on a
# laptop CPU (attention over 784 points), the two others 0.06 s.
# ⚠ Measured on the patch transformer ("no"): 1000 steps with a decay set on
# 16 times more gave 8.9 %, 8000 steps with the decay on 8000 gave 3.0 %
# (256 sources) and 2.8 % (1024 sources); 1e-4 and 3e-4 were worse than 3e-3,
# a warmup too. The models underfitted, they did not diverge.
# Kept short (about 15 minutes for the six models): the errors are above what
# longer training reaches, the comparison of the two modes of one network holds.
N_STEPS = {"transformer": 500, "patch transformer": 2000, "transolver": 2000}
ARCHITECTURE = dict(d_model=32, n_layers=3, n_heads=4, norm="layer")
N_SLICES = 16


# ══════════════════════════════════════════════════════════════════════════════
# 1. Discretisations: macro-cells sampled at reference nodes
# ══════════════════════════════════════════════════════════════════════════════


def cached_macro_mesh(mesh_size: float) -> MacroMesh:
    """A P2 macro-mesh of the lopsided domain, meshed once and cached.

    Args:
        mesh_size: Gmsh's characteristic length.

    Returns:
        The macro-mesh.
    """
    cache = _HERE / f"macro_lopsided_p2_h{mesh_size}.npz"
    if not cache.exists():
        macro = macro_mesh_from_points(
            lopsided_wall(max_seg=0.05), order=2, mesh_size=mesh_size, smooth=True
        )
        np.savez_compressed(cache, nodes=macro.nodes, cells=macro.cells)
    stored = np.load(cache)
    return MacroMesh.from_lagrange(stored["nodes"], stored["cells"], order=2)


coarse_macro, fine_macro = cached_macro_mesh(0.45), cached_macro_mesh(0.3)
discretisations = {
    "trained (49 cells, 4x4)": MacroPatchData.from_macro_mesh(coarse_macro, 4),
    "6x6 nodes": MacroPatchData.from_macro_mesh(coarse_macro, 6),
    f"other mesh ({fine_macro.n_cells} cells, 4x4)": MacroPatchData.from_macro_mesh(
        fine_macro, 4
    ),
}
for name, patches in discretisations.items():
    area = float(scimba.xp.sum(patches.weights))
    print(
        f"{name:>28}: {patches.n_patches * patches.n_nodes:5d} points, area {area:.4f}"
    )
TRAINED = next(iter(discretisations))


# ══════════════════════════════════════════════════════════════════════════════
# 2. Data: one set of sources, read on every discretisation
# ══════════════════════════════════════════════════════════════════════════════

nodes, cells, _ = lopsided_arrays(n_levels=2, mesh_size=0.13)
fe_nodes, fe_cells = nodes[-1], cells[-1]
wall_tree = cKDTree(lopsided_wall())
sources = draw_sources(
    scimba.random.key(0),
    N_TRAIN + N_TEST,
    discretisations[TRAINED].flat_points(),
    wall_tree,
)

data = {}
for name, patches in discretisations.items():
    start = time.perf_counter()
    solver = FiniteElementSolver(fe_nodes, fe_cells, patches.flat_points())
    f, u = solver(*sources)
    shape = (f.shape[0], patches.n_patches, patches.n_nodes, 1)
    data[name] = (f.reshape(shape), u.reshape(shape))
    print(f"  data on {name}: {time.perf_counter() - start:.1f} s")

f_train, u_train = data[TRAINED]
F_SCALE = float(scimba.xp.max(scimba.xp.abs(f_train[:N_TRAIN])))
U_SCALE = float(scimba.xp.max(scimba.xp.abs(u_train[:N_TRAIN])))


def relative_error(predicted, truth, weights):
    """Relative L2 error per sample, integrated with the quadrature weights.

    Args:
        predicted: ``(batch, P, n, 1)``.
        truth: ``(batch, P, n, 1)``.
        weights: ``(P, n)``.

    Returns:
        ``(batch,)``.
    """
    w = weights[None, ..., None]
    return scimba.xp.sqrt(
        scimba.xp.sum(w * (predicted - truth) ** 2, axis=(1, 2, 3))
        / scimba.xp.sum(w * truth**2, axis=(1, 2, 3))
    )


# ══════════════════════════════════════════════════════════════════════════════
# 3. The three architectures, each as a network and as an operator
# ══════════════════════════════════════════════════════════════════════════════


def build(kind, mode, patches, key):
    """One model on the trained discretisation.

    Args:
        kind: ``"transformer"``, ``"patch transformer"`` or ``"transolver"``.
        mode: ``"nn"`` or ``"no"``.
        patches: the trained discretisation.
        key: a random state.

    Returns:
        The operator.
    """
    points, weights = patches.flat_points(), patches.flat_weights()
    if kind == "transformer":
        return TransformerNeuralOperator(
            points, weights, 1, 1, mode=mode, key=key, **ARCHITECTURE
        )
    if kind == "transolver":
        return Transolver(
            points, weights, 1, 1, n_slices=N_SLICES, mode=mode, key=key, **ARCHITECTURE
        )
    return PatchTransformerNeuralOperator(
        patches, 1, 1, mode=mode, key=key, **ARCHITECTURE
    )


def as_trained(kind, f):
    """Inputs in the layout of the model: flat cloud or patches."""
    return f if kind == "patch transformer" else f.reshape(f.shape[0], -1, 1)


@scimba.jit
def _predict_cloud(operator, f, points, weights):
    return scimba.vmap(lambda g: operator(g, points=points, weights=weights))(f)


@scimba.jit
def _predict_patches(operator, f, patches):
    return scimba.vmap(lambda g: operator(g, patches=patches))(f)


def predict(kind, operator, f, patches):
    """The model on any discretisation, without retraining.

    Args:
        kind: the architecture.
        operator: the trained model.
        f: sources ``(batch, P, n, 1)`` on ``patches``.
        patches: the discretisation.

    Returns:
        ``(batch, P, n, 1)``.
    """
    if kind == "patch transformer":
        return _predict_patches(operator, f, patches)
    flat = _predict_cloud(
        operator,
        f.reshape(f.shape[0], -1, 1),
        patches.flat_points(),
        patches.flat_weights(),
    )
    return flat.reshape(f.shape)


KINDS = ("transformer", "patch transformer", "transolver")
MODES = ("nn", "no")
errors, trained = {}, {}
for i, kind in enumerate(KINDS):
    for j, mode in enumerate(MODES):
        operator = build(
            kind, mode, discretisations[TRAINED], scimba.random.key(10 + i)
        )
        projector = NOProjector(
            operator,
            (
                as_trained(kind, f_train[:N_TRAIN] / F_SCALE),
                as_trained(kind, u_train[:N_TRAIN] / U_SCALE),
            ),
            learning_rate=LEARNING_RATE,
            schedule=CosineDecay(N_STEPS[kind], final_ratio=0.05),
        )
        start = time.perf_counter()
        _, projector = projector.project(
            scimba.random.key(20 + 2 * i + j),
            operator,
            N_STEPS[kind],
            batch_size=BATCH_SIZE,
            tqdm_desc=f"  {kind} ({mode})",
        )
        seconds = time.perf_counter() - start
        trained[kind, mode] = projector.operator
        print(f"  {kind} ({mode}): {operator.ndof()} parameters, {seconds:.0f} s")
        for name, patches in discretisations.items():
            if kind == "patch transformer" and patches.n_patches != (
                discretisations[TRAINED].n_patches
            ):
                continue  # another partition: not this operator's domain
            f, u = data[name]
            prediction = (
                predict(kind, projector.operator, f[N_TRAIN:] / F_SCALE, patches)
                * U_SCALE
            )
            errors[kind, mode, name] = float(
                scimba.xp.mean(relative_error(prediction, u[N_TRAIN:], patches.weights))
            )


# ══════════════════════════════════════════════════════════════════════════════
# 4. Results
# ══════════════════════════════════════════════════════════════════════════════

names = list(discretisations)
print("\nmean relative L2 error on the test sources\n")
print(f"{'':>24}" + "".join(f"{n:>30}" for n in names))
for kind in KINDS:
    for mode in MODES:
        row = "".join(
            f"{errors[kind, mode, n]:30.3e}"
            if (kind, mode, n) in errors
            else f"{'n/a':>30}"
            for n in names
        )
        print(f"{kind + ' (' + mode + ')':>24}{row}")

figure, axes = plt.subplots(2, 4, figsize=(17, 9), constrained_layout=True)
wall = np.vstack([lopsided_wall(), lopsided_wall()[:1]])
show = names[1]  # a discretisation every model accepts
patches = discretisations[show]
f, u = data[show]
points = np.asarray(patches.flat_points())
truth = np.asarray(u[N_TRAIN]).ravel()
panels = [
    ("f", np.asarray(f[N_TRAIN]).ravel(), "viridis"),
    ("u (FEM)", truth, "viridis"),
]
for kind in KINDS:
    for mode in MODES:
        prediction = predict(
            kind, trained[kind, mode], f[N_TRAIN : N_TRAIN + 1] / F_SCALE, patches
        )
        panels.append(
            (
                f"{kind} ({mode}) - u",
                np.asarray(prediction[0] * U_SCALE).ravel() - truth,
                "RdBu_r",
            )
        )
limit = max(np.max(np.abs(v)) for title, v, cmap in panels[2:])
for axis, (title, values, cmap) in zip(axes.ravel(), panels, strict=True):
    kwargs = dict(vmin=-limit, vmax=limit) if cmap == "RdBu_r" else {}
    scatter = axis.scatter(
        points[:, 0], points[:, 1], c=values, s=4, cmap=cmap, **kwargs
    )
    axis.plot(wall[:, 0], wall[:, 1], "k-", lw=0.8)
    axis.set_title(title, fontsize=10)
    axis.set_aspect("equal")
    axis.set_xticks([])
    axis.set_yticks([])
    figure.colorbar(scatter, ax=axis, shrink=0.7)
figure.suptitle(f"zero-shot on {show}: errors of the six models on one test source")
output = _HERE / "attention_lopsided_laplacian.png"
figure.savefig(output, dpi=120)
print(f"\nSaved {output}")
plt.show()

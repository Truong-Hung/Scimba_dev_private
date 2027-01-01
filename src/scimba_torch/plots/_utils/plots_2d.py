"""Plot functions for 2D (geometric dim) spaces."""

import numpy as np
import torch

from scimba_common.plots._utils.plots_2d import (
    _get_mesh_and_mask_and_labels_for_2d_plot,
)
from scimba_torch.geometry.regularized_sdf_projectors import RegularizedSdfProjector
from scimba_torch.utils.scimba_tensors import LabelTensor


def _plot_2x_regularized_sdf_projector(
    fig,
    rsdfproj: RegularizedSdfProjector,
    **kwargs,
):
    n_visu = kwargs.get("n_visu", 512)
    n_exact = kwargs.get("n_exact", 2000)
    tol = kwargs.get("tol_implicit_plot", 1e-3)
    colormap = kwargs.get("colormap", "turbo")

    bounding_box = rsdfproj.geometric_domain.bounds.cpu().detach().numpy()

    if rsdfproj.domain_sampler.from_sample:
        points_ex = rsdfproj.domain_sampler.points
        normals_ex = rsdfproj.domain_sampler.normals
    else:
        points_ex, normals_ex = rsdfproj.domain_sampler.bc_sample(n_exact)
        points_ex = points_ex.x
        normals_ex = normals_ex.x

    # compute approximated points of the bc
    _, xy, _, xyl = _get_mesh_and_mask_and_labels_for_2d_plot(
        rsdfproj.geometric_domain, n_visu
    )
    xy_tensor = LabelTensor(
        torch.tensor(xy, dtype=torch.double), torch.tensor(xyl, dtype=torch.int32)
    )
    mu_tensor = LabelTensor(
        torch.ones(xy_tensor.x.shape[0], 0, dtype=torch.double)
    )  # Assuming mu is a constant tensor of ones
    phi = rsdfproj.space.evaluate(xy_tensor, mu_tensor)
    phi = phi.get_components()[:, 0].cpu().detach().numpy()
    x_ap, y_ap = xy[np.abs(phi) < tol].T
    x_ex, y_ex = points_ex.cpu().detach().numpy().T
    nblines, nbcols = 1, 3

    # axe_index = 1
    # axe = fig.add_subplot(nblines, nbcols, axe_index)
    # # Plot exact boundary points
    # axe.scatter(x_ex, y_ex, s=1, label="Exact BC")
    # axe.scatter(x_ap, y_ap, s=1, color="orange", linewidths=1.5, label="Approx. BC")
    # axe.set_title("Exact and approached boundary points")
    # axe.set_xlim(bounding_box[0][0], bounding_box[0][1])
    # axe.set_ylim(bounding_box[1][0], bounding_box[1][1])
    # axe.legend()

    axe_index = 2
    axe = fig.add_subplot(nblines, nbcols, axe_index)

    xy_tensor = LabelTensor(points_ex)
    xy_tensor.x.requires_grad = True
    mu_tensor = LabelTensor(torch.ones(xy_tensor.x.shape[0], 0, dtype=torch.double))
    phi = rsdfproj.space.evaluate(xy_tensor, mu_tensor)
    phi_np = phi.get_components()[:, 0].cpu().detach().numpy()
    max_phi = np.max(np.abs(phi_np))
    mean_phi = np.mean(np.abs(phi_np))

    im = axe.scatter(
        x_ex, y_ex, c=np.abs(phi_np), s=1.5, cmap=colormap, label="exact bound. pnts"
    )
    axe.scatter(x_ap, y_ap, color="grey", s=1, alpha=0.5, label="approx bound. pnts")
    fig.colorbar(im, ax=axe)
    axe.set_title("Max phi: %.2e, Mean phi: %.2e" % (max_phi, mean_phi))
    axe.set_xlim(bounding_box[0][0], bounding_box[0][1])
    axe.set_ylim(bounding_box[1][0], bounding_box[1][1])
    axe.set_aspect("equal")
    axe.legend()

    axe_index = 3
    axe = fig.add_subplot(nblines, nbcols, axe_index)

    # Compute the gradient of the levelset function at the exact boundary
    phi_x, phi_y = rsdfproj.space.grad(phi, xy_tensor)
    phi_x_np = phi_x[:, 0].cpu().detach().numpy()
    phi_y_np = phi_y[:, 0].cpu().detach().numpy()

    n_x, n_y = normals_ex.cpu().detach().numpy().T

    axe.scatter(
        x_ex,
        y_ex,
        s=1,
        # label="Exact boundary points"
    )
    axe.quiver(
        x_ex[::20],
        y_ex[::20],
        n_x[::20],
        n_y[::20],
        color="red",
        label="exact",
        alpha=0.5,
    )
    axe.quiver(
        x_ex[::20],
        y_ex[::20],
        phi_x_np[::20],
        phi_y_np[::20],
        color="blue",
        label="approximated",
        alpha=0.5,
    )
    axe.set_title("normals at the exact boundary")
    axe.set_aspect("equal")
    axe.set_xlim(bounding_box[0][0], bounding_box[0][1])
    axe.set_ylim(bounding_box[1][0], bounding_box[1][1])
    axe.legend()

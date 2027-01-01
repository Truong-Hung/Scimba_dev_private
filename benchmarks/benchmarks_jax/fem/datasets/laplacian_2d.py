from benchopt import BaseDataset

import scimba
from scimba_jax.mapping.mapping import InvertibleFunction
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)

physical_dim = 2
out_dim = 1


def u_exact_fn(x):
    return (
        scimba.xp.sin(scimba.xp.pi * x[0]) * scimba.xp.sin(scimba.xp.pi * x[1])
    ).reshape(out_dim)


def dirichlet_bc(__x):
    return scimba.xp.zeros(out_dim)


class Dataset(BaseDataset):
    name = "laplacian_2d"

    def get_data(self):
        pde = LaplacianWeakForm(
            dim=physical_dim,
            f=lambda x: 2
            * scimba.xp.pi**2
            * scimba.xp.sin(scimba.xp.pi * x[0])
            * scimba.xp.sin(scimba.xp.pi * x[1]),
        )

        mapping_id = InvertibleFunction(lambda x: x, lambda y: y)

        args_for_init = {}
        args_for_run = {}

        return dict(
            pde=pde,
            u_exact_fn=u_exact_fn,
            dirichlet_bc=dirichlet_bc,
            physical_dim=physical_dim,
            out_dim=out_dim,
            mapping_id=mapping_id,
            args_for_init=args_for_init,
            args_for_run=args_for_run,
        )

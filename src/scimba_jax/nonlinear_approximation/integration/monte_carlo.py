"""Monte Carlo integration methods for volumetric and surfacic domains.

Every sampler builds a fixed-size sampling function (``build_*_func``), traced
by the training loops; ``sample`` / ``bc_sample`` run it under ``jit``.
"""

from __future__ import annotations

import math
from copy import deepcopy
from typing import Callable, Sequence
from warnings import warn

import scimba
from scimba_jax.domains.meshless_domains.base import SurfacicDomain, VolumetricDomain
from scimba_jax.nonlinear_approximation.integration.data_sampler import (
    BatchedDataSampler,
    DataSampler,
    get_indexes,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo_box import (
    BoxSampler,
    CompiledSampler,
    _check_n_argument,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo_parameters import (
    UniformParametricSampler,
    UniformVelocitySampler,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo_time import (
    UniformTimeSampler,
)
from scimba_jax.physical_models.abstract_physical_model import (
    AbstractPhysicalModel,
)
from scimba_jax.physical_models.abstract_residuals import DataResidual
from scimba_jax.utils.model_type import check_model_type, get_var_dict
from scimba_jax.utils.scimba_pytree import ScimbaPytree

NDARRAY_TYPE = scimba.xp.ndarray
KEY_TYPE = scimba.xp.ndarray
SAMPLE_TYPE = dict[str, tuple[NDARRAY_TYPE, ...]]
GROUP_SAMPLE_TYPE = dict[str, dict[str, tuple[NDARRAY_TYPE, ...]]]
SAMPLE_FUNC_TYPE = Callable[[KEY_TYPE], tuple[KEY_TYPE, SAMPLE_TYPE]]

DEFAULT_N_COLLOC: int = 1000
DEFAULT_N_BC_COLLOC: int = 1000
DEFAULT_N_IC_COLLOC: int = 1000
DEFAULT_N_DL_COLLOC: int = 1000

#: Points drawn in the bounding box to estimate the fraction inside a domain.
N_VOLUME_ESTIMATION: int = 10_000


class VolumetricSampler(CompiledSampler):
    """Samples points uniformly within a volumetric domain, by rejection in its box.

    Args:
        domain: The volumetric domain being sampled.
        key_for_volume_estimation: The key of the volume estimate
            (``scimba.random.key(0)`` if None).


    Raises:
        ValueError: If the estimated volume of the domain is zero.
    """

    def __init__(
        self,
        domain: VolumetricDomain,
        key_for_volume_estimation: KEY_TYPE | None = None,
    ):
        self.domain = domain  #: The volumetric domain being sampled.
        self.base_sampler = BoxSampler(domain.bounds)  #: Sampler of the bounds.

        key = (
            scimba.random.key(0)
            if key_for_volume_estimation is None
            else key_for_volume_estimation
        )
        draw = self.base_sampler.build_sample_func(N_VOLUME_ESTIMATION)
        # Eager on purpose: a jit of a fresh closure compiled one program per
        # sampler built (534 compiles, 43 s over a 17-file test sample), while
        # the eager ops act on the fixed N_VOLUME_ESTIMATION shape and are
        # shared by every sampler of the process after the first one.
        count = scimba.xp.sum(domain.is_inside(draw(key)[1]))
        fraction = float(count) / N_VOLUME_ESTIMATION
        #: Estimated fraction of the bounds inside the domain, with a 5 % margin.
        self.percent_in: float = 1.0 if fraction >= 1.0 else 0.95 * fraction
        if self.percent_in == 0:
            raise ValueError("the estimated volume of the domain is too small ")
        if self.percent_in < 0.1:
            msg = f"the domain {domain.domain_type} is small compared to its bounds"
            warn(msg, UserWarning, stacklevel=2)

    def build_sample_func(
        self, n: int
    ) -> Callable[[KEY_TYPE], tuple[KEY_TYPE, NDARRAY_TYPE]]:
        """Construct a sampling function with fixed n.

        A batch of the box is drawn and its inside points moved first, until
        at least ``n`` are inside; the points are then mapped.

        Args:
            n: Number of points to sample.

        Returns:
            A sampling function ``key -> (key, points)``, points ``(n, dim)``.
        """
        _check_n_argument(n)
        draw = self.base_sampler.build_sample_func(
            math.ceil(n / (self.percent_in * 0.9))
        )
        domain = self.domain

        def inside_first(key: KEY_TYPE) -> tuple[KEY_TYPE, NDARRAY_TYPE, NDARRAY_TYPE]:
            key, pts = draw(key)
            outside = scimba.xp.logical_not(domain.is_inside(pts)).reshape(-1)
            order = scimba.xp.argsort(
                scimba.xp.astype(outside, scimba.xp.int8), stable=True
            )
            return key, pts[order], scimba.xp.sum(scimba.xp.logical_not(outside))

        if self.percent_in == 1.0:
            # Every estimation point fell inside (a box, its own bounds): one
            # draw, its 11 % margin far above the excluded fraction (below
            # ~3e-4 for 10 000 points inside), and no loop. A while_loop also
            # keeps torch.compile from caching the program (Inductor cannot
            # cache a graph holding one: 157 s of codegen at every run of the
            # strong-residual FNO example).
            def sample_func(key: KEY_TYPE) -> tuple[KEY_TYPE, NDARRAY_TYPE]:
                key, pts, _ = inside_first(key)
                return key, domain.mapping(pts[:n])

            return sample_func

        def sample_func(key: KEY_TYPE) -> tuple[KEY_TYPE, NDARRAY_TYPE]:
            key, pts, _ = scimba.lax.while_loop(
                lambda state: state[2] < n,
                lambda state: inside_first(state[0]),
                inside_first(key),
            )
            return key, domain.mapping(pts[:n])

        return sample_func


class SurfacicSampler(CompiledSampler):
    """Samples a surface through a volumetric sampler of its parametric domain.

    Args:
        domain: The surface domain to be sampled.
    """

    def __init__(self, domain: SurfacicDomain):
        self.domain = domain  #: The surface domain to sample from.
        #: A sampler for the parametric domain.
        self.base_sampler = VolumetricSampler(self.domain.parametric_domain)

    def build_sample_func(
        self, n: int
    ) -> Callable[[KEY_TYPE], tuple[KEY_TYPE, NDARRAY_TYPE, NDARRAY_TYPE]]:
        """Construct a sampling function with fixed n.

        Args:
            n: Number of points to sample.

        Returns:
            A sampling function ``key -> (key, points, normals)``.
        """
        parametric_sample_func = self.base_sampler.build_sample_func(n)

        def sample_func(
            key: KEY_TYPE,
        ) -> tuple[KEY_TYPE, NDARRAY_TYPE, NDARRAY_TYPE]:
            key, parametric_points = parametric_sample_func(key)
            points = self.domain.surface_o_mapping(parametric_points)
            normals = self.domain.compute_normals(parametric_points)
            return key, points, normals

        return sample_func

    def sample(
        self, key: KEY_TYPE, n: int, compute_normals: bool = True
    ) -> tuple[KEY_TYPE, NDARRAY_TYPE, NDARRAY_TYPE]:
        """Samples points on the surface.

        Args:
            key: a PRNG state.
            n: The number of points to sample.
            compute_normals: If False, the normals returned are zeros.

        Returns:
            A PRNG state, the points ``(n, d)`` and the normals ``(n, d)``.
        """
        key, points, normals = super().sample(key, n)
        return key, points, normals if compute_normals else scimba.xp.zeros_like(points)


DICT_OF_SAMPLERS_TYPE = (
    dict[str, SurfacicSampler]
    | dict[str, VolumetricSampler]
    | dict[str, DataSampler]
    | dict[str, BatchedDataSampler]
)


def _build_n_dict(
    n: int,
    dict_of_samplers: DICT_OF_SAMPLERS_TYPE,
) -> dict[str, int]:
    """``n`` split as evenly as possible between the samplers, by label."""
    p = len(dict_of_samplers)
    if p == 0:
        return {}
    q, r = n // p, n % p
    return {label: q + int(i < r) for i, label in enumerate(dict_of_samplers)}


class DomainSampler(CompiledSampler):
    """A sampler for volumetric domains with support for subdomains, holes, and BCs.

    The interior is sampled per subdomain (the main domain minus its
    subdomains, then each subdomain), the boundary per boundary group.

    Args:
        domain: The volumetric domain to sample.
        **kwargs: Additional configuration options including:

            - main_domain_fully_covered: the subdomains cover the main domain.
            - pre_sampling / bc_pre_sampling: draw once, then resample from it.
            - npoint_pre_sampling / bc_npoint_pre_sampling: pre-sampled points
              (100 000 by default).
            - pre_sampling_state: the key of the pre-sampling.

    Raises:
        ValueError: If domain is not a main domain.
    """

    def __init__(self, domain: VolumetricDomain, **kwargs):
        if not domain.is_main_domain:
            raise ValueError("domain must be a main domain")

        self.domain = domain
        self.main_domain_fully_covered = kwargs.get("main_domain_fully_covered", False)

        # The boundaries first: `get_all_bc_domains` fills the domain's lazy
        # list on its first call, so the copies below must see it filled, or
        # two samplers built alike on one domain differ (empty list in the
        # first one's copy) and never share their compiled sampling program.
        self.bc_domains: list[SurfacicDomain] = []
        try:
            bc_domains = domain.get_all_bc_domains()
            assert isinstance(bc_domains, tuple)
            self.bc_domains = sum(bc_domains, [])
        except NotImplementedError:
            warn("the domain does not have boundary conditions", stacklevel=2)

        self.in_samplers: dict[str, VolumetricSampler] = {}
        if not self.main_domain_fully_covered:
            main_domain_without_subdomains = deepcopy(domain)
            for subdomain in domain.list_subdomains:
                main_domain_without_subdomains.add_hole(subdomain)
            self.in_samplers[domain.get_label()] = VolumetricSampler(
                main_domain_without_subdomains
            )
        for subdomain in domain.list_subdomains:
            subdomain_without_holes = deepcopy(subdomain)
            subdomain_without_holes.is_main_domain = True
            subdomain_without_holes.list_subdomains = []
            subdomain_without_holes.list_holes = domain.list_holes
            self.in_samplers[subdomain.get_label()] = VolumetricSampler(
                subdomain_without_holes
            )

        self.bc_samplers: dict[str, dict[str, SurfacicSampler]] = {
            group_name: {
                bc_d.get_label(): SurfacicSampler(bc_d)
                for bc_d in self.bc_domains
                if any(key in bc_d.get_label() for key in keys)
            }
            for group_name, keys in domain.boundaries.items()
        }

        self.pre_sampling = kwargs.get("pre_sampling", False)
        self.bc_pre_sampling = kwargs.get("bc_pre_sampling", False)
        self.npoints_pre_sampling = self.check_and_format_sample_n_argument(
            kwargs.get("npoint_pre_sampling", 100000)
        )
        self.bc_npoints_pre_sampling = self.check_and_format_bc_sample_n_argument(
            kwargs.get("bc_npoint_pre_sampling", 100000)
        )
        key = kwargs.get("pre_sampling_state", scimba.random.key(0))

        if self.pre_sampling:
            key, self.pts = scimba.jit(
                self._new_points_func(self.npoints_pre_sampling)
            )(key)
        if self.bc_pre_sampling:
            key, self.bc_pts_nrs = scimba.jit(
                self._new_bc_points_func(self.bc_npoints_pre_sampling)
            )(key)

    # -- Point counts ---------------------------------------------------------

    def build_n_dict_of_dict_from_int(self, n: int) -> dict[str, dict[str, int]]:
        """``n`` split as evenly as possible between every boundary domain.

        Args:
            n: The total number of boundary points.

        Returns:
            The numbers of points by group, then by boundary label.
        """
        n_bc = sum(len(samplers) for samplers in self.bc_samplers.values())
        if n_bc == 0:
            return {}
        q, r = n // n_bc, n % n_bc
        n_dict_of_dict = {}
        for label, samplers in self.bc_samplers.items():
            rr = min(len(samplers), r)
            n_dict_of_dict[label] = _build_n_dict(len(samplers) * q + rr, samplers)
            r -= rr
        return n_dict_of_dict

    def check_and_format_sample_n_argument(
        self, n: int | dict[str, int]
    ) -> dict[str, int]:
        """Checks and formats the `n` argument of the `sample` method.

        Args:
            n: Number of points to sample, in total or by subdomain label.

        Returns:
            The numbers of points by subdomain label.

        Raises:
            ValueError: The labels of the dict differ from the subdomains'.
        """
        if isinstance(n, int):
            return _build_n_dict(n, self.in_samplers)
        if set(n) != set(self.in_samplers):
            raise ValueError("the dict of numbers of points to sample is missing keys")
        return n

    def check_and_format_bc_sample_n_argument(
        self, n: int | dict[str, int | dict[str, int]]
    ) -> dict[str, dict[str, int]]:
        """Checks and formats the `n` argument of the `bc_sample` method.

        Args:
            n: Number of points to sample, in total, by group, or by group and
                boundary label.

        Returns:
            The numbers of points by group, then by boundary label.

        Raises:
            ValueError: Some keys are missing in the input dictionary.
        """
        if isinstance(n, int):
            return self.build_n_dict_of_dict_from_int(n)
        msg = "the dict of numbers of points to sample is missing keys"
        if any(label not in n for label in self.bc_samplers):
            raise ValueError(msg)
        n_dict_of_dict: dict[str, dict[str, int]] = {}
        for label, samplers in self.bc_samplers.items():
            n_label = n[label]
            if isinstance(n_label, dict):
                if any(bc_label not in n_label for bc_label in samplers):
                    raise ValueError(msg)
                n_dict_of_dict[label] = n_label
            else:
                n_dict_of_dict[label] = _build_n_dict(n_label, samplers)
        return n_dict_of_dict

    # -- Interior ---------------------------------------------------------------

    def _new_points_func(self, n: dict[str, int]) -> SAMPLE_FUNC_TYPE:
        """New points of every subdomain, ``{label: (points,)}``."""
        funcs = {
            label: sampler.build_sample_func(n[label])
            for label, sampler in self.in_samplers.items()
        }

        def sample_func(key: KEY_TYPE) -> tuple[KEY_TYPE, SAMPLE_TYPE]:
            samples: SAMPLE_TYPE = {}
            for label, func in funcs.items():
                key, points = func(key)
                samples[label] = (points,)
            return key, samples

        return sample_func

    def _pre_sampled_points_func(self, n: dict[str, int]) -> SAMPLE_FUNC_TYPE:
        """Points drawn from the pre-sampled ones, ``{label: (points,)}``."""

        def sample_func(key: KEY_TYPE) -> tuple[KEY_TYPE, SAMPLE_TYPE]:
            samples: SAMPLE_TYPE = {}
            for label in self.in_samplers:
                key, idx = get_indexes(key, self.npoints_pre_sampling[label], n[label])
                samples[label] = (self.pts[label][0][idx],)
            return key, samples

        return sample_func

    def build_sample_func(self, n: int | dict[str, int]) -> SAMPLE_FUNC_TYPE:
        """Construct a sampling function of the interior with fixed n.

        Args:
            n: Number of points to sample, in total or by subdomain label.

        Returns:
            A sampling function ``key -> (key, {label: (points,)})``.
        """
        n_dict = self.check_and_format_sample_n_argument(n)
        if self.pre_sampling:
            return self._pre_sampled_points_func(n_dict)
        return self._new_points_func(n_dict)

    # -- Boundary ---------------------------------------------------------------

    def _new_bc_points_func(self, n: dict[str, dict[str, int]]) -> Callable:
        """New points and normals of every boundary, by group then label."""
        funcs = {
            group: {
                label: sampler.build_sample_func(n[group][label])
                for label, sampler in samplers.items()
            }
            for group, samplers in self.bc_samplers.items()
        }

        def sample_func(key: KEY_TYPE) -> tuple[KEY_TYPE, GROUP_SAMPLE_TYPE]:
            samples: GROUP_SAMPLE_TYPE = {}
            for group, group_funcs in funcs.items():
                samples[group] = {}
                for label, func in group_funcs.items():
                    key, points, normals = func(key)
                    samples[group][label] = (points, normals)
            return key, samples

        return sample_func

    def _pre_sampled_bc_points_func(self, n: dict[str, dict[str, int]]) -> Callable:
        """Points and normals drawn from the pre-sampled ones, by group then label."""

        def sample_func(key: KEY_TYPE) -> tuple[KEY_TYPE, GROUP_SAMPLE_TYPE]:
            samples: GROUP_SAMPLE_TYPE = {}
            for group, samplers in self.bc_samplers.items():
                samples[group] = {}
                for label in samplers:
                    key, idx = get_indexes(
                        key, self.bc_npoints_pre_sampling[group][label], n[group][label]
                    )
                    pre_sampled = self.bc_pts_nrs[group][label]
                    samples[group][label] = tuple(a[idx] for a in pre_sampled)
            return key, samples

        return sample_func

    def build_bc_sample_func(
        self, n: int | dict[str, int | dict[str, int]]
    ) -> SAMPLE_FUNC_TYPE:
        """Construct a sampling function of the boundaries with fixed n.

        Args:
            n: Number of points to sample, in total, by group, or by group and
                boundary label.

        Returns:
            A sampling function ``key -> (key, {group: (points, normals)})``.
        """
        n_dict_of_dict = self.check_and_format_bc_sample_n_argument(n)
        if self.bc_pre_sampling:
            per_boundary = self._pre_sampled_bc_points_func(n_dict_of_dict)
        else:
            per_boundary = self._new_bc_points_func(n_dict_of_dict)

        def sample_func(key: KEY_TYPE) -> tuple[KEY_TYPE, SAMPLE_TYPE]:
            key, samples = per_boundary(key)
            return key, {
                group: tuple(
                    scimba.xp.concatenate(
                        [s[i] for s in group_samples.values()], axis=0
                    )
                    for i in (0, 1)
                )
                for group, group_samples in samples.items()
            }

        return sample_func

    def bc_sample(
        self, key: KEY_TYPE, n: int | dict[str, int | dict[str, int]]
    ) -> tuple[KEY_TYPE, SAMPLE_TYPE]:
        """Samples `n` points from the boundary domains.

        Args:
            key: a PRNG state.
            n: Number of points to sample, in total, by group, or by group and
                boundary label.

        Returns:
            A PRNG state and ``{group: (points, normals)}``.
        """
        return self._compiled(self.build_bc_sample_func, n)(key)


SAMPLER_TYPE = (
    DomainSampler
    | UniformParametricSampler
    | UniformTimeSampler
    | UniformVelocitySampler
)


class TensorizedSampler(ScimbaPytree, CompiledSampler):
    """A sampler that combines multiple samplers for tensorized sampling.

    A pytree: the data of ``data_samplers`` are its traced leaves, the rest is
    static and compared by value (integration NOTES).

    Args:
        list_sampler: One sampler per variable of ``model_type``.
        model_type: A string indicating the model type. Defaults to "x_mu".
        bc: Whether to sample boundary conditions. Defaults to True.
        ic: Whether to sample initial conditions. Defaults to True.
        data_samplers: A dictionary of data samplers. Defaults to an empty dictionary.
        batched_data_samplers: A dict. of batched data samplers. Defaults to empty dict.
        domain_vars: The variable of ``model_type`` sampled by a
            ``DomainSampler`` (``["x"]`` by default, ``[]`` for none); at most one.

    Raises:
        ValueError: if no DomainSampler in list_sampler, or if more than one
            domain_vars entry is given, or if data_samplers contains incorrect
            values.
    """

    # The per-count compiled functions (`CompiledSampler`): a cache, not a field.
    _scimba_transient_fields = ("_compiled_cache",)

    def __init__(
        self,
        list_sampler: Sequence[SAMPLER_TYPE],
        model_type: str = "x_mu",
        bc: bool = True,
        ic: bool = True,
        data_samplers: dict[str, DataSampler | DataResidual] = {},
        batched_data_samplers: dict[str, BatchedDataSampler] = {},
        domain_vars: list[str] = ["x"],
    ):
        self.list_sampler = list(list_sampler)  #: A list of samplers to combine.
        self.n_sampler = len(list_sampler)  #: Number of samplers in the list.

        if len(domain_vars) > 1:
            raise ValueError(
                f"domain_vars supports at most one variable, got {domain_vars!r}"
            )
        self._domain_var = domain_vars[0] if domain_vars else None

        check_model_type(model_type, "model_type")
        self.argnums = get_var_dict(model_type)
        has_domain = self._domain_var in self.argnums
        if has_domain and not isinstance(self._domain_sampler, DomainSampler):
            raise ValueError(
                "The %d-th sampler must be a DomainSampler"
                % self.argnums[self._domain_var]
            )
        if "t" in self.argnums and not isinstance(
            self.list_sampler[self.argnums["t"]], UniformTimeSampler
        ):
            raise ValueError(
                "The %d-th sampler must be a UniformTimeSampler" % self.argnums["t"]
            )

        self.indices_other = [
            i
            for i in range(self.n_sampler)
            if not (has_domain and i == self.argnums[self._domain_var])
        ]
        self.bc = bc and has_domain
        self.ic = ic and ("t" in self.argnums)

        self.data_samplers = {}
        for key, val in data_samplers.items():
            if isinstance(val, DataResidual):
                self.data_samplers[key] = DataSampler(val)
            elif isinstance(val, DataSampler):
                self.data_samplers[key] = val
            else:
                raise ValueError(
                    "data_samplers must be a dict of DataResidual or DataSampler"
                )
        self.batched_data_samplers = batched_data_samplers

    @property
    def _domain_sampler(self) -> DomainSampler:
        """The sampler of the domain variable."""
        return self.list_sampler[self.argnums[self._domain_var]]

    def set_batched_data_samplers(self, data_residuals: dict[str, DataResidual]):
        """Sets the batched_data_samplers attribute.

        Args:
            data_residuals: the dictionary of batched data residuals.
        """
        self.batched_data_samplers = {
            key: BatchedDataSampler(val) for key, val in data_residuals.items()
        }

    def renew_sampler(self, new_sampler: SAMPLER_TYPE, sampler_kind: str):
        """Replace the sampler of one variable.

        Args:
            new_sampler: The new sampler to use.
            sampler_kind: The variable, one of the model type's ("x", "t", ...).

        Raises:
            ValueError: incorrect arguments.
        """
        if sampler_kind not in self.argnums:
            raise ValueError(f"sampler_kind must be one of {list(self.argnums.keys())}")
        samplers = list(self.list_sampler)
        samplers[self.argnums[sampler_kind]] = new_sampler
        # assigned, not changed in place: the pytree's caches are dropped
        self.list_sampler = samplers
        self.__dict__.pop("_compiled_cache", None)

    # -- Building blocks --------------------------------------------------------

    def _with_other_variables(
        self, domain_func: SAMPLE_FUNC_TYPE, n_dict: dict[str, int]
    ) -> SAMPLE_FUNC_TYPE:
        """Complete each sample of the domain variable with the other variables."""
        i_domain = self.argnums[self._domain_var]
        funcs = {
            label: [
                (i < i_domain, self.list_sampler[i].build_sample_func(n_dict[label]))
                for i in self.indices_other
            ]
            for label in n_dict
        }

        def sample_func(key: KEY_TYPE) -> tuple[KEY_TYPE, SAMPLE_TYPE]:
            key, samples = domain_func(key)
            completed: SAMPLE_TYPE = {}
            for label, sample in samples.items():
                before, after = (), ()
                for is_before, func in funcs[label]:
                    key, other = func(key)
                    if is_before:
                        before += (other,)
                    else:
                        after += (other,)
                completed[label] = before + tuple(sample) + after
            return key, completed

        return sample_func

    def build_in_sample_func(self, n: int | dict[str, int]) -> SAMPLE_FUNC_TYPE:
        """Build a sampling function of the interior for fixed n.

        Args:
            n: The number of points, in total or by subdomain label.

        Returns:
            A sampling function ``key -> (key, {label: samples})``.
        """
        if self._domain_var not in self.argnums:
            assert isinstance(n, int)
            funcs = [sampler.build_sample_func(n) for sampler in self.list_sampler]

            def sample_func(key: KEY_TYPE) -> tuple[KEY_TYPE, SAMPLE_TYPE]:
                samples = ()
                for func in funcs:
                    key, sample = func(key)
                    samples += (sample,)
                return key, {"interior": samples}

            return sample_func

        domain_sampler = self._domain_sampler
        n_dict = domain_sampler.check_and_format_sample_n_argument(n)
        return self._with_other_variables(domain_sampler.build_sample_func(n), n_dict)

    def build_bc_sample_func(
        self, n: int | dict[str, int | dict[str, int]]
    ) -> SAMPLE_FUNC_TYPE:
        """Build a sampling function of the boundaries for fixed n.

        Args:
            n: The number of boundary points (see ``DomainSampler.bc_sample``).

        Returns:
            A sampling function ``key -> (key, {group: samples})``.
        """
        domain_sampler = self._domain_sampler
        n_dict_of_dict = domain_sampler.check_and_format_bc_sample_n_argument(n)
        n_dict = {label: sum(ns.values()) for label, ns in n_dict_of_dict.items()}
        return self._with_other_variables(
            domain_sampler.build_bc_sample_func(n), n_dict
        )

    def in_sample(
        self, key: KEY_TYPE, n: int | dict[str, int]
    ) -> tuple[KEY_TYPE, SAMPLE_TYPE]:
        """Samples the interior.

        Args:
            key: a PRNG state.
            n: The number of points, in total or by subdomain label.

        Returns:
            A PRNG state and the samples by label.
        """
        return self._compiled(self.build_in_sample_func, n)(key)

    def bc_sample(
        self, key: KEY_TYPE, n: int | dict[str, int | dict[str, int]]
    ) -> tuple[KEY_TYPE, SAMPLE_TYPE]:
        """Samples the boundaries, with their normals.

        Args:
            key: a PRNG state.
            n: The number of boundary points.

        Returns:
            A PRNG state and the samples by boundary group.
        """
        return self._compiled(self.build_bc_sample_func, n)(key)

    # -- Everything -------------------------------------------------------------

    def build_sample_func(
        self,
        n: int | dict[str, int] = DEFAULT_N_COLLOC,
        n_bc: int | dict[str, int | dict[str, int]] = DEFAULT_N_BC_COLLOC,
        n_ic: int | dict[str, int] = DEFAULT_N_IC_COLLOC,
        n_dl: int | dict[str, int] = DEFAULT_N_DL_COLLOC,
    ) -> SAMPLE_FUNC_TYPE:
        """Construct a sampling function of the interior, boundaries and data.

        Args:
            n: Number of collocation points.
            n_bc: Number of boundary collocation points.
            n_ic: Number of initial collocation points.
            n_dl: Number of data collocation points.

        Returns:
            A sampling function.
        """
        funcs = [self.build_in_sample_func(n)]
        if self.bc:
            funcs.append(self.build_bc_sample_func(n_bc))
        if self.ic:
            ic_func = self.build_in_sample_func(n_ic)
            t = self.argnums["t"]

            def without_t(key: KEY_TYPE) -> tuple[KEY_TYPE, SAMPLE_TYPE]:
                key, samples = ic_func(key)
                return key, {
                    "ic " + label: sample[:t] + sample[t + 1 :]
                    for label, sample in samples.items()
                }

            funcs.append(without_t)

        n_dl_dict = (
            n_dl if isinstance(n_dl, dict) else _build_n_dict(n_dl, self.data_samplers)
        )
        data_funcs = {
            label: sampler.build_sample_func(n_dl_dict[label])
            for label, sampler in self.data_samplers.items()
        }

        def sample_func(key: KEY_TYPE) -> tuple[KEY_TYPE, SAMPLE_TYPE]:
            samples: SAMPLE_TYPE = {}
            for func in funcs:
                key, sample = func(key)
                samples = samples | sample
            for label, func in data_funcs.items():
                key, samples[label] = func(key)
            return key, samples

        return sample_func

    def sample(
        self,
        key: KEY_TYPE,
        n: int | dict[str, int] = DEFAULT_N_COLLOC,
        n_bc: int | dict[str, int | dict[str, int]] = DEFAULT_N_BC_COLLOC,
        n_ic: int | dict[str, int] = DEFAULT_N_IC_COLLOC,
        n_dl: int | dict[str, int] = DEFAULT_N_DL_COLLOC,
    ) -> tuple[KEY_TYPE, SAMPLE_TYPE]:
        """Sample all the domains, boundaries and data.

        Args:
            key: The random key.
            n: The number of collocation points to sample.
            n_bc: The number of boundary collocation points to sample.
            n_ic: The number of initial collocation points to sample.
            n_dl: The number of data collocation points to sample.

        Returns:
            The new random key and the sampled points in a dictionary.
        """
        return self._compiled(self.build_sample_func, n, n_bc, n_ic, n_dl)(key)

    def _batched_data_func(self, n_dl: int | dict[str, int]) -> Callable:
        """``(key, batched_pdes) -> (key, samples)`` of the batched data."""
        n_dl_dict = (
            n_dl
            if isinstance(n_dl, dict)
            else _build_n_dict(n_dl, self.batched_data_samplers)
        )
        funcs = {
            label: sampler.build_sample_func(n_dl_dict[label])
            for label, sampler in self.batched_data_samplers.items()
        }

        def sample_func(
            key: KEY_TYPE, batched_pdes: AbstractPhysicalModel
        ) -> tuple[KEY_TYPE, SAMPLE_TYPE]:
            samples: SAMPLE_TYPE = {}
            for label, func in funcs.items():
                key, samples[label] = func(key, batched_pdes.data_residuals[label])
            return key, samples

        return sample_func

    def sample_with_batched_pdes(
        self,
        key: KEY_TYPE,
        batched_pdes: AbstractPhysicalModel,
        n: int | dict[str, int] = DEFAULT_N_COLLOC,
        n_bc: int | dict[str, int | dict[str, int]] = DEFAULT_N_BC_COLLOC,
        n_ic: int | dict[str, int] = DEFAULT_N_IC_COLLOC,
        n_dl: int | dict[str, int] = DEFAULT_N_DL_COLLOC,
    ) -> tuple[KEY_TYPE, SAMPLE_TYPE]:
        """Sample all the domains, boundaries and data, batched data included.

        Args:
            key: The random key.
            batched_pdes: The pdes for the batched data.
            n: The number of collocation points to sample.
            n_bc: The number of boundary collocation points to sample.
            n_ic: The number of initial collocation points to sample.
            n_dl: The number of data collocation points to sample.

        Returns:
            The new random key and the sampled points in a dictionary.
        """
        key, samples = self.sample(key, n, n_bc, n_ic, n_dl)
        key, batched = self._batched_data_func(n_dl)(key, batched_pdes)
        return key, samples | batched

    def build_sample_with_batched_pdes_func(
        self,
        n: int | dict[str, int] = DEFAULT_N_COLLOC,
        n_bc: int | dict[str, int | dict[str, int]] = DEFAULT_N_BC_COLLOC,
        n_ic: int | dict[str, int] = DEFAULT_N_IC_COLLOC,
        n_dl: int | dict[str, int] = DEFAULT_N_DL_COLLOC,
    ) -> Callable[[KEY_TYPE, AbstractPhysicalModel], tuple[KEY_TYPE, SAMPLE_TYPE]]:
        """Construct a sampling function with fixed n, batched data included.

        Args:
            n: Number of collocation points.
            n_bc: Number of boundary collocation points.
            n_ic: Number of initial collocation points.
            n_dl: Number of data collocation points.

        Returns:
            A sampling function ``(key, batched_pdes) -> (key, samples)``.
        """
        sample_func = self.build_sample_func(n, n_bc, n_ic, n_dl)
        batched_func = self._batched_data_func(n_dl)

        def sample_with_batched_data_func(
            key: KEY_TYPE, batched_pdes: AbstractPhysicalModel
        ) -> tuple[KEY_TYPE, SAMPLE_TYPE]:
            key, samples = sample_func(key)
            key, batched = batched_func(key, batched_pdes)
            return key, samples | batched

        return sample_with_batched_data_func

"""The 3D de Rham sequence of a section times a periodic direction.

With the section's members ``Q``, ``N``, ``RT``, ``DQ`` (order ``k``,
:mod:`~.derham_sequence`) and the factor's ``S -d-> D``
(:mod:`~.periodic_factor`):

    V0 = Q x S,   V1 = (N x S) + (Q x D),   V2 = (RT x D) + (DQ x S),   V3 = DQ x D.

Coordinates ``(x, y, phi)``, right-handed (``e_phi = e_x x e_y``; a torus is
``(R, Z, phi)`` in that orientation), metric ``diag(1, 1, h^2)`` with ``h = R``
(torus) or 1. The unknowns are the coefficients of the forms; the physical
components are

    V1: (E_x, E_y), E_phi = e / h;   V2: B_pol = b / h, B_phi = b_phi;   V3: p = q / h,

so the derivatives carry no metric:

    G f = (grad f, d f),
    C (E, e) = (rot e + d Turn E, curl E),   Turn (a, b) = (-b, a),
    Dv (b, b_phi) = div b + d b_phi,

and the metric sits in the masses, 2D weights times 1D masses. Every operator
is a short :class:`~.mode_operator.ModeOperator`.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.derham import local_discrete_derivative
from scimba_jax.linear_approximation.basis.derham_sequence import KINDS, derham_space
from scimba_jax.linear_approximation.basis.mode_operator import ModeOperator
from scimba_jax.linear_approximation.basis.moment_projection import (
    interpolate,
    product_projection,
)
from scimba_jax.physical_models.classical_weakform.hodge_weak_form import (
    HodgeWeakForm,
    axisymmetric_weight,
)

#: The blocks of each member: (member of the section, member of the factor).
MEMBERS = {
    "h1": (("h1", "s"),),
    "hcurl": (("hcurl", "s"), ("h1", "d")),
    "hdiv": (("hdiv", "d"), ("l2", "s")),
    "l2": (("l2", "d"),),
}

#: The derivative of each pair of the section's members (named: two may fit).
SECTION_DERIVATIVES = {
    ("h1", "hcurl"): "grad",
    ("h1", "hdiv"): "rot",
    ("hcurl", "l2"): "curl",
    ("hdiv", "l2"): "div",
}

#: Per member and block: the power of ``h`` of the mass weight.
MASS_POWERS = {"h1": (1,), "hcurl": (1, -1), "hdiv": (-1, 1), "l2": (-1,)}

#: Per member and block: the power of ``h`` that turns a physical component into
#: the form's.
FORM_POWERS = {"h1": (0,), "hcurl": (0, 1), "hdiv": (1, 0), "l2": (1,)}


def turn(x: Any, v: Any) -> Any:
    """``(a, b) -> (-b, a)``, the quarter turn ``e_phi x v``.

    Args:
        x: The point (unused; the signature of a product).
        v: ``(2,)``.

    Returns:
        ``(2,)``.
    """
    del x
    return scimba.xp.stack([-v[1], v[0]])


#: Relative residual of a section's derivative beyond which it is refused: round-off
#: of the fit in thin cells and next to a flat corner, ``det J = 0`` (JET to the wall
#: cut in 2: 1.4e-9, above the 1e-9 of ``local_discrete_derivative``; a pair of
#: spaces that does not fit leaves 1e-2 or more).
DERIVATIVE_TOL = 1e-7


class ProductDeRham:
    """The sequence, its derivatives, masses, interpolations and evaluation.

    Args:
        mesh: The section's mesh.
        order: ``k``.
        factor: A :class:`~.periodic_factor.PeriodicFactor`.
        radius_axis: The coordinate of the section that is ``h`` (0 for a torus
            in ``(R, Z)``), or ``None`` (``h = 1``).
        essential: Name of the boundary held by :meth:`free`.

    Attributes:
        spaces: ``{kind: the section's one-field space}``.
    """

    def __init__(
        self,
        mesh: Any,
        order: int,
        factor: Any,
        radius_axis: int | None = 0,
        essential: str = "boundary",
    ):
        self.mesh, self.order, self.factor = mesh, int(order), factor
        self.radius_axis, self.essential = radius_axis, essential
        self.spaces = {kind: derham_space(mesh, kind, order) for kind in KINDS}
        self._cache: dict = {}

    # -- sizes and vectors ----------------------------------------------------------

    def sizes(self, kind: str) -> tuple[int, ...]:
        """2D sizes of a member's blocks.

        Args:
            kind: ``"h1"``, ``"hcurl"``, ``"hdiv"`` or ``"l2"``.

        Returns:
            One integer per block.
        """
        return tuple(int(self.spaces[a].dofsl.shape[0]) for a, _ in MEMBERS[kind])

    def n_dofs(self, kind: str) -> int:
        """Real unknowns of one mode of a member.

        Args:
            kind: The member.

        Returns:
            ``2 m`` times the 2D sizes.
        """
        return self.factor.n_fields * sum(self.sizes(kind))

    def split(self, kind: str, x: Any) -> list:
        """A flat vector (last axis) as its blocks ``(..., n, 2 m)``.

        Args:
            kind: The member.
            x: ``(..., n_dofs)``.

        Returns:
            One array per block.
        """
        w = self.factor.n_fields
        cuts = np.cumsum([0] + [w * n for n in self.sizes(kind)])
        return [
            x[..., a:b].reshape(x.shape[:-1] + (-1, w))
            for a, b in zip(cuts[:-1], cuts[1:])
        ]

    def free_blocks(self, kind: str) -> list[np.ndarray]:
        """Per block, 1 on the free 2D DOFs and 0 on the essential ones.

        The trace of the member on the boundary: the value (``"h1"``), the
        tangential components (``"hcurl"``), the normal one (``"hdiv"``).

        Args:
            kind: The member.

        Returns:
            One mask per block.
        """
        out = []
        for a, _ in MEMBERS[kind]:
            mask = np.ones(int(self.spaces[a].dofsl.shape[0]))
            if a != "l2":
                mask[np.asarray(self.spaces[a].boundary_dofs(self.essential))] = 0.0
            out.append(mask)
        return out

    def free(self, kind: str) -> np.ndarray:
        """The mask of :meth:`free_blocks` on the flat vector.

        Args:
            kind: The member.

        Returns:
            ``(n_dofs,)`` of 0 and 1.
        """
        w = self.factor.n_fields
        return np.concatenate([np.repeat(m, w) for m in self.free_blocks(kind)])

    # -- derivatives -----------------------------------------------------------------

    def operator(
        self,
        rows: str,
        cols: str,
        terms: list,
        source: ProductDeRham | None = None,
    ) -> ModeOperator:
        """``sum A x B``: ``terms`` as ``(i, j, A, symbol name)``.

        Args:
            rows: The member of the result.
            cols: The member of the argument.
            terms: The row block, the column block, the 2D matrix and the name
                of the factor's symbol.
            source: The sequence of the argument (this one by default), on the same
                section with the same factor: another degree makes the operator
                rectangular (``product_projection`` between the two).

        Returns:
            The operator.

        Raises:
            ValueError: If the two sequences have different factors or meshes.
        """
        source = self if source is None else source
        if source.factor is not self.factor or source.mesh is not self.mesh:
            raise ValueError("the sequences must share their section and factor.")
        return ModeOperator(
            [(i, j, a, self.factor.real_symbol(name)) for i, j, a, name in terms],
            self.sizes(rows),
            source.sizes(cols),
            self.factor.n_fields,
        )

    def _derivative_2d(self, source: str, target: str) -> Any:
        key = (source, target)
        if key not in self._cache:
            self._cache[key] = local_discrete_derivative(
                self.spaces[source],
                self.spaces[target],
                operator=SECTION_DERIVATIVES[key],
                tol=DERIVATIVE_TOL,
            )[0]
        return self._cache[key]

    def _identity(self, kind: str) -> Any:
        from scimba_jax.linear_approximation.galerkin.fem.form_matrix import (
            sparse_incidence,
        )

        key = ("identity", kind)
        if key not in self._cache:
            n = int(self.spaces[kind].dofsl.shape[0])
            self._cache[key] = sparse_incidence(_eye(n))
        return self._cache[key]

    def _turn(self) -> Any:
        from scimba_jax.linear_approximation.galerkin.fem.form_matrix import (
            sparse_incidence,
        )

        if "turn" not in self._cache:
            matrix = product_projection(self.spaces["hcurl"], self.spaces["hdiv"], turn)
            self._cache["turn"] = sparse_incidence(matrix, 1e-12)
        return self._cache["turn"]

    def gradient(self) -> ModeOperator:
        """``G : V0 -> V1``."""
        return self.operator(
            "hcurl",
            "h1",
            [
                (0, 0, self._derivative_2d("h1", "hcurl"), "identity"),
                (1, 0, self._identity("h1"), "derivative"),
            ],
        )

    def curl(self) -> ModeOperator:
        """``C : V1 -> V2``."""
        return self.operator(
            "hdiv",
            "hcurl",
            [
                (0, 1, self._derivative_2d("h1", "hdiv"), "identity"),
                (0, 0, self._turn(), "derivative"),
                (1, 0, self._derivative_2d("hcurl", "l2"), "identity"),
            ],
        )

    def divergence(self) -> ModeOperator:
        """``Dv : V2 -> V3``."""
        return self.operator(
            "l2",
            "hdiv",
            [
                (0, 0, self._derivative_2d("hdiv", "l2"), "identity"),
                (0, 1, self._identity("l2"), "derivative"),
            ],
        )

    # -- masses ------------------------------------------------------------------------

    def mass(self, kind: str, weight: Callable | None = None) -> ModeOperator:
        """``(w u, v)`` with the metric of the member.

        Args:
            kind: The member.
            weight: ``x -> scalar`` on the section, or ``None`` (1).

        Returns:
            The (symmetric, block diagonal) mass.
        """
        terms = []
        for i, ((a, member), power) in enumerate(zip(MEMBERS[kind], MASS_POWERS[kind])):
            matrix = self.section_mass(a, power, weight)
            terms.append((i, i, matrix, f"mass_{member}"))
        return self.operator(kind, kind, terms)

    def section_mass(self, kind: str, power: int, weight: Callable | None) -> Any:
        """The 2D mass of weight ``h^power w``.

        Args:
            kind: A member of the section.
            power: The power of ``h``.
            weight: ``x -> scalar``, or ``None``.

        Returns:
            The matrix.
        """
        from scimba_jax.linear_approximation.galerkin.fem.form_matrix import (
            form_matrices,
        )

        tau = self._weight(power, weight)
        form = HodgeWeakForm(2, kind, alpha=None, tau=tau)
        return form_matrices(form, [self.spaces[kind]])[0][0]

    def _weight(self, power: int, weight: Callable | None) -> Any:
        """``x -> (h^power w,)`` as a form's coefficient (1.0 when it is one)."""
        axis = self.radius_axis
        if axis is None or power == 0:
            if weight is None:
                return 1.0
            return lambda x: scimba.xp.reshape(weight(x), (1,))
        metric = axisymmetric_weight(power, axis)
        if weight is None:
            return metric
        return lambda x: metric(x) * scimba.xp.reshape(weight(x), (1,))

    # -- interpolation and evaluation ------------------------------------------------

    def interpolate(self, kind: str, f: Callable, *args: Any) -> Any:
        """``Pi f`` of a smooth physical field of ``(x, phi)``, every mode.

        Args:
            kind: The member.
            f: ``f(x, phi, *args)`` at one section point, ``phi`` of shape
                ``(n_phi,)``: the physical components, ``(n_comp, n_phi)``
                (``n_comp`` 1 for the scalar members, 3 for the vector ones).
            *args: Data of ``f``.

        Returns:
            ``(n_modes, n_dofs)``.
        """
        phi = scimba.xp.asarray(self.factor.points)
        parts = []
        for (a, member), power, part in zip(
            MEMBERS[kind], FORM_POWERS[kind], self._parts(kind)
        ):
            count = len(phi)
            many = derham_space(self.mesh, a, self.order, count)
            samples = interpolate(
                many, _SampledField(f, power, self.radius_axis, part), phi, *args
            )  # (n_2d, n_phi)
            fields = self.factor.analyse(np.asarray(samples), member)
            parts.append(fields.reshape(self.factor.n_modes, -1))
        return scimba.xp.asarray(np.concatenate(parts, axis=1))

    @staticmethod
    def _parts(kind: str) -> tuple:
        """The physical components each block holds."""
        if kind in ("hcurl", "hdiv"):
            return ((0, 1), (2,))
        return ((0,),)

    def evaluate(self, kind: str, x: Any, points: Any, phi: Any) -> np.ndarray:
        """The physical field at section points and angles.

        Args:
            kind: The member.
            x: ``(n_modes, n_dofs)``.
            points: ``(n_points, 2)`` in the section.
            phi: ``(n_phi,)``.

        Returns:
            ``(n_comp, n_points, n_phi)``.
        """
        points = scimba.xp.asarray(points)
        out = []
        for (a, member), power, block in zip(
            MEMBERS[kind], FORM_POWERS[kind], self.split(kind, scimba.xp.asarray(x))
        ):
            n_modes, n, w = block.shape
            fields = scimba.xp.transpose(block, (1, 0, 2)).reshape(n, n_modes * w)
            space = derham_space(self.mesh, a, self.order, n_modes * w)
            space.dofsl = fields
            values = np.asarray(space.evaluate(points))  # (n_points, n_modes w [2])
            values = values.reshape(len(points), n_modes, w, -1)
            psi = self.factor.synthesis(phi, member)
            values = np.einsum("pnwc,nwf->cpf", values, psi)
            if self.radius_axis is not None and power:
                values = values / np.asarray(points)[:, self.radius_axis, None] ** power
            out.append(values)
        return np.concatenate(out)

    # -- the structure of a mode's matrices ----------------------------------------

    def carrier(self, kind: str, essential: bool = True) -> Any:
        """A multi-space scheme with a member's numbering (never assembled).

        What the Schwarz rules, the smoothers and the transfers read of a
        space: its spaces (``2 m`` fields each), their cells and mesh, and the
        essential DOFs, in the flat numbering of :class:`~.mode_operator.
        ModeOperator`'s vectors. The operator comes apart, as a matrix.

        Args:
            kind: The member.
            essential: Whether the operator holds the member's trace on the
                boundary. A scheme that declares DOFs the operator leaves free is
                wrong: the patch rules drop them and a multigrid zeroes them.

        Returns:
            An ``EllipticFEscheme``.
        """
        return coupled_carrier([(self, kind, essential)])


def coupled_carrier(parts: list) -> Any:
    """The carrier of several members end to end: a coupled system's numbering.

    The flat vector is the members' vectors one after the other (the numbering of
    a block matrix ``[[A, B], [C, D]]`` of their operators), every member on the
    same section mesh (the sequences may have other degrees).

    Args:
        parts: ``[(sequence, kind, essential)]``, in the order of the blocks.

    Returns:
        An ``EllipticFEscheme`` (never assembled).
    """
    from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
        EllipticFEscheme,
    )
    from scimba_jax.physical_models.abstract_physical_weak_model import (
        AbstractPhysicalWeakModel,
    )
    from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet

    spaces, model, i = [], AbstractPhysicalWeakModel(dim=2), 0
    for sequence, kind, essential in parts:
        w = sequence.factor.n_fields
        for a, _ in MEMBERS[kind]:
            spaces.append(derham_space(sequence.mesh, a, sequence.order, w))
            if essential and a != "l2":
                size = w * (2 if a in ("hcurl", "hdiv") else 1)
                model.add_boundary_condition(
                    f"{i}/{sequence.essential}",
                    Dirichlet(lambda x, _n=size: scimba.xp.zeros(_n)),
                )
            i += 1
    return EllipticFEscheme(model, spaces, assembly="general")


class _SampledField:
    """``(x, phi, *args) -> `` the form's components at every sampling angle.

    Equal by value (a static argument of the interpolation program).
    """

    def __init__(self, f: Callable, power: int, axis: Any, part: tuple):
        self.key = (f, int(power), axis, tuple(part))

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _SampledField) and self.key == other.key

    def __hash__(self) -> int:
        return hash(self.key)

    def __call__(self, x: Any, phi: Any, *args: Any) -> Any:
        f, power, axis, part = self.key
        values = scimba.xp.reshape(f(x, phi, *args), (-1, phi.shape[0]))
        values = values[scimba.xp.asarray(part)].T  # (n_phi, n_part)
        return values if axis is None or power == 0 else x[axis] ** power * values


def _eye(n: int) -> Any:
    import scipy.sparse

    return scipy.sparse.identity(n, format="coo")

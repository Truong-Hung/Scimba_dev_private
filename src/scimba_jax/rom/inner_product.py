"""Inner products on a DOF space: the ``X`` of ``(u, v)_X = u^T X v``.

Identity, a diagonal, the L2 mass of a FE/DG/vector-element space (consistent
or lumped, of the whole space or of one component), the symmetric part of a
scheme's Jacobian (an energy product), or a block-diagonal product of these
(several spaces, or one product repeated on the components of a space). Each
one gives ``X v`` and ``X^{-1} r`` without forming ``X``; the dual norm
``||r||_{X'} = sqrt(r^T X^{-1} r)`` measures residuals.
"""

from __future__ import annotations

from typing import Any

import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.dof_map import StaticTable
from scimba_jax.linear_approximation.variables.mass import (
    CONSISTENT_RTOL,
    lumped_diagonal,
    mass_matvec,
    solve_consistent,
)
from scimba_jax.utils.scimba_pytree import ScimbaPytree


def _check_shared_components(mass_locals: Any) -> None:
    """Refuse a one-component DG mass when the components have different masses.

    Checked eagerly only (a traced mass cannot be compared).
    """
    if scimba.is_tracing(mass_locals) or mass_locals.shape[1] == 1:
        return
    m = np.asarray(scimba.device_get(mass_locals))
    if not np.allclose(m, m[:, :1], rtol=1e-12, atol=1e-14 * np.abs(m).max()):
        raise ValueError(
            "the components of this DG space have different masses (different "
            "shape functions): no shared-component product; use the whole "
            "space (structure='monolithic')"
        )


#: The kinds of :class:`InnerProduct`.
KINDS = ("identity", "diagonal", "fe_mass", "dg_mass", "coo", "block")


class InnerProduct(ScimbaPytree):
    """A symmetric positive definite inner product on vectors of size ``n``.

    Build it with the class methods (:meth:`identity`, :meth:`from_diagonal`,
    :meth:`l2`, :meth:`energy`), not with the constructor.

    Args:
        kind: One of :data:`KINDS`.
        n: Size of the vectors.
        diagonal: ``(n,)`` for ``"diagonal"``.
        mass_locals: The cell masses for ``"fe_mass"`` ``(n_cells, nb, nb)``
            and ``"dg_mass"`` ``(n_cells, out_dim, nb, nb)``.
        connectivity: The FE DOF table (``"fe_mass"``).
        n_nodes: Number of FE nodes (``"fe_mass"``).
        out_dim: Components per node (``"fe_mass"``).
        values: COO values (``"coo"``).
        rows: COO rows (``"coo"``).
        cols: COO columns (``"coo"``).
        blocks: The products of the diagonal blocks (``"block"``).
        components: Components of each block (``"block"``): block ``b`` acts
            on node-major ``(n_b, k_b)`` vectors, the same product on every
            component.

    Raises:
        ValueError: If ``kind`` is unknown.
    """

    def __init__(
        self,
        kind: str,
        n: int,
        diagonal: Any = None,
        mass_locals: Any = None,
        connectivity: StaticTable | None = None,
        n_nodes: int = 0,
        out_dim: int = 1,
        values: Any = None,
        rows: StaticTable | None = None,
        cols: StaticTable | None = None,
        blocks: Any = None,
        components: tuple = (),
    ):
        if kind not in KINDS:
            raise ValueError(
                f"unknown inner product kind {kind!r}; pick one of {KINDS}"
            )
        self.kind = kind
        self.n = int(n)
        self.diagonal = diagonal
        self.mass_locals = mass_locals
        self.connectivity = connectivity
        self.n_nodes = int(n_nodes)
        self.out_dim = int(out_dim)
        self.values = values
        self.rows = rows
        self.cols = cols
        self.blocks = None if blocks is None else list(blocks)
        self.components = tuple(int(k) for k in components)

    # ------------------------------------------------------------------
    # Constructors
    # ------------------------------------------------------------------
    @classmethod
    def identity(cls, n: int) -> "InnerProduct":
        """The Euclidean product ``u^T v``.

        Args:
            n: Size of the vectors.

        Returns:
            The inner product.
        """
        return cls("identity", n)

    @classmethod
    def from_diagonal(cls, diagonal: scimba.xp.ndarray) -> "InnerProduct":
        """``u^T diag(d) v``, ``d > 0``.

        Args:
            diagonal: ``(n,)``, strictly positive.

        Returns:
            The inner product.
        """
        diagonal = scimba.xp.asarray(diagonal)
        return cls("diagonal", diagonal.shape[0], diagonal=diagonal)

    @classmethod
    def l2(
        cls, variables: Any, lumped: bool | str = False, component: bool = False
    ) -> "InnerProduct":
        """The L2 product of the space the DOFs expand in: its mass matrix.

        The DOFs are the space's ``dofsl`` flattened in C order (node-major,
        component-minor), so a space of ``k`` variables on one scalar basis
        gets the scalar mass on each component. With ``component=True`` the
        product acts on ONE component (size ``N / k``): the product of the
        shared-component reduced bases.

        Args:
            variables: A ``VariablesFE``, ``VariablesDG`` or
                ``VariablesVectorElement`` (Galerkin: the test basis is the
                trial basis).
            lumped: ``False`` for the consistent mass (default); ``True`` or a
                lumping rule of ``variables/mass.py`` (``"row_sum"`` for
                ``True``) for a diagonal. DG lumping sums the rows of each cell
                block. Not for vector elements (signed shape functions).
            component: The mass of one component (one field for a vector
                element space with several fields).

        Returns:
            The inner product.

        Raises:
            NotImplementedError: For another space, a Petrov-Galerkin one, or a
                lumped vector-element mass. (``component=True`` on a DG space
                whose components have different masses raises ValueError.)
        """
        from scimba_jax.linear_approximation.variables.variables_dg import (
            VariablesDG,
        )
        from scimba_jax.linear_approximation.variables.variables_fe import (
            VariablesFE,
        )
        from scimba_jax.linear_approximation.variables.variables_vector_element import (  # noqa: E501
            VariablesVectorElement,
        )

        if getattr(variables, "_test_basis", None) is not None:
            raise NotImplementedError(
                "InnerProduct.l2 needs a Galerkin space (test basis = trial "
                "basis): a Petrov-Galerkin mass is not symmetric."
            )
        if type(variables) is VariablesVectorElement:
            if lumped:
                raise NotImplementedError(
                    "no lumped mass for a vector-element space: the row sums "
                    "of a signed vector mass are not positive in general"
                )
            mass_locals = _vector_element_masses(variables)
            n_dofs = variables.n_nodes_total
            width = 1 if component else variables.dofsl.shape[1]
            return cls(
                "fe_mass",
                n_dofs * width,
                mass_locals=mass_locals,
                connectivity=variables._connectivity_static,
                n_nodes=n_dofs,
                out_dim=width,
            )
        out_dim = variables._nb_variables_pre_postprocessing
        width = 1 if component else out_dim
        if type(variables) is VariablesFE:
            mass_locals = _fe_masses(variables)
            n_nodes = variables.n_nodes_total
            if lumped:
                rule = "row_sum" if lumped is True else lumped
                if rule == "lobatto":
                    raise NotImplementedError(
                        "lobatto lumping assembles another mass; use 'row_sum' "
                        "or 'hrz' here"
                    )
                diag = lumped_diagonal(
                    mass_locals, variables.connectivity, n_nodes, rule
                )
                return cls.from_diagonal(scimba.xp.repeat(diag, width))
            return cls(
                "fe_mass",
                n_nodes * width,
                mass_locals=mass_locals,
                connectivity=variables._connectivity_static,
                n_nodes=n_nodes,
                out_dim=width,
            )
        if type(variables) is VariablesDG:
            mass_locals = _dg_masses(variables)
            if component:
                _check_shared_components(mass_locals)
                mass_locals = mass_locals[:, :1]
            n_cells, _, nb, _ = mass_locals.shape
            n = n_cells * nb * width
            if lumped:
                if lumped not in (True, "row_sum"):
                    raise NotImplementedError("DG lumping: row sums only")
                # (n_cells, width, nb) -> the dofsl layout (n_cells, nb, width)
                diag = scimba.xp.swapaxes(mass_locals.sum(axis=3), 1, 2)
                return cls.from_diagonal(diag.reshape(-1))
            return cls("dg_mass", n, mass_locals=mass_locals, out_dim=width)
        raise NotImplementedError(
            f"InnerProduct.l2 knows VariablesFE, VariablesDG and "
            f"VariablesVectorElement, not {type(variables).__name__}"
        )

    @classmethod
    def field_scaled(
        cls,
        spaces: Any,
        snapshots: Any,
        scale: Any = "max",
        measure: str = "mass",
    ) -> "InnerProduct":
        """``X_W = D X D``: the L2 product with each field divided by its scale.

        The monolithic multi-field normalisation of Romor, Stabile and Rozza
        (JCP 524, 2025): a field is one component of one space; ``D`` is
        diagonal, ``1 / V_f`` on the DOFs of field ``f``. A POD in ``X_W`` gives
        modes orthonormal in ``X_W`` and in physical units (the scaled POD
        multiplied back, without storing ``D``): ``POD(inner_product=...)``
        unchanged.

        Args:
            spaces: The FE/DG variables, or the list of a multi-space scheme
                (the DOFs of the spaces one after the other).
            snapshots: ``(N, S)`` (or a ``Snapshots``), the homogeneous fields
                the scales are read on.
            scale: ``"max"`` (``max |u_f|``), ``"rms"`` (root mean square) or an
                array of one positive value per field (space by space,
                component by component).
            measure: ``"mass"`` (the consistent mass of :meth:`l2`) or
                ``"lumped"`` (its row sums, a diagonal).

        Returns:
            The inner product (``"block"`` for several spaces).

        Raises:
            ValueError: On an unknown ``scale`` or ``measure``, a scale that is
                not positive, or two components of a consistent mass with
                different scales (use ``measure="lumped"`` or one space per
                field).
        """
        if measure not in ("mass", "lumped"):
            raise ValueError(f"measure={measure!r}: pick 'mass' or 'lumped'")
        spaces = tuple(spaces) if isinstance(spaces, (list, tuple)) else (spaces,)
        values = np.asarray(scimba.device_get(getattr(snapshots, "values", snapshots)))
        layout, offset = [], 0
        for space in spaces:
            size, k = int(np.prod(space.dofsl.shape)), int(space.dofsl.shape[-1])
            layout.append((offset, size, k))
            offset += size
        if offset != values.shape[0]:
            raise ValueError(f"snapshots of {values.shape[0]} DOFs, spaces of {offset}")
        n_fields = sum(k for _, _, k in layout)
        if isinstance(scale, str):
            if scale not in ("max", "rms"):
                raise ValueError(f"scale={scale!r}: 'max', 'rms' or an array")
            scales = []
            for start, size, k in layout:
                block = values[start : start + size].reshape(size // k, k, -1)
                for c in range(k):
                    field = block[:, c]
                    scales.append(
                        np.abs(field).max()
                        if scale == "max"
                        else np.sqrt(np.mean(field * field))
                    )
            scales = np.asarray(scales)
        else:
            scales = np.asarray(scale, dtype=float).reshape(-1)
            if scales.size != n_fields:
                raise ValueError(f"{scales.size} scales for {n_fields} fields")
        if not np.all(scales > 0.0):
            raise ValueError(f"field scales must be positive, got {scales}")
        products, first = [], 0
        for space, (_, size, k) in zip(spaces, layout):
            inv2 = 1.0 / scales[first : first + k] ** 2
            first += k
            if measure == "lumped":
                base = cls.l2(space, lumped=True)
                diag = base.diagonal * np.tile(inv2, size // k)
                products.append(cls.from_diagonal(diag))
                continue
            if np.ptp(inv2) > 0.0:
                raise ValueError(
                    "two components of one space with different scales: their "
                    "consistent mass is shared; use measure='lumped' or one space "
                    "per field"
                )
            base = cls.l2(space)
            products.append(
                cls(
                    base.kind,
                    base.n,
                    mass_locals=base.mass_locals * inv2[0],
                    connectivity=base.connectivity,
                    n_nodes=base.n_nodes,
                    out_dim=base.out_dim,
                )
            )
        if len(products) == 1:
            return products[0]
        return cls.block_diagonal(products)

    @classmethod
    def block_diagonal(
        cls, products: list, components: tuple | None = None
    ) -> "InnerProduct":
        """``diag(X_1 (x) I_k1, X_2 (x) I_k2, ...)`` on concatenated vectors.

        Block ``b`` reads ``n_b * k_b`` consecutive entries as a node-major
        ``(n_b, k_b)`` array and applies ``X_b`` to each of its ``k_b``
        columns: several spaces one after the other (the DOF layout of a
        multi-space scheme), or one scalar product on every component.

        Args:
            products: The block products.
            components: ``k_b`` per block; all 1 if None.

        Returns:
            The inner product.

        Raises:
            ValueError: If ``components`` does not match ``products``.
        """
        products = list(products)
        components = (1,) * len(products) if components is None else components
        if len(components) != len(products):
            raise ValueError(
                f"{len(products)} products and {len(components)} component counts"
            )
        n = sum(p.n * int(k) for p, k in zip(products, components))
        return cls("block", n, blocks=products, components=tuple(components))

    @classmethod
    def energy(
        cls,
        scheme: Any,
        dofsl: scimba.xp.ndarray | None = None,
        space: int | None = None,
    ) -> "InnerProduct":
        """``(J + J^T) / 2``, ``J`` the scheme's Jacobian at ``dofsl``.

        For a linear elliptic scheme the energy product of its operator, read
        off its element matrices (constrained Dirichlet rows are identity rows).
        It must be positive definite; nothing checks it. With ``space``, the
        diagonal block of that space of a multi-space scheme (the velocity
        block of a Stokes scheme, say).

        Args:
            scheme: A Galerkin scheme with ``element_matrices`` and
                ``coo_from_blocks``.
            dofsl: Where to linearise; the scheme's initial DOFs by default.
            space: Index of the space whose diagonal block is kept, or None
                for the whole operator.

        Returns:
            The inner product.
        """
        cls_s = type(scheme)
        if dofsl is None:
            dofsl = scheme._initial_dofs()
        blocks = cls_s.element_matrices(scheme, dofsl)
        values, rows, cols = cls_s.coo_from_blocks(scheme, blocks)
        rows, cols = np.asarray(rows), np.asarray(cols)
        n = int(np.prod(np.shape(dofsl)))
        if space is not None:
            sizes = [int(np.prod(v.dofsl.shape)) for v in scheme.variables_list]
            start = int(np.sum(sizes[:space]))
            n = sizes[space]
            keep = (rows >= start) & (rows < start + n)
            keep &= (cols >= start) & (cols < start + n)
            values = values[np.flatnonzero(keep)]
            rows, cols = rows[keep] - start, cols[keep] - start
        return cls(
            "coo",
            n,
            values=scimba.xp.concatenate([0.5 * values, 0.5 * values]),
            rows=StaticTable(np.concatenate([rows, cols])),
            cols=StaticTable(np.concatenate([cols, rows])),
        )

    # ------------------------------------------------------------------
    # Products and solves
    # ------------------------------------------------------------------
    @property
    def is_diagonal(self) -> bool:
        """Whether ``X`` is diagonal (``X^{1/2}`` is then explicit).

        Returns:
            True for ``"identity"``, ``"diagonal"`` and a block product of
            diagonal blocks.
        """
        if self.kind == "block":
            return all(p.is_diagonal for p in self.blocks)
        return self.kind in ("identity", "diagonal")

    def diagonal_values(self) -> scimba.xp.ndarray:
        """The diagonal of a diagonal product.

        Returns:
            ``(n,)``.

        Raises:
            ValueError: If the product is not diagonal.
        """
        if self.kind == "identity":
            return scimba.xp.ones(self.n)
        if self.kind == "diagonal":
            return self.diagonal
        if self.kind == "block" and self.is_diagonal:
            return scimba.xp.concatenate(
                [
                    scimba.xp.repeat(p.diagonal_values(), k)
                    for p, k in zip(self.blocks, self.components)
                ]
            )
        raise ValueError(f"a {self.kind!r} inner product is not diagonal")

    def _by_block(self, v: scimba.xp.ndarray, method: str) -> scimba.xp.ndarray:
        """``method`` (``"_matvec"`` or ``"_solve"``) block by block, per component."""
        out, start = [], 0
        for p, k in zip(self.blocks, self.components):
            part = v[start : start + p.n * k]
            start += p.n * k
            one = getattr(p, method)
            if k == 1:
                out.append(one(part))
            else:
                nodal = part.reshape(p.n, k)
                out.append(scimba.vmap(one, in_axes=1, out_axes=1)(nodal).reshape(-1))
        return scimba.xp.concatenate(out)

    def _matvec(self, v: scimba.xp.ndarray) -> scimba.xp.ndarray:
        kind = self.kind
        if kind == "block":
            return self._by_block(v, "_matvec")
        if kind == "identity":
            return v
        if kind == "diagonal":
            return self.diagonal * v
        if kind == "fe_mass":
            one = mass_matvec(self.mass_locals, self.connectivity.device, self.n_nodes)
            nodal = v.reshape(self.n_nodes, self.out_dim)
            return scimba.vmap(one, in_axes=1, out_axes=1)(nodal).reshape(-1)
        if kind == "dg_mass":
            n_cells, out_dim, nb, _ = self.mass_locals.shape
            local = v.reshape(n_cells, nb, out_dim)
            return scimba.xp.einsum("cvij,cjv->civ", self.mass_locals, local).reshape(
                -1
            )
        # coo
        return scimba.at(scimba.xp.zeros(self.n, dtype=v.dtype))[self.rows.device].add(
            self.values * v[self.cols.device]
        )

    def _solve(self, r: scimba.xp.ndarray) -> scimba.xp.ndarray:
        kind = self.kind
        if kind == "block":
            return self._by_block(r, "_solve")
        if kind == "identity":
            return r
        if kind == "diagonal":
            return r / self.diagonal
        if kind == "fe_mass":
            rhs = r.reshape(self.n_nodes, self.out_dim)
            return solve_consistent(
                self.mass_locals, self.connectivity.device, self.n_nodes, rhs
            ).reshape(-1)
        if kind == "dg_mass":
            n_cells, out_dim, nb, _ = self.mass_locals.shape
            # (n_cells, nb, out_dim) -> (n_cells, out_dim, nb)
            local = scimba.xp.swapaxes(r.reshape(n_cells, nb, out_dim), 1, 2)
            sol = scimba.vmap(scimba.vmap(scimba.xp.linalg.solve))(
                self.mass_locals, local
            )
            return scimba.xp.swapaxes(sol, 1, 2).reshape(-1)
        return self._solve_coo(r)

    def _solve_coo(self, r: scimba.xp.ndarray) -> scimba.xp.ndarray:
        from scimba_jax.linear_approximation.solvers.krylov import cg_lax

        rows, cols = self.rows.device, self.cols.device
        on_diag = scimba.xp.where(rows == cols, self.values, 0.0)
        diag = scimba.at(scimba.xp.zeros(self.n, dtype=r.dtype))[rows].add(on_diag)
        inverse = 1.0 / diag
        matvec = self._matvec
        rtol = max(CONSISTENT_RTOL, 100.0 * float(scimba.xp.finfo(r.dtype).eps))

        def solve(operator, b):
            x, _, _ = cg_lax(
                operator,
                b,
                tol=rtol * scimba.xp.linalg.norm(b),
                precond=lambda z: inverse * z,
                max_iter=4 * self.n,
            )
            return x

        return scimba.lax.custom_linear_solve(matvec, r, solve, symmetric=True)

    def apply(self, v: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """``X v``.

        Args:
            v: ``(n,)`` or ``(n, k)`` (columns).

        Returns:
            Same shape as ``v``.
        """
        return _apply(self, v)

    def solve(self, r: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """``X^{-1} r``.

        Args:
            r: ``(n,)`` or ``(n, k)`` (columns).

        Returns:
            Same shape as ``r``.
        """
        return _solve(self, r)

    def inner(self, u: scimba.xp.ndarray, v: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """``u^T X v``, column by column for 2D inputs.

        Args:
            u: ``(n,)`` or ``(n, k)``.
            v: Same shape as ``u``.

        Returns:
            A scalar, or ``(k,)``.
        """
        return _inner(self, u, v)

    def norm(self, u: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """``||u||_X``.

        Args:
            u: ``(n,)`` or ``(n, k)``.

        Returns:
            A scalar, or ``(k,)``.
        """
        return _norm(self, u)

    def dual_norm(self, r: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """``||r||_{X'} = sqrt(r^T X^{-1} r)``, the norm of a residual.

        Args:
            r: ``(n,)`` or ``(n, k)``.

        Returns:
            A scalar, or ``(k,)``.
        """
        return _dual_norm(self, r)

    # The residual-metric protocol (``rom/residual_metric.py``): ``Y = X^{-1}``,
    # ``A^T Y B = dual_right(A)^T dual_left(B)``.
    def dual_left(self, v: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """``v`` itself (the left factor of ``A^T X^{-1} B``).

        Args:
            v: ``(n,)`` or ``(n, k)``.

        Returns:
            ``v``.
        """
        return v

    def dual_right(self, v: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """``X^{-1} v`` (the right factor of ``A^T X^{-1} B``).

        Args:
            v: ``(n,)`` or ``(n, k)``.

        Returns:
            Same shape.
        """
        return self.solve(v)

    def dual_pair(self, v: scimba.xp.ndarray) -> tuple:
        """``(v, X^{-1} v)``.

        Args:
            v: ``(n,)`` or ``(n, k)``.

        Returns:
            The pair ``(dual_left(v), dual_right(v))``.
        """
        return v, self.solve(v)

    def dual_gram(self, u: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """``U^T X^{-1} U``.

        Args:
            u: ``(n, k)``.

        Returns:
            ``(k, k)``.
        """
        return u.T @ self.solve(u)

    def describe(self) -> str:
        """A short name for the model report.

        Returns:
            The description.
        """
        return f"X^-1, X = {self.kind}"

    def dense(self) -> scimba.xp.ndarray:
        """``X`` as a dense matrix (``n`` products: for small ``n`` only).

        Returns:
            ``(n, n)``.
        """
        return self.apply(scimba.xp.eye(self.n))


# Module-level programs: called eagerly, the products and the local masses
# compiled operation by operation (about 100 compilations for one POD).
def _apply_impl(ip: InnerProduct, v: scimba.xp.ndarray) -> scimba.xp.ndarray:
    if v.ndim == 1:
        return ip._matvec(v)
    return scimba.vmap(ip._matvec, in_axes=1, out_axes=1)(v)


def _solve_impl(ip: InnerProduct, r: scimba.xp.ndarray) -> scimba.xp.ndarray:
    if r.ndim == 1:
        return ip._solve(r)
    return scimba.vmap(ip._solve, in_axes=1, out_axes=1)(r)


_apply = scimba.jit(_apply_impl)
_solve = scimba.jit(_solve_impl)


@scimba.jit
def _inner(ip: InnerProduct, u: Any, v: Any) -> Any:
    return (u * _apply_impl(ip, v)).sum(axis=0)


@scimba.jit
def _norm(ip: InnerProduct, u: Any) -> Any:
    return scimba.xp.sqrt(scimba.xp.maximum((u * _apply_impl(ip, u)).sum(axis=0), 0.0))


@scimba.jit
def _dual_norm(ip: InnerProduct, r: Any) -> Any:
    z = _solve_impl(ip, r)
    return scimba.xp.sqrt(scimba.xp.maximum((r * z).sum(axis=0), 0.0))


@scimba.jit
def _fe_masses(variables: Any) -> Any:
    from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE

    out_dim = variables._nb_variables_pre_postprocessing
    masses, _ = VariablesFE._local_mass_and_rhs(
        variables, lambda x: scimba.xp.zeros((x.shape[0], out_dim))
    )
    return masses


@scimba.jit
def _dg_masses(variables: Any) -> Any:
    from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG

    return VariablesDG._local_mass_matrices(variables)


@scimba.jit
def _vector_element_masses(variables: Any) -> Any:
    from scimba_jax.linear_approximation.variables.variables_vector_element import (  # noqa: E501
        VariablesVectorElement,
    )

    masses, _ = VariablesVectorElement._local_mass_and_rhs(variables)
    return masses

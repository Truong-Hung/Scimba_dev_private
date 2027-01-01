"""Utility functions for handling model types and variable dictionaries."""

import re

# Symbols with a special meaning; any other component is a free variable name.
RESERVED_SYMBOLS = ["t", "n", "h", "mu", "dofsl", "alpha", "beta"]

#: Arguments a residual's vmap does not batch.
UNBATCHED_SYMBOLS = ("dofsl", "alpha", "beta")

_VALID_SYMBOL_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9]*")


def _symbols(model_type: str) -> list[str]:
    return model_type.split("_") if model_type else []


def check_model_type(arg: str, name: str = "model_type") -> None:
    """Check correctness of model type argument.

    Args:
        arg: the argument to be checked,
        name: the name of the argument.

    Raises:
        ValueError: argument is not supported.
    """
    if arg == "":
        return
    list_of_symbols = arg.split("_")
    if len(list_of_symbols) != len(set(list_of_symbols)):
        raise ValueError(f"{name} must not repeat a variable name, got {arg!r}")
    for symbol in list_of_symbols:
        if not _VALID_SYMBOL_RE.fullmatch(symbol):
            raise ValueError(
                f"{name} must be a snake_case combination of variable names "
                f"(letters/digits only, e.g. 'x_mu', 'p_q_mu', 'u_mu'), got "
                f"{arg!r} (invalid component {symbol!r})"
            )


def state_vars(model_type: str) -> list[str]:
    """The non-reserved ("plain") variable names in a model_type string.

    In order -- e.g. "t_p_q_mu" -> ["p", "q"].

    Args:
        model_type: the model type string.

    Returns:
        The list of plain variable names (excludes the reserved symbols).
    """
    return [s for s in _symbols(model_type) if s not in RESERVED_SYMBOLS]


def get_var_dict(f_type: str, shift: int = 0) -> dict[str, int]:
    """Get variable dictionary from function type string.

    Args:
        f_type: Function type string (e.g., "x_mu", "t_x_n_mu").
        shift: the index of the first argument to consider.

    Returns:
        A dictionary mapping symbol names to their argument index.
    """
    if len(f_type) == 0:
        return {}
    list_of_symbols = f_type.split("_")
    return {symbol: shift + i for i, symbol in enumerate(list_of_symbols)}


def model_type_with_normals(model_type: str, domain_var: str = "x") -> str:
    """Adds ``n`` right after ``domain_var`` in the model type string.

    Args:
        model_type: Original model type string.
        domain_var: The variable normals are attached to. Defaults to "x".

    Returns:
        Model type string with normals (e.g., 'x_mu' -> 'x_n_mu').
    """
    symbols = _symbols(model_type)
    if domain_var in symbols and "n" not in symbols:
        symbols.insert(symbols.index(domain_var) + 1, "n")
    return "_".join(symbols)


def model_type_with_local_size(model_type: str, domain_var: str = "x") -> str:
    """Adds ``h`` (local mesh size) after ``domain_var`` and its ``n`` if present.

    Args:
        model_type: Original model type string.
        domain_var: The variable the size is attached to. Defaults to "x".

    Returns:
        Model type with the local size (``'x_mu'`` -> ``'x_h_mu'``,
        ``'x_n_mu'`` -> ``'x_n_h_mu'``).
    """
    symbols = _symbols(model_type)
    if domain_var in symbols and "h" not in symbols:
        index = symbols.index(domain_var) + 1
        if symbols[index : index + 1] == ["n"]:
            index += 1
        symbols.insert(index, "h")
    return "_".join(symbols)


def model_type_without_time(model_type: str) -> str:
    """Removes the ``t`` symbol from the model type string.

    Args:
        model_type: Original model type string.

    Returns:
        Model type string without time (e.g., 't_x_mu' -> 'x_mu').
    """
    return "_".join(s for s in _symbols(model_type) if s != "t")


def get_vmap_axes(model_type: str) -> tuple[None | int, ...]:
    """Get the axes to vmap.

    Args:
        model_type: the model type string.

    Returns:
        in_axes argument for vmap.
    """
    if model_type == "":
        return (None,)
    list_of_symbols = model_type.split("_")
    return (None,) + tuple(
        None if sym in UNBATCHED_SYMBOLS else 0 for sym in list_of_symbols
    )


def get_vmap_axes_rhs(model_type: str) -> tuple[None | int, ...]:
    """Get the axes to vmap a rhs.

    Args:
        model_type: the model type string.

    Returns:
        in_axes argument for vmap.
    """
    if model_type == "":
        return tuple()
    list_of_symbols = model_type.split("_")
    return tuple(0 for sym in list_of_symbols if sym not in UNBATCHED_SYMBOLS)

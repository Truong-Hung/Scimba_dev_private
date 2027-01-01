"""Shared helpers of the linear_approximation tests.

Family-specific builders live in ``helpers/la_<family>.py`` (one module per
family); this module holds the pieces every family repeats.
"""

import logging

import numpy as np

import scimba
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping

xp = scimba.xp


def identity(x):
    """The identity map (forward and inverse of :data:`IDENTITY`)."""
    return x


def zero(x):
    """Scalar zero data, one value per point."""
    return xp.zeros(x.shape[:-1] + (1,))


def one(x):
    """Scalar one data, one value per point."""
    return xp.ones(x.shape[:-1] + (1,))


def identity_mapping():
    """A one-patch identity :class:`Mapping`."""
    return Mapping(mappings=[InvertibleFunction(identity, identity)])


def dense(apply, n):
    """The ``n x n`` matrix of the linear map ``apply`` (columns = images of e_i)."""
    return np.asarray(scimba.jit(scimba.vmap(apply))(xp.asarray(np.eye(n)))).T


def compilations(fn):
    """``fn()`` and the number of jit programs compiled while it ran."""
    messages = []

    class Record(logging.Handler):
        def emit(self, record):
            messages.append(record.getMessage())

    logger = logging.getLogger("jax")
    handler, level = Record(), logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    try:
        with scimba.log_compiles(True):
            out = fn()
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)
    return out, sum(m.startswith("Compiling") for m in messages)


def relative_l2(a, b, weights=None):
    """Relative (weighted) discrete l2 distance ``|a - b| / |b|``."""
    a, b = np.asarray(a), np.asarray(b)
    w = np.ones(b.shape[0]) if weights is None else np.asarray(weights)
    w = w.reshape((-1,) + (1,) * (b.ndim - 1))
    return float(np.sqrt(np.sum(w * (a - b) ** 2) / np.sum(w * b**2)))


def rate(errors, sizes):
    """Observed convergence orders between consecutive levels."""
    e, h = np.asarray(errors, float), np.asarray(sizes, float)
    return np.log(e[1:] / e[:-1]) / np.log(h[1:] / h[:-1])

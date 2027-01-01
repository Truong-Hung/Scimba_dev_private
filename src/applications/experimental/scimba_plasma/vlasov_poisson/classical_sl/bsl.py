import numpy as np
from scipy.fft import (
    fft,
    fftfreq,  # noqa: F401
    ifft,
)


def bspline(p, j, x):
    """Return the value at x in [0,1[ of the B-spline with integer nodes of degree p with support starting at j.

    Implemented recursively using the de Boor's recursion formula.

    Args:
        p: Degree of the B-spline.
        j: Starting support node.
        x: Evaluation point in [0,1[.

    Returns:
        Value of the B-spline at x.
    """
    assert (x >= 0.0) & (x <= 1.0)
    assert isinstance(p, int) & isinstance(j, int)
    if p == 0:
        if j == 0:
            return 1.0
        else:
            return 0.0
    else:
        w = (x - j) / p
        w1 = (x - j - 1) / p
    return w * bspline(p - 1, j, x) + (1 - w1) * bspline(p - 1, j + 1, x)


class BSpline:
    """Class to compute BSL advection of 1d function."""

    def __init__(self, p, xmin, xmax, ncells):
        assert p & 1 == 1  # check that p is odd
        self.p = p
        self.ncells = ncells
        # compute eigenvalues of degree p b-spline matrix
        self.modes = 2 * np.pi * np.arange(ncells) / ncells
        self.deltax = (xmax - xmin) / ncells

        self.eig_bspl = bspline(p, -(p + 1) // 2, 0.0)
        for j in range(1, (p + 1) // 2):
            self.eig_bspl += (
                bspline(p, j - (p + 1) // 2, 0.0) * 2 * np.cos(j * self.modes)
            )

        self.eigalpha = np.zeros(ncells, dtype=complex)

    def interpolate_disp(self, f, alpha):
        """Compute the interpolating spline of degree p of odd degree of a function f on a periodic uniform mesh.

        At all points xi-alpha.
        """
        p = self.p
        assert np.size(f) == self.ncells
        # compute eigenvalues of cubic splines evaluated at displaced points
        ishift = np.floor(-alpha / self.deltax)
        beta = -ishift - alpha / self.deltax
        self.eigalpha.fill(0.0)
        for j in range(-(p - 1) // 2, (p + 1) // 2 + 1):
            self.eigalpha += bspline(p, j - (p + 1) // 2, beta) * np.exp(
                (ishift + j) * 1j * self.modes
            )

        # compute interpolating spline using fft and properties of circulant matrices
        return np.real(ifft(fft(f) * self.eigalpha / self.eig_bspl))

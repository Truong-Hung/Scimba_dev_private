# u + curl curl u = f on the unit square cut into 3 patches, multipatch B-spline H(curl)
# (degree 2), PCG with the Hiptmair-Xu auxiliary space preconditioner.
DEGREE = 2
REFINEMENTS = ((4, 2), (8, 3), (16, 4))  # (cells per patch direction, MG levels)


def u_exact(x):
    """Exact field, with a zero tangential trace on the unit square."""
    return xp.stack([xp.sin(np.pi * x[1]), xp.sin(np.pi * x[0])])


def source(x):
    """``u + curl curl u = (1 + pi^2) u``."""
    return (1.0 + np.pi**2) * u_exact(x)


def _affine(p, params):
    return params[0:2] + p[0] * params[2:4] + p[1] * params[4:6]


def make_macro_mesh():
    """Three affine patches of the unit square, in a T-junction."""
    maps = [
        FunctionQuadMapping(_affine, np.r_[0, 0, 0.5, 0, 0, 1]),
        FunctionQuadMapping(_affine, np.r_[1.0, 0.0, 0, 0.5, -0.5, 0]),
        FunctionQuadMapping(_affine, np.r_[0.5, 0.5, 0.5, 0, 0, 0.5]),
    ]
    segments = [
        Segment(0, 1, (0, 1), 1, 2, (0, 1), False),
        Segment(0, 1, (1, 2), 2, 3, (0, 1), False),
        Segment(1, 1, (0, 1), 2, 0, (0, 1), True),
    ]
    unit = (np.array([0.0, 1.0]), np.array([0.0, 1.0]))
    return MacroMesh.from_segments(
        maps,
        segments,
        [(np.array([0.0, 1.0]), np.array([0.0, 0.5, 1.0])), unit, unit],
    )


MACRO = make_macro_mesh()


def layout(n):
    """The block mesh with ``n`` cells per patch direction (nested in ``n``)."""
    g = np.linspace(0.0, 1.0, n + 1)
    breaks = [(g, np.r_[0.5 * g, 0.5 + 0.5 * g[1:]]), (g, g), (g, g)]
    return BlockStructuredMesh(
        MACRO, None, UnitSquareTensorized(dim=2, order=6), breaks=breaks
    )


for n, levels in REFINEMENTS:
    form = HcurlWeakForm(dim=2, f=source)
    sequence = SplineDeRham(layout(n), DEGREE)
    container = sequence.container("hcurl", form)
    hiptmair = spline_auxiliary_space(layout, DEGREE, "hcurl", n, levels, container)
    flat, report = container.solve_linear(
        tol=1e-8, return_report=True, preconditioner=hiptmair
    )

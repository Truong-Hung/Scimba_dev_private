# -Delta u = 1 with u = 0 on the boundary, on six domains defined by level sets
# (squircle, annulus, flower, heart, star, batman): one small PINN per domain,
# the boundary condition enforced weakly. No mesh and no mapping is needed.
DOMAINS = [
    ("Squircle", Squircle2D(a=1.0, b=1.0, p=4.0, is_main_domain=True)),
    ("Annulus", Annulus2D(r_inner=0.4, r_outer=1.0, is_main_domain=True)),
    ("Flower", Flower2D(R=1.0, a=0.3, n=3, is_main_domain=True)),
    ("Heart", Heart2D(R=1.0, p=1.0, is_main_domain=True)),
    ("Star", Star2D(R=1.0, a=0.5, n=3, is_main_domain=True)),
    ("Batman", Batman2D(is_main_domain=True)),
]

for (name, domain), n_epochs in zip(DOMAINS, [50, 80, 200, 500, 600, 1000]):
    model = LaplacianDirichletND(domain, f_rhs=lambda xy: jnp.array([1.0]), bc="weak")
    sampler = TensorizedSampler([DomainSampler(domain)], bc=True)   # inside and on the boundary
    nn = MLP(in_size=2, out_size=1, hidden_sizes=[24, 24], key=key)
    space = ApproximationSpace({"x": 2}, [(nn, "scalar", None)], model_type="x")
    pinn = Projector(model, space, sampler,
                     weights={"interior": [1.0], "boundary": [100.0]},   # weak boundary term
                     matrix_regularization=5e-7)
    key, pinn = pinn.project(key, space, n_epochs, 5000, 4000)   # interior, boundary points

# Parametric Helmholtz  -Delta u + k^2 u = f  on (-1, 1)^2, mu in (0, 1), with the
# exact solution u = cos(k pi x) cos(k pi y) exp(-mu^2), which is 2-periodic.
# The boundary conditions are enforced strongly by a periodic (Fourier) embedding:
# the network sees (cos, sin) of the coordinates instead of (x, y), so it is periodic
class HelmholtzResidual(InteriorResidual):
    def __init__(self, domain, f_rhs=None):
        super().__init__(domain=domain, size=1, model_type="x_mu", f_rhs=f_rhs)

    def construct_residual(self, *vars):
        rho = vars[0]
        return -rho.laplacian("x") + FREQUENCY**2 * rho

class HelmholtzND(AbstractPhysicalModel):
    def __init__(self, main_domain, f_rhs=None):
        super().__init__(main_domain=main_domain)
        self.physical_residuals = {
            main_domain.get_label(): HelmholtzResidual(domain=main_domain, f_rhs=f_rhs)}

DOM_X = Square2D([(-1.0, 1.0), (-1.0, 1.0)], is_main_domain=True)
sampler = TensorizedSampler([DomainSampler(DOM_X), UniformParametricSampler([(0.0, 1.0)])],
                            bc=False)                       # no boundary points needed

nn = MLP(in_size=3, out_size=1, hidden_sizes=[16, 16], key=key,
         embedding="periodic", periods=[2.0, 2.0],
         embedding_axes=[0, 1],                             # mu goes through unchanged
         n_periodic_features=1)
space = ApproximationSpace({"x": 2}, [(nn, "scalar", None)], model_type="x_mu")

pinn = Projector(HelmholtzND(DOM_X, f_rhs), space, sampler)
key, pinn = pinn.project(key, space, 150, 2000)             # epochs, collocation points

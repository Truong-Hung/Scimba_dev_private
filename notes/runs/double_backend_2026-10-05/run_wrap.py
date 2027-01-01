"""Run a script with chosen scheme methods wrapped in scimba.jit(torch_compile=True)."""
import os, runpy, sys
import scimba
scimba.set_backend(os.environ.get("SCIMBA_BACKEND", "torch"))
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import EllipticFEscheme
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme_mono_space import EllipticFEschemeMonoSpace
for name in os.environ["WRAP"].split(","):
    for cls in (EllipticFEschemeMonoSpace, EllipticFEscheme):
        if name in cls.__dict__:
            raw = cls.__dict__[name]
            fn = raw.__func__ if isinstance(raw, (classmethod, staticmethod)) else raw
            wrapped = scimba.jit(fn, torch_compile=True)
            setattr(cls, name, staticmethod(wrapped) if isinstance(raw, staticmethod) else (classmethod(wrapped) if isinstance(raw, classmethod) else wrapped))
            print("wrapped", cls.__name__, name, type(raw).__name__, flush=True)
sys.argv = [sys.argv[1]]
runpy.run_path(sys.argv[0], run_name="__main__")

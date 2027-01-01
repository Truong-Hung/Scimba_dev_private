"""Fine-tuning of pre-trained networks with a few adapter parameters."""

from scimba_jax.nonlinear_approximation.fine_tuning.adapter import Adapter
from scimba_jax.nonlinear_approximation.fine_tuning.api import (
    ADAPTERS,
    SPECTRAL_ADAPTERS,
    fine_tune,
    merge_adapters,
)
from scimba_jax.nonlinear_approximation.fine_tuning.bias import BiasAdapter
from scimba_jax.nonlinear_approximation.fine_tuning.diag import Diag
from scimba_jax.nonlinear_approximation.fine_tuning.diagnostics import (
    AdapterSummary,
    SpectrumReport,
    adapter_summary,
    expected_gauge,
    gram_report,
    projector_gram_report,
    spectrum_report,
)
from scimba_jax.nonlinear_approximation.fine_tuning.dora import DoRA
from scimba_jax.nonlinear_approximation.fine_tuning.lokr import LoKr
from scimba_jax.nonlinear_approximation.fine_tuning.lora import LoRA
from scimba_jax.nonlinear_approximation.fine_tuning.low_rank import LowRankAdapter
from scimba_jax.nonlinear_approximation.fine_tuning.oft import OFT
from scimba_jax.nonlinear_approximation.fine_tuning.pissa import PiSSA
from scimba_jax.nonlinear_approximation.fine_tuning.second_order import (
    SECOND_ORDER_OPTIONS,
    balance_adapters,
    second_order_options,
)
from scimba_jax.nonlinear_approximation.fine_tuning.spectral_adapter import (
    SpectralAdapter,
)
from scimba_jax.nonlinear_approximation.fine_tuning.spectral_lora import SpectralLoRA
from scimba_jax.nonlinear_approximation.fine_tuning.spectral_modescale import (
    SpectralModeScale,
)
from scimba_jax.nonlinear_approximation.fine_tuning.spectral_tucker import (
    SpectralTucker,
)
from scimba_jax.nonlinear_approximation.fine_tuning.svf import SVF
from scimba_jax.nonlinear_approximation.fine_tuning.vera import VeRA

__all__ = [
    "ADAPTERS",
    "SECOND_ORDER_OPTIONS",
    "AdapterSummary",
    "SpectrumReport",
    "adapter_summary",
    "balance_adapters",
    "expected_gauge",
    "gram_report",
    "projector_gram_report",
    "second_order_options",
    "spectrum_report",
    "OFT",
    "SPECTRAL_ADAPTERS",
    "SVF",
    "Adapter",
    "BiasAdapter",
    "Diag",
    "DoRA",
    "LoKr",
    "LoRA",
    "LowRankAdapter",
    "PiSSA",
    "SpectralAdapter",
    "SpectralLoRA",
    "SpectralModeScale",
    "SpectralTucker",
    "VeRA",
    "fine_tune",
    "merge_adapters",
]

"""Trial manifolds of the reduced models (plan notes/rom_time_and_manifold_plan.md).

:class:`TrialManifold` (``base.py``) is the map ``z -> u`` a reduced model
searches the solution on; :class:`LinearManifold` (``linear.py``) wraps a
reduced basis (the existing models); :class:`PODClosureManifold`
(``closure.py``) is the quadratic manifold of Geelen and Willcox;
:class:`FeatureManifold` (``base.py``) is the one class every manifold is
(``decode = B phi(z)``, ``phi`` a network, ``B`` optional), with
``networks.py`` the scimba networks as feature maps. Phase HR1 adds
:class:`SampledManifold` (``sampled.py``, a decoder known on a sample only),
:class:`GaussianEncoder` (``stochastic.py``) and :func:`transition_map`
(``local.py``). Phase C1 adds the continuous decoder ``D(z, x)``
(``continuous.py``) and its encoders (``continuous_encoders.py``).
"""

from scimba_jax.rom.manifold.base import (
    FeatureManifold,
    FeatureMap,
    FeatureTangent,
    IdentityFeatures,
    ManifoldTangent,
    SpaceBasis,
    TrialManifold,
    resolve_manifold,
)
from scimba_jax.rom.manifold.centered import (
    AffineFeatures,
    CenteredManifold,
    center_snapshots,
)
from scimba_jax.rom.manifold.closure import PODClosureManifold, QuadraticFeatures
from scimba_jax.rom.manifold.continuous import (
    ContinuousDecoderManifold,
    CoordinateFeatures,
    dof_coordinates,
)
from scimba_jax.rom.manifold.continuous_encoders import (
    AutoDecoderLatents,
    PODCoefficientEncoder,
    PointNetEncoder,
)
from scimba_jax.rom.manifold.elliptic import FullDecode
from scimba_jax.rom.manifold.linear import LinearManifold
from scimba_jax.rom.manifold.local import transition_map
from scimba_jax.rom.manifold.networks import ClosureDecoder, NetworkFeatures
from scimba_jax.rom.manifold.sampled import (
    SampledFeatures,
    SampledManifold,
    teacher_targets,
)
from scimba_jax.rom.manifold.stochastic import GaussianEncoder

__all__ = [
    "AffineFeatures",
    "AutoDecoderLatents",
    "ContinuousDecoderManifold",
    "CoordinateFeatures",
    "PODCoefficientEncoder",
    "PointNetEncoder",
    "dof_coordinates",
    "CenteredManifold",
    "ClosureDecoder",
    "FeatureManifold",
    "FeatureMap",
    "FeatureTangent",
    "FullDecode",
    "GaussianEncoder",
    "IdentityFeatures",
    "LinearManifold",
    "ManifoldTangent",
    "NetworkFeatures",
    "PODClosureManifold",
    "QuadraticFeatures",
    "SampledFeatures",
    "SampledManifold",
    "SpaceBasis",
    "TrialManifold",
    "center_snapshots",
    "resolve_manifold",
    "teacher_targets",
    "transition_map",
]

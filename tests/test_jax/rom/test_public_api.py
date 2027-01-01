"""The public ROM classes are importable from ``scimba_jax.rom``."""

import scimba_jax.rom as rom


def test_all_names_are_exported():
    assert len(rom.__all__) == len(set(rom.__all__))
    for name in rom.__all__:
        assert hasattr(rom, name), name
    for name in (
        "LinearROM",
        "NonlinearROM",
        "POD",
        "OperatorEIM",
        "ParametricProblem",
    ):
        assert name in rom.__all__


def test_continuous_decoder_names_are_exported():
    import scimba_jax.rom.manifold as manifold

    for name in (
        "ContinuousDecoderManifold",
        "CoordinateFeatures",
        "PointNetEncoder",
        "PODCoefficientEncoder",
        "AutoDecoderLatents",
        "dof_coordinates",
    ):
        assert name in manifold.__all__ and hasattr(manifold, name)

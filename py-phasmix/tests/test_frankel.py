"""Property-based tests for Frankel et al. 2023's zebra stripe method."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from phasmock.backgrounds import ExponentialAction
from phasmock.models import ActionAngleTransforms, Frankel, PowerLawRelation

from phasmix.fit.frankel import FrankelResult, compute_frankel_parameters

if TYPE_CHECKING:
    from typing import Final

    from phasmock.models import FrequencyAngle


num_particles: Final[int] = 4096
max_time: Final[float] = 4.0


@pytest.fixture(scope="module")
def frankel_sample() -> tuple[FrequencyAngle, FrankelResult]:
    """Generate one reproducible catalogue and fit it before testing shifts."""
    # Spread the sample across frequencies of order unity to condition the fit.
    relation = PowerLawRelation(scale_jz=3.0, scale_omegaz=1.0, exponent=2.0)
    model = Frankel(amplitude=0.5, time=2.0, offset=0.3, background=ExponentialAction(scale=3.0), relation=relation, m=1)
    transforms = ActionAngleTransforms(relation=relation)
    particles = model.sample(num_particles, rng=0).transform(transforms.to_frequency_angle).points
    original = compute_frankel_parameters(particles.omegaz, particles.thetaz, max_time=max_time)
    return particles, original


@settings(max_examples=24, deadline=None, derandomize=True)
@example(shift=-np.pi)
@example(shift=np.pi)
@given(shift=st.floats(-np.pi, np.pi))
def test_angle_shift(frankel_sample: tuple[FrequencyAngle, FrankelResult], shift: float) -> None:
    """A global angle shift changes only the fitted phase, modulo one turn."""
    particles, original = frankel_sample
    rotated = compute_frankel_parameters(particles.omegaz, particles.thetaz + shift, max_time=max_time)

    # Allow for search and polishing error across independent optimizer runs.
    np.testing.assert_allclose(rotated.amplitude, original.amplitude, rtol=0, atol=0.04)
    np.testing.assert_allclose(rotated.t, original.t, rtol=0, atol=0.3)
    phase_error = (rotated.thetaz0 - original.thetaz0 - shift + np.pi) % (2 * np.pi) - np.pi
    np.testing.assert_allclose(phase_error, 0.0, rtol=0, atol=0.15)

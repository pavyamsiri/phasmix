"""Snapshot tests for Tepper-Garcia et al. 2025's Fourier method."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest
from phasmock.models import ZVz
from phasmock.recipe import ModelRecipe

from phasmix.background_estimators import estimate_scale_factor
from phasmix.fit.ttg_fourier import compute_ttg_coeffs, detect_ttg_phase_spiral

if TYPE_CHECKING:
    from typing import Final, Literal

    from pytest_regressions.ndarrays_regression import NDArraysRegressionFixture


max_mode: Final[int] = 3
num_r_bins: Final[int] = 20


@pytest.mark.parametrize("alpha", [0, 1])
def test_ttgfourier_snapshot(ndarrays_regression: NDArraysRegressionFixture, alpha: Literal[0, 1]) -> None:
    """Compare TTG Fourier measurements for a baseline."""
    recipe = ModelRecipe.from_yaml(Path(__file__).parent.parent / "recipes/ttgfourier_recipe.yaml")
    particles = recipe.generate()
    assert isinstance(particles.points, ZVz)

    scale_factor = estimate_scale_factor(particles.points.z, particles.points.vz)
    r = np.hypot(particles.points.z, particles.points.vz / scale_factor)
    theta = np.arctan2(particles.points.vz, scale_factor * particles.points.z)

    r_edges = np.linspace(0.0, np.max(r), num_r_bins + 1)

    coeffs = compute_ttg_coeffs(
        r,
        theta,
        max_mode=3,
        r_edges=r_edges,
    )
    res = detect_ttg_phase_spiral(coeffs)

    ndarrays_regression.check(
        {
            "strength_m1": res.strength,
            "strength_m2": res.strength_m2,
            "orientation": res.orientation,
            "amp_criterion": res.amp_criterion,
            "slope_criterion": res.slope_criterion,
            "slope_error_criterion": res.slope_error_criterion,
            "monotonicity_criterion": res.monotonicity_criterion,
            "amps": res.amps,
            "phase": res.phase,
            "winding": res.winding,
        },
        basename=f"ttg_alpha_{alpha}",
        default_tolerance={"rtol": 1e-12, "atol": 1e-12},
    )

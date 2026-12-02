"""Snapshot tests for Frankel et al. 2023's zebra stripe method."""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import patch

import numpy as np
from phasmock.coordinates import ActionAngle
from phasmock.models import ActionAngleTransforms, Frankel
from phasmock.recipe import ModelRecipe
from scipy.optimize import differential_evolution

from phasmix.fit.frankel import compute_frankel_parameters

if TYPE_CHECKING:
    from pytest_regressions.ndarrays_regression import NDArraysRegressionFixture


def test_frankel_snapshot(ndarrays_regression: NDArraysRegressionFixture) -> None:
    """Compare the fitted parameters and reconstructed counts against a baseline."""
    recipe = ModelRecipe.from_yaml(Path(__file__).parent.parent / "recipes/frankel_recipe.yaml")
    model = recipe.model
    assert isinstance(model, Frankel)

    catalogue = recipe.generate()
    assert isinstance(catalogue.points, ActionAngle)
    transforms = ActionAngleTransforms(relation=model.relation)
    points = transforms.to_frequency_angle(catalogue.points)

    # The recipe seeds the catalogue. Seed the optimizer independently.
    seeded_optimizer = partial(differential_evolution, rng=np.random.default_rng(17421))
    with patch("phasmix.fit.frankel.optimize.differential_evolution", new=seeded_optimizer):
        result = compute_frankel_parameters(points.omegaz, points.thetaz, max_time=4.0)

    thetaz_mesh, omegaz_mesh = np.meshgrid(
        np.linspace(0.0, 2 * np.pi, 16, endpoint=False),
        np.linspace(0.15, 0.95, 12),
    )
    ndarrays_regression.check(
        {
            "amplitude": np.asarray(result.amplitude),
            "thetaz0": np.asarray(result.thetaz0),
            "winding_time": np.asarray(result.t),
            "reconstructed_counts": result.reconstruct(thetaz_mesh, omegaz_mesh),
        },
        basename="frankel",
        default_tolerance={"rtol": 1e-4, "atol": 1e-5},
    )

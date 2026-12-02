"""Test the Frankel et al. 2023 zebra stripes phase spiral method."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from matplotlib import cm
from matplotlib import colors as mplcolors
from matplotlib import pyplot as plt
from phasmock.backgrounds import ExponentialAction
from phasmock.models import (
    ActionAngle,
    ActionAngleTransforms,
    Frankel,
    FrequencyAngle,
    FrequencyRelation,
    ParticleCatalogue,
    PowerLawRelation,
)
from rich.console import Console
from rich.logging import RichHandler

from phasmix.fit.frankel import compute_frankel_parameters

if TYPE_CHECKING:
    from typing import Final

    from optype import numpy as onp

FORMAT: Final[str] = "%(message)s"
GYR_PER_KPC_KMS: Final[float] = 0.9777922217
log: Final[logging.Logger] = logging.getLogger(__name__)


def setup_logging() -> None:
    """Set up logging."""
    console = Console()
    console_handler = RichHandler(console=console, show_time=False, markup=True)
    handlers: list[logging.Handler] = [console_handler]
    logging.basicConfig(
        level="NOTSET",
        format=FORMAT,
        datefmt="[%X]",
        handlers=handlers,
        encoding="utf-8",
    )
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    logging.getLogger("PIL").setLevel(logging.WARNING)


def _generate_mock() -> tuple[ParticleCatalogue[ActionAngle], ActionAngleTransforms]:
    relation = PowerLawRelation()
    model = Frankel(amplitude=0.43, time=0.5, offset=0.3, background=ExponentialAction(scale=3.0), relation=relation, m=1)
    num_particles: int = 100_000
    particles = model.sample(num_particles)

    transforms = ActionAngleTransforms(relation=relation)

    return (particles, transforms)


def main() -> None:
    data, transforms = _generate_mock()

    freq_angle = data.transform(transforms.to_frequency_angle)
    omegaz = freq_angle.points.omegaz
    thetaz = freq_angle.points.thetaz

    omegaz_bins = np.linspace(20.0, 100.0, 101)
    omegaz_centres = 0.5 * (omegaz_bins[:-1] + omegaz_bins[1:])

    thetaz_bins = np.linspace(0.0, 2.0 * np.pi, 181)
    thetaz_centres = 0.5 * (thetaz_bins[:-1] + thetaz_bins[1:])

    thetaz_mesh, omegaz_mesh = np.meshgrid(thetaz_centres, omegaz_centres)

    density, _, _ = np.histogram2d(thetaz, omegaz, bins=(thetaz_bins, omegaz_bins))

    result = compute_frankel_parameters(omegaz, thetaz)
    log.info("Amplitude = %f", result.amplitude)
    log.info("thetaz0 = %f deg", np.rad2deg(result.thetaz0))
    log.info("t = %f Gyr", result.t * GYR_PER_KPC_KMS)

    sm = cm.ScalarMappable(cmap="viridis", norm=mplcolors.Normalize())
    fig = plt.figure()
    gs = fig.add_gridspec(nrows=1, ncols=3, width_ratios=(1.0, 1.0, 0.05))
    obs_axes = fig.add_subplot(gs[0])
    model_axes = fig.add_subplot(gs[1])
    cbar_axes = fig.add_subplot(gs[2])

    _ = obs_axes.set_title("Observed")
    _ = model_axes.set_title("Reconstruction")

    for ax in (obs_axes, model_axes):
        _ = ax.set_xlabel(r"$\theta_{z} \,\, (\mathrm{rad})$")
        _ = ax.set_ylabel(r"$\Omega_{z} \,\, (\mathrm{km}/\mathrm{s}/\mathrm{kpc})$")

    _ = obs_axes.pcolormesh(thetaz_mesh, omegaz_mesh, density.T, norm=sm.norm, cmap=sm.get_cmap())
    _ = model_axes.pcolormesh(
        thetaz_mesh, omegaz_mesh, result.reconstruct(thetaz_mesh, omegaz_mesh), norm=sm.norm, cmap=sm.get_cmap()
    )
    _ = fig.colorbar(sm, cax=cbar_axes, label="Count")

    fig.tight_layout()
    fig.savefig("out.png")
    plt.close(fig)


if __name__ == "__main__":
    setup_logging()
    main()

"""Mock data generator for phase spirals in Omegaz-thetaz space."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from matplotlib import cm
from matplotlib import colors as mplcolors
from matplotlib import pyplot as plt

from phasmix.fit.frankel import compute_frankel_parameters

if TYPE_CHECKING:
    from typing import Final

    from optype import numpy as onp

GYR_PER_KPC_KMS: Final[float] = 0.9777922217


@dataclass(frozen=True)
class FrankelMockModel:
    # Perturbation parameters
    amplitude: float
    time: float
    offset: float

    # Background parameters
    mean_jz: float = 3.0
    scale_jz: float = 6.0
    scale_omegaz: float = 70.0
    exponent: float = 0.25

    def model_phase(self, *, omega_ref: float = 60.0) -> float:
        return np.mod(self.offset + omega_ref * self.time, 2 * np.pi)

    def generate(
        self, num_particles: int, *, rng: np.random.Generator | None = None
    ) -> tuple[onp.Array1D[np.float64], onp.Array1D[np.float64]]:
        _rng = np.random.default_rng() if rng is None else rng

        # sample Omegaz
        jz_samples = _rng.exponential(scale=self.mean_jz, size=num_particles)
        omegaz = self._frequency_from_action(jz_samples)

        # sample thetaz
        psi = FrankelMockModel.sample_perturbed_angles(_rng, num_particles, self.amplitude)
        thetaz = np.mod(psi + omegaz * self.time + self.offset, 2.0 * np.pi)

        return omegaz, thetaz

    def _frequency_from_action(self, jz: onp.Array1D[np.float64]) -> onp.Array1D[np.float64]:
        return self.scale_omegaz * np.power(1 + jz / self.scale_jz, -self.exponent)

    @staticmethod
    def sample_perturbed_angles(
        rng: np.random.Generator,
        num_particles: int,
        alpha: float,
    ) -> onp.Array1D[np.float64]:
        if not 0.0 <= alpha <= 1.0:
            msg = "alpha must lie within [0, 1]"
            raise ValueError(msg)

        angles = np.empty(num_particles)
        remaining = np.arange(num_particles)

        num_trials: int = 1
        while remaining.size > 0:
            proposal = rng.uniform(0.0, 2 * np.pi, size=remaining.size)

            probability = (1 + alpha * np.cos(proposal)) / (1 + alpha)

            accepted = rng.random(remaining.size) < probability

            angles[remaining[accepted]] = proposal[accepted]
            remaining = remaining[~accepted]
            num_trials += 1

        return angles


def main() -> None:
    omegaz_bins = np.linspace(20.0, 100.0, 101)
    omegaz_centres = 0.5 * (omegaz_bins[:-1] + omegaz_bins[1:])

    thetaz_bins = np.linspace(0.0, 2.0 * np.pi, 181)
    thetaz_centres = 0.5 * (thetaz_bins[:-1] + thetaz_bins[1:])

    model = FrankelMockModel(
        amplitude=0.5,
        time=0.8,
        offset=0.0,
    )

    omegaz, thetaz = model.generate(10_000, rng=np.random.default_rng(3234))
    result = compute_frankel_parameters(omegaz, thetaz, omegaz_bins=omegaz_bins)
    print(f"Amplitude = {result.amplitude}")
    print(f"thetaz0 = {np.rad2deg(result.thetaz0)} deg")
    print(f"t = {result.t * GYR_PER_KPC_KMS} Gyr, {result.t} internal units")
    omega_ref: float = 60.0
    theta_ref = np.mod(result.thetaz0 + omega_ref * result.t, 2 * np.pi)
    print(f"Angle at Omega_ref = {omega_ref} is {np.rad2deg(theta_ref)} deg (Model)")
    print(f"Angle at Omega_ref = {omega_ref} is {np.rad2deg(model.model_phase())} deg ( Fit )")

    thetaz_mesh, omegaz_mesh = np.meshgrid(thetaz_centres, omegaz_centres)

    density, _, _ = np.histogram2d(thetaz, omegaz, bins=(thetaz_bins, omegaz_bins))
    reconstruction = result.reconstruct(thetaz_mesh, omegaz_mesh)

    sm = cm.ScalarMappable(cmap="viridis", norm=mplcolors.Normalize())
    fig = plt.figure()
    axes = fig.add_subplot(131)
    recons_axes = fig.add_subplot(132)
    resid_axes = fig.add_subplot(133)

    _ = axes.pcolormesh(thetaz_mesh, omegaz_mesh, density.T, norm=sm.norm, cmap=sm.get_cmap())
    _ = recons_axes.pcolormesh(thetaz_mesh, omegaz_mesh, reconstruction, norm=sm.norm, cmap=sm.get_cmap())
    img = resid_axes.pcolormesh(
        thetaz_mesh, omegaz_mesh, reconstruction - density.T, norm=mplcolors.CenteredNorm(vcenter=0.0), cmap="seismic"
    )
    _ = fig.colorbar(img)

    plt.show()
    plt.close()


if __name__ == "__main__":
    main()

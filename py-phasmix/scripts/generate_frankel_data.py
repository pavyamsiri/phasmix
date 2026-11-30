"""Mock data generator for phase spirals in Omegaz-thetaz space."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from matplotlib import cm
from matplotlib import colors as mplcolors
from matplotlib import pyplot as plt

from phasmix.background_estimators import estimate_gaussian_smooth_background_axisymmetric
from phasmix.fit import FitSuccess, Fixed, MaskConfig, PSpiralFitter, ParameterBounds, SigmoidMaskConfig, create_sigmoid_mask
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

    def model_phase(self) -> float:
        omega_ref: float = self._frequency_from_action(np.array([0.5**2]))[0]
        print(f"Reference omegaz (500pc) = {omega_ref}")
        return np.mod(self.offset + omega_ref * self.time, 2 * np.pi)

    def generate(
        self, num_particles: int, *, rng: np.random.Generator | None = None
    ) -> tuple[
        onp.Array1D[np.float64],
        onp.Array1D[np.float64],
        onp.Array1D[np.float64],
    ]:
        _rng = np.random.default_rng() if rng is None else rng

        # sample Omegaz
        jz_samples = _rng.exponential(scale=self.mean_jz, size=num_particles)
        omegaz = self._frequency_from_action(jz_samples)

        # sample thetaz
        psi = FrankelMockModel.sample_perturbed_angles(_rng, num_particles, self.amplitude)
        thetaz = np.mod(psi + omegaz * self.time + self.offset, 2.0 * np.pi)

        return jz_samples, omegaz, thetaz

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

    thetaz_mesh, omegaz_mesh = np.meshgrid(thetaz_centres, omegaz_centres)

    xz_bins = np.linspace(-4.0, 4.0, 103)
    xz_centres = 0.5 * (xz_bins[:-1] + xz_bins[1:])

    yz_bins = np.linspace(-4.0, 4.0, 101)
    yz_centres = 0.5 * (yz_bins[:-1] + yz_bins[1:])

    xz_mesh, yz_mesh = np.meshgrid(xz_centres, yz_centres)

    model = FrankelMockModel(
        amplitude=0.5,
        time=0.8,
        offset=0.0,
    )

    jz, omegaz, thetaz = model.generate(100_000, rng=np.random.default_rng(3234))
    xz = np.sqrt(jz) * np.cos(thetaz)
    yz = np.sqrt(jz) * np.sin(thetaz)
    result = compute_frankel_parameters(omegaz, thetaz, omegaz_bins=omegaz_bins)
    print(f"Amplitude = {result.amplitude}")
    print(f"thetaz0 = {np.rad2deg(result.thetaz0)} deg")
    print(f"t = {result.t * GYR_PER_KPC_KMS} Gyr, {result.t} internal units")
    omega_ref: float = 60.0
    theta_ref = np.mod(result.thetaz0 + omega_ref * result.t, 2 * np.pi)
    print(f"Angle at Omega_ref = {omega_ref} is {np.rad2deg(theta_ref)} deg (Model)")
    print(f"Angle at Omega_ref = {omega_ref} is {np.rad2deg(model.model_phase())} deg ( Fit )")

    density, _, _ = np.histogram2d(thetaz, omegaz, bins=(thetaz_bins, omegaz_bins))
    reconstruction = result.reconstruct(thetaz_mesh, omegaz_mesh)

    act_density, _, _ = np.histogram2d(xz, yz, bins=(xz_bins, yz_bins))
    act_bg = estimate_gaussian_smooth_background_axisymmetric(xz, yz, xz_bins, yz_bins)
    fitter = PSpiralFitter(
        backend="rust",
        optimizer="differential_evolution",
        mask_func=SigmoidMaskConfig(z_scale=2.0, vz_scale=2.0),
        bounds=ParameterBounds(scale_factor=Fixed(1.0), b=(0.005, 0.5), c=(0.0, 0.004)),
    )
    res = fitter.fit_spiral_with_background(act_density.T, act_bg, xz_mesh, yz_mesh, winding=-1)
    assert isinstance(res, FitSuccess)
    print(f"Alinder model took {res.result.num_iterations} iterations")
    print(f"alpha = {res.result.final_model.components[0].alpha}")
    print(f"b = {res.result.final_model.components[0].b}")
    print(f"c = {res.result.final_model.components[0].c}")
    print(f"theta0 = {np.rad2deg(res.result.final_model.components[0].theta0)} deg")
    print(f"scale factor = {res.result.final_model.components[0].scale_factor}")
    print(f"rho = {res.result.final_model.components[0].rho}")
    print(f"model phase = {np.rad2deg(res.result.final_model.components[0].model_phase())} deg")

    sm = cm.ScalarMappable(cmap="viridis", norm=mplcolors.Normalize())
    fig = plt.figure()
    axes = fig.add_subplot(221)
    recons_axes = fig.add_subplot(222)
    act_axes = fig.add_subplot(223)
    fit_axes = fig.add_subplot(224)

    _ = axes.pcolormesh(thetaz_mesh, omegaz_mesh, density.T, norm=sm.norm, cmap=sm.get_cmap())
    _ = recons_axes.pcolormesh(thetaz_mesh, omegaz_mesh, reconstruction, norm=sm.norm, cmap=sm.get_cmap())
    _ = act_axes.pcolormesh(xz_mesh, yz_mesh, act_density.T, norm=sm.norm, cmap=sm.get_cmap())
    _ = fit_axes.pcolormesh(xz_mesh, yz_mesh, res.result.final_model.prediction(), norm=sm.norm, cmap=sm.get_cmap())

    plt.show()
    plt.close()


if __name__ == "__main__":
    main()

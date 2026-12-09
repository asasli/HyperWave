"""LVK time-domain CBC waveform facade (bilby-free, batched, FFT-free).

:class:`TDGW` mirrors :class:`~hyperwave.detectors.lvk.waveform.GW` for
pure time-domain inference: it wraps a :class:`DetectorNoise` instance, a
batched :class:`~hyperwave.detectors.waveforms.td_template.TDTemplate`, and
per-detector time-domain whiteners (:class:`ARWhitener` or
:class:`ToeplitzWhitener`).

Injecting a signal via :meth:`make_injections_to_ifo` adds the projected
time-domain waveform directly onto the stored time-domain strain without
passing through any FFT, while preserving a snapshot of the noise-only time
series so repeated injections never accumulate.
"""

from __future__ import annotations

import numpy as np

from ..waveforms.td_template import TDTemplate
from ..whitening import ARWhitener, ToeplitzWhitener
from .noise import color


class TDGW:
    """LVK time-domain CBC waveform and data facade."""

    is_time_domain: bool = True

    def __init__(
        self,
        noise,
        approximant: str = "IMRPhenomTPHM",
        reference_frequency: float = 50.0,
        parameters=(
            "chirp_mass", "mass_ratio", "luminosity_distance", "psi", "phase",
            "ra", "dec", "chi_1", "chi_2", "cos_theta_jn", "cos_tilt_1",
            "cos_tilt_2", "phi_12", "phi_jl", "geocent_time",
        ),
        static_parameters=None,
        n_jobs: int = 1,
        fd_half_width: int = 32,
        fd_beta: float = 10.0,
        catch_waveform_errors: bool = True,
    ):
        self.noise = noise
        self.reference_frequency = float(reference_frequency)
        self.duration = float(noise.duration)
        self.start_time = float(noise.start_time)
        self.end_time = float(noise.end_time)
        self.sampling_rate = float(noise.sampling_rate)
        self.minimum_frequency = float(noise.minimum_frequency)
        self.maximum_frequency = float(noise.maximum_frequency)
        self.ifos = noise.ifos
        self.Nifo = self.ifos.number_of_interferometers
        self.ifos_list = list(noise.detectors)
        self.approximant = str(approximant).strip("'\"")
        self.parameters = list(parameters)
        self.static_parameters = {} if static_parameters is None else dict(static_parameters)
        self.injection_parameters = self.parameters + list(self.static_parameters.keys())
        self.color_scheme = color

        self.template = TDTemplate(
            detectors=self.ifos_list,
            sampling_rate=self.sampling_rate,
            duration=self.duration,
            start_time=self.start_time,
            minimum_frequency=self.minimum_frequency,
            reference_frequency=self.reference_frequency,
            approximant=self.approximant,
            parameters=self.parameters,
            static_parameters=self.static_parameters,
            trigger_time=noise.trigger_time,
            n_jobs=n_jobs,
            fd_half_width=fd_half_width,
            fd_beta=fd_beta,
            catch_waveform_errors=catch_waveform_errors,
        )

        # Snapshot the noise-only time-domain strain so repeated injections
        # never accumulate (and so glitches/signals stay cleanly separated).
        self._base_td = [
            None
            if (
                ifo.strain_data._frequency_domain_strain is None
                and ifo.strain_data._time_domain_strain is None
            )
            else np.array(ifo.strain_data.time_domain_strain, dtype=float, copy=True)
            for ifo in self.ifos
        ]

    # -- time grids & detector data ---------------------------------------
    def time_array(self, ifo: int = 0) -> np.ndarray:
        return self.ifos[ifo].strain_data.time_array

    def detector_data_td(self, ifo: int) -> np.ndarray:
        idx = ifo if isinstance(ifo, int) else self.ifos_list.index(ifo)
        return np.asarray(self.ifos[idx].strain_data.time_domain_strain, dtype=float)

    def all_detector_data_td(self) -> np.ndarray:
        """Stacked time-domain strain across all detectors, shape ``(n_ifo, n_samples)``."""
        return np.stack([self.detector_data_td(i) for i in range(self.Nifo)], axis=0)

    def detector_psd(self, ifo: int):
        idx = ifo if isinstance(ifo, int) else self.ifos_list.index(ifo)
        return (
            np.array(self.ifos[idx].frequency_array),
            np.array(self.ifos[idx].power_spectral_density_array),
        )

    # -- whiteners --------------------------------------------------------
    def build_whiteners(
        self,
        order: int = 512,
        method: str = "ar",
        *,
        zero_dc_nyquist: bool = True,
        nonfinite: str = "edge_clamp",
        diagonal_jitter: float = 0.0,
    ) -> list[ARWhitener | ToeplitzWhitener]:
        """Construct one time-domain whitener per interferometer from its PSD.

        Parameters
        ----------
        order : int, default 512
            AR filter order (used when ``method="ar"``).
        method : {"ar", "toeplitz"}, default "ar"
            ``"ar"`` builds :class:`ARWhitener` (Levinson-Durbin);
            ``"toeplitz"`` builds exact Cholesky :class:`ToeplitzWhitener`
            (recommended only for short segments, ``n_samples <= ~2048``).
        """
        m = str(method).lower()
        whiteners = []
        for ifo in self.ifos:
            if m == "ar":
                whiteners.append(
                    ARWhitener.from_interferometer(
                        ifo,
                        order=order,
                        zero_dc_nyquist=zero_dc_nyquist,
                        nonfinite=nonfinite,
                        diagonal_jitter=diagonal_jitter,
                    )
                )
            elif m == "toeplitz":
                whiteners.append(
                    ToeplitzWhitener.from_psd(
                        ifo.power_spectral_density_array,
                        sampling_frequency=ifo.sampling_frequency,
                        n_samples=self.template.n_samples,
                        zero_dc_nyquist=zero_dc_nyquist,
                        nonfinite=nonfinite,
                        diagonal_jitter=diagonal_jitter if diagonal_jitter > 0 else 1e-12,
                    )
                )
            else:
                raise ValueError(f"Unknown whitener method {method!r}; expected 'ar' or 'toeplitz'.")
        return whiteners

    # -- waveform generation & injections ---------------------------------
    def make_injections_to_ifo_batch(self, thetas, *, default_distance: float | None = None):
        """Batched pure time-domain generation: ``(N, n_ifo, n_samples)``."""
        return self.template.make_injections_to_ifo_batch(
            thetas, default_distance=default_distance
        )

    def whitened_batch(
        self,
        thetas,
        whiteners,
        analysis_start: int | None = None,
        *,
        default_distance: float | None = None,
    ):
        """Batched sparse-support whitened generation: ``(eh, valid)``."""
        return self.template.whitened_batch(
            thetas,
            whiteners,
            analysis_start=analysis_start,
            default_distance=default_distance,
        )

    def _inject_into_data(self, gw_params):
        full = self.template.make_injections_to_ifo_batch(np.atleast_2d(gw_params))[0]
        for j, ifo in enumerate(self.ifos):
            base = self._base_td[j]
            ifo.strain_data.set_from_time_domain_strain(
                full[j].copy() if base is None else base + full[j]
            )
        return full

    def make_injections_to_ifo(self, gw_params) -> dict[str, np.ndarray]:
        """Inject the TD waveform into the stored strain and return ``{ifo: td_array}``."""
        full = self._inject_into_data(gw_params)
        return {str(name): full[j] for j, name in enumerate(self.ifos_list)}

    def waveform_ifo(self, gw_params, ifoID: int) -> np.ndarray:
        """Pure TD waveform for a single detector without mutating stored strain."""
        full = self.template.make_injections_to_ifo_batch(np.atleast_2d(gw_params))[0]
        idx = ifoID if isinstance(ifoID, int) else self.ifos_list.index(ifoID)
        return full[idx]

    def inject_sine_gaussian_glitch(
        self,
        ifo,
        t0: float,
        f0: float,
        Q: float,
        snr: float,
        phi: float = 0.0,
        whitener=None,
        order: int = 512,
    ) -> np.ndarray:
        """Add a time-domain sine-Gaussian glitch calibrated to TD whitened SNR.

        Parameters
        ----------
        ifo : int or str
            Target detector index or name (e.g. ``"L1"``).
        t0 : float
            Glitch peak time in **seconds from segment start** (or GPS time if
            ``t0 > duration``).
        f0 : float
            Central frequency in Hz.
        Q : float
            Quality factor (``tau = Q / (sqrt(2) * pi * f0)``).
        snr : float
            Target time-domain whitened optimal SNR ``sqrt(sum(W g)^2)``.
        phi : float, default 0.0
            Phase in radians.
        whitener : ARWhitener or ToeplitzWhitener, optional
            Whitener used to calibrate the glitch SNR (built from the detector
            PSD with ``order`` if omitted).

        Returns
        -------
        glitch_td : ndarray, shape ``(n_samples,)``
            The injected time-domain glitch strain.
        """
        idx = ifo if isinstance(ifo, int) else self.ifos_list.index(ifo)
        det_ifo = self.ifos[idx]
        tt = np.arange(self.template.n_samples, dtype=float) / self.sampling_rate
        t_rel = float(t0) - self.start_time if float(t0) > self.duration else float(t0)
        tau = float(Q) / (np.sqrt(2.0) * np.pi * float(f0))
        g = np.exp(-0.5 * ((tt - t_rel) / tau) ** 2) * np.cos(
            2.0 * np.pi * float(f0) * (tt - t_rel) + float(phi)
        )
        if whitener is None:
            whitener = ARWhitener.from_interferometer(det_ifo, order=order)
        eg = whitener.whiten_analysis(g)
        norm = float(np.sqrt(np.dot(eg, eg)))
        if norm <= 0.0:
            raise ValueError("Glitch has zero whitened norm in the analysis window.")
        glitch_td = g * (float(snr) / norm)

        current = np.asarray(det_ifo.strain_data.time_domain_strain, dtype=float)
        det_ifo.strain_data.set_from_time_domain_strain(current + glitch_td)
        return glitch_td


__all__ = ["TDGW"]

"""Batched time-domain GW template: parameter adapter + FFT-free projection.

:class:`TDTemplate` mirrors :class:`~hyperwave.detectors.waveforms.template.Template`
in the time domain:

1. Maps HyperWave's sampling parameters (``chirp_mass``, ``mass_ratio``,
   ``chi_1``, ``cos_tilt_1``, ``cos_theta_jn`` ... or direct ``mass_1``,
   ``mass_2``, ``a_1``, ``tilt_1``, ``theta_jn``) onto the LAL intrinsic
   convention.
2. Generates time-domain polarisations via :class:`LALTDWaveform`
   (``lalsimulation.SimInspiralTD``).
3. Projects onto every detector using HyperWave's vectorised ``lal``-backed
   antenna patterns and geocentric delays, placing waveforms at continuous
   sub-sample arrival times via a Kaiser-windowed sinc fractional-delay filter
   (zero FFTs anywhere).

For :class:`~hyperwave.detectors.whitening.ARWhitener` whiteners,
:meth:`whitened_batch` convolves strictly on the finite non-zero template
support rather than over the full segment, producing bit-exact whitened
templates faster on long segments.
"""

from __future__ import annotations

import numpy as np
from scipy.special import i0

from ..geometry import get_detector
from ..whitening import ARWhitener
from .base import INTRINSIC_PARAMETERS
from .lal_td_backend import LALTDWaveform
from .template import DEFAULT_BBH_PARAMETERS, _spin_amplitude_and_tilt, component_masses


def fractional_delay_taps(
    frac: float, half_width: int = 32, beta: float = 10.0
) -> np.ndarray:
    """Kaiser-windowed sinc FIR taps for a fractional sample delay ``frac``.

    Evaluates ``g[m + L - 1] = sinc(m - frac) * K_beta(m - frac)`` for
    ``m = -L + 1 .. L``, where ``L = half_width``. At ``frac == 0`` this
    reduces to an exact Kronecker delta at index ``L - 1``. Convolving a
    series ``h`` (starting at sample ``n``) with ``g`` shifts it by ``+frac``
    samples, starting at sample ``n - (L - 1)``.
    """
    L = int(half_width)
    if L < 1:
        raise ValueError(f"half_width must be >= 1; got {L}.")
    x = np.arange(-L + 1, L + 1, dtype=float) - float(frac)
    arg = np.clip(1.0 - (x / L) ** 2, 0.0, None)
    w = i0(float(beta) * np.sqrt(arg)) / i0(float(beta))
    return np.sinc(x) * w


class TDTemplate:
    """Batched multi-detector time-domain CBC waveform template (FFT-free).

    Parameters
    ----------
    detectors : sequence of str
        Interferometer prefixes (e.g. ``["H1", "L1"]``).
    sampling_rate : float
        Sampling frequency in Hz.
    duration : float
        Analysis segment duration in seconds.
    start_time : float
        Segment GPS start time in seconds.
    minimum_frequency : float, default 20.0
        Starting gravitational-wave frequency in Hz for ``SimInspiralTD``.
    reference_frequency : float, default 50.0
        Reference frequency in Hz for spin definitions.
    approximant : str, default "IMRPhenomTPHM"
        LALSimulation time-domain approximant name.
    parameters : sequence of str, optional
        Sampled parameter names (defaults to :data:`DEFAULT_BBH_PARAMETERS`).
    static_parameters : dict, optional
        Fixed parameters held constant across batches (e.g. ``geocent_time``
        or ``luminosity_distance`` when distance-marginalizing).
    trigger_time : float, optional
        Fallback geocentric GPS time when ``geocent_time`` is omitted from
        both ``parameters`` and ``static_parameters``.
    n_jobs : int, default 1
        Number of joblib workers for LAL waveform generation.
    fd_half_width : int, default 32
        Half-width ``L`` of the Kaiser-sinc fractional-delay filter (total
        ``2L`` taps).
    fd_beta : float, default 10.0
        Kaiser window shape parameter ``beta`` for the fractional-delay filter.
    catch_waveform_errors : bool, default True
        Passed to :class:`LALTDWaveform`.
    """

    is_time_domain: bool = True

    def __init__(
        self,
        detectors,
        sampling_rate: float,
        duration: float,
        start_time: float,
        minimum_frequency: float = 20.0,
        reference_frequency: float = 50.0,
        approximant: str = "IMRPhenomTPHM",
        parameters=None,
        static_parameters=None,
        trigger_time: float | None = None,
        n_jobs: int = 1,
        fd_half_width: int = 32,
        fd_beta: float = 10.0,
        catch_waveform_errors: bool = True,
        pn_spin_order: int = -1,
        pn_tidal_order: int = -1,
        pn_phase_order: int = -1,
        pn_amplitude_order: int = 0,
    ):
        self.detector_names = [str(d) for d in detectors]
        self.detectors = [get_detector(name) for name in self.detector_names]
        self.sampling_rate = float(sampling_rate)
        self.dt = 1.0 / self.sampling_rate
        self.duration = float(duration)
        self.n_samples = int(round(self.sampling_rate * self.duration))
        self.start_time = float(start_time)
        self.minimum_frequency = float(minimum_frequency)
        self.reference_frequency = float(reference_frequency)
        self.approximant = str(approximant).strip("'\"")
        self.parameters = (
            list(parameters) if parameters is not None else list(DEFAULT_BBH_PARAMETERS)
        )
        self.static_parameters = dict(static_parameters or {})
        self.trigger_time = (
            float(trigger_time) if trigger_time is not None else self.start_time
        )
        self.n_jobs = int(n_jobs)
        self.fd_half_width = int(fd_half_width)
        self.fd_beta = float(fd_beta)

        self.backend_name = "lal_td"
        self.backend = LALTDWaveform(
            sampling_rate=self.sampling_rate,
            approximant=self.approximant,
            reference_frequency=self.reference_frequency,
            minimum_frequency=self.minimum_frequency,
            catch_waveform_errors=catch_waveform_errors,
            pn_spin_order=pn_spin_order,
            pn_tidal_order=pn_tidal_order,
            pn_phase_order=pn_phase_order,
            pn_amplitude_order=pn_amplitude_order,
            n_jobs=self.n_jobs,
        )

        # Diagnostic counters (match td_like.TDWaveform semantics).
        self.n_calls = 0
        self.n_fail = 0
        self.n_early = 0

    @property
    def time_array(self) -> np.ndarray:
        """Segment GPS timestamps, shape ``(n_samples,)``."""
        return self.start_time + np.arange(self.n_samples, dtype=float) * self.dt

    # -- parameter adapter (identical conventions to FD Template) ----------
    def _to_intrinsic(self, named: dict[str, np.ndarray], default_distance: float | None = None):
        get = named.get

        if "mass_1" in named and "mass_2" in named:
            mass_1 = np.asarray(named["mass_1"], float)
            mass_2 = np.asarray(named["mass_2"], float)
        else:
            mass_1, mass_2 = component_masses(
                np.asarray(named["chirp_mass"], float),
                np.asarray(named["mass_ratio"], float),
            )

        if "theta_jn" in named:
            theta_jn = np.asarray(named["theta_jn"], float)
        else:
            theta_jn = np.arccos(
                np.clip(np.asarray(get("cos_theta_jn", 1.0), float), -1.0, 1.0)
            )

        if "a_1" in named:
            a_1 = np.abs(np.asarray(named["a_1"], float))
            tilt_1 = np.asarray(
                get("tilt_1", np.arccos(np.clip(get("cos_tilt_1", 1.0), -1.0, 1.0))),
                float,
            )
        else:
            a_1, tilt_1 = _spin_amplitude_and_tilt(get("chi_1", 0.0), get("cos_tilt_1", 1.0))

        if "a_2" in named:
            a_2 = np.abs(np.asarray(named["a_2"], float))
            tilt_2 = np.asarray(
                get("tilt_2", np.arccos(np.clip(get("cos_tilt_2", 1.0), -1.0, 1.0))),
                float,
            )
        else:
            a_2, tilt_2 = _spin_amplitude_and_tilt(get("chi_2", 0.0), get("cos_tilt_2", 1.0))

        if "luminosity_distance" in named:
            dist = np.asarray(named["luminosity_distance"], float)
        elif default_distance is not None:
            dist = np.full(mass_1.shape, float(default_distance), dtype=float)
        else:
            raise KeyError("Missing required parameter 'luminosity_distance'.")

        n = mass_1.shape[0] if mass_1.ndim else 1
        ones = np.ones(n, dtype=float)
        intrinsic = {
            "mass_1": mass_1 * ones,
            "mass_2": mass_2 * ones,
            "luminosity_distance": dist * ones,
            "theta_jn": theta_jn * ones,
            "phase": np.asarray(named["phase"], float) * ones,
            "a_1": a_1 * ones,
            "a_2": a_2 * ones,
            "tilt_1": tilt_1 * ones,
            "tilt_2": tilt_2 * ones,
            "phi_12": np.asarray(get("phi_12", 0.0), float) * ones,
            "phi_jl": np.asarray(get("phi_jl", 0.0), float) * ones,
            "lambda_1": np.asarray(get("lambda_1", 0.0), float) * ones,
            "lambda_2": np.asarray(get("lambda_2", 0.0), float) * ones,
            "eccentricity": np.asarray(get("eccentricity", 0.0), float) * ones,
        }
        return {k: intrinsic[k] for k in INTRINSIC_PARAMETERS}

    def _named_from_theta(self, thetas) -> tuple[dict[str, np.ndarray], int]:
        thetas = np.atleast_2d(np.asarray(thetas, dtype=float))
        if thetas.shape[1] != len(self.parameters):
            raise ValueError(
                f"Expected {len(self.parameters)} waveform parameters "
                f"({self.parameters}); got {thetas.shape[1]}."
            )
        named = {name: thetas[:, i] for i, name in enumerate(self.parameters)}
        n = thetas.shape[0]
        for key, value in self.static_parameters.items():
            named[key] = np.full(n, float(value), dtype=float)
        return named, n

    def _extrinsics(self, named: dict[str, np.ndarray], n: int):
        ra = np.asarray(named["ra"], float)
        dec = np.asarray(named["dec"], float)
        psi = np.asarray(named["psi"], float)
        if "geocent_time" in named:
            gps = np.asarray(named["geocent_time"], float)
        else:
            gps = np.full(n, float(self.trigger_time), dtype=float)

        fps, fcs, delays = [], [], []
        for det in self.detectors:
            fp, fc = det.antenna_response(ra, dec, psi, gps)
            delay = det.time_delay_from_geocenter(ra, dec, gps)
            fps.append(fp)
            fcs.append(fc)
            delays.append(delay)
        return gps, fps, fcs, delays

    def _project_single_det(
        self, hp: np.ndarray, hc: np.ndarray, epoch: float, fp: float, fc: float,
        gps_t: float, delay: float,
    ) -> tuple[np.ndarray, int]:
        """Project one polarisation pair onto one detector with sub-sample delay.

        Returns ``(h, k0)`` where ``h[m]`` sits at segment sample index ``k0 + m``.
        """
        h = fp * hp + fc * hc
        s = ((gps_t - self.start_time) + delay + epoch) * self.sampling_rate
        n0 = int(np.floor(s))
        frac = s - n0
        if abs(frac) < 1e-12:
            return h, n0
        g = fractional_delay_taps(frac, self.fd_half_width, self.fd_beta)
        return np.convolve(h, g), n0 - (self.fd_half_width - 1)

    # -- public API -------------------------------------------------------
    def make_injections_to_ifo_batch(
        self, thetas, *, default_distance: float | None = None
    ) -> np.ndarray:
        """Batched projected time-domain waveforms, shape ``(N, n_ifo, n_samples)``.

        Rows where the LAL waveform call fails are filled with ``np.nan``.
        """
        named, n = self._named_from_theta(thetas)
        intrinsic = self._to_intrinsic(named, default_distance=default_distance)
        pols = self.backend.polarizations(intrinsic)
        gps, fps, fcs, delays = self._extrinsics(named, n)
        self.n_calls += n

        n_ifo = len(self.detectors)
        N = self.n_samples
        out = np.zeros((n, n_ifo, N), dtype=float)
        for i, pol in enumerate(pols):
            if pol is None:
                self.n_fail += 1
                out[i] = np.nan
                continue
            hp, hc, epoch = pol
            for j in range(n_ifo):
                h, k0 = self._project_single_det(
                    hp, hc, epoch, float(fps[j][i]), float(fcs[j][i]),
                    float(gps[i]), float(delays[j][i]),
                )
                lo = max(k0, 0)
                hi = min(k0 + h.size, N)
                if hi > lo:
                    out[i, j, lo:hi] = h[lo - k0 : hi - k0]
        return out

    def make_injections_to_ifo(self, gw_params) -> dict[str, np.ndarray]:
        """Single-vector path: returns ``{ifo_name: 1-D TD strain array}``."""
        signals = self.make_injections_to_ifo_batch(np.atleast_2d(gw_params))
        return {name: signals[0, j, :] for j, name in enumerate(self.detector_names)}

    def whitened_batch(
        self,
        thetas,
        whiteners,
        analysis_start: int | None = None,
        *,
        default_distance: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Batched whitened projected waveforms on the analysis slice ``[analysis_start, N)``.

        Exploits finite template support for :class:`ARWhitener` instances
        (direct convolution only over the active support of ``h``), reproducing
        full-length causal filtering to machine precision while avoiding work
        on zero-padded samples.

        Returns
        -------
        eh : ndarray, shape ``(N, n_ifo, n_samples - analysis_start)``
            Whitened templates on the analysis window.
        valid : ndarray of bool, shape ``(N,)``
            ``False`` for any batch row where LAL waveform generation failed.
        """
        n_ifo = len(self.detectors)
        if len(whiteners) != n_ifo:
            raise ValueError(
                f"Expected {n_ifo} whiteners (one per detector); got {len(whiteners)}."
            )
        if analysis_start is None:
            analysis_start = max(int(w.order) for w in whiteners)
        else:
            analysis_start = int(analysis_start)

        named, n = self._named_from_theta(thetas)
        intrinsic = self._to_intrinsic(named, default_distance=default_distance)
        pols = self.backend.polarizations(intrinsic)
        gps, fps, fcs, delays = self._extrinsics(named, n)
        self.n_calls += n

        N = self.n_samples
        n_ana = N - analysis_start
        eh = np.zeros((n, n_ifo, n_ana), dtype=float)
        valid = np.ones(n, dtype=bool)

        for i, pol in enumerate(pols):
            if pol is None:
                self.n_fail += 1
                valid[i] = False
                continue
            hp, hc, epoch = pol
            for j, w in enumerate(whiteners):
                h, k0 = self._project_single_det(
                    hp, hc, epoch, float(fps[j][i]), float(fcs[j][i]),
                    float(gps[i]), float(delays[j][i]),
                )
                lo = max(k0, 0)
                hi = min(k0 + h.size, N)
                if hi <= lo:
                    continue
                if isinstance(w, ARWhitener):
                    if lo < w.order:
                        self.n_early += 1
                    hw = w.whiten_support(h[lo - k0 : hi - k0])
                    a0 = max(lo, analysis_start)
                    a1 = min(hi + w.order, N)
                    if a1 > a0:
                        eh[i, j, a0 - analysis_start : a1 - analysis_start] = hw[
                            a0 - lo : a1 - lo
                        ]
                else:
                    full = np.zeros(N, dtype=float)
                    full[lo:hi] = h[lo - k0 : hi - k0]
                    eh[i, j, :] = w.whiten(full)[analysis_start:]
        return eh, valid


__all__ = ["TDTemplate", "fractional_delay_taps"]

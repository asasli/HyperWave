"""Direct-lalsimulation time-domain CBC waveform backend.

``LALTDWaveform`` generates plus/cross time-domain polarisations directly via
``lalsimulation.SimInspiralTD`` (e.g. ``IMRPhenomTPHM``, ``IMRPhenomTP``,
``SEOBNRv4PHM``, ``SEOBNRv5PHM``) without passing through any FFT and without
importing ``bilby``.

Each source in a batch returns ``(h_plus, h_cross, epoch)`` where ``epoch`` is
the time of the first sample relative to coalescence (seconds). Parallelism
across a walker batch uses ``joblib`` just like :class:`LALWaveform`.
"""

from __future__ import annotations

import numpy as np
from joblib import Parallel, delayed

from .base import normalize_intrinsic_batch
from .lal_backend import PARSEC, SOLAR_MASS, _spins_to_lalsim


class LALTDWaveform:
    """Batched time-domain CBC waveform generator backed by ``lalsimulation``.

    Parameters
    ----------
    sampling_rate : float
        Sampling rate in Hz (``dt = 1 / sampling_rate``).
    approximant : str, default "IMRPhenomTPHM"
        LALSimulation time-domain approximant name.
    reference_frequency : float, default 50.0
        Reference frequency in Hz for spin definitions.
    minimum_frequency : float, default 20.0
        Starting gravitational-wave frequency in Hz.
    catch_waveform_errors : bool, default True
        If True, return ``None`` for parameter vectors where LAL raises a
        domain/runtime error so samplers map them to ``-inf`` instead of
        crashing.
    pn_spin_order, pn_tidal_order, pn_phase_order, pn_amplitude_order : int
        PN order flags passed to the LAL waveform dictionary (matching
        :class:`LALWaveform` / bilby defaults).
    n_jobs : int, default 1
        Number of joblib workers for batch generation.
    """

    def __init__(
        self,
        sampling_rate: float,
        approximant: str = "IMRPhenomTPHM",
        reference_frequency: float = 50.0,
        minimum_frequency: float = 20.0,
        *,
        catch_waveform_errors: bool = True,
        pn_spin_order: int = -1,
        pn_tidal_order: int = -1,
        pn_phase_order: int = -1,
        pn_amplitude_order: int = 0,
        n_jobs: int = 1,
    ):
        import lalsimulation as lalsim

        self.sampling_rate = float(sampling_rate)
        if not np.isfinite(self.sampling_rate) or self.sampling_rate <= 0.0:
            raise ValueError(f"sampling_rate must be positive; got {sampling_rate}.")
        self.dt = 1.0 / self.sampling_rate
        self.approximant_name = str(approximant).strip("'\"")
        self.approximant = int(lalsim.GetApproximantFromString(self.approximant_name))
        self.reference_frequency = float(reference_frequency)
        self.minimum_frequency = float(minimum_frequency)
        self.catch_waveform_errors = bool(catch_waveform_errors)
        self.pn_spin_order = int(pn_spin_order)
        self.pn_tidal_order = int(pn_tidal_order)
        self.pn_phase_order = int(pn_phase_order)
        self.pn_amplitude_order = int(pn_amplitude_order)
        self.n_jobs = int(n_jobs)

    def _waveform_dictionary(self, lambda_1: float, lambda_2: float):
        import lal
        import lalsimulation as lalsim

        d = lal.CreateDict()
        lalsim.SimInspiralWaveformParamsInsertTidalLambda1(d, float(lambda_1))
        lalsim.SimInspiralWaveformParamsInsertTidalLambda2(d, float(lambda_2))
        lalsim.SimInspiralWaveformParamsInsertPNSpinOrder(d, self.pn_spin_order)
        lalsim.SimInspiralWaveformParamsInsertPNTidalOrder(d, self.pn_tidal_order)
        lalsim.SimInspiralWaveformParamsInsertPNPhaseOrder(d, self.pn_phase_order)
        lalsim.SimInspiralWaveformParamsInsertPNAmplitudeOrder(d, self.pn_amplitude_order)
        return d

    def _single(self, p: dict[str, float]) -> tuple[np.ndarray, np.ndarray, float] | None:
        import lalsimulation as lalsim

        mass_1_si = p["mass_1"] * SOLAR_MASS
        mass_2_si = p["mass_2"] * SOLAR_MASS
        distance_si = p["luminosity_distance"] * 1e6 * PARSEC
        phase = p["phase"]

        if mass_1_si <= 0.0 or mass_2_si <= 0.0 or distance_si <= 0.0:
            if self.catch_waveform_errors:
                return None
            raise ValueError("Masses and luminosity_distance must be positive.")

        try:
            iota, s1x, s1y, s1z, s2x, s2y, s2z = _spins_to_lalsim(
                p["theta_jn"],
                p["phi_jl"],
                p["tilt_1"],
                p["tilt_2"],
                p["phi_12"],
                p["a_1"],
                p["a_2"],
                mass_1_si,
                mass_2_si,
                self.reference_frequency,
                phase,
            )

            wf_dict = self._waveform_dictionary(p["lambda_1"], p["lambda_2"])
            if self.pn_amplitude_order != 0:
                start_frequency = lalsim.SimInspiralfLow2fStart(
                    float(self.minimum_frequency),
                    int(self.pn_amplitude_order),
                    self.approximant,
                )
            else:
                start_frequency = self.minimum_frequency

            hplus, hcross = lalsim.SimInspiralTD(
                mass_1_si,
                mass_2_si,
                s1x,
                s1y,
                s1z,
                s2x,
                s2y,
                s2z,
                distance_si,
                iota,
                phase,
                0.0,
                p["eccentricity"],
                0.0,
                self.dt,
                start_frequency,
                self.reference_frequency,
                wf_dict,
                self.approximant,
            )
        except Exception:  # pragma: no cover - depends on LAL domain errors
            if not self.catch_waveform_errors:
                raise
            return None

        epoch = float(hplus.epoch.gpsSeconds) + float(hplus.epoch.gpsNanoSeconds) * 1e-9
        return (
            np.array(hplus.data.data, dtype=float, copy=True),
            np.array(hcross.data.data, dtype=float, copy=True),
            epoch,
        )

    def polarizations(
        self, params: dict[str, np.ndarray]
    ) -> list[tuple[np.ndarray, np.ndarray, float] | None]:
        """Generate a batch of time-domain ``(h_plus, h_cross, epoch)`` tuples."""
        keys = list(params)
        n = max((np.asarray(params[k]).size for k in keys), default=1) if keys else 1
        batch = normalize_intrinsic_batch(params, n)
        rows = [{k: float(batch[k][i]) for k in batch} for i in range(n)]

        if self.n_jobs > 1 and n > 1:
            return Parallel(n_jobs=self.n_jobs)(delayed(self._single)(r) for r in rows)
        return [self._single(r) for r in rows]

    @property
    def name(self) -> str:  # pragma: no cover - cosmetic
        return type(self).__name__


__all__ = ["LALTDWaveform"]

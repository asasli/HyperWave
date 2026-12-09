"""LISA noise model — analytic AET sensitivity on a frequency grid.

The LISA counterpart of :class:`hyperwave.detectors.lvk.noise.DetectorNoise`:
it builds the analytic instrument noise PSD (SciRD acceleration + optical-metrology
terms) on a chosen frequency band, so a LISA pipeline can construct its likelihood
the same way an LVK one does — ``noise`` carries the PSD and the analysis grid,
the template carries the waveform.

Example::

    noise = LISANoise.narrowband(f0_hz=2.613e-3, tobs_years=1.0, buffer_bins=2000)
    f, psd = noise.frequency_array, noise.psd      # (nfreq,), (nchannels, nfreq)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from lisatools.sensitivity import AE1SensitivityMatrix, AET1SensitivityMatrix

from ..whitening import ARWhitener, ToeplitzWhitener

CLIGHT = 299_792_458.0
LISA_ARM = 2.5e9                       # LISA arm length [m]
LISA_LT = LISA_ARM / CLIGHT            # light travel time along one arm [s]
SECS_PER_YEAR = 365.25 * 86400.0

# SciRD defaults (log10 of acceleration / optical-metrology variances), matching
# the paper's noise_model: 3e-15 m/s^2/sqrt(Hz) and 15e-12 m/sqrt(Hz).
SA_DEFAULT = float(np.log10((3.0e-15) ** 2))
SI_DEFAULT = float(np.log10((15.0e-12) ** 2))

AET_CHANNELS = ("A", "E")


def lisa_aet_psd(fvec, Sa=SA_DEFAULT, Si=SI_DEFAULT, nchannels=2):
    """Analytic LISA A/E noise PSD on ``fvec`` (paper ``statutils.noise_model``).

    Returns ``(nchannels, len(fvec))``; the A and E channels share the same
    diagonal sensitivity in this model.
    """
    f = np.asarray(fvec, dtype=float)
    x = 2.0 * np.pi * LISA_LT * f
    Spm = (10.0 ** Sa) * (1.0 + (0.4e-3 / f) ** 2) * (1.0 + (f / 8e-3) ** 4) \
        * (2 * np.pi * f) ** -4 * (2 * np.pi * f / CLIGHT) ** 2
    Sop = (10.0 ** Si) * (1.0 + (2e-3 / f) ** 4) * (2 * np.pi * f / CLIGHT) ** 2
    Sn = 8.0 * np.sin(x) ** 2 * (2 * Spm * (3 + 2 * np.cos(x) + np.cos(2 * x))
                                 + Sop * (2 + np.cos(x)))
    return np.array([Sn] * nchannels)


@dataclass
class LISANoise:
    """LISA analysis band + analytic AET noise PSD.

    Parameters
    ----------
    frequency_array : ndarray
        The analysis frequency grid [Hz].
    tobs_years, dt : float
        Observation time [yr] and cadence [s] (carried through to the template).
    Sa, Si : float
        log10 acceleration / optical-metrology noise variances.
    channels : sequence of str
        AET channel labels (default ``("A", "E")``).
    """

    frequency_array: np.ndarray
    tobs_years: float = 1.0
    dt: float = 15.0
    Sa: float = SA_DEFAULT
    Si: float = SI_DEFAULT
    channels: tuple = AET_CHANNELS

    @property
    def df(self) -> float:
        return float(self.frequency_array[1] - self.frequency_array[0])

    @property
    def tobs_seconds(self) -> float:
        return self.tobs_years * SECS_PER_YEAR

    @property
    def psd(self) -> np.ndarray:
        """``(nchannels, nfreq)`` analytic AET PSD on the analysis grid."""
        return lisa_aet_psd(self.frequency_array, self.Sa, self.Si,
                            nchannels=len(self.channels))

    def to_sensitivity_matrix(self, **sens_kwargs):
        """Return the ``lisatools`` sensitivity matrix on ``self.frequency_array``."""
        ch = tuple(str(c).upper() for c in self.channels)
        if ch == ("A", "E"):
            return AE1SensitivityMatrix(self.frequency_array, **sens_kwargs)
        if ch == ("A", "E", "T"):
            return AET1SensitivityMatrix(self.frequency_array, **sens_kwargs)
        raise ValueError(
            f"Unsupported LISA channels {ch!r}; expected ('A', 'E') or ('A', 'E', 'T')."
        )

    def build_td_whiteners(
        self,
        n_samples: int,
        *,
        order: int = 256,
        method: str = "ar",
        use_lisatools: bool = True,
        nonfinite: str = "edge_clamp",
        diagonal_jitter: float = 0.0,
        **sens_kwargs,
    ) -> list[ARWhitener | ToeplitzWhitener]:
        """Construct per-channel time-domain whiteners for a LISA segment of ``n_samples``."""
        fs = 1.0 / float(self.dt)
        f_full = np.fft.rfftfreq(int(n_samples), float(self.dt))
        nch = len(self.channels)
        psd_full = np.zeros((nch, f_full.size), dtype=float)
        if use_lisatools:
            ch = tuple(str(c).upper() for c in self.channels)
            if ch == ("A", "E"):
                smat = AE1SensitivityMatrix(f_full[1:], **sens_kwargs)
            elif ch == ("A", "E", "T"):
                smat = AET1SensitivityMatrix(f_full[1:], **sens_kwargs)
            else:
                raise ValueError(f"Unsupported LISA channels {ch!r}.")
            raw = smat.sens_mat
            if hasattr(raw, "get"):
                raw = raw.get()
            psd_full[:, 1:] = np.asarray(raw, dtype=float)
        else:
            psd_full[:, 1:] = lisa_aet_psd(f_full[1:], self.Sa, self.Si, nchannels=nch)

        m = str(method).lower()
        whiteners = []
        for c in range(nch):
            if m == "ar":
                whiteners.append(
                    ARWhitener.from_psd(
                        psd_full[c],
                        sampling_frequency=fs,
                        order=order,
                        zero_dc_nyquist=True,
                        nonfinite=nonfinite,
                        diagonal_jitter=diagonal_jitter,
                    )
                )
            elif m == "toeplitz":
                whiteners.append(
                    ToeplitzWhitener.from_psd(
                        psd_full[c],
                        sampling_frequency=fs,
                        n_samples=int(n_samples),
                        zero_dc_nyquist=True,
                        nonfinite=nonfinite,
                        diagonal_jitter=diagonal_jitter if diagonal_jitter > 0 else 1e-12,
                    )
                )
            else:
                raise ValueError(f"Unknown whitener method {method!r}; expected 'ar' or 'toeplitz'.")
        return whiteners

    @classmethod
    def narrowband(cls, f0_hz, tobs_years=1.0, dt=15.0, buffer_bins=2000,
                   Sa=SA_DEFAULT, Si=SI_DEFAULT, half_window_hz=1e-6):
        """Build a dense narrow band around ``f0_hz`` (a near-monochromatic UCB).

        ``df = 1 / Tobs``; the band spans ``f0 ± (half_window + buffer_bins·df)``,
        matching the paper's per-source window.
        """
        tobs_s = tobs_years * SECS_PER_YEAR
        df = 1.0 / tobs_s
        lo = f0_hz - half_window_hz
        hi = f0_hz + half_window_hz
        start = max(int((lo - buffer_bins * df) / df), 1)
        end = int((hi + buffer_bins * df) / df)
        fvec = (start + np.arange(end - start + 1)) * df
        return cls(frequency_array=fvec, tobs_years=tobs_years, dt=dt, Sa=Sa, Si=Si)

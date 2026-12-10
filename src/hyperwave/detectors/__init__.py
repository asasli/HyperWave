"""Detector interfaces for HyperWave.

Generic, bilby-free building blocks:

* :mod:`~hyperwave.detectors.geometry` - :class:`Detector` (lal-backed antenna
  response and time delays)
* :mod:`~hyperwave.detectors.strain` - :class:`StrainData` and FFT helpers
* :mod:`~hyperwave.detectors.psd` - :class:`PowerSpectralDensity`
* :mod:`~hyperwave.detectors.data` - :class:`Interferometer` /
  :class:`InterferometerList` containers
* :mod:`~hyperwave.detectors.waveforms` - batched waveform backends and
  :class:`Template`

Instrument-specific layers: :mod:`~hyperwave.detectors.lvk`,
:mod:`~hyperwave.detectors.lisa`.
"""

from . import conditioning, data, geometry, lvk, psd, strain, waveforms, whitening
from .calibration import SplineCalibration, make_calibration_bank
from .conditioning import condition_band, find_spectral_lines, whiteness_report
from .data import Interferometer, InterferometerList
from .geometry import Detector
from .psd import PowerSpectralDensity
from .strain import StrainData
from .waveforms import (
    LALTDWaveform,
    TDTemplate,
    Template,
    WaveletTemplate,
    fractional_delay_taps,
)
from .whitening import (
    ARWhitener,
    ToeplitzWhitener,
    acf_from_psd,
    acf_from_timeseries,
    levinson_durbin,
)

__all__ = [
    "Detector",
    "PowerSpectralDensity",
    "StrainData",
    "Interferometer",
    "InterferometerList",
    "Template",
    "TDTemplate",
    "LALTDWaveform",
    "fractional_delay_taps",
    "WaveletTemplate",
    "ARWhitener",
    "ToeplitzWhitener",
    "acf_from_psd",
    "acf_from_timeseries",
    "levinson_durbin",
    "SplineCalibration",
    "make_calibration_bank",
    "conditioning",
    "condition_band",
    "find_spectral_lines",
    "whiteness_report",
    "geometry",
    "psd",
    "strain",
    "data",
    "waveforms",
    "whitening",
    "lvk",
    "lisa",
]


def __getattr__(name: str):
    if name == "lisa":
        from . import lisa

        return lisa
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

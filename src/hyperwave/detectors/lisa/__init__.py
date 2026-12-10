"""LISA detector helpers (eager ``lisaanalysistools`` integration)."""

from . import smbhb
from .aet import (
    AE_CHANNELS,
    AET_CHANNELS,
    AE1SensitivityMatrix,
    AET1SensitivityMatrix,
    AnalysisContainer,
    DataResidualArray,
    LISAAETTDTemplate,
    LISAAETTemplate,
    SensitivityMatrix,
    build_lisa_aet_likelihood,
    build_lisa_aet_td_likelihood,
    build_lisa_aet_td_noise_likelihood,
    lisatools_available,
    make_lisa_analysis_container,
    make_lisa_data_container,
    make_lisa_sensitivity,
    prepare_lisa_aet_inputs,
    prepare_lisa_aet_td_inputs,
)
from .noise import LISANoise, lisa_aet_psd
from .smbhb import SMBHBbbhxTemplate, sky_credible_area

# UCBTemplate needs gbgpu (LISA env only); keep the import optional so
# lisatools-only setups still import cleanly.
try:
    from .ucb import UCB_PARAMETER_NAMES, UCB_PERIODIC, UCBTemplate
except ImportError:  # pragma: no cover - gbgpu not installed
    UCBTemplate = None
    UCB_PARAMETER_NAMES = UCB_PERIODIC = None

__all__ = [
    "AE_CHANNELS",
    "AET_CHANNELS",
    "AnalysisContainer",
    "DataResidualArray",
    "SensitivityMatrix",
    "AE1SensitivityMatrix",
    "AET1SensitivityMatrix",
    "make_lisa_sensitivity",
    "make_lisa_data_container",
    "make_lisa_analysis_container",
    "LISAAETTemplate",
    "LISAAETTDTemplate",
    "build_lisa_aet_likelihood",
    "build_lisa_aet_td_likelihood",
    "build_lisa_aet_td_noise_likelihood",
    "lisatools_available",
    "prepare_lisa_aet_inputs",
    "prepare_lisa_aet_td_inputs",
    "LISANoise",
    "lisa_aet_psd",
    "smbhb",
    "SMBHBbbhxTemplate",
    "sky_credible_area",
    "UCBTemplate",
    "UCB_PARAMETER_NAMES",
    "UCB_PERIODIC",
]

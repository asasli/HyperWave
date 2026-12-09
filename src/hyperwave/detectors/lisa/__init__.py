"""LISA detector helpers."""

from . import smbhb
from .aet import (
    AET_CHANNELS,
    LISAAETTemplate,
    build_lisa_aet_likelihood,
    lisatools_available,
    prepare_lisa_aet_inputs,
)
from .noise import LISANoise, lisa_aet_psd
from .smbhb import SMBHBbbhxTemplate, sky_credible_area

# UCBTemplate needs gbgpu (LISA env only); keep the import optional so the
# package still imports on machines without the LISA stack.
try:
    from .ucb import UCB_PARAMETER_NAMES, UCB_PERIODIC, UCBTemplate
except ImportError:  # pragma: no cover - gbgpu not installed
    UCBTemplate = None
    UCB_PARAMETER_NAMES = UCB_PERIODIC = None

__all__ = [
    "AET_CHANNELS",
    "LISAAETTemplate",
    "build_lisa_aet_likelihood",
    "lisatools_available",
    "prepare_lisa_aet_inputs",
    "LISANoise",
    "lisa_aet_psd",
    "smbhb",
    "SMBHBbbhxTemplate",
    "sky_credible_area",
    "UCBTemplate",
    "UCB_PARAMETER_NAMES",
    "UCB_PERIODIC",
]

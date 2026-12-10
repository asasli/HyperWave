"""HyperWave: hyperbolic likelihood tools for gravitational-wave data analysis."""

from importlib import metadata

__version__ = "2.0.0"

try:  # Prefer distribution version if installed
    __version__ = metadata.version("hyperwave")
except metadata.PackageNotFoundError:
    pass

from . import detectors, plots, validation
from .detectors import (
    ARWhitener,
    Detector,
    Interferometer,
    InterferometerList,
    LALTDWaveform,
    PowerSpectralDensity,
    StrainData,
    TDTemplate,
    Template,
    ToeplitzWhitener,
    WaveletTemplate,
)
from .detectors.lvk import GW, TDGW, DetectorNoise
from .inference import (
    AdaptiveFlowProposal,
    ContextAwareBirthRJMove,
    DataInference,
    FlowTrainingCallback,
    InferenceRunner,
    LVKinference,
    SNRPrior,
    build_wavelet_priors,
    flow_backend_available,
    make_flow_distribution_move,
    make_flow_rj_move,
    per_detector_noise_priors,
    td_noise_priors,
)
from .likelihoods import (
    GWLikelihoods,
    HeterodyneLikelihood,
    LogLike,
    TDGWLikelihoods,
    TDLogLike,
    WaveletLikelihood,
    gpu_backend_available,
    loglike,
)
from .ml4gw import ml4gw_available, torch_cuda_available
from .result import Result
from .ripple import jax_gpu_available, ripple_available
from .utils import load_object, save_object

__all__ = [
    "__version__",
    # io / results
    "load_object",
    "save_object",
    "Result",
    # inference (bilby priors retained here)
    "LVKinference",
    "InferenceRunner",
    "DataInference",
    "per_detector_noise_priors",
    "td_noise_priors",
    "AdaptiveFlowProposal",
    "ContextAwareBirthRJMove",
    "FlowTrainingCallback",
    "flow_backend_available",
    "make_flow_distribution_move",
    "make_flow_rj_move",
    # likelihoods
    "GWLikelihoods",
    "TDGWLikelihoods",
    "TDLogLike",
    "HeterodyneLikelihood",
    "WaveletLikelihood",
    "LogLike",
    "loglike",
    "gpu_backend_available",
    # detectors / waveforms (bilby-free)
    "Detector",
    "PowerSpectralDensity",
    "StrainData",
    "Interferometer",
    "InterferometerList",
    "Template",
    "TDTemplate",
    "LALTDWaveform",
    "ARWhitener",
    "ToeplitzWhitener",
    "WaveletTemplate",
    "DetectorNoise",
    "GW",
    "TDGW",
    # wavelet reconstruction
    "build_wavelet_priors",
    "SNRPrior",
    # acceleration probes
    "ml4gw_available",
    "torch_cuda_available",
    "ripple_available",
    "jax_gpu_available",
    # subpackages
    "detectors",
    "plots",
    "validation",
]

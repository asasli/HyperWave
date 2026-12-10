# Time-Domain Likelihoods and Parameter Estimation

HyperWave provides a complete **time-domain** inference pipeline with zero FFTs
in the likelihood evaluation path. This is especially natural for:

- **Localized glitches** (blips, short sine-Gaussians, multi-wavelet bursts)
  that occupy only a few milliseconds in time while spreading across the entire
  frequency band.
- **Native time-domain waveform models** such as ``IMRPhenomTPHM``,
  ``IMRPhenomTP``, ``SEOBNRv4PHM``, and ``SEOBNRv5PHM``, avoiding windowing and
  spectral-leakage artifacts.
- **Direct time-domain noise characterization** from off-source autocovariance
  estimates.

## Components

| Class / Function | Module | Role |
| --- | --- | --- |
| `ARWhitener` | `hyperwave.detectors.whitening` | Causal AR($p$) Levinson-Durbin whitener (from PSD or off-source TD noise) |
| `ToeplitzWhitener` | `hyperwave.detectors.whitening` | Exact Cholesky whitener for short TD windows |
| `LALTDWaveform` | `hyperwave.detectors.waveforms` | Bilby-free batched `lalsimulation.SimInspiralTD` generator |
| `TDTemplate` | `hyperwave.detectors.waveforms` | Multi-detector TD projection with Kaiser-sinc fractional delays and sparse-support whitening |
| `TDGW` | `hyperwave.detectors.lvk` | LVK facade pairing `DetectorNoise`, `TDTemplate`, whiteners, and TD glitch injection |
| `TDGWLikelihoods` | `hyperwave.likelihoods` | Batched CPU/GPU TD Gaussian, block-hyperbolic, fixed-shape, and distance-marginalized likelihoods |
| `TDLogLike` | `hyperwave.likelihoods` | Data-only TD block-hyperbolic likelihood for noise diagnostics |

## Whitening in the time domain

Given a stationary autocovariance $R(k)$ (either from a one-sided PSD via
Wiener-Khinchin at start-up with `ARWhitener.from_psd`, or estimated directly
in the time domain from off-source strain with `ARWhitener.from_timeseries`),
Levinson-Durbin solves the Yule-Walker equations for the monic order-$p$
prediction-error filter $a$ ($a_0 = 1$) and innovation variance $\sigma_p^2$.
Convolving with $b = a / \sigma_p$ maps stationary coloured Gaussian noise to
unit-variance i.i.d. innovations for $t \ge p$:

$$
e_k = (W(d - h))_k, \qquad k = p, \dots, N - 1.
$$

The first $p$ conditioning samples are dropped (conditional likelihood). For
`ARWhitener`, templates are whitened strictly on their finite non-zero support
(`np.convolve(h_support, b)`), matching full-length `lfilter` to machine
precision.

## Time-domain Gaussian and block-hyperbolic likelihoods

Let $n = n_b M$ analysis innovations be partitioned into $n_b$ contiguous
blocks of $M$ consecutive samples (`block_size=M`; any remainder $n_{\text{raw}}
\bmod M$ is dropped at the pre-signal start so Gaussian and hyperbolic share
the exact same samples).

- **Time-domain Gaussian** (`like.gaussian`):
  $$
  \ln L_G = -\frac{1}{2} \sum_{d=1}^{n_{\text{ifo}}} \sum_{k} e_{d,k}^2 - \frac{n_{\text{ifo}} n}{2}\ln(2\pi).
  $$

- **Time-domain block hyperbolic** (`like.hyperbolic_classic`, `like.hyperbolic`, `like.hyperbolic_fixed`):
  For each block with squared norm $r_j^2 = \sum_{k \in j} e_k^2$ and effective
  dimension $D$ ($D = M$ for independent per-detector blocks, the default; or
  $D = M n_{\text{ifo}}$ with `combine_detectors=True`), setting
  $\lambda = (D + 1) / 2$:
  $$
  \ln p(e_j \mid \alpha, \delta)
  = \lambda \ln\frac{\alpha}{\delta}
  + \frac{1 - D}{2}\ln(2\pi)
  - \ln(2\alpha)
  - \ln\mathrm{kve}(\lambda, \alpha\delta)
  - \frac{\alpha r_j^2}{\delta + \sqrt{\delta^2 + r_j^2}}.
  $$

  Evaluating via the exponentially scaled Bessel function $\mathrm{kve}$ (with
  a 3-term Hankel asymptotic series for large $\alpha\delta$) eliminates
  catastrophic cancellation and reproduces $\ln L_G$ exactly in the Gaussian
  limit $\alpha = \delta \to \infty$.

  - `block_size=1` gives 1-D per-sample hyperbolic ($\lambda = 1$).
  - `block_size=10..20` ($\approx 5\text{–}10\;\mathrm{ms}$ at $2048\;\mathrm{Hz}$)
    matches the duration of blip glitches so a single anomalous block pays a
    linear rather than quadratic penalty.
  - Keeping `combine_detectors=False` (default) — especially together with
    `shape_per_detector=True` — ensures an incoherent glitch in one detector
    does not downweight clean data in the other detectors at the same timestamp.

## Distance marginalization for Gaussian and block-hyperbolic

Because whitening is linear, scaling luminosity distance $d_L \to d_{\text{ref}} / a$
scales the whitened template as $e_h \to a e_h$, so every block's squared
residual is an exact quadratic in $a$:

$$
r_j^2(a) = \sum_{k \in j} e_{d,k}^2 - 2 a \sum_{k \in j} e_{d,k} e_{h,k} + a^2 \sum_{k \in j} e_{h,k}^2.
$$

Passing `distance_bounds=(d_min, d_max)` enables `gaussian_distmarg`,
`hyperbolic_classic_distmarg`, `hyperbolic_distmarg`, and
`hyperbolic_fixed_distmarg`, integrating over `luminosity_distance` with zero
extra waveform calls, plus `sample_luminosity_distance(...)` for conditional
distance posterior reconstruction.

## Quick start

```python
import numpy as np
from hyperwave import DetectorNoise, TDGW, TDGWLikelihoods, LVKinference, td_noise_priors

trigger_time = 1268189526.951953
params = [
    "chirp_mass", "mass_ratio", "luminosity_distance", "psi", "phase",
    "ra", "dec", "chi_1", "chi_2", "cos_theta_jn", "cos_tilt_1",
    "cos_tilt_2", "phi_12", "phi_jl",
]

noise = DetectorNoise(4.0, 2048.0, trigger_time, ["H1", "L1"],
                      minimum_frequency=20.0, maximum_frequency=1024.0,
                      post_trigger_duration=1.0)
noise.generate_noise(real_noise=False, seed=42)

template = TDGW(noise, approximant="IMRPhenomTPHM", reference_frequency=50.0,
                parameters=params, static_parameters={"geocent_time": trigger_time})

theta = [28.1, 0.806, 600.0, 1.1, 0.9, 1.375, -0.21,
         0.0, 0.0, np.cos(0.4), 1.0, 1.0, 0.0, 0.0]
template.make_injections_to_ifo(theta)

like = TDGWLikelihoods.from_lvk_td(
    template, order=512, block_size=16, nsegs=1, shape_per_detector=True
)
print("TD Gaussian:", like.gaussian(theta))
print("TD Hyperbolic (ML fixed):", like.hyperbolic_fixed(theta))
```

See `examples/pe_time_domain/bbh_td_pe.py` for a full runnable LVK PE script
with `eryn`, `pocomc`, or `dynesty`, optional L1 blip glitch injection,
distance marginalization, and FFT-free time-domain waveform reconstruction.
For LISA A/E(/T) time-domain PE with eager `lisaanalysistools` containers
(`DataResidualArray`, `AE1SensitivityMatrix`, `AnalysisContainer`), see
`build_lisa_aet_td_likelihood` in [LISA](lisa.md) and
`examples/lisa/lisa_td_pe.py`.

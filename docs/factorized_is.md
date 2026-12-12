# Factorized Importance Sampler (`factorized_is`)

HyperWave's `factorized_is` sampler implements the 5-stage network-free
factorized importance sampler developed for fast, glitch-robust compact binary
coalescence (BNS and BBH) inference, with optional PyTorch GPU acceleration.

## Algorithm

Every stage carries an explicit normalized density, so posterior samples and
Bayesian evidences do not depend on MCMC convergence:

1. **Intrinsic pool (`intrinsic_pool` or `tempered_pool`):** Adaptive defensive
   Student-$t$ importance sampling (or likelihood-tempered SMC) over
   $(\Delta \mathcal{M}_c, q, \chi_{\mathrm{SO}}[, \tilde{\Lambda}])$ towards
   $t(v) = \pi_{\mathrm{int}}(v)\exp(\beta S(v)/2)$, where $S(v)$ is the sum of
   per-detector matched-filter peak SNR$^2$. Yields an unbiased estimate of the
   normalizing constant $\ln \hat{Z}_t = \ln \int t(v)\,dv$.
2. **Atoms & rejuvenation (`rejuvenate_atoms`):** Resamples $K$ intrinsic atoms
   from the pool and runs $t$-invariant Metropolis moves.
3. **Extrinsic quadrature (`sample_extrinsic_cells`):** Clusters atoms into
   arrival-time lag groups and builds a BAYESTAR-like coherent sky, time,
   orientation, and distance quadrature $Q_0$ per group (with optional lag
   envelope max-pooling to prevent sky-ring support holes).
4. **Per-atom refinement:** Auxiliary-variable sampling–importance–resampling
   (SIR) of extrinsic candidates on strictly disjoint time cells (`widen=1`
   default) under each atom's coherent factorized likelihood $g$.
5. **Exact reweighting, evidence & Bayes factor:** Evaluates exact importance
   weights on the identical sample set under both the Gaussian and
   per-detector/per-band hyperbolic likelihoods (using a two-pass zoomed
   variance-aligned log-space `ShapeProposal` in $(\ln\alpha, \ln[\delta/\alpha])$
   with exact Jacobian $\alpha\delta$ and prior-box masking), either on compressed
   heterodyned bins (`weight_backend="compressed"`) or routed directly through
   HyperWave's `GWLikelihoods` (`weight_backend="gw_likelihood"`, calling
   `like.gaussian` and `like.hyperbolic_classic` with `shape_per_detector=True`).

With `robust=True` (default), Stages 1–4 run on an IRLS-reweighted copy of the
data (`FactorizedEvent.robust()`) so transient glitches cannot capture the
proposal, while Stage 5 evaluates exact likelihood weights on the un-modified
data.

## Evidence and Hyperbolic-vs-Gaussian Bayes Factor

The Bayesian evidence is estimated directly as

$$
\ln \hat{Z} = \ln \hat{Z}_t + \mathrm{logmeanexp}_k(\ln \tilde{w}_k),
\qquad
\sigma(\ln \hat{Z}) = \sqrt{\max\!\left(\frac{1}{\mathrm{ESS}} - \frac{1}{K},\, 0\right) + \sigma(\ln \hat{Z}_t)^2},
$$

including all exact prior normalizations:

- exact parameter prior normalization (component-mass uniform or chirp-mass/q
  uniform, isotropic sky/orientation, power-law distance, spins, and conditional
  tidal trapezoid),
- exact hyperbolic shape prior $\ln \pi_{\mathrm{shape}} = -N_{\mathrm{blocks}}[\ln(\alpha_{\max}-\alpha_{\min}) + \ln(\delta_{\max}-\delta_{\min})]$,
- optional optimal-SNR selection truncation $\ln P(\rho_{\mathrm{opt}} \ge \rho_{\min})$
  when `min_snr > 0`.

Because Gaussian and hyperbolic weights are evaluated on the **exact same
samples** with the identical whitened-bin Gaussian normalization
$-N_{\mathrm{kept}} \ln(2\pi)$ (when `weight_backend="gw_likelihood"`, Stage 5
automatically detects `GWLikelihoods(include_norm=True)` so the constant is
never double-counted), the Bayes factor
$\ln B_{\mathrm{hyp/gauss}} = \ln \hat{Z}_{\mathrm{hyp}} - \ln \hat{Z}_{\mathrm{gauss}}$
cancels $\ln \hat{Z}_t$ identically and includes a paired delta-method standard
error.

## Usage with `LVKinference`

```python
from hyperwave.inference import LVKinference, per_detector_noise_priors
from hyperwave.likelihoods import GWLikelihoods

like = GWLikelihoods(
    data=data, f=freqs, ifos_list=["H1", "L1"], noise=psd,
    template=gw, ddims=True, nsegs=4, shape_per_detector=True,
)
noise_priors = per_detector_noise_priors(
    ifo_names=["H1", "L1"], nsegs=4,
    alpha_range=(1e-4, 30.0), delta_range=(1e-4, 3000.0), classic=True,
)
runner = LVKinference(
    loglikelihood=like.hyperbolic_classic,
    sampler_name="factorized_is",
    priors=priors,
    noise_priors=noise_priors,
    common_params={"save_dir": "out", "TAG": "event", "like": "hyperbolic"},
    sampler_kwargs={"atoms": 2048, "groups": 8, "envelope": 4, "device": "cuda"},
)
runner.run()
res = runner.get_result(injection=truth)
print(res.log_evidence, res.log_evidence_err)
print(res.metadata["factorized_is"]["log_bayes_factor_hyp_gauss"])
```

See `examples/pe_factorized_is/bns_bbh_factorized_pe.py` for a full BNS and BBH
demo script (including `--fixed-sky`, `--glitch-snr`, and `--pool tempered`).

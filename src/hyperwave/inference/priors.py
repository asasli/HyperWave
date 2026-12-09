import numpy as np
from scipy.stats import rv_continuous


def wrapper_for_eryn(bilby_prior, name="bilby_eryn_wrapper"):
        class Prior(rv_continuous):
            def __init__(self):
                super().__init__(name=name)
                self.minimum = bilby_prior.minimum
                self.maximum = bilby_prior.maximum
                self._width = self.maximum - self.minimum

            def _pdf(self, x):
                # Eryn expects this to be normalized PDF
                ln_prob = np.array([bilby_prior.ln_prob(xi) for xi in np.atleast_1d(x)])
                prob = np.exp(ln_prob)
                return prob

            def _cdf(self, x):
                # Approximate numerically if no cdf in Bilby
                # You can skip this if not needed in Eryn
                cdf_values = np.array([bilby_prior.cdf(xi) for xi in np.atleast_1d(x)])
                return cdf_values
            
            # Define a scipy.stats-like rvs function
            # def rvs(self, size=1, random_state=None):
            #     if random_state is not None:
            #         np.random.seed(random_state)
            #     samples = np.array(bilby_prior.sample(size))
            #     return samples.flatten() if size > 1 else samples[0]
            def rvs(self, size=1, random_state=None):
                if random_state is not None:
                    np.random.seed(random_state)
                samples = bilby_prior.sample(size)
                return np.array(samples)

            def _ppf(self, q):
                # Use inverse transform sampling (optional)
                raise NotImplementedError("PPF not available for this prior.")

            def prob(self, x):
                """Binary mask: 1 if in support, 0 if out"""
                x = np.atleast_1d(x)
                return (self.minimum <= x) & (x <= self.maximum)

            def logpdf(self, x, *args, **kwargs):
                """Log-prior that returns -inf outside the support.

                Some bilby priors (e.g. ``UniformInComponentsMassRatio``) return
                NaN for out-of-bounds inputs, which crashes Eryn when a stretch
                move proposes outside the prior box. Clip to the support first and
                guard against any residual non-finite values.
                """
                x = np.atleast_1d(np.asarray(x, dtype=float))
                out = np.full(x.shape, -np.inf, dtype=float)
                inb = np.isfinite(x) & (x >= self.minimum) & (x <= self.maximum)
                if np.any(inb):
                    lp = np.array([bilby_prior.ln_prob(float(xi)) for xi in x[inb]])
                    out[inb] = np.where(np.isfinite(lp), lp, -np.inf)
                return out

        return Prior()

def wrapper_for_pocomc(bilby_prior, name="bilby_eryn_wrapper"):
    """Convert Bilby priors into POCOMC-compatible format."""
    # Define a scipy.stats-like logpdf function
    def logpdf(x):
        return bilby_prior.ln_prob(x)
        
    # Define a scipy.stats-like rvs function
    def rvs(size=1, random_state=None):
        if random_state is not None:
            np.random.seed(random_state)
        samples = np.array(bilby_prior.sample(size)).flatten()
        return samples
        
    def support():
        return (float(bilby_prior.minimum), float(bilby_prior.maximum))


    # Create a placeholder distribution object
    prior_dist = type(f'BilbyPriorWrapper_{name}', (), {})()
    prior_dist.logpdf = logpdf
    prior_dist.rvs = rvs
    prior_dist.support = support
    
    return prior_dist


def per_detector_noise_priors(
    ifo_names,
    nsegs: int = 1,
    alpha_range=(0.0, 30.0),
    delta_range=(0.0, 30.0),
    ratio_range=(0.0, 30.0),
    classic: bool = True,
):
    """Build ordered Bilby priors for ``shape_per_detector=True`` likelihoods.

    Column ordering matches ``GWLikelihoods`` and ``TDGWLikelihoods`` in
    segment-major order:
    ``alpha_{ifo}_{seg}`` for ``seg in 0..nsegs-1``, ``ifo in ifo_names``,
    followed by ``delta_{ifo}_{seg}`` (when ``classic=True``) or
    ``ratio_{ifo}_{seg}`` (when ``classic=False``).
    """
    import bilby

    ifo_names = [str(d) for d in ifo_names]
    nsegs = int(nsegs)
    a_lo, a_hi = float(alpha_range[0]), float(alpha_range[1])
    t_lo, t_hi = (
        (float(delta_range[0]), float(delta_range[1]))
        if classic
        else (float(ratio_range[0]), float(ratio_range[1]))
    )
    tail_prefix = "delta" if classic else "ratio"
    tail_tex = r"\delta" if classic else r"r"

    priors = {}
    for seg in range(nsegs):
        for ifo in ifo_names:
            key = f"alpha_{ifo}_{seg}"
            priors[key] = bilby.core.prior.Uniform(
                minimum=a_lo,
                maximum=a_hi,
                name=key,
                latex_label=rf"$\alpha_{{\mathrm{{{ifo}}},{seg}}}$",
            )
    for seg in range(nsegs):
        for ifo in ifo_names:
            key = f"{tail_prefix}_{ifo}_{seg}"
            priors[key] = bilby.core.prior.Uniform(
                minimum=t_lo,
                maximum=t_hi,
                name=key,
                latex_label=rf"${tail_tex}_{{\mathrm{{{ifo}}},{seg}}}$",
            )
    return priors


def td_noise_priors(
    ifo_names=None,
    nsegs: int = 1,
    ddims: bool = True,
    shape_per_detector: bool = False,
    alpha_range=(0.0, 30.0),
    delta_range=(0.0, 30.0),
    ratio_range=(0.0, 30.0),
    classic: bool = True,
):
    """Build ordered Bilby noise-shape priors for :class:`TDGWLikelihoods`.

    Matches the exact parameter column ordering of ``hyperbolic_classic``
    (``classic=True``) and ``hyperbolic`` (``classic=False``) for shared or
    per-detector shape parameters.
    """
    import bilby

    if shape_per_detector:
        if ifo_names is None:
            raise ValueError("ifo_names is required when shape_per_detector=True.")
        return per_detector_noise_priors(
            ifo_names=ifo_names,
            nsegs=nsegs,
            alpha_range=alpha_range,
            delta_range=delta_range,
            ratio_range=ratio_range,
            classic=classic,
        )

    nsegs = int(nsegs)
    a_lo, a_hi = float(alpha_range[0]), float(alpha_range[1])
    t_lo, t_hi = (
        (float(delta_range[0]), float(delta_range[1]))
        if classic
        else (float(ratio_range[0]), float(ratio_range[1]))
    )
    tail_prefix = "delta" if classic else "ratio"
    tail_tex = r"\delta" if classic else r"r"

    priors = {}
    if ddims:
        for seg in range(nsegs):
            key = f"alpha_{seg}"
            priors[key] = bilby.core.prior.Uniform(
                minimum=a_lo,
                maximum=a_hi,
                name=key,
                latex_label=rf"$\alpha_{seg}$",
            )
    else:
        priors["alpha"] = bilby.core.prior.Uniform(
            minimum=a_lo,
            maximum=a_hi,
            name="alpha",
            latex_label=r"$\alpha$",
        )

    for seg in range(nsegs):
        key = f"{tail_prefix}_{seg}"
        priors[key] = bilby.core.prior.Uniform(
            minimum=t_lo,
            maximum=t_hi,
            name=key,
            latex_label=rf"${tail_tex}_{seg}$",
        )
    return priors

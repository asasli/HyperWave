"""Time-domain BBH parameter estimation with AR(p) whitening and block-hyperbolic likelihoods.

Runs parameter estimation fully in the time domain with zero FFTs in the
likelihood path:

* Whitening: causal AR(p) prediction-error filter via Levinson-Durbin
  (:class:`~hyperwave.detectors.whitening.ARWhitener`).
* Waveform: native time-domain CBC polarisations (``IMRPhenomTPHM`` by default,
  or ``IMRPhenomTP`` for faster CPU tests) projected onto H1+L1 with a
  Kaiser-windowed sinc fractional-delay filter (:class:`~hyperwave.detectors.lvk.TDGW`).
* Likelihood: :class:`~hyperwave.likelihoods.TDGWLikelihoods` supporting
  ``gaussian``, ``hyperbolic`` (sampled shape), ``hyperbolic_fixed`` (ML shape
  fitted at ``h = 0``), per-detector shapes, and optional exact numerical
  distance marginalization (``--distmarg``) for both Gaussian and
  block-hyperbolic likelihoods.
* Optional localized blip glitch in L1 only (``--glitch-snr``) to test
  time-domain glitch robustness.

Usage::

    python examples/pe_time_domain/bbh_td_pe.py --quick
    python examples/pe_time_domain/bbh_td_pe.py --like hyperbolic --block-size 16 --glitch-snr 15
    python examples/pe_time_domain/bbh_td_pe.py --like hyperbolic --distmarg --sampler dynesty --quick
"""

from __future__ import annotations

import argparse
import os
import time

import bilby
import numpy as np

from hyperwave.detectors.lvk import TDGW, DetectorNoise
from hyperwave.inference import LVKinference, td_noise_priors
from hyperwave.likelihoods import TDGWLikelihoods

BBH_PARAMETER_NAMES = [
    "chirp_mass", "mass_ratio", "luminosity_distance", "psi", "phase",
    "ra", "dec", "chi_1", "chi_2", "cos_theta_jn", "cos_tilt_1",
    "cos_tilt_2", "phi_12", "phi_jl",
]
FULL_PERIODIC = ["psi", "phase", "ra", "phi_12", "phi_jl"]


def injected_bbh() -> dict[str, float]:
    """A GW150914-like BBH (component masses 36 / 29 Msun)."""
    m1, m2 = 36.0, 29.0
    mc = (m1 + m2) * (m1 * m2 / (m1 + m2) ** 2) ** 0.6
    return dict(
        chirp_mass=mc,
        mass_ratio=m2 / m1,
        luminosity_distance=600.0,
        psi=1.1,
        phase=0.9,
        ra=1.375,
        dec=-0.2108,
        chi_1=0.0,
        chi_2=0.0,
        cos_theta_jn=float(np.cos(0.4)),
        cos_tilt_1=1.0,
        cos_tilt_2=1.0,
        phi_12=0.0,
        phi_jl=0.0,
    )


def build_problem(
    *,
    mode: str = "fast",
    like_kind: str = "hyperbolic",
    approximant: str = "IMRPhenomTPHM",
    duration: float = 4.0,
    fs: float = 2048.0,
    fmin: float = 20.0,
    ar_order: int = 512,
    block_size: int = 16,
    nsegs: int = 1,
    shape_per_detector: bool = False,
    distmarg: bool = False,
    glitch_snr: float = 0.0,
    seed: int = 42,
    n_jobs: int = 1,
    gpu: bool = False,
):
    """Build synthetic H1+L1 TD data, inject a BBH (+ optional L1 glitch), and return likelihood."""
    trigger_time = 1268189526.951953
    detectors = ["H1", "L1"]
    truth = injected_bbh()

    noise = DetectorNoise(
        duration,
        fs,
        trigger_time,
        detectors,
        minimum_frequency=fmin,
        maximum_frequency=fs / 2.0,
        post_trigger_duration=1.0,
    )
    noise.generate_noise(real_noise=False, seed=seed)

    # Injection template uses the full parameter set so truth is injected cleanly.
    injector = TDGW(
        noise,
        approximant=approximant,
        reference_frequency=50.0,
        parameters=BBH_PARAMETER_NAMES,
        static_parameters={"geocent_time": trigger_time},
        n_jobs=n_jobs,
    )
    inj_vec = [truth[k] for k in BBH_PARAMETER_NAMES]
    injected_signals = injector.make_injections_to_ifo(inj_vec)

    whiteners = injector.build_whiteners(order=ar_order)
    glitch_td = None
    if glitch_snr > 0.0:
        # Localized blip glitch in L1 only, ~60 ms before coalescence.
        t_glitch = (trigger_time - noise.start_time) - 0.06
        glitch_td = injector.inject_sine_gaussian_glitch(
            "L1", t0=t_glitch, f0=120.0, Q=3.5, snr=glitch_snr, whitener=whiteners[1]
        )

    # Select sampled vs static parameters according to mode / distmarg.
    if mode == "fast":
        sampled_wf = ["chirp_mass", "mass_ratio"]
        if not distmarg:
            sampled_wf.append("luminosity_distance")
    else:
        sampled_wf = [
            k for k in BBH_PARAMETER_NAMES if not (distmarg and k == "luminosity_distance")
        ]

    static_params = {k: truth[k] for k in BBH_PARAMETER_NAMES if k not in sampled_wf}
    static_params["geocent_time"] = trigger_time
    if distmarg:
        static_params["luminosity_distance"] = 1000.0  # reference distance for scaling

    template = TDGW(
        noise,
        approximant=approximant,
        reference_frequency=50.0,
        parameters=sampled_wf,
        static_parameters=static_params,
        n_jobs=n_jobs,
    )

    data_td = injector.all_detector_data_td()
    dist_bounds = (150.0, 2000.0) if distmarg else None
    likelihood = TDGWLikelihoods(
        data=data_td,
        whiteners=whiteners,
        ifos_list=detectors,
        template=template,
        block_size=block_size,
        nsegs=nsegs,
        ddims=True,
        shape_per_detector=shape_per_detector,
        distance_bounds=dist_bounds,
        gpu=gpu,
    )

    if like_kind == "gaussian":
        logl_fn = likelihood.gaussian_distmarg if distmarg else likelihood.gaussian
        like_tag = "td_gaussian"
    elif like_kind == "hyperbolic_fixed":
        fitted = likelihood.fit_noise_shape()
        print(f"[setup] ML-fitted TD hyperbolic shape (M={block_size}):\n{fitted}")
        logl_fn = (
            likelihood.hyperbolic_fixed_distmarg if distmarg else likelihood.hyperbolic_fixed
        )
        like_tag = "td_hyperbolic_fixed"
    else:
        logl_fn = (
            likelihood.hyperbolic_classic_distmarg
            if distmarg
            else likelihood.hyperbolic_classic
        )
        like_tag = "hyperbolic"

    info = dict(
        truth=truth,
        sampled_wf=sampled_wf,
        detectors=detectors,
        template=template,
        injector=injector,
        injected_signals=injected_signals,
        glitch_td=glitch_td,
        data_td=data_td,
        likelihood=likelihood,
        like_tag=like_tag,
        trigger_time=trigger_time,
    )
    return logl_fn, info


def make_priors(
    sampled_wf: list[str],
    detectors: list[str],
    *,
    like_kind: str,
    nsegs: int,
    shape_per_detector: bool,
):
    """Build science priors and (when sampled) time-domain hyperbolic noise-shape priors."""
    all_priors = {
        "chirp_mass": bilby.gw.prior.UniformInComponentsChirpMass(
            24.0, 33.0, name="chirp_mass", latex_label=r"$\mathcal{M}$"
        ),
        "mass_ratio": bilby.gw.prior.UniformInComponentsMassRatio(
            0.5, 1.0, name="mass_ratio", latex_label="$q$"
        ),
        "luminosity_distance": bilby.gw.prior.UniformComovingVolume(
            name="luminosity_distance", minimum=150.0, maximum=2000.0,
            latex_label="$d_L$", unit="Mpc",
        ),
        "psi": bilby.core.prior.Uniform(0.0, np.pi, name="psi", latex_label=r"$\psi$"),
        "phase": bilby.core.prior.Uniform(0.0, 2.0 * np.pi, name="phase", latex_label=r"$\phi$"),
        "ra": bilby.core.prior.Uniform(0.0, 2.0 * np.pi, name="ra", latex_label=r"$\alpha$"),
        "dec": bilby.core.prior.Cosine(name="dec", latex_label=r"$\delta$"),
        "chi_1": bilby.core.prior.Uniform(-0.9, 0.9, name="chi_1", latex_label=r"$\chi_1$"),
        "chi_2": bilby.core.prior.Uniform(-0.9, 0.9, name="chi_2", latex_label=r"$\chi_2$"),
        "cos_theta_jn": bilby.core.prior.Uniform(
            -1.0, 1.0, name="cos_theta_jn", latex_label=r"$\cos\theta_{JN}$"
        ),
        "cos_tilt_1": bilby.core.prior.Uniform(
            -1.0, 1.0, name="cos_tilt_1", latex_label=r"$\cos t_1$"
        ),
        "cos_tilt_2": bilby.core.prior.Uniform(
            -1.0, 1.0, name="cos_tilt_2", latex_label=r"$\cos t_2$"
        ),
        "phi_12": bilby.core.prior.Uniform(
            0.0, 2.0 * np.pi, name="phi_12", latex_label=r"$\phi_{12}$"
        ),
        "phi_jl": bilby.core.prior.Uniform(
            0.0, 2.0 * np.pi, name="phi_jl", latex_label=r"$\phi_{JL}$"
        ),
    }
    priors = bilby.core.prior.PriorDict({k: all_priors[k] for k in sampled_wf})

    if like_kind == "hyperbolic":
        noise_priors = td_noise_priors(
            ifo_names=detectors,
            nsegs=nsegs,
            ddims=True,
            shape_per_detector=shape_per_detector,
            alpha_range=(0.1, 30.0),
            delta_range=(0.1, 30.0),
            classic=True,
        )
    else:
        noise_priors = {}
    return priors, noise_priors


def main():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--mode", choices=["fast", "full"], default="fast")
    p.add_argument(
        "--like",
        choices=["hyperbolic", "hyperbolic_fixed", "gaussian"],
        default="hyperbolic",
    )
    p.add_argument("--sampler", choices=["eryn", "pocomc", "dynesty"], default="eryn")
    p.add_argument("--approximant", default="IMRPhenomTPHM")
    p.add_argument("--order", type=int, default=512, help="AR(p) whitening order")
    p.add_argument(
        "--block-size",
        type=int,
        default=16,
        help="consecutive whitened samples per hyperbolic block (~8 ms at 2048 Hz)",
    )
    p.add_argument("--nsegs", type=int, default=1)
    p.add_argument("--shape-per-detector", action="store_true")
    p.add_argument("--distmarg", action="store_true", help="marginalize luminosity_distance")
    p.add_argument("--glitch-snr", type=float, default=0.0, help="L1-only blip glitch SNR")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-jobs", type=int, default=1)
    p.add_argument("--gpu", action="store_true")
    p.add_argument("--outdir", default="results/pe_time_domain")
    p.add_argument("--quick", action="store_true", help="tiny sampler settings for a smoke test")
    args = p.parse_args()

    os.makedirs(os.path.join(args.outdir, "chains"), exist_ok=True)
    logl_fn, info = build_problem(
        mode=args.mode,
        like_kind=args.like,
        approximant=args.approximant,
        ar_order=args.order,
        block_size=args.block_size,
        nsegs=args.nsegs,
        shape_per_detector=args.shape_per_detector,
        distmarg=args.distmarg,
        glitch_snr=args.glitch_snr,
        seed=args.seed,
        n_jobs=args.n_jobs,
        gpu=args.gpu,
    )
    priors, noise_priors = make_priors(
        info["sampled_wf"],
        info["detectors"],
        like_kind=args.like,
        nsegs=args.nsegs,
        shape_per_detector=args.shape_per_detector,
    )
    periodic = [k for k in FULL_PERIODIC if k in priors] or None
    ndim = len(priors) + len(noise_priors)
    tag = f"bbh_td_{args.mode}_{args.like}_M{args.block_size}_{args.sampler}"

    if args.sampler == "eryn":
        kw = (
            dict(nwalkers=max(2 * ndim + 2, 12), ntemps=3, burn=20, nsteps=40)
            if args.quick
            else dict(nwalkers=max(4 * ndim, 32), ntemps=8, burn=1500, nsteps=4000)
        )
    elif args.sampler == "dynesty":
        kw = (
            dict(nlive=40, dlogz=2.0, walks=10, seed=args.seed)
            if args.quick
            else dict(nlive=500, dlogz=0.1, walks=100, seed=args.seed)
        )
    else:
        kw = (
            dict(n_total=1000, n_effective=256, n_active=128)
            if args.quick
            else dict(n_total=20000, n_effective=4000, n_active=1000)
        )

    lik = info["likelihood"]
    true_wf = np.array([info["truth"][k] for k in info["sampled_wf"]], dtype=float)
    opt_snr = float(lik.optimal_snr(true_wf))
    print(
        f"[TD PE] approx={args.approximant} like={args.like} M={args.block_size} "
        f"AR({args.order}) distmarg={args.distmarg} glitch_snr={args.glitch_snr}"
    )
    print(f"        n_analysis={lik.n_analysis}, n_blocks={lik.n_blocks}, "
          f"ndim={ndim}, TD optimal SNR={opt_snr:.2f}")

    t0 = time.perf_counter()
    inf = LVKinference(
        logl_fn,
        sampler_name=args.sampler,
        priors=priors,
        noise_priors=noise_priors,
        common_params={"save_dir": args.outdir, "TAG": tag, "like": info["like_tag"]},
        sampler_kwargs=kw,
        periodic=periodic,
    )
    inf.run()
    wall = time.perf_counter() - t0
    res = inf.get_result(injection=info["truth"])
    res.save(os.path.join(args.outdir, f"{tag}_result.npz"))

    print(f"\n[{args.sampler}] wall-clock {wall:.1f} s | {res.n_samples} samples")
    if res.log_evidence is not None:
        print(f"  log_evidence = {res.log_evidence:.3f} +/- {res.log_evidence_err:.3f}")
    med = res.median()
    ci = res.credible_interval(0.9)
    for k in info["sampled_wf"]:
        lo, hi = ci[k]
        print(f"  {k:<22} truth={info['truth'][k]:8.4f}  median={med[k]:8.4f}  90% CI=({lo:.4f}, {hi:.4f})")

    if args.distmarg:
        dist_kind = "hyperbolic_classic" if args.like == "hyperbolic" else args.like
        n_rec = min(200, res.n_samples)
        d_draws = lik.sample_luminosity_distance(
            res.samples[:n_rec], kind=dist_kind, n_draws=1, rng=args.seed
        )
        d_lo, d_med, d_hi = np.nanpercentile(d_draws, [5, 50, 95])
        print(
            f"  {'luminosity_distance':<22} truth={info['truth']['luminosity_distance']:8.2f}  "
            f"median={d_med:8.2f}  90% CI=({d_lo:.2f}, {d_hi:.2f}) [reconstructed]"
        )

    # Pure time-domain waveform reconstruction (zero FFTs).
    try:
        import matplotlib

        matplotlib.use("Agg")
        from hyperwave.plots.td_reconstruction import (
            compute_credible_region,
            plot_td_reconstruction,
        )

        n_wf_draws = 30 if args.quick else 200
        wf_samples = res.samples[:, : len(info["sampled_wf"])]
        rng_rec = np.random.default_rng(args.seed)
        draw_idx = rng_rec.integers(0, res.n_samples, size=n_wf_draws)
        recons = info["template"].make_injections_to_ifo_batch(wf_samples[draw_idx])[:, 0, :]
        if args.distmarg:
            dist_kind = "hyperbolic_classic" if args.like == "hyperbolic" else args.like
            d_rec = lik.sample_luminosity_distance(
                res.samples[draw_idx], kind=dist_kind, n_draws=1, rng=rng_rec
            )
            recons = recons * (lik._ref_distance / d_rec)[:, None]
        cred = compute_credible_region(recons, credibility=0.9, method="quantile")
        times = info["template"].time_array(0) - info["trigger_time"]
        case = "gaussian" if args.like == "gaussian" else "hyperbolic"
        out_png = os.path.join(args.outdir, f"{tag}_td_recon.png")
        plot_td_reconstruction(
            times,
            cred,
            signal_td=info["injected_signals"]["H1"],
            case=case,
            title=f"TD Reconstruction (H1, {args.like}, M={args.block_size})",
            xlim=(-0.15, 0.04),
            outpath=out_png,
            show=False,
        )
        print(f"  TD reconstruction -> {out_png}")
    except Exception as exc:  # pragma: no cover - plotting is optional
        print(f"  (TD reconstruction plot skipped: {exc})")

    return wall, res


if __name__ == "__main__":
    main()

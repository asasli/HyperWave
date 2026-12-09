"""LISA time-domain parameter estimation with eager ``lisatools`` + ``TDGWLikelihoods``.

Demonstrates LISA A/E time-domain inference built directly on ``lisaanalysistools``
(``DataResidualArray``, ``AE1SensitivityMatrix``, ``AnalysisContainer``) and
HyperWave's time-domain block-hyperbolic likelihood (:class:`TDGWLikelihoods`):

    lisatools (DataResidualArray + AE1SensitivityMatrix)
      -> LISAAETTDTemplate
      -> build_lisa_aet_td_likelihood (AR(p) whitening, block-hyperbolic / Gaussian)
      -> LVKinference (eryn / pocomc / dynesty)

Uses a fast analytic LISA-band modulated burst/chirp TDI model so the script
runs cleanly on CPU in seconds without requiring ``bbhx`` or ``gbgpu``; swap in
any time-domain LISA generator (``fastlisaresponse`` / ``few`` / TD glitch or
burst models, or ``LISAAETTDTemplate.from_fd_template(...)``) through the exact
same bridge.

Usage::

    python examples/lisa/lisa_td_pe.py --quick
    python examples/lisa/lisa_td_pe.py --like hyperbolic --block-size 16 --glitch-snr 15
    python examples/lisa/lisa_td_pe.py --like hyperbolic_fixed --sampler dynesty --quick
"""

from __future__ import annotations

import argparse
import os
import time

import bilby
import numpy as np

from hyperwave.detectors.lisa import (
    AE1SensitivityMatrix,
    AnalysisContainer,
    DataResidualArray,
    LISAAETTDTemplate,
    build_lisa_aet_td_likelihood,
)
from hyperwave.inference import LVKinference, td_noise_priors


def _lisa_td_burst_batch(amplitude, f0_mhz, t0_hr, phi0, *, t_arr):
    """Analytic two-channel (A, E) LISA-band time-domain modulated signal.

    Returns shape ``(N, 2, n_samples)`` in real strain units.
    """
    amp = np.atleast_1d(np.asarray(amplitude, dtype=float))
    f0 = np.atleast_1d(np.asarray(f0_mhz, dtype=float)) * 1e-3  # mHz -> Hz
    t0 = np.atleast_1d(np.asarray(t0_hr, dtype=float)) * 3600.0  # hr -> s
    phi = np.atleast_1d(np.asarray(phi0, dtype=float))

    tau = 2000.0  # ~33 min envelope width in LISA band
    u = t_arr[None, :] - t0[:, None]
    env = amp[:, None] * np.exp(-0.5 * (u / tau) ** 2)
    phase = 2.0 * np.pi * f0[:, None] * u + phi[:, None]

    # Orthogonal A and E responses with distinct phase/amplitude factors.
    h_a = env * np.cos(phase)
    h_e = 0.85 * env * np.sin(phase + 0.35)
    return np.stack([h_a, h_e], axis=1)


def build_problem(
    *,
    dt: float = 15.0,
    n_samples: int = 2048,
    ar_order: int = 128,
    block_size: int = 16,
    like_kind: str = "hyperbolic",
    shape_per_detector: bool = False,
    glitch_snr: float = 0.0,
    seed: int = 42,
):
    """Generate coloured LISA A/E time-domain data with ``lisatools`` and inject a signal."""
    channels = ("A", "E")
    t_arr = np.arange(n_samples, dtype=float) * dt
    f_full = np.fft.rfftfreq(n_samples, dt)
    fs = 1.0 / dt

    # Build sensitivity matrix directly via lisatools (f > 0 avoids DC singularity).
    sens = AE1SensitivityMatrix(f_full[1:])
    psd_pos = np.asarray(
        sens.sens_mat.get() if hasattr(sens.sens_mat, "get") else sens.sens_mat,
        dtype=float,
    )
    psd_full = np.zeros((2, f_full.size), dtype=float)
    psd_full[:, 1:] = psd_pos

    # Coloured Gaussian LISA noise in the time domain matching psd_full.
    rng = np.random.default_rng(seed)
    norm = 0.5 * np.sqrt(n_samples * dt)
    white = (
        rng.normal(0.0, norm, (2, f_full.size))
        + 1j * rng.normal(0.0, norm, (2, f_full.size))
    )
    white[:, 0] = 0.0
    white[:, -1] = 0.0
    noise_td = np.fft.irfft(white * np.sqrt(psd_full), n=n_samples, axis=-1) * fs

    # Calibrate an injected signal at ~20 SNR using the PSD scale at f0 = 4 mHz.
    f0_true_mhz = 4.0
    idx_f0 = int(np.argmin(np.abs(f_full - f0_true_mhz * 1e-3)))
    amp_scale = float(np.sqrt(psd_full[0, idx_f0] / 4000.0)) * 20.0
    truth = dict(
        amplitude=amp_scale,
        f0_mhz=f0_true_mhz,
        t0_hr=0.55 * n_samples * dt / 3600.0,
        phi0=1.1,
    )

    def sig_batch(amplitude, f0_mhz, t0_hr, phi0):
        return _lisa_td_burst_batch(amplitude, f0_mhz, t0_hr, phi0, t_arr=t_arr)

    def sig_single(amplitude, f0_mhz, t0_hr, phi0):
        return sig_batch(amplitude, f0_mhz, t0_hr, phi0)[0]

    template = LISAAETTDTemplate(
        parameters=["amplitude", "f0_mhz", "t0_hr", "phi0"],
        signal_model=sig_single,
        batch_signal_model=sig_batch,
        dt=dt,
        n_samples=n_samples,
        channels=channels,
    )

    inj_sig = template.make_injections_to_ifo_batch(
        np.array([[truth[k] for k in template.parameters]])
    )[0]
    data_td = noise_td + inj_sig

    # Wrap time-domain data and sensitivity in native lisatools containers.
    data_container = DataResidualArray(data_td, dt=dt)
    analysis_container = AnalysisContainer(data_container, sens)

    like = build_lisa_aet_td_likelihood(
        data_td=analysis_container,
        template=template,
        dt=dt,
        channels=channels,
        order=ar_order,
        block_size=block_size,
        nsegs=1,
        ddims=True,
        shape_per_detector=shape_per_detector,
    )

    # Optional localized LISA glitch in channel A only.
    if glitch_snr > 0.0:
        t_gl = 0.35 * n_samples * dt
        g = np.exp(-0.5 * ((t_arr - t_gl) / 150.0) ** 2) * np.cos(
            2.0 * np.pi * 6e-3 * (t_arr - t_gl)
        )
        eg = like.whiteners[0].whiten_analysis(g)
        data_td[0] = data_td[0] + g * (glitch_snr / float(np.sqrt(np.dot(eg, eg))))
        data_container = DataResidualArray(data_td, dt=dt)
        analysis_container = AnalysisContainer(data_container, sens)
        like = build_lisa_aet_td_likelihood(
            data_td=analysis_container,
            template=template,
            dt=dt,
            channels=channels,
            whiteners=like.whiteners,
            block_size=block_size,
            nsegs=1,
            ddims=True,
            shape_per_detector=shape_per_detector,
        )

    if like_kind == "gaussian":
        logl_fn = like.gaussian
        like_tag = "td_gaussian"
    elif like_kind == "hyperbolic_fixed":
        fitted = like.fit_noise_shape()
        print(f"[setup] ML-fitted LISA TD hyperbolic shape (M={block_size}):\n{fitted}")
        logl_fn = like.hyperbolic_fixed
        like_tag = "td_hyperbolic_fixed"
    else:
        logl_fn = like.hyperbolic_classic
        like_tag = "hyperbolic"

    return logl_fn, like, template, truth, like_tag


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--like",
        choices=["hyperbolic", "hyperbolic_fixed", "gaussian"],
        default="hyperbolic",
    )
    p.add_argument("--sampler", choices=["eryn", "pocomc", "dynesty"], default="eryn")
    p.add_argument("--dt", type=float, default=15.0, help="LISA cadence [s]")
    p.add_argument("--n-samples", type=int, default=2048)
    p.add_argument("--order", type=int, default=128, help="AR(p) whitening order")
    p.add_argument("--block-size", type=int, default=16)
    p.add_argument("--shape-per-detector", action="store_true")
    p.add_argument("--glitch-snr", type=float, default=0.0, help="channel-A glitch SNR")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--outdir", default="results/lisa_td")
    p.add_argument("--quick", action="store_true")
    args = p.parse_args()

    os.makedirs(os.path.join(args.outdir, "chains"), exist_ok=True)
    logl_fn, like, template, truth, like_tag = build_problem(
        dt=args.dt,
        n_samples=args.n_samples,
        ar_order=args.order,
        block_size=args.block_size,
        like_kind=args.like,
        shape_per_detector=args.shape_per_detector,
        glitch_snr=args.glitch_snr,
        seed=args.seed,
    )

    priors = bilby.core.prior.PriorDict(
        {
            "amplitude": bilby.core.prior.Uniform(
                0.2 * truth["amplitude"], 2.5 * truth["amplitude"], name="amplitude"
            ),
            "f0_mhz": bilby.core.prior.Uniform(3.2, 4.8, name="f0_mhz"),
            "t0_hr": bilby.core.prior.Uniform(
                truth["t0_hr"] - 0.6, truth["t0_hr"] + 0.6, name="t0_hr"
            ),
            "phi0": bilby.core.prior.Uniform(0.0, 2.0 * np.pi, name="phi0"),
        }
    )
    noise_priors = (
        td_noise_priors(
            ifo_names=["A", "E"],
            nsegs=1,
            ddims=True,
            shape_per_detector=args.shape_per_detector,
            alpha_range=(0.1, 30.0),
            delta_range=(0.1, 30.0),
        )
        if args.like == "hyperbolic"
        else {}
    )
    ndim = len(priors) + len(noise_priors)
    tag = f"lisa_td_{args.like}_M{args.block_size}_{args.sampler}"

    if args.sampler == "eryn":
        kw = (
            dict(nwalkers=max(2 * ndim + 2, 16), ntemps=3, burn=30, nsteps=60)
            if args.quick
            else dict(nwalkers=max(4 * ndim, 32), ntemps=8, burn=1000, nsteps=3000)
        )
    elif args.sampler == "dynesty":
        kw = (
            dict(nlive=40, dlogz=2.0, walks=10, seed=args.seed)
            if args.quick
            else dict(nlive=400, dlogz=0.1, walks=50, seed=args.seed)
        )
    else:
        kw = (
            dict(n_total=1000, n_effective=256, n_active=128)
            if args.quick
            else dict(n_total=15000, n_effective=4000, n_active=1000)
        )

    true_vec = np.array([truth[k] for k in template.parameters], dtype=float)
    print(
        f"[LISA TD PE] like={args.like} M={args.block_size} AR({args.order}) "
        f"glitch_snr={args.glitch_snr} | TD optimal SNR={float(like.optimal_snr(true_vec)):.2f}"
    )

    t0 = time.perf_counter()
    inf = LVKinference(
        logl_fn,
        sampler_name=args.sampler,
        priors=priors,
        noise_priors=noise_priors,
        common_params={"save_dir": args.outdir, "TAG": tag, "like": like_tag},
        sampler_kwargs=kw,
        periodic=["phi0"],
    )
    inf.run()
    wall = time.perf_counter() - t0
    res = inf.get_result(injection=truth)
    res.save(os.path.join(args.outdir, f"{tag}_result.npz"))

    print(f"\n[{args.sampler}] wall-clock {wall:.1f} s | {res.n_samples} samples")
    if res.log_evidence is not None:
        print(f"  log_evidence = {res.log_evidence:.3f} +/- {res.log_evidence_err:.3f}")
    med = res.median()
    ci = res.credible_interval(0.9)
    for k in template.parameters:
        lo, hi = ci[k]
        print(f"  {k:<12} truth={truth[k]:10.4g}  median={med[k]:10.4g}  90% CI=({lo:.4g}, {hi:.4g})")
    return wall, res


if __name__ == "__main__":
    main()

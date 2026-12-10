"""Factorized Importance Sampling PE for BNS and BBH with HyperWave.

Demonstrates the 5-stage network-free factorized importance sampler integrated
into HyperWave's :class:`~hyperwave.likelihoods.GWLikelihoods` and
:class:`~hyperwave.inference.LVKinference`:

* **BNS mode** (``--mode bns``): tidal ``TaylorF2`` or ``IMRPhenomPv2_NRTidal``
  with ``lambda_tilde`` and per-detector/per-band ``hyperbolic_classic``
  (``shape_per_detector=True``, ``alpha ~ U(0, 30)``, ``delta ~ U(0, 3000)``).
* **BBH mode** (``--mode bbh``): 8 s ``IMRPhenomD`` / ``IMRPhenomPv2`` /
  ``IMRPhenomXPHM`` without tides, routed directly through ``GWLikelihoods``.
* Computes both Gaussian and hyperbolic posteriors, exact Bayesian evidences
  ``ln Z_gauss`` / ``ln Z_hyp``, and the paired Bayes factor
  ``ln B(hyp/gauss)`` from the exact same sample set.

Usage::

    python examples/pe_factorized_is/bns_bbh_factorized_pe.py --mode bbh --quick
    python examples/pe_factorized_is/bns_bbh_factorized_pe.py --mode bns --glitch-snr 30 --quick
    python examples/pe_factorized_is/bns_bbh_factorized_pe.py --mode bbh --approximant IMRPhenomPv2 --fixed-sky
"""

from __future__ import annotations

import argparse
import os
import time

import bilby
import numpy as np

from hyperwave.detectors.geometry import greenwich_mean_sidereal_time
from hyperwave.detectors.lvk import GW, DetectorNoise
from hyperwave.inference import (
    LVKinference,
    per_detector_noise_priors,
)
from hyperwave.likelihoods import GWLikelihoods


def _inject_fd_glitch(data_fd, freqs, psd, df, snr, rng, det_idx=1):
    """Inject a localized narrow-band frequency-domain glitch into ``det_idx``."""
    out = data_fd.copy()
    f0 = float(freqs[len(freqs) // 3])
    bw = max(5.0 * df, 8.0)
    env = np.exp(-0.5 * ((freqs - f0) / bw) ** 2) * np.sqrt(psd[det_idx])
    phase = np.exp(1j * rng.uniform(0.0, 2.0 * np.pi, size=len(freqs)))
    glitch = env * phase
    cur_snr = np.sqrt(float(4.0 * df * np.sum(np.abs(glitch) ** 2 / psd[det_idx])))
    out[det_idx] = out[det_idx] + glitch * (float(snr) / max(cur_snr, 1e-30))
    return out


def build_bbh_setup(args, rng):
    duration = 4.0 if args.quick else 8.0
    sampling_rate = 1024.0 if args.quick else 2048.0
    f_min, f_max = 30.0 if args.quick else 20.0, 256.0 if args.quick else 512.0
    trigger_time = 1126259462.4
    detectors = ["H1", "L1"]

    noise = DetectorNoise(
        detectors=detectors,
        duration=duration,
        sampling_rate=sampling_rate,
        trigger_time=trigger_time,
        minimum_frequency=f_min,
        maximum_frequency=f_max,
    )
    noise.generate_noise(real_noise=False, seed=args.seed)
    truth = {
        "chirp_mass": 28.1,
        "mass_ratio": 0.82,
        "chi_1": 0.05,
        "chi_2": -0.04,
        "luminosity_distance": 600.0,
        "cos_theta_jn": 0.7,
        "ra": 1.375,
        "dec": -0.35,
        "psi": 1.2,
        "geocent_time": trigger_time,
        "phase": 1.1,
    }
    params = list(truth.keys())
    static = {}
    if args.fixed_sky:
        params = [p for p in params if p not in ("ra", "dec")]
        static["ra"] = truth["ra"]
        static["dec"] = truth["dec"]

    gw = GW(
        noise=noise,
        approximant=args.approximant or "IMRPhenomD",
        reference_frequency=50.0,
        parameters=params,
        static_parameters=static,
    )
    gw._inject_into_data([truth[p] for p in params])

    priors = bilby.core.prior.PriorDict(
        {
            "chirp_mass": bilby.core.prior.Uniform(truth["chirp_mass"] - 1.5, truth["chirp_mass"] + 1.5),
            "mass_ratio": bilby.core.prior.Uniform(0.4, 1.0),
            "chi_1": bilby.core.prior.Uniform(-0.5, 0.5),
            "chi_2": bilby.core.prior.Uniform(-0.5, 0.5),
            "luminosity_distance": bilby.core.prior.PowerLaw(alpha=2, minimum=100.0, maximum=1500.0),
            "cos_theta_jn": bilby.core.prior.Uniform(-1.0, 1.0),
            "psi": bilby.core.prior.Uniform(0.0, np.pi),
            "geocent_time": bilby.core.prior.Uniform(trigger_time - 0.025, trigger_time + 0.025),
            "phase": bilby.core.prior.Uniform(0.0, 2.0 * np.pi),
        }
    )
    if not args.fixed_sky:
        priors["ra"] = bilby.core.prior.Uniform(0.0, 2.0 * np.pi)
        priors["dec"] = bilby.core.prior.Cosine(-0.5 * np.pi, 0.5 * np.pi)
    return gw, priors, truth, trigger_time, False


def build_bns_setup(args, rng):
    duration = 16.0 if args.quick else 128.0
    sampling_rate = 1024.0 if args.quick else 2048.0
    f_min, f_max = 40.0 if args.quick else 30.0, 256.0 if args.quick else 1000.0
    trigger_time = 1187008882.43
    detectors = ["H1", "L1"]

    noise = DetectorNoise(
        detectors=detectors,
        duration=duration,
        sampling_rate=sampling_rate,
        trigger_time=trigger_time,
        minimum_frequency=f_min,
        maximum_frequency=f_max,
    )
    noise.generate_noise(real_noise=False, seed=args.seed)
    truth = {
        "chirp_mass": 1.1975,
        "mass_ratio": 0.88,
        "chi_1": 0.01,
        "chi_2": -0.01,
        "lambda_1": 400.0,
        "lambda_2": 600.0,
        "luminosity_distance": 60.0,
        "cos_theta_jn": 0.85,
        "ra": 3.446,
        "dec": -0.408,
        "psi": 0.9,
        "geocent_time": trigger_time,
        "phase": 1.5,
    }
    params = list(truth.keys())
    static = {}
    if args.fixed_sky:
        params = [p for p in params if p not in ("ra", "dec")]
        static["ra"] = truth["ra"]
        static["dec"] = truth["dec"]

    gw = GW(
        noise=noise,
        approximant=args.approximant or "TaylorF2",
        reference_frequency=f_min,
        parameters=params,
        static_parameters=static,
    )
    gw._inject_into_data([truth[p] for p in params])

    priors = bilby.core.prior.PriorDict(
        {
            "chirp_mass": bilby.core.prior.Uniform(
                truth["chirp_mass"] - 0.005, truth["chirp_mass"] + 0.005
            ),
            "mass_ratio": bilby.core.prior.Uniform(0.55, 1.0),
            "chi_1": bilby.core.prior.Uniform(-0.05, 0.05),
            "chi_2": bilby.core.prior.Uniform(-0.05, 0.05),
            "lambda_1": bilby.core.prior.Uniform(0.0, 3000.0),
            "lambda_2": bilby.core.prior.Uniform(0.0, 3000.0),
            "luminosity_distance": bilby.core.prior.PowerLaw(alpha=2, minimum=20.0, maximum=250.0),
            "cos_theta_jn": bilby.core.prior.Uniform(-1.0, 1.0),
            "psi": bilby.core.prior.Uniform(0.0, np.pi),
            "geocent_time": bilby.core.prior.Uniform(trigger_time - 0.025, trigger_time + 0.025),
            "phase": bilby.core.prior.Uniform(0.0, 2.0 * np.pi),
        }
    )
    if not args.fixed_sky:
        priors["ra"] = bilby.core.prior.Uniform(0.0, 2.0 * np.pi)
        priors["dec"] = bilby.core.prior.Cosine(-0.5 * np.pi, 0.5 * np.pi)
    return gw, priors, truth, trigger_time, True


def main():
    parser = argparse.ArgumentParser(description="Factorized importance sampling PE with HyperWave")
    parser.add_argument("--mode", choices=["bns", "bbh"], default="bbh")
    parser.add_argument("--approximant", type=str, default=None)
    parser.add_argument("--like", choices=["hyperbolic", "gaussian"], default="hyperbolic")
    parser.add_argument("--pool", choices=["adaptive", "tempered"], default="adaptive")
    parser.add_argument("--glitch-snr", type=float, default=0.0)
    parser.add_argument("--fixed-sky", action="store_true")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--outdir", type=str, default="out_factorized_is")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    if args.mode == "bns":
        gw, priors, truth, trigger_time, include_tides = build_bns_setup(args, rng)
    else:
        gw, priors, truth, trigger_time, include_tides = build_bbh_setup(args, rng)

    freqs = gw.frequency_array()
    data = np.asarray([gw.detector_data_fd(i) for i in range(gw.Nifo)])
    psd = np.asarray([gw.detector_asd_masked(i)[1] ** 2 for i in range(gw.Nifo)])
    if args.glitch_snr > 0.0:
        data = _inject_fd_glitch(data, freqs, psd, gw.df, args.glitch_snr, rng)

    like = GWLikelihoods(
        data=data,
        f=freqs,
        ifos_list=gw.ifos_list,
        noise=psd,
        template=gw,
        ddims=True,
        nsegs=4,
        shape_per_detector=True,
    )
    noise_priors = per_detector_noise_priors(
        ifo_names=gw.ifos_list,
        nsegs=4,
        alpha_range=(1e-4, 30.0),
        delta_range=(1e-4, 3000.0),
        classic=True,
    )

    fis_kwargs = dict(
        include_tides=include_tides,
        pool_mode=args.pool,
        n_bins=256 if args.quick else 1024,
        atoms=128 if args.quick else 2048,
        pool_first=256 if args.quick else 4096,
        pool_size=128 if args.quick else 2048,
        pool_rounds=2 if args.quick else 6,
        rejuvenate_moves=6 if args.quick else 30,
        groups=2 if args.quick else 8,
        fine=8 if args.quick else 64,
        master=1024 if args.quick else 16384,
        cells_per_atom=64 if args.quick else 256,
        n_tc=61 if args.quick else 161,
        envelope=2 if args.quick else 4,
        device=args.device,
        seed=args.seed,
        weight_backend="compressed" if args.mode == "bns" else "gw_likelihood",
    )
    if args.fixed_sky:
        gmst = greenwich_mean_sidereal_time(trigger_time)
        fis_kwargs["fixed_sky"] = ((truth["ra"] - gmst) % (2.0 * np.pi), np.sin(truth["dec"]))

    t0 = time.perf_counter()
    runner = LVKinference(
        loglikelihood=like.hyperbolic_classic if args.like == "hyperbolic" else like.gaussian,
        sampler_name="factorized_is",
        priors=priors,
        noise_priors=noise_priors,
        common_params={
            "save_dir": args.outdir,
            "TAG": f"{args.mode}_{args.like}",
            "like": args.like,
        },
        sampler_kwargs=fis_kwargs,
    )
    runner.run()
    res = runner.get_result(injection=truth)
    wall = time.perf_counter() - t0

    fis_meta = res.metadata["factorized_is"]
    print(f"\n[{args.mode.upper()} factorized_is] finished in {wall:.1f}s")
    print(f"  ln Z ({args.like}): {res.log_evidence:.3f} +/- {res.log_evidence_err:.3f}")
    if fis_meta["log_bayes_factor_hyp_gauss"] is not None:
        print(
            f"  ln B (hyp / gauss): {fis_meta['log_bayes_factor_hyp_gauss']:+.3f} "
            f"+/- {fis_meta['log_bayes_factor_err']:.3f}"
        )
    for k, eff in fis_meta["efficiency"].items():
        print(f"  efficiency ({k:10s}): {100.0 * eff:5.1f}%  (ESS = {fis_meta['ess'][k]:.1f})")
    med = res.median()
    for name in ("chirp_mass", "mass_ratio", "luminosity_distance", "geocent_time"):
        if name in med and name in truth:
            print(f"  {name:20s}: med={med[name]:.6g}  truth={truth[name]:.6g}")
    out_npz = os.path.join(args.outdir, f"{args.mode}_{args.like}_result.npz")
    res.save(out_npz)
    print(f"  Saved Result -> {out_npz}")


if __name__ == "__main__":
    main()

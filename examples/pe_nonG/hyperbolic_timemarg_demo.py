"""Benchmark for HyperWave's two-stage IRLS-ZoomFFT hyperbolic time marginalization.

Demonstrates accuracy, glitch immunity, and speed of
``GWLikelihoods.hyperbolic_classic_timemarg`` (``method='hybrid'`` vs
``method='exact'``) across four regimes on LAL ``IMRPhenomXPHM`` H1+L1 data:

  1. Loud BBH (SNR ~ 26) with moderate hyperbolic parameters
  2. Loud BBH + massive H1 broadband glitch (SNR = 80 at -40 ms)
  3. Moderate BBH (SNR ~ 12) + chirp-mimicking H1 glitch (SNR = 40 at -40 ms)
  4. Pure noise (SNR = 0, flat background) verifying the CDF-stratified
     control-variate background estimator.

Usage:
    python examples/pe_nonG/hyperbolic_timemarg_demo.py
"""

from __future__ import annotations

import time

import numpy as np

from hyperwave.detectors.lvk import GW, DetectorNoise
from hyperwave.likelihoods import GWLikelihoods

PARAMS = [
    "chirp_mass", "mass_ratio", "luminosity_distance", "psi", "phase",
    "ra", "dec", "chi_1", "chi_2", "cos_theta_jn", "cos_tilt_1",
    "cos_tilt_2", "phi_12", "phi_jl",
]


def main():
    trig = 1268189526.951953
    duration, fs, fmin, fmax = 4.0, 4096.0, 20.0, 512.0
    dt_true = 0.013742
    bounds = (trig - 0.1, trig + 0.1)

    q = 29.0 / 36.0
    eta = 36.0 * 29.0 / (36.0 + 29.0) ** 2
    mc = (36.0 + 29.0) * eta**0.6
    theta_base = np.array([
        mc, q, 600.0, 1.23, 0.64, 1.375, 0.21, 0.0, 0.0,
        np.cos(0.4), 1.0, 1.0, 0.0, 0.0,
    ])

    ng = DetectorNoise(
        duration, fs, trig, ["H1", "L1"],
        minimum_frequency=fmin, maximum_frequency=fmax,
    )
    ng.generate_noise(real_noise=False, seed=42)
    tmpl = GW(
        ng, "IMRPhenomXPHM", reference_frequency=50.0,
        parameters=PARAMS, static_parameters={"geocent_time": trig},
    )
    f, a0 = tmpl.detector_asd_masked(0)
    a1 = tmpl.detector_asd_masked(1)[1]
    psd = np.array([a0**2, a1**2])
    noise_fd = np.array([tmpl.detector_data_fd(0), tmpl.detector_data_fd(1)])
    four_df = 4.0 * float(f[1] - f[0])

    cases = [
        ("1. Loud BBH (SNR~26, a=2.0, d=2.0)", 600.0, 2.0, 2.0, "none", False),
        ("2. Loud BBH + H1 glitch (SNR=80 at -40ms)", 600.0, 1.5, 0.8, "broadband", False),
        ("3. BBH (SNR~12) + chirp-mimic H1 glitch (SNR=40)", 1300.0, 1.2, 0.4, "chirp", False),
        ("4. Pure noise (SNR=0, faint template dL=3000)", 3000.0, 1.5, 0.5, "none", True),
    ]

    print("HyperWave Two-Stage IRLS-ZoomFFT Hyperbolic Time Marginalization Benchmark")
    print("Grid: 32,768 Hz over [t0-0.1, t0+0.1] s (M=6,554 nodes), k_peak=256, k_bg=64\n")

    for title, dL, alpha, delta, glitch, pure_noise in cases:
        th = theta_base.copy()
        th[2] = dL
        h_ref = tmpl.make_injections_to_ifo_batch(th[None, :])[0]
        if pure_noise:
            data = noise_fd.copy()
        else:
            data = noise_fd + h_ref * np.exp(-2j * np.pi * f[None, :] * dt_true)
        if glitch == "broadband":
            g_env = np.exp(-0.5 * ((f - 140.0) / 35.0) ** 2) * np.sqrt(psd[0])
            g_env *= 80.0 / np.sqrt(four_df * np.sum(np.abs(g_env) ** 2 / psd[0]))
            data[0] = data[0] + g_env * np.exp(-2j * np.pi * f * (-0.04))
        elif glitch == "chirp":
            norm_h1 = np.sqrt(four_df * np.sum(np.abs(h_ref[0]) ** 2 / psd[0]))
            data[0] = data[0] + h_ref[0] * (40.0 / norm_h1) * np.exp(-2j * np.pi * f * (-0.04))

        lik = GWLikelihoods(
            data=data, f=f, ifos_list=["H1", "L1"], noise=psd, template=tmpl,
            ddims=False, nsegs=4, gpu=False,
            time_bounds=bounds, time_marginalization=True, time_fs=32768.0,
            hyperbolic_time_method="hybrid",
            hyperbolic_time_k_peak=256, hyperbolic_time_k_bg=64,
        )
        row = np.concatenate([th, [alpha, delta, delta, delta, delta]])

        t0 = time.perf_counter()
        ll_hyb = float(lik.hyperbolic_classic_timemarg(row, method="hybrid"))
        t_hyb = (time.perf_counter() - t0) * 1e3

        t0 = time.perf_counter()
        ll_ex = float(lik.hyperbolic_classic_timemarg(row, method="exact"))
        t_ex = (time.perf_counter() - t0) * 1e3

        draws = lik.sample_geocent_time(row, kind="hyperbolic_classic", n_draws=1000, rng=42)
        t_rec_ms = (float(np.median(draws)) - trig) * 1e3
        t_std_ms = float(np.std(draws)) * 1e3

        print(f"{title}")
        print(f"  |hybrid - exact| = {abs(ll_hyb - ll_ex):.3e} nat  "
              f"(hybrid {t_hyb:.1f} ms vs exact {t_ex:.1f} ms -> {t_ex / t_hyb:.1f}x faster)")
        if not pure_noise:
            print(f"  Reconstructed dt = {t_rec_ms:+.3f} +/- {t_std_ms:.3f} ms  "
                  f"(true {dt_true * 1e3:+.3f} ms)")


if __name__ == "__main__":
    main()

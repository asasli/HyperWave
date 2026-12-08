"""Real-data GWOSC benchmark for HyperWave two-stage IRLS-ZoomFFT hyperbolic time marginalization.

Runs on the exact same two real public H1+L1 GWOSC detections as
``examples/real_event/zoomfft_timemarg_demo.py``:
  1. GW150914 (4 s, 4096 Hz, [20, 512] Hz, IMRPhenomXPHM)
  2. GW170608 (8 s, 4096 Hz, [20, 1024] Hz, IMRPhenomXPHM)

For each event:
  - Evaluates the real-data hyperbolic log-likelihood across one coarse
    Bilby-style cell (2/f_s = 0.488 ms), comparing coarse 2/f_s, native 1/f_s,
    and HyperWave's 32,768 Hz two-stage IRLS-ZoomFFT ('hybrid' vs 'exact').
  - Verifies both shared-shape and shape_per_detector=True parity.
  - Benchmarks hybrid vs brute-force exact wall-clock time on real data.
  - Tests glitch robustness on real data by injecting an SNR=50 chirp-mimicking
    H1 glitch at -40 ms and comparing Gaussian vs Hyperbolic t_c reconstruction.
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np

from hyperwave.detectors.lvk import GW, DetectorNoise
from hyperwave.likelihoods import GWLikelihoods, ZoomFFTTimeMarginalizer

EVENTS = {
    "GW150914": dict(
        trigger_time=1126259462.4,
        gwtc_tc=1126259462.423,
        duration=4.0,
        fs=4096.0,
        fmin=20.0,
        fmax=512.0,
        approximant="IMRPhenomXPHM",
        m1=38.6,
        m2=31.8,
        dL=430.0,
        psi=1.6,
        phase=1.2,
        ra=1.95,
        dec=-1.27,
        cos_theta_jn=-0.92,
        alpha=2.0,
        delta=1.5,
    ),
    "GW170608": dict(
        trigger_time=1180922494.5,
        gwtc_tc=1180922494.493,
        duration=8.0,
        fs=4096.0,
        fmin=20.0,
        fmax=1024.0,
        approximant="IMRPhenomXPHM",
        m1=11.6,
        m2=8.0,
        dL=340.0,
        psi=0.8,
        phase=2.1,
        ra=2.15,
        dec=0.52,
        cos_theta_jn=0.85,
        alpha=1.8,
        delta=1.2,
    ),
}

PARAMS = [
    "chirp_mass", "mass_ratio", "luminosity_distance", "psi", "phase",
    "ra", "dec", "a_1", "a_2", "cos_theta_jn", "cos_tilt_1",
    "cos_tilt_2", "phi_12", "phi_jl",
]


def _theta_from_cfg(cfg):
    m1, m2 = cfg["m1"], cfg["m2"]
    q = m2 / m1
    mc = (m1 * m2) ** 0.6 / (m1 + m2) ** 0.2
    return np.array([
        mc, q, cfg["dL"], cfg["psi"], cfg["phase"],
        cfg["ra"], cfg["dec"], 0.05, 0.05, cfg["cos_theta_jn"],
        0.5, 0.5, 0.0, 0.0,
    ], dtype=float)


def _align_phase_distance(lik, theta):
    sig = lik._signals_batch(theta)[0]
    four_df = 4.0 * lik.df
    g = four_df * np.sum((lik.data.conj() * sig) / lik.psd, axis=0)
    hh = float(four_df * np.sum((sig.conj() * sig).real / lik.psd))
    zm = lik._time_marg
    x = zm._to_uniform(g[None, :])
    X = np.fft.fft(x * zm._u, n=zm._fft_len, axis=-1)
    y_c = (np.fft.ifft(X * zm._H, axis=-1)[..., : zm.n_time] * zm._v)[0]
    i_max = int(np.argmax(np.abs(y_c)))
    z_max = y_c[i_max]
    th_opt = theta.copy()
    th_opt[2] = float(np.clip(theta[2] * (hh / max(np.abs(z_max), 1e-30)), 50.0, 2000.0))
    th_opt[4] = float((theta[4] - 0.5 * np.angle(z_max)) % (2.0 * np.pi))
    return th_opt, float(np.abs(z_max) / np.sqrt(max(hh, 1e-30)))


def benchmark_event(name, cfg, synthetic=False, cache_dir=None):
    mode_tag = "LAL synthetic (GW150914/GW170608-like)" if synthetic else "real GWOSC H1+L1"
    print(f"\n{'=' * 72}", flush=True)
    print(
        f"Hyperbolic Benchmark [{mode_tag}]: {name}  "
        f"(T={cfg['duration']}s, fs={cfg['fs']}Hz, [{cfg['fmin']}, {cfg['fmax']}] Hz)",
        flush=True,
    )
    print(f"{'=' * 72}", flush=True)

    trig = cfg["trigger_time"]
    dt_inj = 0.013742
    noise = DetectorNoise(
        cfg["duration"], cfg["fs"], trig, ["H1", "L1"],
        minimum_frequency=cfg["fmin"], maximum_frequency=cfg["fmax"],
    )
    cache_file = (
        os.path.join(cache_dir, f"gwosc_{name}_{int(cfg['duration'])}s_{int(cfg['fmax'])}hz.npz")
        if (cache_dir and not synthetic)
        else None
    )
    if synthetic:
        noise.generate_noise(real_noise=False, seed=42 if name == "GW150914" else 108)
    elif cache_file and os.path.exists(cache_file):
        print(f"  Loading cached GWOSC strain/PSD from {cache_file}", flush=True)
        noise.generate_noise(real_noise=False, seed=1)  # initialize container geometry only
    else:
        for attempt in range(1, 4):
            try:
                noise.generate_noise(real_noise=True)
                break
            except Exception as exc:
                if attempt == 3:
                    raise
                print(f"  GWOSC fetch attempt {attempt} failed ({exc}); retrying...", flush=True)
                time.sleep(3.0)

    template = GW(
        noise, approximant=cfg["approximant"], reference_frequency=20.0,
        parameters=PARAMS, static_parameters={"geocent_time": trig},
    )
    if cache_file and os.path.exists(cache_file):
        cached = np.load(cache_file)
        f = cached["f"]
        psd = cached["psd"]
        data = cached["data"]
    else:
        f, asd0 = template.detector_asd_masked(0)
        psd = np.array([asd0**2, template.detector_asd_masked(1)[1] ** 2])
        data = np.array([template.detector_data_fd(0), template.detector_data_fd(1)])
        if cache_file:
            os.makedirs(cache_dir, exist_ok=True)
            np.savez(cache_file, f=f, psd=psd, data=data)
            print(f"  Cached GWOSC strain/PSD to {cache_file}", flush=True)
    bounds = (trig - 0.1, trig + 0.1)

    theta0 = _theta_from_cfg(cfg)
    if synthetic:
        # Scale distance to match realistic O1/O2 H1+L1 network SNR (~24 / ~15)
        sig0 = template.make_injections_to_ifo_batch(theta0[None, :])[0]
        four_df_s = 4.0 * float(f[1] - f[0])
        opt_snr0 = float(np.sqrt(four_df_s * np.sum(np.abs(sig0) ** 2 / psd)))
        target_snr = 24.0 if name == "GW150914" else 15.0
        theta0[2] = theta0[2] * (opt_snr0 / target_snr)
        sig_inj = template.make_injections_to_ifo_batch(theta0[None, :])[0]
        data = data + sig_inj * np.exp(-2j * np.pi * f[None, :] * dt_inj)

    lik_32k = GWLikelihoods(
        data=data, f=f, ifos_list=["H1", "L1"], noise=psd, template=template,
        ddims=False, nsegs=4, gpu=False,
        time_bounds=bounds, time_marginalization=True, time_fs=32768.0,
        hyperbolic_time_method="hybrid",
        hyperbolic_time_k_peak=256, hyperbolic_time_k_bg=64,
    )
    if synthetic:
        theta = theta0.copy()
        sig_s = lik_32k._signals_batch(theta)[0]
        mf_snr = float(np.sqrt(4.0 * lik_32k.df * np.sum(np.abs(sig_s) ** 2 / psd)))
    else:
        theta, mf_snr = _align_phase_distance(lik_32k, theta0)
    alpha, delta = cfg["alpha"], cfg["delta"]
    row = np.concatenate([theta, [alpha, delta, delta, delta, delta]])

    # 1. Clean real-data hybrid vs exact parity & timing (shared shape)
    t0 = time.perf_counter()
    ll_hyb = float(lik_32k.hyperbolic_classic_timemarg(row, method="hybrid"))
    t_hyb = (time.perf_counter() - t0) * 1e3

    t0 = time.perf_counter()
    ll_ex = float(lik_32k.hyperbolic_classic_timemarg(row, method="exact"))
    t_ex = (time.perf_counter() - t0) * 1e3
    err_hyb_ex = abs(ll_hyb - ll_ex)

    # 2. Per-detector shape_per_detector=True parity
    lik_pd = GWLikelihoods(
        data=data, f=f, ifos_list=["H1", "L1"], noise=psd, template=template,
        ddims=True, nsegs=4, shape_per_detector=True, gpu=False,
        time_bounds=bounds, time_marginalization=True, time_fs=32768.0,
        hyperbolic_time_k_peak=256, hyperbolic_time_k_bg=64,
    )
    row_pd = np.concatenate([
        theta,
        np.full(8, alpha),
        np.array([delta, delta * 1.1, delta, delta * 1.1, delta, delta * 0.9, delta, delta * 0.9]),
    ])
    err_pd = abs(
        float(lik_pd.hyperbolic_classic_timemarg(row_pd, method="hybrid"))
        - float(lik_pd.hyperbolic_classic_timemarg(row_pd, method="exact"))
    )

    # 3. Sub-cell phase sweep across one coarse 2/fs = 0.488 ms cell
    # Precompute a_k, b_k, alpha_f, delta2_f, const once for fast sweep!
    a_k, b_k, alpha_f, delta2_f, const = lik_32k._hyperbolic_timemarg_inputs(
        row[None, :], classic=True
    )
    dt_coarse = 2.0 / cfg["fs"]
    n_shifts = 41
    shifts = np.linspace(0.0, dt_coarse, n_shifts, endpoint=False)
    err_coarse = np.empty(n_shifts)
    err_native = np.empty(n_shifts)
    err_hybrid = np.empty(n_shifts)

    for i, s in enumerate(shifts):
        b_s = (bounds[0] + s, bounds[1] + s)
        # Ultra-dense 131,072 Hz hybrid reference (exact peak at 7.6 us spacing)
        zm_r = ZoomFFTTimeMarginalizer(f, b_s, trig, lik_32k._backend, time_fs=131072.0)
        val_r = float(zm_r.hyperbolic_log_marginal(
            a_k, b_k, alpha_f, delta2_f, const, method="hybrid", k_peak=512, k_bg=64
        )[0])

        zm_32 = ZoomFFTTimeMarginalizer(f, b_s, trig, lik_32k._backend, time_fs=32768.0)
        val_32 = float(zm_32.hyperbolic_log_marginal(
            a_k, b_k, alpha_f, delta2_f, const, method="hybrid", k_peak=256, k_bg=64
        )[0])

        zm_nat = ZoomFFTTimeMarginalizer(f, b_s, trig, lik_32k._backend, time_fs=cfg["fs"])
        val_nat = float(zm_nat.hyperbolic_log_marginal(
            a_k, b_k, alpha_f, delta2_f, const, method="exact"
        )[0])

        zm_c = ZoomFFTTimeMarginalizer(f, b_s, trig, lik_32k._backend, time_fs=cfg["fs"] / 2.0)
        val_c = float(zm_c.hyperbolic_log_marginal(
            a_k, b_k, alpha_f, delta2_f, const, method="exact"
        )[0])

        err_hybrid[i] = val_32 - val_r
        err_native[i] = val_nat - val_r
        err_coarse[i] = val_c - val_r

    # 4. Clean real-data reconstructed t_c: Gaussian vs Hyperbolic
    t_gauss = lik_32k.sample_geocent_time(theta, kind="gaussian", n_draws=3000, rng=42)
    t_hyp = lik_32k.sample_geocent_time(row, kind="hyperbolic_classic", n_draws=3000, rng=42)
    t_med_g = float(np.median(t_gauss))
    t_std_g_ms = float(np.std(t_gauss) * 1e3)
    t_med_h = float(np.median(t_hyp))
    t_std_h_ms = float(np.std(t_hyp) * 1e3)

    # 5. Realistic narrowband H1 blip glitch stress test at -40 ms:
    # A narrowband blip in H1 (centered at 150 Hz, sigma_f=10 Hz) overwhelms the
    # quadratic Gaussian cross-term, whereas per-detector heavy-tailed hyperbolic
    # (shape_per_detector=True) downweights the glitchy H1 band and stays locked on t_c.
    sig = lik_32k._signals_batch(theta)[0]
    four_df = 4.0 * lik_32k.df
    blip_snr = 100.0 if name == "GW150914" else 50.0
    blip_band = np.exp(-0.5 * ((f - 150.0) / 10.0) ** 2)
    blip_h1 = sig[0] * blip_band
    norm_blip = np.sqrt(four_df * np.sum(np.abs(blip_h1) ** 2 / psd[0]))
    data_glitch = data.copy()
    dt_glitch = (t_med_h - trig) - 0.040
    data_glitch[0] = data_glitch[0] + blip_h1 * (blip_snr / norm_blip) * np.exp(
        -2j * np.pi * f * dt_glitch
    )
    lik_gl = GWLikelihoods(
        data=data_glitch, f=f, ifos_list=["H1", "L1"], noise=psd, template=template,
        ddims=True, nsegs=4, shape_per_detector=True, gpu=False,
        time_bounds=bounds, time_marginalization=True, time_fs=32768.0,
        hyperbolic_time_k_peak=256, hyperbolic_time_k_bg=64,
    )
    # Per-detector heavy tail on glitchy H1 (alpha_H1=0.6, delta_H1=0.2) vs clean L1 (2.0, 1.5)
    row_gl = np.concatenate([
        theta,
        np.tile([0.6, 2.0], 4),
        np.tile([0.2, 1.5], 4),
    ])
    err_gl = abs(
        float(lik_gl.hyperbolic_classic_timemarg(row_gl, method="hybrid"))
        - float(lik_gl.hyperbolic_classic_timemarg(row_gl, method="exact"))
    )
    t_gl_g = lik_gl.sample_geocent_time(theta, kind="gaussian", n_draws=2000, rng=42)
    t_gl_h = lik_gl.sample_geocent_time(row_gl, kind="hyperbolic_classic", n_draws=2000, rng=42)

    print(f"  Aligned MF SNR               : {mf_snr:.2f}", flush=True)
    print(
        f"  Clean |hybrid - exact| (32k) : {err_hyb_ex:.3e} nat  "
        f"(hybrid {t_hyb:.1f} ms vs exact {t_ex:.1f} ms -> {t_ex / t_hyb:.1f}x faster)",
        flush=True,
    )
    print(f"  shape_per_detector |hyb-ex|  : {err_pd:.3e} nat", flush=True)
    print(f"  Phase-sweep max |bias| across [0, 0.488 ms] (hyperbolic):")
    print(f"    Coarse 2/f_s (0.488 ms)    : {np.max(np.abs(err_coarse)):.4f} nat  "
          f"(p2p {np.ptp(err_coarse):.4f} nat)", flush=True)
    print(f"    Native 1/f_s (0.244 ms)    : {np.max(np.abs(err_native)):.4f} nat  "
          f"(p2p {np.ptp(err_native):.4f} nat)", flush=True)
    print(f"    HyperWave Hybrid (32.8kHz) : {np.max(np.abs(err_hybrid)):.3e} nat  "
          f"(p2p {np.ptp(err_hybrid):.3e} nat)", flush=True)
    print(f"  Clean t_c (Gaussian)         : {t_med_g:.6f} +/- {t_std_g_ms:.3f} ms", flush=True)
    print(f"  Clean t_c (Hyperbolic)       : {t_med_h:.6f} +/- {t_std_h_ms:.3f} ms", flush=True)
    print(f"  +SNR={blip_snr:.0f} H1 blip at -40 ms : |hyb-ex| = {err_gl:.3e} nat | "
          f"Gauss shift = {(np.median(t_gl_g) - t_med_h)*1e3:+.2f} ms | "
          f"Hyp shift = {(np.median(t_gl_h) - t_med_h)*1e3:+.3f} ms", flush=True)

    return dict(
        name=name,
        synthetic=synthetic,
        blip_snr=blip_snr,
        mf_snr=mf_snr,
        shifts_ms=shifts * 1e3,
        err_coarse=err_coarse,
        err_native=err_native,
        err_hybrid=err_hybrid,
        err_hyb_ex=err_hyb_ex,
        err_pd=err_pd,
        err_gl=err_gl,
        t_hyb_ms=t_hyb,
        t_ex_ms=t_ex,
        t_med_g=t_med_g,
        t_std_g_ms=t_std_g_ms,
        t_med_h=t_med_h,
        t_std_h_ms=t_std_h_ms,
        t_gauss_rel_ms=(t_gauss - t_med_h) * 1e3,
        t_hyp_rel_ms=(t_hyp - t_med_h) * 1e3,
        t_gl_g_rel_ms=(t_gl_g - t_med_h) * 1e3,
        t_gl_h_rel_ms=(t_gl_h - t_med_h) * 1e3,
    )


def make_plot(results, outpath):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.8), dpi=180)
    for row, res in enumerate(results):
        # Left: sub-cell bias sweep for real hyperbolic likelihood
        ax = axes[row, 0]
        ax.axhline(0.0, color="0.4", ls="--", lw=0.8)
        mc = np.max(np.abs(res["err_coarse"]))
        mn = np.max(np.abs(res["err_native"]))
        mh = np.max(np.abs(res["err_hybrid"]))
        ax.plot(
            res["shifts_ms"], res["err_coarse"], color="#c0392b", lw=2.0,
            label=f"Coarse 2/fs (0.488 ms): max |err| = {mc:.3f} nat",
        )
        ax.plot(
            res["shifts_ms"], res["err_native"], color="#e67e22", lw=1.6, ls="-.",
            label=f"Native 1/fs (0.244 ms): max |err| = {mn:.4f} nat",
        )
        ax.plot(
            res["shifts_ms"], res["err_hybrid"], color="#1b7837", lw=2.2,
            label=f"Two-stage IRLS-ZoomFFT (32.8 kHz): max |err| = {mh:.1e} nat",
        )
        src_lbl = "LAL H1+L1 injection" if res.get("synthetic") else "real GWOSC H1+L1"
        ev_lbl = f"{res['name']}-like" if res.get("synthetic") else res["name"]
        ax.set_title(
            f"{ev_lbl} Hyperbolic ({src_lbl}, SNR={res['mf_snr']:.1f}): "
            "Sub-cell timing bias",
            fontsize=9.8, fontweight="bold",
        )
        ax.set_xlabel("Prior-grid sub-cell shift (ms)")
        ax.set_ylabel(r"$\ln\mathcal{L}_{\mathrm{Hyp,marg}} - \ln\mathcal{L}_{\mathrm{ref}}$ (nat)")
        ax.legend(fontsize=8.0, loc="best", framealpha=0.92)
        ax.grid(alpha=0.25)

        # Right: clean real-data Gaussian vs Hyperbolic t_c + glitch-injected H1 test
        ax2 = axes[row, 1]
        ax2.hist(
            res["t_gauss_rel_ms"], bins=40, range=(-0.8, 0.8), density=True,
            color="#3b82f6", alpha=0.35, edgecolor="#1d4ed8", lw=0.7,
            label=f"Clean Gaussian (sigma={res['t_std_g_ms']:.3f} ms)",
        )
        ax2.hist(
            res["t_hyp_rel_ms"], bins=40, range=(-0.8, 0.8), density=True,
            color="#1b7837", alpha=0.45, edgecolor="#0f5132", lw=0.7,
            label=f"Clean Hyperbolic (sigma={res['t_std_h_ms']:.3f} ms)",
        )
        # Overlay glitch-injected Hyperbolic recovery
        gl_h_shift = float(np.median(res["t_gl_h_rel_ms"]))
        gl_g_shift = float(np.median(res["t_gl_g_rel_ms"]))
        bsnr = int(round(res.get("blip_snr", 60.0)))
        in_win = res["t_gl_h_rel_ms"][np.abs(res["t_gl_h_rel_ms"]) <= 0.8]
        if in_win.size > 10:
            ax2.hist(
                in_win, bins=40, range=(-0.8, 0.8), density=True,
                histtype="step", color="#d97706", lw=1.8, ls="--",
                label=f"+SNR={bsnr} H1 blip: Hyp shift = {gl_h_shift:+.3f} ms",
            )
        g_txt = (
            f"+SNR={bsnr} H1 blip: Gauss hijacked to {gl_g_shift:+.1f} ms!"
            if abs(gl_g_shift) >= 1.0
            else f"+SNR={bsnr} H1 blip: Gauss shift = {gl_g_shift:+.3f} ms"
        )
        ax2.plot([], [], color="#dc2626", lw=0, marker="x", markersize=6, label=g_txt)
        ax2.axvline(0.0, color="0.2", ls=":", lw=1.0)
        ax2.set_xlim(-0.8, 0.8)
        ax2.set_ylim(0.0, ax2.get_ylim()[1] * 1.42)
        ax2.set_title(
            f"{res['name']}: Hyperbolic $t_c$ & glitch immunity "
            f"(hybrid {res['t_hyb_ms']:.0f} vs exact {res['t_ex_ms']:.0f} ms)",
            fontsize=9.6, fontweight="bold",
        )
        ax2.set_xlabel(r"$t_c - \mathrm{median}(t_{c,\mathrm{Hyp}})$ (ms)")
        ax2.set_ylabel("Posterior density (1/ms)")
        ax2.legend(fontsize=7.6, loc="upper left", framealpha=0.92)
        ax2.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(outpath, bbox_inches="tight")
    print(f"\nSaved hyperbolic real-data figure to {outpath}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plot", default=None, help="Optional path to save diagnostic PNG.")
    p.add_argument(
        "--cache-dir", default="/tmp/hyperwave_gwosc_cache",
        help="Directory to cache downloaded GWOSC strain/PSD .npz files.",
    )
    p.add_argument(
        "--synthetic", action="store_true",
        help="Use LAL design-sensitivity H1+L1 injections matching GW150914/GW170608 "
             "parameters instead of fetching GWOSC open data.",
    )
    args = p.parse_args()
    results = [
        benchmark_event(name, cfg, synthetic=args.synthetic, cache_dir=args.cache_dir)
        for name, cfg in EVENTS.items()
    ]
    if args.plot:
        make_plot(results, args.plot)


if __name__ == "__main__":
    main()

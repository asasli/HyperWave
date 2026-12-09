"""Real-data GWOSC benchmark for HyperWave ZoomFFT time marginalization.

Downloads real public H1+L1 strain from GWOSC for two landmark BBH detections
with contrasting bandwidths:

  1. GW150914 (heavy BBH, M_tot ~ 65 Msun, f in [20, 512] Hz, SNR ~ 24)
  2. GW170608 (light BBH, M_tot ~ 19 Msun, f in [20, 1024] Hz, SNR ~ 15)

For each event, the script:
  - Evaluates the time-marginalized Gaussian log-likelihood as the prior
    window shifts across one coarse native FFT cell (2 / 4096 s = 0.488 ms),
    comparing a coarse Bilby-style 2/f_s FFT grid against HyperWave's
    32,768 Hz Bluestein ZoomFFT and an ultra-dense 262,144 Hz reference.
  - Verifies exact Whittle per-segment time marginalization parity.
  - Reconstructs the real-data geocent_time posterior via
    ``GWLikelihoods.sample_geocent_time`` and checks against GWTC-1.
  - Benchmarks batched (N=100 walkers) ZoomFFT overhead vs LAL waveform cost.

Usage:
    python examples/real_event/zoomfft_timemarg_demo.py [--plot out.png]
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from hyperwave.detectors.lvk import GW, DetectorNoise
from hyperwave.likelihoods import GWLikelihoods, ZoomFFTTimeMarginalizer

# Published GWTC-1 MAP-like reference parameters (for real-data likelihood audit).
EVENTS = {
    "GW150914": dict(
        trigger_time=1126259462.4,
        gwtc_tc=1126259462.423,
        duration=4.0,
        fs=4096.0,
        fmin=20.0,
        fmax=512.0,
        approximant="IMRPhenomXPHM",
        # (m1, m2, dL [Mpc], psi, phase, ra, dec, a1, a2, cos_theta_jn, ...)
        m1=38.6,
        m2=31.8,
        dL=430.0,
        psi=1.6,
        phase=1.2,
        ra=1.95,
        dec=-1.27,
        cos_theta_jn=-0.92,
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


def _optimize_phase_and_distance(lik, theta):
    """Analytically align (phase, distance) at the peak time so SNR matches real data."""
    sig = lik._signals_batch(theta)[0]  # (n_ifo, n_freq)
    four_df = 4.0 * lik.df
    g = four_df * np.sum((lik.data.conj() * sig) / lik.psd, axis=0)
    hh = float(four_df * np.sum((sig.conj() * sig).real / lik.psd))
    # Complex matched-filter timeseries over [t_min, t_max] to get peak phase & SNR.
    zm = lik._time_marg
    x = zm._to_uniform(g[None, :])
    X = np.fft.fft(x * zm._u, n=zm._fft_len, axis=-1)
    y_complex = (np.fft.ifft(X * zm._H, axis=-1)[..., : zm.n_time] * zm._v)[0]
    i_max = int(np.argmax(np.abs(y_complex)))
    z_max = y_complex[i_max]
    # Rotate template phase by -arg(z_max)/2 (dominant l=m=2 scaling) and match amplitude.
    opt_snr = np.abs(z_max) / np.sqrt(max(hh, 1e-30))
    d_scale = hh / max(np.abs(z_max), 1e-30)
    th_opt = theta.copy()
    th_opt[2] = float(np.clip(theta[2] * d_scale, 50.0, 2000.0))
    th_opt[4] = float((theta[4] - 0.5 * np.angle(z_max)) % (2.0 * np.pi))
    return th_opt, float(opt_snr), float(zm.t_grid[i_max])


def benchmark_event(name, cfg):
    print(f"\n{'=' * 72}")
    print(f"Real GWOSC event: {name}  (duration={cfg['duration']}s, fs={cfg['fs']}Hz, "
          f"band=[{cfg['fmin']}, {cfg['fmax']}] Hz)")
    print(f"{'=' * 72}")

    trig = cfg["trigger_time"]
    noise = DetectorNoise(
        cfg["duration"], cfg["fs"], trig, ["H1", "L1"],
        minimum_frequency=cfg["fmin"], maximum_frequency=cfg["fmax"],
    )
    noise.generate_noise(real_noise=True)

    template = GW(
        noise, approximant=cfg["approximant"], reference_frequency=20.0,
        parameters=PARAMS, static_parameters={"geocent_time": trig},
    )
    f, asd0 = template.detector_asd_masked(0)
    psd = np.array([asd0**2, template.detector_asd_masked(1)[1] ** 2])
    data = np.array([template.detector_data_fd(0), template.detector_data_fd(1)])

    bounds = (trig - 0.1, trig + 0.1)
    lik_32k = GWLikelihoods(
        data=data, f=f, ifos_list=["H1", "L1"], noise=psd, template=template,
        ddims=False, nsegs=4, gpu=False,
        time_bounds=bounds, time_marginalization=True, time_fs=32768.0,
    )
    lik_ref = GWLikelihoods(
        data=data, f=f, ifos_list=["H1", "L1"], noise=psd, template=template,
        ddims=False, nsegs=4, gpu=False,
        time_bounds=bounds, time_marginalization=True, time_fs=262144.0,
    )

    theta0 = _theta_from_cfg(cfg)
    theta, mf_snr, t_peak = _optimize_phase_and_distance(lik_32k, theta0)
    # Re-evaluate at aligned point for exact peak SNR and time timeseries.
    sig = lik_32k._signals_batch(theta)  # (1, n_ifo, n_freq)
    four_df = 4.0 * lik_32k.df
    g = four_df * np.sum((lik_32k.data.conj()[None] * sig) / lik_32k.psd[None], axis=1)
    hh = float(four_df * np.sum((sig.conj() * sig).real / lik_32k.psd[None]))
    const = float(np.sum(lik_32k.yy_noise) - 0.5 * hh)

    ts_32k = lik_32k._time_marg.inner_product_timeseries(g)[0]
    t_grid_32k = lik_32k._time_marg.t_grid
    ll_32k_val = float(lik_32k.gaussian(theta))
    ll_ref_val = float(lik_ref.gaussian(theta))
    log_bf_peak = const + float(np.max(ts_32k)) - float(np.sum(lik_32k.yy_noise))
    peak_snr = np.sqrt(max(2.0 * log_bf_peak, 0.0))

    # Sweep prior-grid phase offset across one coarse Bilby-style step (2 / f_s = 0.488 ms).
    dt_coarse = 2.0 / cfg["fs"]
    dt_native = 1.0 / cfg["fs"]
    n_shifts = 41
    shifts = np.linspace(0.0, dt_coarse, n_shifts, endpoint=False)
    err_coarse = np.empty(n_shifts)
    err_native = np.empty(n_shifts)
    err_zoom32k = np.empty(n_shifts)

    # Exact reference over each shifted window (262,144 Hz).
    for i, s in enumerate(shifts):
        b_s = (bounds[0] + s, bounds[1] + s)
        zm_r = ZoomFFTTimeMarginalizer(f, b_s, trig, lik_32k._backend, time_fs=262144.0)
        val_r = float(zm_r.log_marginal_factor(g)[0])

        zm_32 = ZoomFFTTimeMarginalizer(f, b_s, trig, lik_32k._backend, time_fs=32768.0)
        val_32 = float(zm_32.log_marginal_factor(g)[0])

        # Native 1/f_s = 0.244 ms FFT grid (4096 Hz)
        zm_nat = ZoomFFTTimeMarginalizer(f, b_s, trig, lik_32k._backend, time_fs=cfg["fs"])
        val_nat = float(zm_nat.log_marginal_factor(g)[0])

        # Bilby-style 2/f_s = 0.488 ms grid (2048 Hz)
        zm_bilby = ZoomFFTTimeMarginalizer(f, b_s, trig, lik_32k._backend, time_fs=cfg["fs"] / 2.0)
        val_bilby = float(zm_bilby.log_marginal_factor(g)[0])

        err_zoom32k[i] = val_32 - val_r
        err_native[i] = val_nat - val_r
        err_coarse[i] = val_bilby - val_r

    # Posterior geocent_time reconstruction via sample_geocent_time
    t_draws = lik_32k.sample_geocent_time(theta, n_draws=4000, rng=42)
    t_med = float(np.median(t_draws))
    t_std_ms = float(np.std(t_draws) * 1e3)

    # Batched throughput benchmark (N=100 walkers): LAL waveform vs ZoomFFT overhead
    rng = np.random.default_rng(7)
    batch = np.tile(theta, (100, 1))
    batch[:, 0] *= 1.0 + rng.normal(0.0, 0.01, size=100)
    batch[:, 4] = rng.uniform(0.0, 2.0 * np.pi, size=100)

    t0 = time.perf_counter()
    sig_b = lik_32k._signals_batch(batch)
    t_wf = (time.perf_counter() - t0) * 1e3

    g_b = four_df * np.sum((lik_32k.data.conj()[None] * sig_b) / lik_32k.psd[None], axis=1)
    t0 = time.perf_counter()
    _ = lik_32k._time_marg.log_marginal_factor(g_b)
    t_czt = (time.perf_counter() - t0) * 1e3

    # Whittle parity at zero log-levels
    th_w0 = np.concatenate([theta, np.zeros(4)])
    whittle_diff = abs(float(lik_32k.whittle_level(th_w0)) - ll_32k_val)

    print(f"  Aligned matched-filter SNR : {peak_snr:.2f}  (complex-peak SNR {mf_snr:.2f})")
    print(f"  Reconstructed geocent_time : {t_med:.6f} +/- {t_std_ms:.3f} ms  "
          f"(GWTC-1 ref: {cfg['gwtc_tc']:.3f})")
    print(f"  logL_marg (32,768 Hz)      : {ll_32k_val:.6f}  "
          f"(|err vs 262kHz ref| = {abs(ll_32k_val - ll_ref_val):.2e} nat)")
    print(f"  Phase-sweep max |bias| across [0, 2/f_s = {dt_coarse*1e3:.3f} ms]:")
    print(f"    Bilby-like 2/f_s (0.488 ms) : {np.max(np.abs(err_coarse)):.4f} nat  "
          f"(peak-to-peak {np.ptp(err_coarse):.4f} nat)")
    print(f"    Native 1/f_s     (0.244 ms) : {np.max(np.abs(err_native)):.4f} nat  "
          f"(peak-to-peak {np.ptp(err_native):.4f} nat)")
    print(f"    HyperWave ZoomFFT (32.8kHz) : {np.max(np.abs(err_zoom32k)):.2e} nat  "
          f"(peak-to-peak {np.ptp(err_zoom32k):.2e} nat)")
    print(f"  Whittle(level=1) parity    : {whittle_diff:.2e} nat")
    print(f"  Batch (N=100 walkers) cost : LAL waveforms = {t_wf:.1f} ms | "
          f"ZoomFFT = {t_czt:.1f} ms ({100.0 * t_czt / (t_wf + t_czt):.1f}% of total)")

    return dict(
        name=name,
        shifts_ms=shifts * 1e3,
        err_coarse=err_coarse,
        err_native=err_native,
        err_zoom32k=err_zoom32k,
        t_grid_ms=(t_grid_32k - t_med) * 1e3,
        ts_rel=ts_32k - np.max(ts_32k),
        t_draws_ms=(t_draws - t_med) * 1e3,
        t_med=t_med,
        gwtc_tc=cfg["gwtc_tc"],
        t_std_ms=t_std_ms,
        peak_snr=peak_snr,
        t_wf_ms=t_wf,
        t_czt_ms=t_czt,
    )


def make_plot(results, outpath):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6), dpi=180)
    for row, res in enumerate(results):
        # Left panel: phase-sweep bias across one coarse 0.488 ms cell
        ax = axes[row, 0]
        ax.axhline(0.0, color="0.4", ls="--", lw=0.8)
        max_c = np.max(np.abs(res["err_coarse"]))
        max_n = np.max(np.abs(res["err_native"]))
        max_z = np.max(np.abs(res["err_zoom32k"]))
        ax.plot(
            res["shifts_ms"], res["err_coarse"],
            color="#c0392b", lw=2.0,
            label=f"Coarse 2/fs (0.488 ms): max |err| = {max_c:.3f} nat",
        )
        ax.plot(
            res["shifts_ms"], res["err_native"],
            color="#e67e22", lw=1.6, ls="-.",
            label=f"Native 1/fs (0.244 ms): max |err| = {max_n:.4f} nat",
        )
        ax.plot(
            res["shifts_ms"], res["err_zoom32k"],
            color="#1f77b4", lw=2.2,
            label=f"HyperWave ZoomFFT (32.8 kHz): max |err| = {max_z:.1e} nat",
        )
        ax.set_title(
            f"{res['name']} (real GWOSC H1+L1, SNR={res['peak_snr']:.1f}): "
            "Sub-cell timing bias",
            fontsize=10.5, fontweight="bold",
        )
        ax.set_xlabel("Prior-grid sub-cell shift (ms)")
        ax.set_ylabel(r"$\ln\mathcal{L}_{\mathrm{marg}} - \ln\mathcal{L}_{\mathrm{ref}}$ (nat)")
        ax.legend(fontsize=8.2, loc="best", framealpha=0.92)
        ax.grid(alpha=0.25)

        # Right panel: reconstructed coalescence-time posterior & exact ZoomFFT peak
        ax2 = axes[row, 1]
        mask = np.abs(res["t_grid_ms"]) <= 1.5
        p_curve = np.exp(res["ts_rel"][mask])
        p_curve /= np.trapezoid(p_curve, res["t_grid_ms"][mask])
        ax2.hist(
            res["t_draws_ms"], bins=45, density=True, color="#4c8cbf", alpha=0.45,
            edgecolor="#1f5a8c", lw=0.6, label="sample_geocent_time() (4,000 draws)",
        )
        ax2.plot(
            res["t_grid_ms"][mask], p_curve, color="#0d3b66", lw=1.8,
            label="Exact 32.8 kHz ZoomFFT density",
        )
        ax2.axvline(
            0.0, color="#0d3b66", ls=":", lw=1.1,
            label=f"Median: {res['t_med']:.5f} s (sigma={res['t_std_ms']:.3f} ms)",
        )
        # Mark coarse Bilby-style 0.488 ms grid spacing for visual scale
        for k in range(-3, 4):
            ax2.axvline(k * 0.48828125, color="#c0392b", alpha=0.22, lw=0.8, ls="--")
        ax2.plot([], [], color="#c0392b", alpha=0.5, lw=1.0, ls="--",
                 label="Coarse 0.488 ms grid spacing (2/fs)")
        ax2.set_xlim(-1.5, 1.5)
        ax2.set_title(
            f"{res['name']}: Reconstructed $t_c$ posterior "
            f"(LAL {res['t_wf_ms']:.0f} ms vs ZoomFFT {res['t_czt_ms']:.1f} ms / 100 walkers)",
            fontsize=9.8, fontweight="bold",
        )
        ax2.set_xlabel(r"$t_c - \mathrm{median}(t_c)$ (ms)")
        ax2.set_ylabel("Posterior density (1/ms)")
        ax2.legend(fontsize=7.8, loc="upper right", framealpha=0.92)
        ax2.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(outpath, bbox_inches="tight")
    print(f"\nSaved benchmark figure to {outpath}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plot", default=None, help="Optional path to save diagnostic PNG figure.")
    args = p.parse_args()

    results = [benchmark_event(name, cfg) for name, cfg in EVENTS.items()]
    if args.plot:
        make_plot(results, args.plot)


if __name__ == "__main__":
    main()

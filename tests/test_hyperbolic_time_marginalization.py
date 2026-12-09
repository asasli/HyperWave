"""Unit tests for two-stage IRLS-ZoomFFT hyperbolic time marginalization."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.special import logsumexp

from conftest import requires_lal
from hyperwave.likelihoods import GWLikelihoods


class _AnalyticTemplate:
    """Lightweight synthetic batched template with exact phase-shift timing."""

    def __init__(self, f, ifos, t_ref, parameters=("amp", "phi0"), static_parameters=None):
        self._f = np.asarray(f, dtype=float)
        self.ifos = list(ifos)
        self.trigger_time = float(t_ref)
        self.parameters = list(parameters)
        self.static_parameters = dict(static_parameters or {"geocent_time": t_ref})

    def make_injections_to_ifo_batch(self, thetas):
        thetas = np.atleast_2d(np.asarray(thetas, dtype=float))
        n = thetas.shape[0]
        f = self._f
        env = (f / 100.0) ** (-7.0 / 6.0)
        phi_base = 2.0 * np.pi * (0.04 * (f / 100.0) ** (-5.0 / 3.0))
        out = np.empty((n, len(self.ifos), f.size), dtype=np.complex128)
        for j in range(len(self.ifos)):
            amp = thetas[:, 0] * (1.0 + 0.15 * j)
            phi0 = thetas[:, 1] + 0.3 * j
            if "geocent_time" in self.parameters:
                idx_t = self.parameters.index("geocent_time")
                dt = thetas[:, idx_t] - self.trigger_time
            else:
                dt = np.zeros(n)
            phase = phi_base[None, :] + phi0[:, None] - 2.0 * np.pi * f[None, :] * dt[:, None]
            out[:, j, :] = amp[:, None] * env[None, :] * np.exp(1j * phase)
        return out

    def make_injections_to_ifo(self, theta):
        batch = self.make_injections_to_ifo_batch(np.atleast_2d(theta))[0]
        return {ch: batch[j] for j, ch in enumerate(self.ifos)}


def _make_problem(dt_true=0.013742, add_glitch=False, pure_noise=False, seed=42):
    rng = np.random.default_rng(seed)
    df = 0.25
    f = np.arange(20.0, 256.0 + 0.5 * df, df)
    ifos = ["H1", "L1"]
    t_ref = 0.0
    bounds = (t_ref - 0.08, t_ref + 0.08)
    psd = np.vstack([np.full_like(f, 1.0), np.full_like(f, 1.3)])

    # Stationary Gaussian noise with exact frequency-domain variance PSD / (4 df)
    sigma = np.sqrt(psd / (4.0 * df))
    noise = (rng.normal(scale=sigma) + 1j * rng.normal(scale=sigma)) / np.sqrt(2.0)

    tmpl_inj = _AnalyticTemplate(
        f, ifos, t_ref, parameters=("amp", "phi0", "geocent_time"), static_parameters={}
    )
    if pure_noise:
        data = noise
    else:
        sig = tmpl_inj.make_injections_to_ifo_batch(np.array([1.2, 0.7, t_ref + dt_true]))[0]
        data = noise + sig
        if add_glitch:
            # Loud broadband H1 glitch at dt = -0.035 s
            g_env = np.exp(-0.5 * ((f - 110.0) / 25.0) ** 2)
            g_env *= 50.0 / np.sqrt(4.0 * df * np.sum(np.abs(g_env) ** 2 / psd[0]))
            data[0] = data[0] + g_env * np.exp(-2j * np.pi * f * (-0.035))

    tmpl = _AnalyticTemplate(f, ifos, t_ref, parameters=("amp", "phi0"))
    return f, ifos, psd, data, tmpl, tmpl_inj, t_ref, bounds, dt_true


@pytest.mark.parametrize("ddims", [False, True])
@pytest.mark.parametrize("classic", [False, True])
def test_hyperbolic_timemarg_matches_direct_quadrature(ddims, classic):
    f, ifos, psd, data, tmpl, tmpl_inj, _, bounds, _ = _make_problem()
    nsegs = 4

    lik_hyb = GWLikelihoods(
        data=data, f=f, ifos_list=ifos, noise=psd, template=tmpl,
        ddims=ddims, nsegs=nsegs, gpu=False,
        time_bounds=bounds, time_marginalization=True, time_fs=8192.0,
        hyperbolic_time_method="hybrid", hyperbolic_time_k_peak=128, hyperbolic_time_k_bg=64,
    )
    lik_ex = GWLikelihoods(
        data=data, f=f, ifos_list=ifos, noise=psd, template=tmpl,
        ddims=ddims, nsegs=nsegs, gpu=False,
        time_bounds=bounds, time_marginalization=False, time_fs=8192.0,
        hyperbolic_time_method="exact",
    )
    lik_full = GWLikelihoods(
        data=data, f=f, ifos_list=ifos, noise=psd, template=tmpl_inj,
        ddims=ddims, nsegs=nsegs, gpu=False,
    )

    # Build a 2-walker batch with distinct per-segment shape parameters.
    if ddims:
        alphas = np.array([[1.8, 2.2, 1.5, 2.0], [1.3, 1.7, 2.1, 1.4]])
    else:
        alphas = np.array([[1.8], [1.3]])
    tails = np.array([[0.6, 1.1, 0.8, 1.4], [0.9, 0.5, 1.2, 0.7]])
    wf = np.array([[1.2, 0.7], [0.95, 0.9]])
    thetas = np.hstack([wf, alphas, tails])

    fn_auto = lik_hyb.hyperbolic_classic if classic else lik_hyb.hyperbolic
    fn_ex = lik_ex.hyperbolic_classic_timemarg if classic else lik_ex.hyperbolic_timemarg
    fn_full = lik_full.hyperbolic_classic if classic else lik_full.hyperbolic

    ll_hyb = fn_auto(thetas)
    ll_ex = fn_ex(thetas)
    # Hybrid must match exact all-M quadrature to < 1e-4 nat.
    np.testing.assert_allclose(ll_hyb, ll_ex, rtol=1e-7, atol=1e-4)

    # Exact all-M must match brute-force lik_full on the exact same midpoint grid to ~1e-10.
    t_grid = lik_ex._time_marg.t_grid
    for idx in range(2):
        th_grid = np.column_stack([
            np.full(t_grid.size, wf[idx, 0]),
            np.full(t_grid.size, wf[idx, 1]),
            t_grid,
            np.tile(alphas[idx], (t_grid.size, 1)),
            np.tile(tails[idx], (t_grid.size, 1)),
        ])
        ref = float(logsumexp(fn_full(th_grid)) - np.log(t_grid.size))
        np.testing.assert_allclose(ll_ex[idx], ref, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("classic", [False, True])
def test_hyperbolic_timemarg_shape_per_detector(classic):
    f, ifos, psd, data, tmpl, tmpl_inj, _, bounds, _ = _make_problem()
    nsegs = 2

    lik = GWLikelihoods(
        data=data, f=f, ifos_list=ifos, noise=psd, template=tmpl,
        ddims=True, nsegs=nsegs, shape_per_detector=True, gpu=False,
        time_bounds=bounds, time_marginalization=True, time_fs=8192.0,
        hyperbolic_time_method="hybrid", hyperbolic_time_k_peak=128, hyperbolic_time_k_bg=64,
    )
    lik_full = GWLikelihoods(
        data=data, f=f, ifos_list=ifos, noise=psd, template=tmpl_inj,
        ddims=True, nsegs=nsegs, shape_per_detector=True, gpu=False,
    )

    # 2 segments x 2 detectors = 4 alpha columns + 4 tail columns
    row = np.array([1.2, 0.7, 1.5, 2.3, 1.9, 1.2, 0.8, 1.4, 0.5, 1.1])
    fn = lik.hyperbolic_classic if classic else lik.hyperbolic
    fn_ex = lik.hyperbolic_classic_timemarg if classic else lik.hyperbolic_timemarg
    fn_full = lik_full.hyperbolic_classic if classic else lik_full.hyperbolic

    val_hyb = float(fn(row))
    val_ex = float(fn_ex(row, method="exact"))
    t_grid = lik._time_marg.t_grid
    th_grid = np.column_stack([
        np.full(t_grid.size, row[0]),
        np.full(t_grid.size, row[1]),
        t_grid,
        np.tile(row[2:], (t_grid.size, 1)),
    ])
    ref = float(logsumexp(fn_full(th_grid)) - np.log(t_grid.size))

    np.testing.assert_allclose(val_ex, ref, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(val_hyb, ref, rtol=1e-7, atol=1e-4)


def test_hyperbolic_timemarg_glitch_and_pure_noise_accuracy():
    # (a) Loud H1 glitch + signal: hybrid must stay exact to < 1e-6 nat.
    f, ifos, psd, data_g, tmpl, _, _, bounds, dt_true = _make_problem(add_glitch=True)
    lik_g = GWLikelihoods(
        data=data_g, f=f, ifos_list=ifos, noise=psd, template=tmpl,
        ddims=False, nsegs=2, time_bounds=bounds, time_marginalization=True,
        time_fs=8192.0, hyperbolic_time_k_peak=128, hyperbolic_time_k_bg=64,
    )
    row_g = np.array([1.2, 0.7, 1.5, 0.5, 0.7])
    val_hyb = float(lik_g.hyperbolic_classic_timemarg(row_g, method="hybrid"))
    val_ex = float(lik_g.hyperbolic_classic_timemarg(row_g, method="exact"))
    assert abs(val_hyb - val_ex) < 1e-6

    # Reconstructed geocent_time stays locked on true signal, not the -35 ms glitch!
    draws = lik_g.sample_geocent_time(row_g, kind="hyperbolic_classic", n_draws=1000, rng=17)
    assert abs(np.mean(draws) - dt_true) < 2e-4

    # (b) Pure noise (SNR = 0, flat background): CDF-stratified control variate stays < 5e-3 nat.
    f, ifos, psd, data_n, tmpl_n, _, _, bounds, _ = _make_problem(pure_noise=True, seed=99)
    lik_n = GWLikelihoods(
        data=data_n, f=f, ifos_list=ifos, noise=psd, template=tmpl_n,
        ddims=False, nsegs=2, time_bounds=bounds, time_marginalization=True,
        time_fs=8192.0, hyperbolic_time_k_peak=256, hyperbolic_time_k_bg=64,
    )
    for amp in (0.15, 0.8):
        row_n = np.array([amp, 0.5, 1.4, 0.3, 0.5])
        v_h = float(lik_n.hyperbolic_classic_timemarg(row_n, method="hybrid"))
        v_e = float(lik_n.hyperbolic_classic_timemarg(row_n, method="exact"))
        assert abs(v_h - v_e) < 5e-3


def test_hyperbolic_timemarg_non_uniform_prior_and_invalid_shape_safety():
    f, ifos, psd, data, tmpl, _, t_ref, bounds, _ = _make_problem()

    class _GaussianPrior:
        def __init__(self, mu, sigma, lo, hi):
            self.mu, self.sigma, self.minimum, self.maximum = mu, sigma, lo, hi

        def ln_prob(self, t):
            return -0.5 * ((t - self.mu) / self.sigma) ** 2 - np.log(
                self.sigma * np.sqrt(2.0 * np.pi)
            )

    t_prior = _GaussianPrior(t_ref + 0.01, 0.015, bounds[0], bounds[1])
    lik = GWLikelihoods(
        data=data, f=f, ifos_list=ifos, noise=psd, template=tmpl,
        ddims=False, nsegs=2, time_prior=t_prior, time_marginalization=True,
        time_fs=8192.0, hyperbolic_time_k_peak=128, hyperbolic_time_k_bg=64,
    )
    rows = np.array([
        [1.2, 0.7, 1.8, 0.7, 0.9],      # valid
        [1.2, 0.7, -1.0, 0.7, 0.9],     # invalid alpha <= 0 -> mapped to self._inf
        [1.2, 0.7, 1.8, 0.0, 0.9],      # invalid delta == 0 -> mapped to self._inf
    ])
    val_hyb = lik.hyperbolic_classic(rows)
    val_ex = lik.hyperbolic_classic_timemarg(rows[:1], method="exact")
    np.testing.assert_allclose(val_hyb[0], float(val_ex), rtol=1e-7, atol=1e-4)
    assert val_hyb[1] == lik._inf
    assert val_hyb[2] == lik._inf


@requires_lal
def test_lal_bbh_hyperbolic_timemarg_end_to_end(segment, bbh_parameter_names, bbh_theta):
    from hyperwave.detectors.lvk import GW, DetectorNoise

    trig = segment["trigger_time"]
    dt_inj = 0.00813
    ng = DetectorNoise(
        segment["duration"], segment["sampling_rate"], trig, segment["detectors"],
        maximum_frequency=512.0,
    )
    ng.generate_noise(real_noise=False, seed=42)
    inj = GW(
        ng, "IMRPhenomPv2", reference_frequency=50.0,
        parameters=bbh_parameter_names,
        static_parameters={"geocent_time": trig + dt_inj},
    )
    inj.make_injections_to_ifo(bbh_theta)

    f, a0 = inj.detector_asd_masked(0)
    a1 = inj.detector_asd_masked(1)[1]
    psd = np.array([a0**2, a1**2])
    data = np.array([inj.detector_data_fd(0), inj.detector_data_fd(1)])

    tmpl_marg = GW(
        ng, "IMRPhenomPv2", reference_frequency=50.0,
        parameters=bbh_parameter_names,
        static_parameters={"geocent_time": trig},
    )
    bounds = (trig - 0.1, trig + 0.1)
    lik = GWLikelihoods(
        data=data, f=f, ifos_list=segment["detectors"], noise=psd,
        template=tmpl_marg, ddims=False, nsegs=4, gpu=False,
        time_bounds=bounds, time_marginalization=True, time_fs=32768.0,
        hyperbolic_time_k_peak=256, hyperbolic_time_k_bg=64,
    )

    row = np.concatenate([bbh_theta, [1.8, 0.9, 1.1, 0.7, 1.2]])
    ll_hyb = float(lik.hyperbolic_classic(row))
    ll_ex = float(lik.hyperbolic_classic_timemarg(row, method="exact"))
    assert abs(ll_hyb - ll_ex) < 1e-6

    draws = lik.sample_geocent_time(row, kind="hyperbolic_classic", n_draws=500, rng=101)
    assert abs(np.mean(draws) - (trig + dt_inj)) < 5e-4

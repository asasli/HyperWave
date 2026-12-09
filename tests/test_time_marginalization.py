"""Unit tests for batched Bluestein ZoomFFT time marginalization."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.special import logsumexp

from conftest import requires_lal
from hyperwave.backends import get_array_backend
from hyperwave.likelihoods import GWLikelihoods, ZoomFFTTimeMarginalizer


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
        # Broadband chirp-like spectrum spanning [f_min, f_max] for narrow time peaks.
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


# ---------------------------------------------------------------------------
# 1. Low-level Bluestein CZT accuracy (contiguous & notched frequency grids)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("with_notch", [False, True])
def test_zoomfft_matches_direct_dft_to_machine_precision(with_notch):
    rng = np.random.default_rng(123)
    df = 0.25
    f = np.arange(20.0, 512.0 + 0.5 * df, df)
    if with_notch:
        # Remove a 50 Hz notch (like Virgo 49.5-50.5 Hz).
        f = f[(f < 49.5) | (f > 50.5)]

    t_ref = 1243926527.0
    bounds = (t_ref - 0.1, t_ref + 0.1)
    zm = ZoomFFTTimeMarginalizer(
        f=f,
        time_bounds=bounds,
        time_reference=t_ref,
        backend=get_array_backend(gpu=False),
        time_fs=8192.0,
    )
    assert zm._is_contiguous is (not with_notch)

    g = rng.normal(size=(4, f.size)) + 1j * rng.normal(size=(4, f.size))
    ts_czt = zm.inner_product_timeseries(g)

    # Check against direct explicit matrix evaluation on a subset of time indices.
    probe = np.array([0, 1, 17, zm.n_time // 2, zm.n_time - 2, zm.n_time - 1])
    dt_probe = zm.dt_grid[probe]
    phase = np.exp(-2j * np.pi * f[:, None] * dt_probe[None, :])
    ts_direct = (g @ phase).real

    np.testing.assert_allclose(ts_czt[:, probe], ts_direct, rtol=1e-11, atol=1e-11)


def test_zoomfft_eliminates_coarse_grid_bias():
    """Compare coarse 2/4096 s grid vs 32,768 Hz ZoomFFT on a realistic BBH spectrum."""
    df = 0.25
    f = np.arange(20.0, 1024.0 + 0.5 * df, df)
    t_ref = 1000.0
    bounds = (t_ref - 0.1, t_ref + 0.1)
    # Place true merger halfway between two coarse Bilby-style 2/4096 s nodes.
    dt_coarse = 2.0 / 4096.0
    dt_true = 17.5 * dt_coarse  # exact worst-case half-cell offset

    # Realistic inspiral-like f^(-7/6) amplitude spectrum (SNR = 30, sigma_t ~ 0.1 ms).
    h_ref = (f / 100.0) ** (-7.0 / 6.0) * np.exp(1j * 0.01 * f)
    h_ref = h_ref / np.sqrt(4.0 * df * np.sum(np.abs(h_ref) ** 2)) * 30.0
    d = h_ref * np.exp(-2j * np.pi * f * dt_true)
    g = (4.0 * df * np.conj(d) * h_ref)[None, :]

    # Ultra-dense reference quadrature (262,144 Hz).
    zm_ref = ZoomFFTTimeMarginalizer(
        f, bounds, t_ref, get_array_backend(False), time_fs=262144.0
    )
    val_ref = float(zm_ref.log_marginal_factor(g)[0])

    # Default 32,768 Hz ZoomFFT.
    zm_32k = ZoomFFTTimeMarginalizer(
        f, bounds, t_ref, get_array_backend(False), time_fs=32768.0
    )
    val_32k = float(zm_32k.log_marginal_factor(g)[0])

    # Coarse 2048 Hz grid (2/4096 s spacing, like default Bilby at 4096 Hz).
    t_coarse = np.arange(bounds[0], bounds[1], dt_coarse)
    ts_coarse = (g[0] @ np.exp(-2j * np.pi * f[:, None] * (t_coarse - t_ref)[None, :])).real
    val_coarse = float(logsumexp(ts_coarse) - np.log(t_coarse.size))

    err_32k = abs(val_32k - val_ref)
    err_coarse = abs(val_coarse - val_ref)
    assert err_32k < 1e-6
    assert err_coarse > 0.5  # coarse grid misses the narrow half-cell peak badly


# ---------------------------------------------------------------------------
# 2. GWLikelihoods integration: Gaussian, Whittle, non-uniform prior, sampling
# ---------------------------------------------------------------------------


def _make_synthetic_problem(with_notch=False, dt_true=0.013742, t_ref=0.0):
    df = 0.25
    f = np.arange(20.0, 512.0 + 0.5 * df, df)
    if with_notch:
        f = f[(f < 49.5) | (f > 50.5)]
    ifos = ["H1", "L1"]
    bounds = (t_ref - 0.1, t_ref + 0.1)

    psd = np.vstack([
        np.full_like(f, 1.0),
        np.full_like(f, 1.4),
    ])
    # Inject a signal shifted by dt_true with SNR ~ 15.
    tmpl_inj = _AnalyticTemplate(
        f, ifos, t_ref, parameters=("amp", "phi0", "geocent_time"), static_parameters={}
    )
    theta_true = np.array([1.2, 0.7, t_ref + dt_true])
    data = tmpl_inj.make_injections_to_ifo_batch(theta_true)[0]

    tmpl = _AnalyticTemplate(f, ifos, t_ref, parameters=("amp", "phi0"))
    return f, ifos, psd, data, tmpl, tmpl_inj, t_ref, bounds, dt_true


@pytest.mark.parametrize("with_notch", [False, True])
def test_gaussian_and_whittle_timemarg_match_direct_quadrature(with_notch):
    f, ifos, psd, data, tmpl, tmpl_inj, t_ref, bounds, _ = _make_synthetic_problem(with_notch)

    # API style 1: time_bounds configured, time_marginalization=False keeps gaussian() untouched.
    lik = GWLikelihoods(
        data=data, f=f, ifos_list=ifos, noise=psd, template=tmpl,
        ddims=False, nsegs=4, gpu=False,
        time_bounds=bounds, time_marginalization=False, time_fs=32768.0,
    )
    # API style 2: time_marginalization=True dispatches gaussian() & whittle_level().
    lik_auto = GWLikelihoods(
        data=data, f=f, ifos_list=ifos, noise=psd, template=tmpl,
        ddims=False, nsegs=4, gpu=False,
        time_bounds=bounds, time_marginalization=True, time_fs=32768.0,
    )
    # Unmarginalized likelihood with explicit geocent_time for brute-force quadrature.
    lik_full = GWLikelihoods(
        data=data, f=f, ifos_list=ifos, noise=psd, template=tmpl_inj,
        ddims=False, nsegs=4, gpu=False,
    )

    thetas = np.array([[1.2, 0.7], [0.95, 1.1]])
    ll_gauss_tm = lik.gaussian_timemarg(thetas)
    ll_gauss_auto = lik_auto.gaussian(thetas)
    np.testing.assert_allclose(ll_gauss_tm, ll_gauss_auto, rtol=0, atol=1e-13)

    # Unmarginalized gaussian() on `lik` still evaluates at t_ref (differs from marginalized).
    ll_at_ref = lik.gaussian(thetas)
    assert np.all(np.abs(ll_gauss_tm - ll_at_ref) > 1.0)

    # Direct quadrature on the exact same midpoint grid must agree to machine precision.
    t_grid = lik._time_marg.t_grid
    for idx, row in enumerate(thetas):
        th_grid = np.column_stack([
            np.full(t_grid.size, row[0]),
            np.full(t_grid.size, row[1]),
            t_grid,
        ])
        ll_grid = lik_full.gaussian(th_grid)
        ref = float(logsumexp(ll_grid) - np.log(t_grid.size))
        np.testing.assert_allclose(ll_gauss_tm[idx], ref, rtol=1e-10, atol=1e-10)

    # Whittle per-segment time marginalization:
    # (a) with log_levels = 0, reduces identically to gaussian_timemarg;
    thetas_w0 = np.column_stack([thetas, np.zeros((2, 4))])
    np.testing.assert_allclose(lik.whittle_timemarg(thetas_w0), ll_gauss_tm, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(
        lik_auto.whittle_level(thetas_w0), ll_gauss_tm, rtol=1e-11, atol=1e-11
    )

    # (b) with non-trivial per-segment levels, matches direct quadrature.
    levels = np.array([[0.12, -0.08, 0.25, -0.15], [-0.05, 0.18, -0.10, 0.07]])
    thetas_w = np.column_stack([thetas, levels])
    ll_whittle_tm = lik.whittle_timemarg(thetas_w)
    for idx in range(2):
        th_grid = np.column_stack([
            np.full(t_grid.size, thetas[idx, 0]),
            np.full(t_grid.size, thetas[idx, 1]),
            t_grid,
            np.tile(levels[idx], (t_grid.size, 1)),
        ])
        ll_grid = lik_full.whittle_level(th_grid)
        ref = float(logsumexp(ll_grid) - np.log(t_grid.size))
        np.testing.assert_allclose(ll_whittle_tm[idx], ref, rtol=1e-10, atol=1e-10)


def test_non_uniform_time_prior():
    f, ifos, psd, data, tmpl, tmpl_inj, t_ref, bounds, _ = _make_synthetic_problem()

    class _TruncatedGaussianPrior:
        def __init__(self, mu, sigma, lo, hi):
            self.mu = mu
            self.sigma = sigma
            self.minimum = lo
            self.maximum = hi
            from scipy.stats import norm
            self._log_norm = np.log(norm.cdf((hi - mu) / sigma) - norm.cdf((lo - mu) / sigma))

        def ln_prob(self, t):
            return (
                -0.5 * ((t - self.mu) / self.sigma) ** 2
                - 0.5 * np.log(2.0 * np.pi)
                - np.log(self.sigma)
                - self._log_norm
            )

    t_prior = _TruncatedGaussianPrior(t_ref + 0.01, 0.02, bounds[0], bounds[1])
    lik = GWLikelihoods(
        data=data, f=f, ifos_list=ifos, noise=psd, template=tmpl,
        ddims=False, nsegs=4, gpu=False,
        time_prior=t_prior, time_marginalization=True, time_fs=32768.0,
    )
    lik_full = GWLikelihoods(
        data=data, f=f, ifos_list=ifos, noise=psd, template=tmpl_inj,
        ddims=False, nsegs=4, gpu=False,
    )

    row = np.array([1.2, 0.7])
    val = float(lik.gaussian(row))
    t_grid = lik._time_marg.t_grid
    th_grid = np.column_stack([
        np.full(t_grid.size, row[0]), np.full(t_grid.size, row[1]), t_grid
    ])
    ll_prior_grid = (
        lik_full.gaussian(th_grid) + t_prior.ln_prob(t_grid) + np.log(lik._time_marg.dt)
    )
    ref = float(logsumexp(ll_prior_grid))
    np.testing.assert_allclose(val, ref, rtol=1e-10, atol=1e-10)


def test_sample_geocent_time_recovers_truth_and_bounds():
    f, ifos, psd, data, tmpl, _, t_ref, bounds, dt_true = _make_synthetic_problem()
    lik = GWLikelihoods(
        data=data, f=f, ifos_list=ifos, noise=psd, template=tmpl,
        ddims=False, nsegs=4, gpu=False,
        time_bounds=bounds, time_marginalization=True, time_fs=32768.0,
    )
    theta_true = np.array([1.2, 0.7])
    draws = lik.sample_geocent_time(theta_true, n_draws=2000, rng=42)
    assert draws.shape == (2000,)
    assert np.all((draws >= bounds[0]) & (draws <= bounds[1]))
    # Conditional posterior mean must match injected coalescence time to < 0.05 ms.
    assert abs(np.mean(draws) - (t_ref + dt_true)) < 5e-5

    # Batched whittle reconstruction check.
    batch_w = np.tile(np.array([1.2, 0.7, 0.0, 0.0, 0.0, 0.0]), (50, 1))
    draws_w = lik.sample_geocent_time(batch_w, kind="whittle", n_draws=1, rng=7, batch_size=16)
    assert draws_w.shape == (50,)
    assert abs(np.mean(draws_w) - (t_ref + dt_true)) < 2e-4


def test_time_marginalization_guardrails():
    f, ifos, psd, data, tmpl, tmpl_inj, _, bounds, _ = _make_synthetic_problem()

    with pytest.raises(ValueError, match="time_bounds"):
        GWLikelihoods(
            data=data, f=f, ifos_list=ifos, noise=psd, template=tmpl,
            time_marginalization=True,
        )

    with pytest.raises(ValueError, match="geocent_time"):
        GWLikelihoods(
            data=data, f=f, ifos_list=ifos, noise=psd, template=tmpl_inj,
            time_bounds=bounds, time_marginalization=True,
        )

    lik = GWLikelihoods(
        data=data, f=f, ifos_list=ifos, noise=psd, template=tmpl,
        ddims=False, nsegs=4, time_bounds=bounds, time_marginalization=True,
    )
    th_hyp = np.array([[1.2, 0.7, 2.0, 1.0, 1.0, 1.0, 1.0]])
    with pytest.raises(NotImplementedError, match="time_marginalization"):
        lik.gaussian_calmarg(np.array([[1.2, 0.7]]))
    with pytest.raises(NotImplementedError, match="time_marginalization"):
        lik.hyperbolic_calmarg(th_hyp)
    with pytest.raises(NotImplementedError, match="time_marginalization"):
        lik.hyperbolic_calsample(th_hyp)


# ---------------------------------------------------------------------------
# 3. Full LAL BBH end-to-end parity check (Earth-rotation + LAL projection)
# ---------------------------------------------------------------------------


@requires_lal
def test_lal_bbh_gaussian_timemarg_matches_direct_quadrature(
    segment, bbh_parameter_names, bbh_theta
):
    from hyperwave.detectors.lvk import GW, DetectorNoise

    trig = segment["trigger_time"]
    dt_inj = 0.00813  # non-grid offset in seconds
    ng = DetectorNoise(
        segment["duration"], segment["sampling_rate"], trig, segment["detectors"],
        maximum_frequency=segment["maximum_frequency"],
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
    tmpl_full = GW(
        ng, "IMRPhenomPv2", reference_frequency=50.0,
        parameters=list(bbh_parameter_names) + ["geocent_time"],
        static_parameters={},
    )

    bounds = (trig - 0.1, trig + 0.1)
    lik_tm = GWLikelihoods(
        data=data, f=f, ifos_list=segment["detectors"], noise=psd,
        template=tmpl_marg, ddims=False, nsegs=4, gpu=False,
        time_bounds=bounds, time_marginalization=True, time_fs=32768.0,
    )
    lik_full = GWLikelihoods(
        data=data, f=f, ifos_list=segment["detectors"], noise=psd,
        template=tmpl_full, ddims=False, nsegs=4, gpu=False,
    )

    ll_tm = float(lik_tm.gaussian(bbh_theta))
    # Direct quadrature on a dense window around the peak + uniform tail.
    t_local = np.linspace(trig + dt_inj - 0.005, trig + dt_inj + 0.005, 401)
    th_local = np.column_stack([np.tile(bbh_theta, (t_local.size, 1)), t_local])
    ll_local = lik_full.gaussian(th_local)
    dt_loc = t_local[1] - t_local[0]
    ref_peak = float(logsumexp(ll_local) + np.log(dt_loc / (bounds[1] - bounds[0])))

    # Within ~1e-3 nat (small residual is only Earth rotation over dt_inj = 8 ms).
    assert abs(ll_tm - ref_peak) < 5e-3

    # Reconstructed geocent_time recovers the injected sub-grid time accurately.
    t_draws = lik_tm.sample_geocent_time(bbh_theta, n_draws=500, rng=101)
    assert abs(np.mean(t_draws) - (trig + dt_inj)) < 5e-4

"""Tests for HyperWave time-domain whitening, templates, likelihoods, and PE.

Covers both lightweight synthetic tests (always run, no LAL required) and full
LAL / bilby / Eryn / dynesty integration tests:

1. AR(p) Levinson-Durbin and Toeplitz Cholesky whiteners (from PSD and from
   off-source TD noise with zero FFTs).
2. Kaiser-sinc fractional delay accuracy and sparse-support AR whitening
   equivalence to full-length filtering.
3. Overflow-safe ``log_kve`` continuity across the Hankel asymptotic switch.
4. Exact Gaussian limit ``alpha = delta -> inf`` of ``TDGWLikelihoods`` across
   block sizes ``M``, shared/per-detector shapes, and combined/independent
   detector modes.
5. Numerical distance marginalization (Gaussian and block-hyperbolic) verified
   against brute-force grid logsumexp, plus conditional distance recovery.
6. Localized blip-glitch suppression by block-hyperbolic vs Gaussian.
7. ``LALTDWaveform`` / ``TDTemplate`` / ``TDGW`` vs bilby FD Whittle on
   ``IMRPhenomTPHM``.
8. End-to-end time-domain PE smoke tests with ``LVKinference`` (``eryn`` and
   ``dynesty``) and FFT-free TD waveform reconstruction.
"""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest
from scipy.signal import lfilter

from conftest import requires_bilby, requires_lal
from hyperwave.detectors.waveforms.td_template import fractional_delay_taps
from hyperwave.detectors.whitening import (
    ARWhitener,
    ToeplitzWhitener,
    acf_from_psd,
    acf_from_timeseries,
    levinson_durbin,
)
from hyperwave.likelihoods.time_domain import (
    TDGWLikelihoods,
    TDLogLike,
    fit_td_hyperbolic_shape,
    log_kve,
)

requires_eryn = pytest.mark.skipif(
    importlib.util.find_spec("eryn") is None or importlib.util.find_spec("bilby") is None,
    reason="eryn and bilby required for LVKinference tests",
)
requires_dynesty = pytest.mark.skipif(
    importlib.util.find_spec("dynesty") is None or importlib.util.find_spec("bilby") is None,
    reason="dynesty and bilby required for nested-sampling tests",
)


# --------------------------------------------------------------------------- #
# Lightweight synthetic TD template (no LAL dependency)
# --------------------------------------------------------------------------- #
class _PulseTemplate:
    """Analytic multi-detector Gaussian-modulated sinusoid TD template."""

    is_time_domain = True

    def __init__(self, ifos, n_samples, fs, parameters=("amplitude", "t0"), static_parameters=None):
        self.ifos = list(ifos)
        self.n_samples = int(n_samples)
        self.fs = float(fs)
        self.t = np.arange(self.n_samples, dtype=float) / self.fs
        self.parameters = list(parameters)
        self.static_parameters = dict(static_parameters or {})

    def make_injections_to_ifo_batch(self, thetas, *, default_distance=None):
        thetas = np.atleast_2d(np.asarray(thetas, dtype=float))
        n = thetas.shape[0]
        named = {k: thetas[:, i] for i, k in enumerate(self.parameters)}
        for k, v in self.static_parameters.items():
            named[k] = np.full(n, float(v), dtype=float)
        if "luminosity_distance" not in named and default_distance is not None:
            named["luminosity_distance"] = np.full(n, float(default_distance), dtype=float)

        dist = named.get("luminosity_distance", np.full(n, 1000.0, dtype=float))
        amp = named.get("amplitude", np.ones(n, dtype=float)) * (1000.0 / dist)
        t0 = named.get("t0", np.full(n, 0.5 * self.n_samples / self.fs))
        f0 = 80.0
        tau = 0.03

        out = np.empty((n, len(self.ifos), self.n_samples), dtype=float)
        for j in range(len(self.ifos)):
            dt_det = 0.005 * j
            phase_j = 0.4 * j
            u = self.t[None, :] - (t0[:, None] + dt_det)
            sig = amp[:, None] * np.exp(-0.5 * (u / tau) ** 2) * np.cos(
                2.0 * np.pi * f0 * u + phase_j
            )
            out[:, j, :] = sig
        return out

    def make_injections_to_ifo(self, theta):
        batch = self.make_injections_to_ifo_batch(np.atleast_2d(theta))[0]
        return {ch: batch[j] for j, ch in enumerate(self.ifos)}


# --------------------------------------------------------------------------- #
# 1. Whitening tests
# --------------------------------------------------------------------------- #
def test_levinson_durbin_recovers_exact_ar2():
    # Exact stationary AR(2): x_t - 0.7 x_{t-1} + 0.25 x_{t-2} = eps_t, Var(eps) = 2.5
    a_true = np.array([1.0, -0.7, 0.25])
    sigma2_true = 2.5
    # Theoretical autocovariance via Yule-Walker:
    # R0 + a1 R1 + a2 R2 = sigma2; R1 + a1 R0 + a2 R1 = 0; R2 + a1 R1 + a2 R0 = 0
    M = np.array(
        [
            [1.0, a_true[1], a_true[2]],
            [a_true[1], 1.0 + a_true[2], 0.0],
            [a_true[2], a_true[1], 1.0],
        ]
    )
    R012 = np.linalg.solve(M, np.array([sigma2_true, 0.0, 0.0]))
    R = np.zeros(8)
    R[:3] = R012
    for k in range(3, 8):
        R[k] = -(a_true[1] * R[k - 1] + a_true[2] * R[k - 2])

    a_est, s2_est = levinson_durbin(R, order=2)
    np.testing.assert_allclose(a_est, a_true, atol=1e-12)
    np.testing.assert_allclose(s2_est, sigma2_true, rtol=1e-12)

    # Higher order adds zero coefficients and keeps innovation variance unchanged.
    a5, s2_5 = levinson_durbin(R, order=5)
    np.testing.assert_allclose(a5[:3], a_true, atol=1e-12)
    np.testing.assert_allclose(a5[3:], 0.0, atol=1e-12)
    np.testing.assert_allclose(s2_5, sigma2_true, rtol=1e-12)


def test_ar_whitener_from_timeseries_zero_fft():
    rng = np.random.default_rng(123)
    a_true = np.array([1.0, -0.75, 0.3])
    eps = rng.standard_normal(40000) * 1.5
    x = lfilter([1.0], a_true, eps)

    w = ARWhitener.from_timeseries(x, sampling_frequency=1024.0, order=8, method="direct")
    e = w.whiten_analysis(x)
    assert abs(np.var(e) - 1.0) < 0.03
    lags = [np.dot(e[:-k], e[k:]) / np.dot(e, e) for k in range(1, 12)]
    assert np.max(np.abs(lags)) < 0.025


def test_toeplitz_whitener_matches_ar_for_ar2():
    a_true = np.array([1.0, -0.6, 0.2])
    sigma2 = 1.7
    M = np.array(
        [
            [1.0, a_true[1], a_true[2]],
            [a_true[1], 1.0 + a_true[2], 0.0],
            [a_true[2], a_true[1], 1.0],
        ]
    )
    R = np.zeros(64)
    R[:3] = np.linalg.solve(M, np.array([sigma2, 0.0, 0.0]))
    for k in range(3, 64):
        R[k] = -(a_true[1] * R[k - 1] + a_true[2] * R[k - 2])

    w_ar = ARWhitener(R, sampling_frequency=256.0, order=2)
    w_tp = ToeplitzWhitener(R, sampling_frequency=256.0, n_samples=64)

    rng = np.random.default_rng(7)
    x = rng.standard_normal((5, 64))
    e_ar = w_ar.whiten_batch(x)[:, 2:]
    e_tp = w_tp.whiten_batch(x)[:, 2:]
    # For a pure AR(2) process, exact Cholesky rows t >= 2 are identical to AR(2)!
    np.testing.assert_allclose(e_tp, e_ar, rtol=1e-11, atol=1e-11)


def test_acf_from_psd_nonfinite_modes():
    f = np.linspace(0.0, 512.0, 513)
    psd = 1e-46 * (1.0 + (40.0 / np.maximum(f, 1.0)) ** 4)
    psd[f < 10.0] = np.inf

    acf_clamp = acf_from_psd(psd, 1024.0, nonfinite="edge_clamp")
    acf_zero = acf_from_psd(psd, 1024.0, nonfinite="zero")
    assert np.all(np.isfinite(acf_clamp)) and acf_clamp[0] > 0
    assert np.all(np.isfinite(acf_zero)) and acf_zero[0] > 0

    with pytest.raises(ValueError, match="non-finite"):
        acf_from_psd(psd, 1024.0, nonfinite="raise")


def test_ar_whiten_support_matches_full_lfilter():
    rng = np.random.default_rng(9)
    acf = acf_from_timeseries(lfilter([1.0], [1.0, -0.5, 0.2], rng.standard_normal(5000)), 32)
    w = ARWhitener(acf, sampling_frequency=512.0, order=16)

    N = 256
    lo, hi = 60, 140
    h_supp = rng.standard_normal(hi - lo)
    full = np.zeros(N)
    full[lo:hi] = h_supp

    ref = w.whiten(full)[w.order :]
    hw = w.whiten_support(h_supp)
    fast = np.zeros(N - w.order)
    a0 = max(lo, w.order)
    a1 = min(hi + w.order, N)
    fast[a0 - w.order : a1 - w.order] = hw[a0 - lo : a1 - lo]
    np.testing.assert_allclose(fast, ref, rtol=1e-13, atol=1e-13)


# --------------------------------------------------------------------------- #
# 2. Fractional delay & hyperbolic Bessel numerics
# --------------------------------------------------------------------------- #
def test_fractional_delay_zero_and_half_sample():
    g0 = fractional_delay_taps(0.0, half_width=32, beta=10.0)
    expected = np.zeros(64)
    expected[31] = 1.0
    np.testing.assert_allclose(g0, expected, atol=1e-15)

    # Half-sample shift of a bandlimited pulse vs exact Fourier phase shift.
    fs = 2048.0
    N = 2048
    t = np.arange(N) / fs
    h = np.exp(-0.5 * ((t - 0.5) / 0.02) ** 2) * np.cos(2.0 * np.pi * 150.0 * (t - 0.5))
    hf = np.fft.rfft(h)
    freqs = np.fft.rfftfreq(N, 1.0 / fs)
    h_exact = np.fft.irfft(hf * np.exp(-2j * np.pi * freqs * (0.5 / fs)), n=N)

    g_half = fractional_delay_taps(0.5, half_width=32, beta=10.0)
    h_sinc = np.convolve(h, g_half)[31 : 31 + N]
    mismatch = 1.0 - float(np.dot(h_exact, h_sinc)) / float(
        np.linalg.norm(h_exact) * np.linalg.norm(h_sinc)
    )
    assert mismatch < 1e-8


@pytest.mark.parametrize("lam", [1.0, 1.5, 5.5, 10.5, 32.5])
def test_log_kve_continuity_and_large_x(lam):
    # Continuity across the asymptotic transition at x = 1e6.
    below = log_kve(lam, 1e6 - 1e-2)
    above = log_kve(lam, 1e6 + 1e-2)
    assert np.isfinite(below) and np.isfinite(above)
    assert abs(above - below) < 1e-7

    # Very large x (would NaN in raw scipy.special.kve).
    huge = log_kve(lam, 1e12)
    assert np.isfinite(huge)


# --------------------------------------------------------------------------- #
# 3. TDGWLikelihoods math & invariants (stub template, fast)
# --------------------------------------------------------------------------- #
def _white_whitener(fs=512.0, order=8):
    acf = np.zeros(order + 2)
    acf[0] = 1.0
    return ARWhitener(acf, sampling_frequency=fs, order=order)


@pytest.mark.parametrize("block_size", [1, 8, 20])
@pytest.mark.parametrize("combine_detectors", [False, True])
def test_td_hyperbolic_exact_gaussian_limit(block_size, combine_detectors):
    rng = np.random.default_rng(11)
    n_ifo, N, fs = 2, 512, 512.0
    w = _white_whitener(fs=fs, order=8)
    tmpl = _PulseTemplate(["H1", "L1"], N, fs)
    true_p = np.array([[2.0, 0.5]])
    data = rng.standard_normal((n_ifo, N)) + tmpl.make_injections_to_ifo_batch(true_p)[0]

    lik = TDGWLikelihoods(
        data=data,
        whiteners=[w, w],
        ifos_list=["H1", "L1"],
        template=tmpl,
        block_size=block_size,
        nsegs=2,
        ddims=True,
        combine_detectors=combine_detectors,
    )
    wf = np.array([[2.0, 0.5], [1.5, 0.48], [0.0, 0.5]])
    ll_g = lik.gaussian(wf)
    ll_lr = lik.gaussian_log_likelihood_ratio(wf)
    np.testing.assert_allclose(ll_g - lik.noise_log_likelihood_gaussian, ll_lr, atol=1e-11)

    big = np.full((wf.shape[0], 4), 1e5)  # 2 alphas + 2 deltas
    ll_h = lik.hyperbolic_classic(np.hstack([wf, big]))
    np.testing.assert_allclose(ll_h, ll_g, rtol=1e-7, atol=1e-5)

    # Ratio parameterization: ratio = delta / alpha = 1.0 -> delta = alpha = 1e5.
    ratio_cols = np.column_stack([np.full((wf.shape[0], 2), 1e5), np.ones((wf.shape[0], 2))])
    ll_hr = lik.hyperbolic(np.hstack([wf, ratio_cols]))
    np.testing.assert_allclose(ll_hr, ll_h, rtol=1e-12, atol=1e-12)

    # Fixed-shape mode at (1e5, 1e5) matches Gaussian too.
    ll_hf = lik.hyperbolic_fixed(wf, shape=(1e5, 1e5))
    np.testing.assert_allclose(ll_hf, ll_g, rtol=1e-7, atol=1e-5)


def test_td_shape_per_detector_and_single_ifo_equivalence():
    rng = np.random.default_rng(21)
    N, fs = 512, 512.0
    w = _white_whitener(fs=fs, order=8)
    tmpl1 = _PulseTemplate(["H1"], N, fs)
    data1 = rng.standard_normal((1, N))

    lik_pd = TDGWLikelihoods(
        data=data1, whiteners=[w], ifos_list=["H1"], template=tmpl1,
        block_size=8, nsegs=2, ddims=True, shape_per_detector=True,
    )
    lik_sh = TDGWLikelihoods(
        data=data1, whiteners=[w], ifos_list=["H1"], template=tmpl1,
        block_size=8, nsegs=2, ddims=True, shape_per_detector=False,
    )
    theta = np.array([[1.0, 0.5, 2.5, 4.0, 1.5, 3.0], [0.5, 0.4, 5.0, 3.0, 6.0, 2.0]])
    np.testing.assert_allclose(
        lik_pd.hyperbolic_classic(theta), lik_sh.hyperbolic_classic(theta), rtol=1e-12, atol=1e-12
    )

    # Two detectors with shape_per_detector=True: Gaussian limit and dim count.
    tmpl2 = _PulseTemplate(["H1", "L1"], N, fs)
    data2 = rng.standard_normal((2, N))
    lik2 = TDGWLikelihoods(
        data=data2, whiteners=[w, w], ifos_list=["H1", "L1"], template=tmpl2,
        block_size=8, nsegs=2, ddims=True, shape_per_detector=True,
    )
    assert lik2._ndims == 2 + 2 * 2 * 2  # 2 wf + 4 alpha + 4 delta
    wf = np.array([[1.0, 0.5], [0.0, 0.5]])
    ll_g = lik2.gaussian(wf)
    ll_h = lik2.hyperbolic_classic(np.hstack([wf, np.full((2, 8), 1e5)]))
    np.testing.assert_allclose(ll_h, ll_g, rtol=1e-7, atol=1e-5)

    # Invalid negative shape cleanly returns sentinel infs, not NaN.
    bad = np.hstack([wf, -np.ones((2, 8))])
    ll_bad = lik2.hyperbolic_classic(bad)
    assert np.all(ll_bad == lik2._inf)


def test_td_gaussian_level_matches_gaussian_at_unit_level():
    rng = np.random.default_rng(31)
    N, fs = 256, 512.0
    w = _white_whitener(fs=fs, order=8)
    tmpl = _PulseTemplate(["H1", "L1"], N, fs)
    data = rng.standard_normal((2, N))
    lik = TDGWLikelihoods(
        data=data, whiteners=[w, w], ifos_list=["H1", "L1"], template=tmpl,
        block_size=4, nsegs=2,
    )
    wf = np.array([[1.0, 0.25], [0.2, 0.3]])
    ll_g = lik.gaussian(wf)
    ll_lvl = lik.gaussian_level(np.hstack([wf, np.zeros((2, 2))]))  # 10**0 == 1
    np.testing.assert_allclose(ll_lvl, ll_g, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("block_size", [1, 10])
def test_td_distance_marginalization_exact_vs_bruteforce(block_size):
    rng = np.random.default_rng(42)
    N, fs = 512, 512.0
    w = _white_whitener(fs=fs, order=8)

    # Inject a pulse at true distance d_L = 500 Mpc.
    tmpl_full = _PulseTemplate(
        ["H1", "L1"], N, fs, parameters=("amplitude", "t0", "luminosity_distance")
    )
    data = (
        rng.standard_normal((2, N))
        + tmpl_full.make_injections_to_ifo_batch(np.array([[2.5, 0.5, 500.0]]))[0]
    )

    # Distance-marginalized template holds luminosity_distance at ref=1000 Mpc.
    tmpl_dm = _PulseTemplate(
        ["H1", "L1"],
        N,
        fs,
        parameters=("amplitude", "t0"),
        static_parameters={"luminosity_distance": 1000.0},
    )
    lik_dm = TDGWLikelihoods(
        data=data,
        whiteners=[w, w],
        ifos_list=["H1", "L1"],
        template=tmpl_dm,
        block_size=block_size,
        nsegs=1,
        ddims=True,
        distance_bounds=(150.0, 2000.0),
        distance_n_grid=64,
        dist_chunk=16,
    )
    lik_full = TDGWLikelihoods(
        data=data,
        whiteners=[w, w],
        ifos_list=["H1", "L1"],
        template=tmpl_full,
        block_size=block_size,
        nsegs=1,
        ddims=True,
    )

    wf = np.array([[2.5, 0.5], [1.8, 0.49]])
    shape = np.array([[3.5, 2.2], [5.0, 4.0]])
    theta_h = np.hstack([wf, shape])

    # Brute-force reference on the exact same distance grid.
    d_grid = lik_dm._dist_grid
    log_w = lik_dm._dist_log_w_host
    ref_g = np.empty(wf.shape[0])
    ref_h = np.empty(wf.shape[0])
    for i in range(wf.shape[0]):
        full_rows = np.column_stack([np.tile(wf[i], (len(d_grid), 1)), d_grid])
        ll_g_k = lik_full.gaussian(full_rows)
        m = np.max(log_w + ll_g_k)
        ref_g[i] = m + np.log(np.sum(np.exp(log_w + ll_g_k - m)))

        h_rows = np.column_stack([full_rows, np.tile(shape[i], (len(d_grid), 1))])
        ll_h_k = lik_full.hyperbolic_classic(h_rows)
        mh = np.max(log_w + ll_h_k)
        ref_h[i] = mh + np.log(np.sum(np.exp(log_w + ll_h_k - mh)))

    np.testing.assert_allclose(lik_dm.gaussian_distmarg(wf), ref_g, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(
        lik_dm.hyperbolic_classic_distmarg(theta_h), ref_h, rtol=1e-11, atol=1e-11
    )

    # Conditional distance sampling recovers d_L ~ 500 Mpc at true (amp, t0).
    draws = lik_dm.sample_luminosity_distance(
        theta_h[0], kind="hyperbolic_classic", n_draws=1000, rng=7
    )
    assert abs(np.median(draws) - 500.0) < 80.0


def test_td_loglike_matches_zero_signal_likelihood():
    rng = np.random.default_rng(55)
    N, fs = 512, 512.0
    w = _white_whitener(fs=fs, order=8)
    data = rng.standard_normal((2, N))
    tmpl = _PulseTemplate(["H1", "L1"], N, fs)

    lik_gw = TDGWLikelihoods(
        data=data, whiteners=[w, w], ifos_list=["H1", "L1"], template=tmpl,
        block_size=8, nsegs=2, ddims=True, shape_per_detector=True,
    )
    lik_d = TDLogLike(
        data=data, ifos_list=["H1", "L1"], whiteners=[w, w],
        block_size=8, nsegs=2, ddims=True, shape_per_detector=True,
    )
    shape = rng.uniform(1.0, 8.0, size=(3, 8))
    wf_zero = np.zeros((3, 2))
    np.testing.assert_allclose(
        lik_d.hyperbolic_classic(shape),
        lik_gw.hyperbolic_classic(np.hstack([wf_zero, shape])),
        rtol=1e-12,
        atol=1e-12,
    )


def test_block_hyperbolic_suppresses_localized_blip_glitch():
    """A localized high-SNR blip glitch is strongly downweighted by M=16 block hyperbolic."""
    rng = np.random.default_rng(101)
    N, fs = 4096, 2048.0
    w = _white_whitener(fs=fs, order=16)
    noise = rng.standard_normal((1, N))

    # Add an SNR=25 localized sine-Gaussian blip (~5 ms wide) at t = 1.0 s.
    t = np.arange(N) / fs
    g = np.exp(-0.5 * ((t - 1.0) / 0.004) ** 2) * np.cos(2.0 * np.pi * 140.0 * (t - 1.0))
    g *= 25.0 / np.linalg.norm(g[16:])
    data = noise + g[None, :]

    # Stub template returning the glitch itself to measure the pure likelihood gain.
    class _GlitchTmpl:
        parameters = ["scale"]

        def make_injections_to_ifo_batch(self, p):
            s = np.atleast_2d(p)[:, 0]
            return (s[:, None] * g[None, :])[:, None, :]

    lik_m1 = TDGWLikelihoods(data=data, whiteners=[w], ifos_list=["L1"], template=_GlitchTmpl(), block_size=1)
    lik_m16 = TDGWLikelihoods(data=data, whiteners=[w], ifos_list=["L1"], template=_GlitchTmpl(), block_size=16)

    lnlr_g = float(lik_m16.gaussian_log_likelihood_ratio([[1.0]]))
    lnlr_h1 = float(lik_m1.hyperbolic_fixed_log_likelihood_ratio([[1.0]]))
    lnlr_h16 = float(lik_m16.hyperbolic_fixed_log_likelihood_ratio([[1.0]]))

    # Block hyperbolic M=16 must retain far less of the localized blip gain than Gaussian.
    assert lnlr_g > 200.0
    assert lnlr_h16 / lnlr_g < 0.45
    assert lnlr_h16 < lnlr_h1


@requires_bilby
def test_td_noise_priors_match_likelihood_dims():
    from hyperwave.inference import per_detector_noise_priors, td_noise_priors

    p_shared = td_noise_priors(nsegs=2, ddims=False, shape_per_detector=False)
    assert list(p_shared.keys()) == ["alpha", "delta_0", "delta_1"]

    p_ddims = td_noise_priors(nsegs=2, ddims=True, shape_per_detector=False)
    assert list(p_ddims.keys()) == ["alpha_0", "alpha_1", "delta_0", "delta_1"]

    p_pd = per_detector_noise_priors(["H1", "L1"], nsegs=2, classic=True)
    assert list(p_pd.keys()) == [
        "alpha_H1_0", "alpha_L1_0", "alpha_H1_1", "alpha_L1_1",
        "delta_H1_0", "delta_L1_0", "delta_H1_1", "delta_L1_1",
    ]


# --------------------------------------------------------------------------- #
# 4. Full LAL + Bilby + PE integration tests
# --------------------------------------------------------------------------- #
@requires_lal
def test_td_template_whitened_batch_equals_full_whiten(bbh_theta, bbh_parameter_names):
    from hyperwave.detectors.lvk import TDGW, DetectorNoise

    trig = 1268189526.951953
    ng = DetectorNoise(
        4.0, 2048.0, trig, ["H1", "L1"],
        minimum_frequency=20.0, maximum_frequency=1024.0, post_trigger_duration=1.0,
    )
    ng.generate_noise(real_noise=False, seed=42)
    td_gw = TDGW(
        ng, approximant="IMRPhenomTP", reference_frequency=50.0,
        parameters=bbh_parameter_names, static_parameters={"geocent_time": trig},
    )
    whiteners = td_gw.build_whiteners(order=512)

    other = list(bbh_theta)
    other[0] *= 1.03
    thetas = np.array([bbh_theta, other, bbh_theta])

    eh_fast, valid = td_gw.whitened_batch(thetas, whiteners, analysis_start=512)
    assert np.all(valid)
    np.testing.assert_array_equal(eh_fast[0], eh_fast[2])

    raw = td_gw.make_injections_to_ifo_batch(thetas)
    eh_ref = np.stack(
        [whiteners[j].whiten_batch(raw[:, j, :])[:, 512:] for j in range(2)], axis=1
    )
    np.testing.assert_allclose(eh_fast, eh_ref, rtol=1e-11, atol=1e-11)

    # Single-vector helper matches batched row 0 bit-for-bit.
    single = td_gw.make_injections_to_ifo(bbh_theta)
    np.testing.assert_array_equal(single["H1"], raw[0, 0])
    np.testing.assert_array_equal(single["L1"], raw[0, 1])


@requires_lal
@requires_bilby
def test_td_tphm_matches_bilby_fd_whittle(bbh_theta, bbh_parameter_names):
    import bilby

    from hyperwave.detectors.lvk import TDGW, DetectorNoise
    from hyperwave.detectors.strain import nfft

    trig = 1268189526.951953
    fs, dur = 2048.0, 4.0
    ng = DetectorNoise(
        dur, fs, trig, ["H1", "L1"],
        minimum_frequency=20.0, maximum_frequency=1024.0, post_trigger_duration=1.0,
    )
    ng.generate_noise(real_noise=False, seed=7)
    td_gw = TDGW(
        ng, approximant="IMRPhenomTPHM", reference_frequency=50.0,
        parameters=bbh_parameter_names, static_parameters={"geocent_time": trig},
    )
    theta_inj = list(bbh_theta)
    theta_inj[2] = 600.0  # loud enough for a tight SNR & lnLR cross-check
    sig_td = td_gw.make_injections_to_ifo(theta_inj)

    lik = TDGWLikelihoods.from_lvk_td(td_gw, order=512, block_size=16)
    snr_td = float(lik.optimal_snr(theta_inj))
    lnlr_td = float(lik.gaussian_log_likelihood_ratio(theta_inj))

    # Compare projected TD template vs bilby's SimInspiralFD IMRPhenomTPHM in [20, 800] Hz.
    ifos = bilby.gw.detector.InterferometerList(["H1", "L1"])
    wfg = bilby.gw.WaveformGenerator(
        duration=dur,
        sampling_frequency=fs,
        start_time=ng.start_time,
        frequency_domain_source_model=bilby.gw.source.lal_binary_black_hole,
        parameter_conversion=bilby.gw.conversion.convert_to_lal_binary_black_hole_parameters,
        waveform_arguments=dict(
            waveform_approximant="IMRPhenomTPHM",
            reference_frequency=50.0,
            minimum_frequency=20.0,
            maximum_frequency=800.0,
        ),
    )
    pdict = dict(zip(bbh_parameter_names, theta_inj), geocent_time=trig)
    # Convert HyperWave cos_* / chi_* to bilby convention for the reference call.
    pdict["theta_jn"] = float(np.arccos(pdict.pop("cos_theta_jn")))
    pdict["a_1"] = abs(pdict.pop("chi_1"))
    pdict["a_2"] = abs(pdict.pop("chi_2"))
    pdict["tilt_1"] = float(np.arccos(pdict.pop("cos_tilt_1")))
    pdict["tilt_2"] = float(np.arccos(pdict.pop("cos_tilt_2")))

    pol_fd = wfg.frequency_domain_strain(pdict)
    snr2_fd = 0.0
    for j, ifo in enumerate(ifos):
        ifo.minimum_frequency = 20.0
        ifo.maximum_frequency = 800.0
        f_hw, psd_hw = td_gw.detector_psd(j)
        ifo.strain_data.set_from_frequency_domain_strain(
            frequency_domain_strain=nfft(td_gw.detector_data_td(j), fs)[0],
            frequency_array=f_hw,
            duration=dur,
            start_time=ng.start_time,
        )
        h_bilby = ifo.get_detector_response(pol_fd, pdict)
        h_td_fd, _ = nfft(sig_td[ifo.name], fs)
        mask = (f_hw >= 20.0) & (f_hw <= 800.0)
        w_f = 4.0 / dur / psd_hw[mask]
        ip = float(np.sum(w_f * (np.conj(h_bilby[mask]) * h_td_fd[mask]).real))
        nb = float(np.sqrt(np.sum(w_f * np.abs(h_bilby[mask]) ** 2)))
        nt = float(np.sqrt(np.sum(w_f * np.abs(h_td_fd[mask]) ** 2)))
        match = ip / (nb * nt)
        assert match > 0.999
        snr2_fd += nb * nb

    snr_fd = float(np.sqrt(snr2_fd))
    assert abs(snr_td / snr_fd - 1.0) < 0.03
    assert lnlr_td > 0.3 * snr_fd**2


@requires_lal
@requires_eryn
def test_td_pe_end_to_end_eryn(tmp_path, bbh_theta, bbh_parameter_names):
    import bilby

    from hyperwave.detectors.lvk import TDGW, DetectorNoise
    from hyperwave.inference import LVKinference, td_noise_priors
    from hyperwave.plots.td_reconstruction import reconstruct_td_waveforms

    trig = 1268189526.951953
    ng = DetectorNoise(
        4.0, 2048.0, trig, ["H1", "L1"],
        minimum_frequency=20.0, maximum_frequency=1024.0, post_trigger_duration=1.0,
    )
    ng.generate_noise(real_noise=False, seed=42)

    truth = dict(zip(bbh_parameter_names, bbh_theta))
    truth["luminosity_distance"] = 500.0
    inj = TDGW(
        ng, approximant="IMRPhenomTP", reference_frequency=50.0,
        parameters=bbh_parameter_names, static_parameters={"geocent_time": trig},
    )
    inj.make_injections_to_ifo([truth[k] for k in bbh_parameter_names])

    sampled = ["chirp_mass", "mass_ratio"]
    static = {k: truth[k] for k in bbh_parameter_names if k not in sampled}
    static["geocent_time"] = trig
    tmpl = TDGW(
        ng, approximant="IMRPhenomTP", reference_frequency=50.0,
        parameters=sampled, static_parameters=static,
    )
    lik = TDGWLikelihoods.from_lvk_td(tmpl, order=256, block_size=16, nsegs=1, ddims=True)

    priors = bilby.core.prior.PriorDict(
        {
            "chirp_mass": bilby.core.prior.Uniform(truth["chirp_mass"] - 1.5, truth["chirp_mass"] + 1.5),
            "mass_ratio": bilby.core.prior.Uniform(0.6, 1.0),
        }
    )
    noise_priors = td_noise_priors(nsegs=1, ddims=True, alpha_range=(0.5, 25.0), delta_range=(0.5, 25.0))

    inf = LVKinference(
        lik.hyperbolic_classic,
        sampler_name="eryn",
        priors=priors,
        noise_priors=noise_priors,
        common_params={"save_dir": str(tmp_path), "TAG": "td_smoke", "like": "hyperbolic"},
        sampler_kwargs=dict(nwalkers=10, ntemps=2, burn=6, nsteps=10),
    )
    inf.run()
    res = inf.get_result(injection=truth)
    assert res.n_samples > 0
    assert res.n_dim == 4
    assert np.all(np.isfinite(res.samples))

    # FFT-free TD waveform reconstruction directly from hyperbolic posterior samples.
    recons = reconstruct_td_waveforms(tmpl, res.samples, detector_idx=0, num_samples=4, random_seed=0)
    assert recons.shape == (4, tmpl.template.n_samples)
    assert np.all(np.isfinite(recons))


@requires_dynesty
def test_td_pe_end_to_end_dynesty_stub(tmp_path):
    """End-to-end nested sampling (dynesty) with TD block-hyperbolic + distance marginalization."""
    import bilby

    from hyperwave.inference import LVKinference

    rng = np.random.default_rng(77)
    N, fs = 512, 512.0
    w = _white_whitener(fs=fs, order=8)
    tmpl_inj = _PulseTemplate(["H1", "L1"], N, fs, parameters=("amplitude", "t0", "luminosity_distance"))
    data = (
        rng.standard_normal((2, N))
        + tmpl_inj.make_injections_to_ifo_batch(np.array([[2.0, 0.5, 500.0]]))[0]
    )
    tmpl = _PulseTemplate(
        ["H1", "L1"], N, fs, parameters=("amplitude", "t0"),
        static_parameters={"luminosity_distance": 1000.0},
    )
    lik = TDGWLikelihoods(
        data=data, whiteners=[w, w], ifos_list=["H1", "L1"], template=tmpl,
        block_size=8, nsegs=1, distance_bounds=(200.0, 1500.0), distance_n_grid=32,
    )
    lik.fit_noise_shape()

    priors = bilby.core.prior.PriorDict(
        {
            "amplitude": bilby.core.prior.Uniform(0.5, 4.0, name="amplitude"),
            "t0": bilby.core.prior.Uniform(0.45, 0.55, name="t0"),
        }
    )
    inf = LVKinference(
        lik.hyperbolic_fixed_distmarg,
        sampler_name="dynesty",
        priors=priors,
        noise_priors={},
        common_params={"save_dir": str(tmp_path), "TAG": "td_dyn", "like": "td_hyperbolic_fixed"},
        sampler_kwargs=dict(nlive=25, dlogz=2.0, walks=5, seed=1),
    )
    inf.run()
    res = inf.get_result(injection={"amplitude": 2.0, "t0": 0.5})
    assert res.n_samples > 0
    assert res.log_evidence is not None and np.isfinite(res.log_evidence)
    assert res.log_evidence_err is not None and res.log_evidence_err > 0.0
    assert abs(res.median()["t0"] - 0.5) < 0.015


def test_fit_td_hyperbolic_shape_gaussian_vs_heavy_tailed():
    rng = np.random.default_rng(19)
    # Pure unit Gaussian noise blocks (M=4) -> fitted alpha*delta should be large.
    g_r2 = np.sum(rng.standard_normal((1000, 4)) ** 2, axis=1)
    a_g, d_g = fit_td_hyperbolic_shape(g_r2, block_dim=4)
    assert a_g * d_g > 5.0

    # Heavy-tailed data with 2% massive outliers -> much smaller alpha*delta.
    ht_r2 = g_r2.copy()
    ht_r2[:20] += 400.0
    a_ht, d_ht = fit_td_hyperbolic_shape(ht_r2, block_dim=4)
    assert a_ht * d_ht < 10.0 and a_ht < a_g

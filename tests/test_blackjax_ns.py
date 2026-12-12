"""Tests for blackjax-ns (NS-AW / NSS) integration in HyperWave."""

from __future__ import annotations

import bilby
import numpy as np
import pytest
from scipy.special import i0

from hyperwave.inference import (
    DataInference,
    LVKinference,
    UnitHypercubePriorTransform,
    blackjax_ns_available,
    run_blackjax_ns,
)
from hyperwave.inference.sampling import _eryn_thermodynamic_evidence

requires_blackjax_ns = pytest.mark.skipif(
    not blackjax_ns_available(),
    reason="jax / blackjax.ns not installed",
)


@requires_blackjax_ns
@pytest.mark.parametrize("method", ["acceptance_walk", "nss"])
def test_blackjax_ns_recovers_exact_gaussian_evidence_and_posterior(method):
    """Both NS-AW and NSS must recover analytical logZ and posterior moments."""
    mu = np.array([0.8, -0.5, 0.3])
    cov = np.array([
        [0.09, 0.03, -0.01],
        [0.03, 0.16, 0.02],
        [-0.01, 0.02, 0.04],
    ])
    inv_cov = np.linalg.inv(cov)
    sign, logdet = np.linalg.slogdet(2.0 * np.pi * cov)
    assert sign > 0
    # Prior is Uniform(-5, 5)^3 -> volume = 10^3; Gaussian mass outside [-5, 5]^3 is < 1e-20.
    exact_logz = 0.5 * logdet - 3.0 * np.log(10.0)

    seen_batch_sizes = []

    def loglikelihood(theta):
        th = np.atleast_2d(theta)
        seen_batch_sizes.append(th.shape[0])
        diff = th - mu[None, :]
        return -0.5 * np.einsum("ni,ij,nj->n", diff, inv_cov, diff)

    priors = {
        "x0": bilby.core.prior.Uniform(-5.0, 5.0, name="x0"),
        "x1": bilby.core.prior.Uniform(-5.0, 5.0, name="x1"),
        "x2": bilby.core.prior.Uniform(-5.0, 5.0, name="x2"),
    }

    k_batch = 64
    res = run_blackjax_ns(
        loglikelihood,
        priors,
        method=method,
        num_live=256,
        num_delete=k_batch,
        num_inner_steps=45 if method == "acceptance_walk" else 12,
        dlogz=0.05,
        seed=123,
        n_samples=3000,
        fixed_batch_size=True,
        progress=False,
    )

    # Every batched callback call must hit the exact static batch size k_batch
    assert set(seen_batch_sizes) == {k_batch}
    assert res.samples.shape == (3000, 3)
    assert res.ess > 200.0
    assert res.log_evidence_err > 0.0
    assert abs(res.log_evidence - exact_logz) < max(0.35, 4.0 * res.log_evidence_err)

    post_mean = np.mean(res.samples, axis=0)
    post_std = np.std(res.samples, axis=0)
    np.testing.assert_allclose(post_mean, mu, atol=0.08)
    np.testing.assert_allclose(post_std, np.sqrt(np.diag(cov)), rtol=0.18)


@requires_blackjax_ns
def test_blackjax_ns_aw_periodic_boundary_and_exact_von_mises_evidence():
    """NS-AW must wrap periodic parameters cleanly across the 0 == 2*pi seam."""
    kappa = 12.0
    # Integral_0^{2pi} exp(kappa cos(phi)) dphi / (2pi) = I_0(kappa)
    exact_logz = float(np.log(i0(kappa)))

    def loglikelihood(theta):
        th = np.atleast_2d(theta)
        phi = th[:, 0]
        x = th[:, 1]
        return kappa * np.cos(phi) - 0.5 * ((x - 1.0) / 0.25) ** 2

    # Exact logZ for x ~ Uniform(-3, 3) with sigma=0.25: 0.5*log(2*pi*0.25^2) - log(6)
    exact_logz += 0.5 * np.log(2.0 * np.pi * 0.25**2) - np.log(6.0)

    priors = {
        "phase": bilby.core.prior.Uniform(0.0, 2.0 * np.pi, name="phase"),
        "x": bilby.core.prior.Uniform(-3.0, 3.0, name="x"),
    }
    res = run_blackjax_ns(
        loglikelihood,
        priors,
        method="acceptance_walk",
        periodic=[0],
        num_live=256,
        num_delete=64,
        num_inner_steps=40,
        dlogz=0.05,
        seed=7,
        n_samples=3000,
        progress=False,
    )

    assert abs(res.log_evidence - exact_logz) < max(0.35, 4.0 * res.log_evidence_err)
    # Circular mean of phase must be near 0 (mod 2*pi)
    phi_s = res.samples[:, 0]
    circ_mean = float(np.arctan2(np.mean(np.sin(phi_s)), np.mean(np.cos(phi_s))))
    assert abs(circ_mean) < 0.08
    # Both sides of the seam (near 0 and near 2*pi) must be populated
    assert np.mean(phi_s < 0.5) > 0.3
    assert np.mean(phi_s > 2.0 * np.pi - 0.5) > 0.3


@requires_blackjax_ns
def test_unit_hypercube_transform_handles_non_uniform_and_unbounded_priors():
    """UnitHypercubePriorTransform must handle Sine, PowerLaw, and Gaussian priors safely."""
    priors = {
        "inc": bilby.core.prior.Sine(name="inc"),
        "dL": bilby.core.prior.PowerLaw(alpha=2.0, minimum=100.0, maximum=1000.0, name="dL"),
        "g": bilby.core.prior.Gaussian(mu=0.0, sigma=1.0, name="g"),
    }
    tr = UnitHypercubePriorTransform(priors)
    u = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5], [1.0, 1.0, 1.0]])
    th = tr.to_physical(u)
    assert th.shape == (3, 3)
    assert np.all(np.isfinite(th))
    np.testing.assert_allclose(th[1, 0], 0.5 * np.pi, atol=1e-12)
    np.testing.assert_allclose(th[1, 2], 0.0, atol=1e-12)
    lp = tr.log_prior_physical(th)
    # Sine prior density vanishes at exact 0 (sin(0)=0 -> ln_prob=-inf); interior points are finite.
    assert np.isfinite(lp[1])
    th_interior = tr.to_physical(np.array([[1e-6, 1e-6, 1e-6], [1.0 - 1e-6, 1.0 - 1e-6, 1.0 - 1e-6]]))
    assert np.all(np.isfinite(tr.log_prior_physical(th_interior)))


@requires_blackjax_ns
def test_lvk_and_data_inference_blackjax_ns_end_to_end(tmp_path):
    """LVKinference and DataInference integrate blackjax-ns, get_evidence(), and Result."""
    priors = {
        "a": bilby.core.prior.Uniform(-4.0, 4.0, name="a"),
        "phi": bilby.core.prior.Uniform(0.0, 2.0 * np.pi, name="phi"),
    }
    noise_priors = {
        "alpha": bilby.core.prior.Uniform(1.0, 5.0, name="alpha"),
    }

    def ll_gauss(theta):
        th = np.atleast_2d(theta)
        return -0.5 * ((th[:, 0] - 0.7) / 0.3) ** 2 + 4.0 * np.cos(th[:, 1] - 1.5)

    runner = LVKinference(
        loglikelihood=ll_gauss,
        sampler_name="blackjax-ns",
        priors=priors,
        noise_priors=noise_priors,
        common_params={"save_dir": str(tmp_path), "TAG": "test_bjns", "like": "gauss"},
        sampler_kwargs={
            "num_live": 128,
            "num_delete": 32,
            "num_inner_steps": 30,
            "dlogz": 0.1,
            "seed": 11,
            "n_samples": 1000,
            "progress": False,
        },
        periodic=["phi"],
    )
    runner.run()

    samples = runner.get_samples()
    assert samples.shape == (1000, 2)
    logz, logz_err = runner.get_evidence()
    assert np.isfinite(logz) and np.isfinite(logz_err) and logz_err > 0.0

    result = runner.get_result(injection={"a": 0.7, "phi": 1.5})
    assert result.log_evidence == pytest.approx(logz)
    assert result.log_evidence_err == pytest.approx(logz_err)
    assert result.sampler == "blackjax-ns"
    assert abs(result.median()["a"] - 0.7) < 0.12
    assert "ess" in result.metadata and result.metadata["ess"] > 50.0

    # Reload evidence from disk on a fresh LVKinference instance (no in-memory cache)
    runner_reload = LVKinference(
        loglikelihood=ll_gauss,
        sampler_name="blackjax-ns",
        priors=priors,
        noise_priors=noise_priors,
        common_params={"save_dir": str(tmp_path), "TAG": "test_bjns", "like": "gauss"},
    )
    logz2, logz_err2 = runner_reload.get_evidence()
    assert logz2 == pytest.approx(logz)
    assert logz_err2 == pytest.approx(logz_err)

    # DataInference noise-only run with blackjax-ns
    def ll_noise(theta):
        th = np.atleast_2d(theta)
        return -0.5 * ((th[:, 0] - 2.5) / 0.25) ** 2

    di = DataInference(
        loglikelihood=ll_noise,
        noise_priors=noise_priors,
        common_params={"save_dir": str(tmp_path), "TAG": "noise_bjns"},
        sampler_name="ns-aw",
        sampler_kwargs={
            "num_live": 96,
            "num_delete": 24,
            "num_inner_steps": 25,
            "dlogz": 0.1,
            "seed": 5,
            "n_samples": 500,
            "progress": False,
        },
    )
    di.run()
    di_samples = di.get_samples()
    assert di_samples.shape == (500, 1)
    assert abs(float(np.median(di_samples[:, 0])) - 2.5) < 0.1
    di_logz, di_err = di.get_evidence()
    exact_di = 0.5 * np.log(2.0 * np.pi * 0.25**2) - np.log(4.0)
    assert abs(di_logz - exact_di) < max(0.3, 4.0 * di_err)


def test_eryn_thermodynamic_evidence_trapezoidal_accuracy(tmp_path, monkeypatch):
    """Verify thermodynamic integration evidence helper recovers exact analytical integral."""
    from hyperwave.inference import sampling

    dummy_file = tmp_path / "dummy_eryn.h5"
    dummy_file.write_bytes(b"")

    # Analytical test: <ln L>_beta = -5.0 + 10.0 * beta -> integral_0^1 = 0.0
    betas = np.linspace(0.0, 1.0, 21)
    rng = np.random.default_rng(0)
    mean_ll = -5.0 + 10.0 * betas
    logl = mean_ll[None, :, None] + rng.normal(0.0, 0.05, size=(100, 21, 8))

    class _FakeHDFBackend:
        def __init__(self, path):
            self.path = path

        def get_betas(self, discard=0):
            return np.tile(betas, (100, 1))

        def get_log_like(self, discard=0):
            return logl

    monkeypatch.setattr(sampling, "HDFBackend", _FakeHDFBackend)
    logz, logz_err = _eryn_thermodynamic_evidence(str(dummy_file))
    assert abs(logz - 0.0) < 0.02
    assert 0.0 < logz_err < 0.02


def test_eryn_thermodynamic_evidence_warns_on_incomplete_beta_ladder(tmp_path, monkeypatch):
    """Thermodynamic integration should warn when the beta ladder omits beta=0 or beta=1."""
    from hyperwave.inference import sampling

    dummy_file = tmp_path / "dummy_eryn_trunc.h5"
    dummy_file.write_bytes(b"")
    betas = np.linspace(0.05, 1.0, 10)
    logl = np.zeros((20, 10, 4))

    class _FakeHDFBackend:
        def __init__(self, path):
            self.path = path

        def get_betas(self, discard=0):
            return np.tile(betas, (20, 1))

        def get_log_like(self, discard=0):
            return logl

    monkeypatch.setattr(sampling, "HDFBackend", _FakeHDFBackend)
    with pytest.warns(UserWarning, match=r"\[0, 1\]"):
        _eryn_thermodynamic_evidence(str(dummy_file))


def test_unit_hypercube_transform_rejects_constraint_prior():
    """UnitHypercubePriorTransform must raise a clear TypeError on Constraint priors."""
    priors = {
        "a": bilby.core.prior.Uniform(0.0, 1.0, name="a"),
        "c": bilby.core.prior.Constraint(minimum=0.0, maximum=1.0, name="c"),
    }
    with pytest.raises(TypeError, match="rescale"):
        UnitHypercubePriorTransform(priors)


@requires_blackjax_ns
def test_blackjax_ns_gpu_ripple_timemarg_end_to_end(tmp_path):
    """End-to-end GPU GW PE with RippleWaveform + CuPy ZoomFFT + blackjax-ns (NS-AW)."""
    from hyperwave import gpu_backend_available, jax_gpu_available
    from hyperwave.detectors.waveforms import Template
    from hyperwave.likelihoods import GWLikelihoods
    from hyperwave.ripple import ripple_available

    if not (ripple_available() and jax_gpu_available() and gpu_backend_available()):
        pytest.skip("Requires ripplegw + JAX CUDA + CuPy GPU")

    trig = 1126259462.42
    duration, fs, fmin, fmax = 4.0, 1024.0, 20.0, 512.0
    farr = np.linspace(0.0, 0.5 * fs, int(fs * duration) // 2 + 1)
    static_params = {
        "mass_ratio": 0.82,
        "psi": 1.2,
        "ra": 1.95,
        "dec": -1.27,
        "chi_1": 0.1,
        "chi_2": -0.05,
        "cos_theta_jn": 0.7,
        "cos_tilt_1": 1.0,
        "cos_tilt_2": 1.0,
        "phi_12": 0.0,
        "phi_jl": 0.0,
        "geocent_time": trig,
    }
    sampled_params = ["chirp_mass", "luminosity_distance", "phase"]
    truth = np.array([28.1, 450.0, 1.3])

    tmpl = Template(
        backend="ripple",
        gpu=True,
        x64=True,
        detectors=["H1", "L1"],
        frequency_array=farr,
        sampling_rate=fs,
        duration=duration,
        start_time=trig - 0.5 * duration,
        minimum_frequency=fmin,
        maximum_frequency=fmax,
        reference_frequency=50.0,
        approximant="IMRPhenomXAS",
        parameters=sampled_params,
        static_parameters=static_params,
    )
    f_m = tmpl.frequency_array_masked()
    data = tmpl.make_injections_to_ifo_batch(truth[None, :])[0]
    psd = np.full((2, f_m.size), 1e-46, dtype=float)

    lik = GWLikelihoods(
        data=data,
        f=f_m,
        ifos_list=["H1", "L1"],
        noise=psd,
        template=tmpl,
        ddims=False,
        nsegs=2,
        gpu=True,
        time_bounds=(trig - 0.05, trig + 0.05),
        time_reference=trig,
        time_marginalization=True,
        time_fs=8192.0,
    )

    priors = {
        "chirp_mass": bilby.core.prior.Uniform(26.5, 29.5, name="chirp_mass"),
        "luminosity_distance": bilby.core.prior.Uniform(250.0, 750.0, name="luminosity_distance"),
        "phase": bilby.core.prior.Uniform(0.0, 2.0 * np.pi, name="phase"),
    }

    runner = LVKinference(
        loglikelihood=lik.gaussian_timemarg,
        sampler_name="blackjax-ns",
        priors=priors,
        noise_priors={},
        common_params={"save_dir": str(tmp_path), "TAG": "gw_gpu_ns", "like": "gauss"},
        sampler_kwargs={
            "num_live": 256,
            "num_delete": 63,
            "num_inner_steps": 30,
            "dlogz": 0.2,
            "seed": 42,
            "n_samples": 1500,
            "progress": False,
        },
        periodic=["phase"],
    )
    runner.run()
    res = runner.get_result(
        injection={"chirp_mass": 28.1, "luminosity_distance": 450.0, "phase": 1.3}
    )
    assert np.isfinite(res.log_evidence) and res.log_evidence_err > 0.0
    assert abs(res.median()["chirp_mass"] - 28.1) < 0.15
    assert abs(res.median()["luminosity_distance"] - 450.0) < 35.0

    # Also verify gradient-free NS-AW directly over two-stage IRLS-ZoomFFT hyperbolic_classic_timemarg
    lik_hyp = GWLikelihoods(
        data=data,
        f=f_m,
        ifos_list=["H1", "L1"],
        noise=psd,
        template=tmpl,
        ddims=False,
        nsegs=2,
        gpu=True,
        time_bounds=(trig - 0.05, trig + 0.05),
        time_reference=trig,
        time_marginalization=True,
        time_fs=8192.0,
        hyperbolic_time_method="hybrid",
        hyperbolic_time_k_peak=128,
        hyperbolic_time_k_bg=32,
    )
    noise_priors = {
        "alpha": bilby.core.prior.Uniform(1.0, 5.0, name="alpha"),
        "delta_0": bilby.core.prior.Uniform(0.5, 4.0, name="delta_0"),
        "delta_1": bilby.core.prior.Uniform(0.5, 4.0, name="delta_1"),
    }
    runner_hyp = LVKinference(
        loglikelihood=lik_hyp.hyperbolic_classic_timemarg,
        sampler_name="blackjax-ns",
        priors=priors,
        noise_priors=noise_priors,
        common_params={"save_dir": str(tmp_path), "TAG": "gw_gpu_hyp_ns", "like": "hyperbolic"},
        sampler_kwargs={
            "num_live": 128,
            "num_delete": 63,
            "num_inner_steps": 20,
            "dlogz": 0.5,
            "seed": 43,
            "n_samples": 1000,
            "progress": False,
        },
        periodic=["phase"],
    )
    runner_hyp.run()
    res_hyp = runner_hyp.get_result()
    assert res_hyp.samples.shape == (1000, 6)
    assert np.isfinite(res_hyp.log_evidence) and res_hyp.log_evidence_err > 0.0
    assert abs(res_hyp.median()["chirp_mass"] - 28.1) < 0.25


def test_include_norm_matches_hyperbolic_gaussian_limit():
    """GWLikelihoods(include_norm=True) matches hyperbolic_classic in the alpha=delta->inf limit."""
    from hyperwave.likelihoods import GWLikelihoods

    rng = np.random.default_rng(99)
    n_freq, n_ifo = 256, 2
    f = np.linspace(20.0, 276.0, n_freq)
    psd = np.full((n_ifo, n_freq), 1.0, dtype=float)
    sig = (rng.normal(0.0, 0.3, (n_ifo, n_freq)) + 1j * rng.normal(0.0, 0.3, (n_ifo, n_freq)))
    data = sig + (rng.normal(0.0, 0.5, (n_ifo, n_freq)) + 1j * rng.normal(0.0, 0.5, (n_ifo, n_freq)))

    class _StubTemplate:
        parameters = ["x"]
        static_parameters = {"geocent_time": 100.0}

        def make_injections_to_ifo_batch(self, theta):
            th = np.atleast_2d(theta)
            return th[:, 0:1, None] * sig[None, :, :]

    tmpl = _StubTemplate()
    common = dict(
        data=data,
        f=f,
        ifos_list=["H1", "L1"],
        noise=psd,
        template=tmpl,
        ddims=False,
        nsegs=2,
        gpu=False,
        time_bounds=(99.95, 100.05),
        time_reference=100.0,
        time_marginalization=False,
        time_fs=2048.0,
    )
    lik_raw = GWLikelihoods(include_norm=False, **common)
    lik_norm = GWLikelihoods(include_norm=True, **common)
    lik_pd = GWLikelihoods(
        data=data, f=f, ifos_list=["H1", "L1"], noise=psd, template=tmpl,
        ddims=True, nsegs=2, shape_per_detector=True, gpu=False,
        time_bounds=(99.95, 100.05), time_reference=100.0,
        time_marginalization=False, time_fs=2048.0,
    )

    expected_norm = -n_freq * n_ifo * np.log(2.0 * np.pi)
    assert lik_norm.gaussian_log_norm == pytest.approx(expected_norm)

    th_g = np.array([1.05])
    th_w = np.array([1.05, 0.0, 0.0])  # log10(level) = 0 -> level = 1
    big = 1e4
    th_h_shared = np.array([1.05, big, big, big])
    th_h_pd = np.array([1.05, big, big, big, big, big, big, big, big])

    # Fixed-time exact parity with hyperbolic Gaussian limit
    ll_g_raw = float(lik_raw.gaussian(th_g))
    ll_g_norm = float(lik_norm.gaussian(th_g))
    ll_w_norm = float(lik_norm.whittle_level(th_w))
    ll_h_shared = float(lik_raw.hyperbolic_classic(th_h_shared))
    ll_h_pd = float(lik_pd.hyperbolic_classic(th_h_pd))

    assert ll_g_norm - ll_g_raw == pytest.approx(expected_norm, rel=1e-12)
    assert ll_w_norm == pytest.approx(ll_g_norm, abs=1e-10)
    assert ll_h_shared == pytest.approx(ll_g_norm, abs=1e-3)
    assert ll_h_pd == pytest.approx(ll_g_norm, abs=1e-3)

    # Time-marginalized exact parity with hyperbolic Gaussian limit
    ll_gtm_raw = float(lik_raw.gaussian_timemarg(th_g))
    ll_gtm_norm = float(lik_norm.gaussian_timemarg(th_g))
    ll_wtm_norm = float(lik_norm.whittle_timemarg(th_w))
    ll_htm_shared = float(lik_raw.hyperbolic_classic_timemarg(th_h_shared, method="exact"))
    ll_htm_pd = float(lik_pd.hyperbolic_classic_timemarg(th_h_pd, method="exact"))

    assert ll_gtm_norm - ll_gtm_raw == pytest.approx(expected_norm, rel=1e-12)
    assert ll_wtm_norm == pytest.approx(ll_gtm_norm, abs=1e-10)
    assert ll_htm_shared == pytest.approx(ll_gtm_norm, abs=1e-3)
    assert ll_htm_pd == pytest.approx(ll_gtm_norm, abs=1e-3)


def test_hyperbolic_gw_cancellation_free_precision():
    """GWLikelihoods hyperbolic kernels stay accurate to <1e-10 nats at 128s-scale & large alpha*delta."""
    from hyperwave.likelihoods import GWLikelihoods

    rng = np.random.default_rng(1234)
    n_freq, n_ifo = 27649, 2  # 128 s, 40-256 Hz scale
    f = np.linspace(40.0, 256.0, n_freq)
    df = float(f[1] - f[0])
    psd = np.full((n_ifo, n_freq), 1.0, dtype=float)
    data = rng.normal(0.0, 1.0, (n_ifo, n_freq)) + 1j * rng.normal(0.0, 1.0, (n_ifo, n_freq))
    sig = rng.normal(0.0, 0.1, (n_ifo, n_freq)) + 1j * rng.normal(0.0, 0.1, (n_ifo, n_freq))

    class _StubTemplate:
        parameters = ["x"]
        static_parameters = {"geocent_time": 100.0}

        def make_injections_to_ifo_batch(self, theta):
            th = np.atleast_2d(theta)
            return th[:, 0:1, None] * sig[None, :, :]

    tmpl = _StubTemplate()
    lik_pd = GWLikelihoods(
        data=data, f=f, ifos_list=["H1", "L1"], noise=psd, template=tmpl,
        ddims=True, nsegs=4, shape_per_detector=True, include_norm=True, gpu=False,
    )
    lik_sh = GWLikelihoods(
        data=data, f=f, ifos_list=["H1", "L1"], noise=psd, template=tmpl,
        ddims=True, nsegs=4, shape_per_detector=False, include_norm=True, gpu=False,
    )

    # 1) Extreme prior corner alpha=30, delta=3000 (where N*alpha*delta ~ 2.5e9)
    a_val, d_val = 30.0, 3000.0
    th_pd = np.array([1.0] + [a_val] * 8 + [d_val] * 8)
    ll_pd = float(lik_pd.hyperbolic_classic(th_pd))

    yy = 4.0 * df * np.abs(data - sig) ** 2 / psd
    ref_pd = float(
        np.sum(
            np.log(a_val / d_val)
            - np.log(2.0 * np.pi)
            - np.log1p(1.0 / (a_val * d_val))
            - a_val * yy / (np.sqrt(d_val * d_val + yy) + d_val)
        )
    )
    assert abs(ll_pd - ref_pd) < 1e-10

    # 2) Extreme Gaussian limit alpha = delta = 1e6 (Hankel regime, zero NaN/overflow)
    big = 1e6
    ll_g = float(lik_pd.gaussian(np.array([1.0])))
    ll_pd_big = float(lik_pd.hyperbolic_classic(np.array([1.0] + [big] * 16)))
    ll_sh_big = float(lik_sh.hyperbolic_classic(np.array([1.0] + [big] * 8)))
    assert np.isfinite(ll_pd_big) and np.isfinite(ll_sh_big)
    assert abs(ll_pd_big - ll_g) < 1e-4
    assert abs(ll_sh_big - ll_g) < 1e-4


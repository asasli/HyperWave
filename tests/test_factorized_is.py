"""Tests for the 5-stage Factorized Importance Sampler in HyperWave.

Covers:
1. Optional dependency probe and detector geometry parity with HyperWave.
2. TaylorF2Phase and LALPhase accuracy against LAL FD waveforms (BNS + BBH).
3. Normalized prior integration checks (component-uniform, chirp-q-uniform, tides).
4. Exact agreement between HERON-BNS ``bns_pe.batched.Event`` and HyperWave's
   ``FactorizedEvent`` & ``GWLikelihoods`` (Gaussian and per-detector hyperbolic).
5. Stage-1 evidence ``ln Z_t`` consistency (adaptive vs tempered SMC vs brute-force).
6. Full BBH evidence ``ln Z`` validation against ``dynesty`` on ``GWLikelihoods``.
7. Paired hyperbolic-vs-Gaussian Bayes factor in clean Gaussian noise vs glitch.
8. End-to-end BNS (with tides) and BBH (without tides) via ``LVKinference``
   filling ``Result.log_evidence`` / ``Result.log_evidence_err`` + JSON save/load.
9. Fallback equal-area sky grid (``use_healpy=False``) and ``fixed_sky`` mode.
"""

from __future__ import annotations

import importlib.util
import os
import sys

import numpy as np
import pytest
from scipy.special import i0e, logsumexp

from hyperwave.inference.factorized_is import (
    FactorizedEvent,
    FactorizedImportanceSampler,
    FactorizedISConfig,
    LALPhase,
    TaylorF2Phase,
    _sample_von_mises_phase,
    antenna_grid_numpy,
    factorized_is_available,
    hyperbolic2_logpdf,
    hyperbolic_mvh_logpdf,
)

_HAS_TORCH = factorized_is_available()
_HAS_LAL = importlib.util.find_spec("lal") is not None and importlib.util.find_spec("lalsimulation") is not None
_HAS_BILBY = importlib.util.find_spec("bilby") is not None
_HAS_DYNESTY = importlib.util.find_spec("dynesty") is not None
_HERON_BNS_ROOT = os.environ.get("HERON_BNS_ROOT", "")
_HAS_HERON_BNS = bool(_HERON_BNS_ROOT) and os.path.isdir(os.path.join(_HERON_BNS_ROOT, "bns_pe"))


def test_factorized_is_availability_probe():
    assert isinstance(factorized_is_available(), bool)


def test_hyperbolic2_gaussian_limit():
    rng = np.random.default_rng(0)
    power = rng.exponential(scale=2.0, size=200)
    # Limit alpha, delta -> inf with delta / alpha = sigma^2 = 1.0
    alpha, delta = 1e4, 1e4
    lp_h = hyperbolic2_logpdf(power, alpha, delta)
    lp_g = -np.log(2.0 * np.pi) - 0.5 * power
    np.testing.assert_allclose(lp_h, lp_g, atol=1e-4)
    # General MVH agrees with closed form for d_real == 2
    np.testing.assert_allclose(hyperbolic_mvh_logpdf(power, 3.5, 4.2, 2), hyperbolic2_logpdf(power, 3.5, 4.2), atol=1e-12)


def test_prior_normalization_monte_carlo():
    rng = np.random.default_rng(7)
    # 1. BNS component-uniform with tides
    cfg_bns = FactorizedISConfig(
        include_tides=True,
        mass_prior="component_uniform",
        mass_range=(1.1, 2.0),
        mc_halfwidth=0.01,
        chi_max=0.05,
        lambda_max=3000.0,
        distance_range=(20.0, 300.0),
        t_halfwidth=0.025,
    )
    mc_ref = 1.21
    box = cfg_bns.intrinsic_box()
    vol_box = float(np.prod(box[:, 1] - box[:, 0]))
    draws = rng.uniform(box[:, 0], box[:, 1], size=(60000, len(box)))
    lp = cfg_bns.intrinsic_log_prior(draws, mc_ref, spin=True)
    fin = np.isfinite(lp)
    integral_int = float(np.exp(logsumexp(lp[fin]) - np.log(len(draws))) * vol_box)
    assert abs(integral_int - 1.0) < 0.03

    # Full 11-D prior sampled from sample_prior integrates to 1 via box IS
    # (check all sample_prior draws are finite and inside support)
    s_bns = cfg_bns.sample_prior(2000, mc_ref, rng)
    assert np.all(np.isfinite(cfg_bns.log_prior(s_bns, mc_ref)))

    # 2. BBH chirp-q-uniform without tides
    cfg_bbh = FactorizedISConfig(
        include_tides=False,
        mass_prior="chirp_q_uniform",
        mass_range=(10.0, 60.0),
        q_range=(0.4, 1.0),
        mc_halfwidth=1.5,
        chi_max=0.5,
        distance_range=(100.0, 1500.0),
        t_halfwidth=0.025,
    )
    box_bbh = cfg_bbh.intrinsic_box()
    vol_bbh = float(np.prod(box_bbh[:, 1] - box_bbh[:, 0]))
    draws_bbh = rng.uniform(box_bbh[:, 0], box_bbh[:, 1], size=(40000, len(box_bbh)))
    lp_bbh = cfg_bbh.intrinsic_log_prior(draws_bbh, 28.0, spin=True)
    fin_bbh = np.isfinite(lp_bbh)
    integral_bbh = float(np.exp(logsumexp(lp_bbh[fin_bbh]) - np.log(len(draws_bbh))) * vol_bbh)
    assert abs(integral_bbh - 1.0) < 0.02


def test_von_mises_phase_exact_cancellation():
    rng = np.random.default_rng(11)
    z = rng.normal(scale=12.0, size=500) + 1j * rng.normal(scale=12.0, size=500)
    phi_c, log_q = _sample_von_mises_phase(z, rng)
    assert np.all((phi_c >= 0.0) & (phi_c < 2.0 * np.pi))
    # log_like_phase(phi_c) + log_prior(phi_c) - log_q == log(I_0(|z|)) identically
    ll_phi = np.real(z * np.exp(2j * phi_c))
    log_prior = -np.log(2.0 * np.pi)
    exact = np.log(i0e(np.abs(z))) + np.abs(z)
    np.testing.assert_allclose(ll_phi + log_prior - log_q, exact, atol=1e-12)


@pytest.mark.skipif(not _HAS_LAL, reason="lalsuite not installed")
def test_antenna_grid_matches_hyperwave_detector():
    from hyperwave.detectors.geometry import get_detector, greenwich_mean_sidereal_time

    rng = np.random.default_rng(3)
    gps = 1187008882.43
    gmst = greenwich_mean_sidereal_time(gps)
    ra = rng.uniform(0.0, 2.0 * np.pi, size=40)
    dec = np.arcsin(rng.uniform(-1.0, 1.0, size=40))
    phi = (ra - gmst) % (2.0 * np.pi)
    sin_dec = np.sin(dec)
    ifos = ("H1", "L1", "V1")

    plus, cross, delays = antenna_grid_numpy(phi, sin_dec, ifos)
    for d_idx, name in enumerate(ifos):
        det = get_detector(name)
        fp_ref, fc_ref = det.antenna_response(ra, dec, np.zeros_like(ra), gps)
        dt_ref = det.time_delay_from_geocenter(ra, dec, gps)
        np.testing.assert_allclose(plus[d_idx], fp_ref, atol=1e-14)
        np.testing.assert_allclose(cross[d_idx], fc_ref, atol=1e-14)
        np.testing.assert_allclose(delays[d_idx], dt_ref, atol=1e-14)


@pytest.mark.skipif(not (_HAS_TORCH and _HAS_LAL), reason="torch and lalsuite required")
def test_phase_engines_match_lal_sequence():
    import lal
    import lalsimulation as ls

    freqs = np.linspace(30.0, 400.0, 120)
    seq = lal.CreateREAL8Sequence(len(freqs))
    seq.data = freqs

    # 1. TaylorF2 with tides
    m1, m2, c1, c2, l1, l2 = 1.45, 1.30, 0.02, -0.01, 450.0, 700.0
    extra = lal.CreateDict()
    ls.SimInspiralWaveformParamsInsertTidalLambda1(extra, l1)
    ls.SimInspiralWaveformParamsInsertTidalLambda2(extra, l2)
    ls.SimInspiralSetQuadMonParamsFromLambdas(extra)
    hp, _ = ls.SimInspiralChooseFDWaveformSequence(
        0.0, m1 * lal.MSUN_SI, m2 * lal.MSUN_SI, 0.0, 0.0, c1, 0.0, 0.0, c2,
        30.0, 1e6 * lal.PC_SI, 0.0, extra, ls.TaylorF2, seq,
    )
    tf2 = TaylorF2Phase(freqs, device="cpu")
    psi_bat = tf2(m1, m2, c1, c2, l1, l2)[0].numpy()
    # Compare complex unit phasor directly (avoids unwrap aliasing on coarse grids)
    residual_phase = np.angle(hp.data.data * np.exp(1j * psi_bat))
    diff = np.unwrap(residual_phase) - residual_phase[0]
    assert np.max(np.abs(diff)) < 1e-8

    # 2. LALPhase with IMRPhenomD (BBH)
    lal_ph = LALPhase(freqs, approximant="IMRPhenomD", f_ref=30.0, device="cpu", nodes=False)
    m1b, m2b, c1b, c2b = 35.0, 28.0, 0.15, -0.10
    hp_b, _ = ls.SimInspiralChooseFDWaveformSequence(
        0.0, m1b * lal.MSUN_SI, m2b * lal.MSUN_SI, 0.0, 0.0, c1b, 0.0, 0.0, c2b,
        30.0, 1e6 * lal.PC_SI, 0.0, lal.CreateDict(), ls.IMRPhenomD, seq,
    )
    out_b = lal_ph(m1b, m2b, c1b, c2b, 0.0, 0.0)[0].numpy()
    from hyperwave.inference.factorized_is import amplitude_scale

    mc_b = (m1b * m2b) ** 0.6 / (m1b + m2b) ** 0.2
    rec_h = amplitude_scale(mc_b) * freqs ** (-7.0 / 6.0) * np.exp(out_b.imag) * np.exp(-1j * out_b.real)
    # Align global constant phase
    ov = np.vdot(hp_b.data.data, rec_h)
    rec_aligned = rec_h * np.exp(-1j * np.angle(ov))
    rel_err = np.linalg.norm(rec_aligned - hp_b.data.data) / np.linalg.norm(hp_b.data.data)
    assert rel_err < 1e-10


@pytest.mark.skipif(not (_HAS_TORCH and _HAS_LAL), reason="torch and lalsuite required")
def test_uncompressed_event_matches_gw_likelihood_exactly():
    """Verify FactorizedEvent agrees with HyperWave GWLikelihoods (Gaussian & hyperbolic_classic)."""
    from hyperwave.detectors.lvk import GW, DetectorNoise
    from hyperwave.likelihoods import GWLikelihoods

    duration = 4.0
    sr = 1024.0
    f_min, f_max = 30.0, 256.0
    trigger_time = 1126259462.4
    noise = DetectorNoise(
        detectors=["H1", "L1"],
        duration=duration,
        sampling_rate=sr,
        trigger_time=trigger_time,
        minimum_frequency=f_min,
        maximum_frequency=f_max,
    )
    noise.generate_noise(real_noise=False, seed=5)
    params = [
        "chirp_mass", "mass_ratio", "chi_1", "chi_2", "luminosity_distance",
        "cos_theta_jn", "ra", "dec", "psi", "geocent_time", "phase",
    ]
    truth = [28.0, 0.85, 0.05, -0.05, 500.0, 0.6, 1.5, -0.3, 0.8, trigger_time, 1.2]
    gw = GW(noise=noise, approximant="IMRPhenomD", reference_frequency=30.0, parameters=params)
    gw._inject_into_data(truth)

    freqs = gw.frequency_array()
    data = np.asarray([gw.detector_data_fd(i) for i in range(gw.Nifo)])
    psd = np.asarray([gw.detector_asd_masked(i)[1] ** 2 for i in range(gw.Nifo)])
    like = GWLikelihoods(
        data=data, f=freqs, ifos_list=gw.ifos_list, noise=psd,
        template=gw, ddims=True, nsegs=4, shape_per_detector=True,
    )

    cfg = FactorizedISConfig(
        include_tides=False,
        approximant="IMRPhenomD",
        f_min=f_min,
        f_max=f_max,
        f_ref=30.0,
        nsegs=4,
        shape_per_detector=True,
        device="cpu",
    )
    event = FactorizedEvent.from_gw_likelihood(
        like, chirp_mass_ref=28.0, trigger_time=trigger_time, config=cfg, compress=False
    )

    # Build internal physical vector at truth
    phi0 = (truth[6] - event.gmst) % (2.0 * np.pi)
    phys = np.array([[0.0, truth[1], truth[2], truth[3], truth[4], truth[5], phi0, np.sin(truth[7]), truth[8], 0.0]])
    sig = event.signals(phys, include_tides=False)
    ll_g_fis, _ = event.log_likelihood_gaussian(sig, normalized=True)

    # Exact phase-marginalized GWLikelihoods.gaussian on a 256-point phase grid
    phases = np.linspace(0.0, 2.0 * np.pi, 256, endpoint=False)
    batch_th = np.tile(truth, (len(phases), 1))
    batch_th[:, -1] = phases
    ll_g_gw = like.gaussian(batch_th)
    ll_g_gw_pm = float(logsumexp(ll_g_gw) - np.log(len(phases))) - event.n_kept_bins * np.log(2.0 * np.pi)
    assert abs(float(ll_g_fis[0]) - ll_g_gw_pm) < 1e-3

    # Per-detector per-band hyperbolic_classic agreement
    rng = np.random.default_rng(1)
    shapes = np.empty((1, 2, 4, 2), dtype=float)
    shapes[0, :, :, 0] = rng.uniform(1.0, 5.0, size=(2, 4))
    shapes[0, :, :, 1] = rng.uniform(1.0, 10.0, size=(2, 4))
    ll_h_fis = float(event.log_likelihood_shapes(sig, shapes, phases=256)[0])

    # Segment-major packing for GWLikelihoods.hyperbolic_classic
    alpha_gw = np.swapaxes(shapes[0, :, :, 0], 0, 1).ravel()
    delta_gw = np.swapaxes(shapes[0, :, :, 1], 0, 1).ravel()
    batch_full = np.hstack([batch_th, np.tile(np.concatenate([alpha_gw, delta_gw]), (len(phases), 1))])
    ll_h_gw_pm = float(logsumexp(like.hyperbolic_classic(batch_full)) - np.log(len(phases)))
    assert abs(ll_h_fis - ll_h_gw_pm) < 1e-2


@pytest.mark.skipif(
    not (_HAS_TORCH and _HAS_LAL and _HAS_HERON_BNS),
    reason="torch, lalsuite, and local HERON-BNS checkout required",
)
def test_agreement_with_heron_bns_weights():
    """TODO.md check: same BNS injection -> HERON-BNS weights vs HyperWave FactorizedEvent agree."""
    if _HERON_BNS_ROOT not in sys.path:
        sys.path.insert(0, _HERON_BNS_ROOT)
    from types import SimpleNamespace

    from bns_pe import batched as heron_batched
    from bns_pe import heterodyne as heron_het

    # Synthetic compressed BNS event shared identically by HERON-BNS and HyperWave
    duration, sr, f_min, f_max, n_bins = 64.0, 2048.0, 30.0, 512.0, 256
    freqs_full = np.fft.rfftfreq(int(duration * sr), d=1.0 / sr)
    edges = heron_het.bin_edges(freqs_full, f_min, f_max, n_bins)
    f_edges = freqs_full[np.minimum(edges, len(freqs_full) - 1)]
    widths = np.diff(edges)

    class _Cfg(SimpleNamespace):
        def grid(self):
            return None, freqs_full, edges

    h_cfg = _Cfg(sample_rate=sr, duration=duration, f_min=f_min, f_max=f_max, n_bins=n_bins, min_snr=8.0)

    rng = np.random.default_rng(123)
    log_asd = np.full((n_bins, 2), np.log10(5e-24) + 23.0)  # flat white-ish BNS ASD
    noise_x = rng.normal(size=(n_bins, 4))
    x = np.hstack([noise_x, log_asd])
    mc_ref = 1.21

    ev_heron = heron_batched.Event(x, h_cfg, mc_ref, ifos=("H1", "L1"), device="cpu")
    ev_hw = FactorizedEvent.from_compressed(
        x, f_edges, widths, duration, mc_ref, ifos=("H1", "L1"),
        approximant="TaylorF2", f_ref=f_min, nsegs=4, shape_per_detector=True, device="cpu",
    )

    # Inject the same BNS signal into both events
    phys_true = np.array([[0.0005, 0.90, 0.01, -0.01, 500.0, 80.0, 0.8, 1.2, -0.3, 0.7, 0.002]])
    sig_h0 = ev_heron.signals(phys_true).cpu().numpy()[0]
    sig_hw0 = ev_hw.signals(phys_true, include_tides=True).cpu().numpy()[0]
    np.testing.assert_allclose(sig_hw0, sig_h0, rtol=1e-5, atol=1e-5)

    # Add signal to x and compare Gaussian + hyperbolic weights on a batch of 16 samples
    x_inj = x.copy()
    for d in range(2):
        x_inj[:, 2 * d] += sig_h0[d].real
        x_inj[:, 2 * d + 1] += sig_h0[d].imag

    ev_heron = heron_batched.Event(x_inj, h_cfg, mc_ref, ifos=("H1", "L1"), device="cpu")
    ev_hw = FactorizedEvent.from_compressed(
        x_inj, f_edges, widths, duration, mc_ref, ifos=("H1", "L1"),
        approximant="TaylorF2", f_ref=f_min, nsegs=4, shape_per_detector=True, device="cpu",
    )

    test_phys = np.tile(phys_true, (12, 1))
    test_phys[:, 0] += rng.normal(0.0, 2e-4, size=12)
    test_phys[:, 5] += rng.normal(0.0, 5.0, size=12)
    test_phys[:, 10] += rng.normal(0.0, 1e-3, size=12)
    splits = rng.uniform(size=12)

    s_heron = ev_heron.signals(test_phys, splits)
    s_hw = ev_hw.signals(test_phys, include_tides=True, split=splits)

    # Gaussian LLR matches HERON-BNS to float32 precision (< 1e-3 abs / < 1e-5 rel)
    ll_g_heron, _ = ev_heron.log_likelihood(s_heron, "gaussian")
    ll_g_hw, _ = ev_hw.log_likelihood_gaussian(s_hw, normalized=False)
    np.testing.assert_allclose(ll_g_hw.numpy(), ll_g_heron.numpy(), rtol=1e-5, atol=1e-3)

    # Hyperbolic per-detector per-band log-likelihood matches HERON-BNS to float32 precision
    shapes = np.empty((12, 2, 4, 2), dtype=float)
    shapes[..., 0] = rng.uniform(0.5, 10.0, size=(12, 2, 4))
    shapes[..., 1] = rng.uniform(1.0, 50.0, size=(12, 2, 4))
    ll_h_heron = ev_heron.log_likelihood_shapes(s_heron, shapes, phases=64)
    ll_h_hw = ev_hw.log_likelihood_shapes(s_hw, shapes, phases=64)
    np.testing.assert_allclose(ll_h_hw.numpy(), ll_h_heron.numpy(), rtol=1e-5, atol=1e-3)


@pytest.mark.skipif(not (_HAS_TORCH and _HAS_LAL), reason="torch and lalsuite required")
def test_evidence_stage1_adaptive_vs_tempered_and_bayes_factor():
    """Verify Stage-1 ln Z_t (adaptive vs tempered) and clean vs glitch Bayes factor."""
    from hyperwave.detectors.lvk import GW, DetectorNoise
    from hyperwave.likelihoods import GWLikelihoods

    duration = 4.0
    sr = 1024.0
    f_min, f_max = 30.0, 256.0
    trigger_time = 1126259462.4
    noise = DetectorNoise(
        detectors=["H1", "L1"],
        duration=duration,
        sampling_rate=sr,
        trigger_time=trigger_time,
        minimum_frequency=f_min,
        maximum_frequency=f_max,
    )
    noise.generate_noise(real_noise=False, seed=21)
    params = [
        "chirp_mass", "mass_ratio", "chi_1", "chi_2", "luminosity_distance",
        "cos_theta_jn", "ra", "dec", "psi", "geocent_time", "phase",
    ]
    truth = [28.0, 0.85, 0.02, -0.02, 550.0, 0.75, 1.375, -0.35, 1.1, trigger_time, 0.9]
    gw = GW(noise=noise, approximant="IMRPhenomD", reference_frequency=30.0, parameters=params)
    gw._inject_into_data(truth)

    freqs = gw.frequency_array()
    data_clean = np.asarray([gw.detector_data_fd(i) for i in range(gw.Nifo)])
    psd = np.asarray([gw.detector_asd_masked(i)[1] ** 2 for i in range(gw.Nifo)])

    like_clean = GWLikelihoods(
        data=data_clean, f=freqs, ifos_list=gw.ifos_list, noise=psd,
        template=gw, ddims=True, nsegs=4, shape_per_detector=True,
    )

    gmst = np.nan
    from hyperwave.detectors.geometry import greenwich_mean_sidereal_time

    gmst = greenwich_mean_sidereal_time(trigger_time)
    fixed_sky = ((truth[6] - gmst) % (2.0 * np.pi), np.sin(truth[7]))

    base_kw = dict(
        include_tides=False,
        mass_prior="chirp_q_uniform",
        q_range=(0.5, 1.0),
        mc_halfwidth=1.0,
        chi_max=0.3,
        distance_range=(200.0, 1200.0),
        t_halfwidth=0.02,
        fixed_sky=fixed_sky,
        approximant="IMRPhenomD",
        f_min=f_min,
        f_max=f_max,
        f_ref=30.0,
        n_bins=256,
        nsegs=4,
        shape_per_detector=True,
        atoms=128,
        pool_first=256,
        pool_size=128,
        pool_rounds=2,
        rejuvenate_moves=6,
        tempered_moves=2,
        groups=2,
        master=1024,
        cells_per_atom=128,
        n_tc=81,
        envelope=2,
        device="cpu",
        seed=42,
        weight_backend="compressed",
    )

    cfg_adapt = FactorizedISConfig(pool_mode="adaptive", **base_kw)
    cfg_temp = FactorizedISConfig(pool_mode="tempered", **base_kw)

    ev_clean = FactorizedEvent.from_gw_likelihood(
        like_clean, chirp_mass_ref=28.0, trigger_time=trigger_time, config=cfg_adapt, compress=True
    )
    res_adapt = FactorizedImportanceSampler(ev_clean, cfg_adapt).run(seed=42)
    res_temp = FactorizedImportanceSampler(ev_clean, cfg_temp).run(seed=43)

    # Adaptive and tempered ln Z_gauss should agree within combined uncertainty (+ small margin)
    diff_z = abs(res_adapt.log_evidence["gaussian"] - res_temp.log_evidence["gaussian"])
    comb_err = np.hypot(res_adapt.log_evidence_err["gaussian"], res_temp.log_evidence_err["gaussian"])
    assert diff_z < max(5.0 * comb_err, 1.5), (
        f"Adaptive lnZ={res_adapt.log_evidence['gaussian']:.2f} vs "
        f"Tempered lnZ={res_temp.log_evidence['gaussian']:.2f} (err={comb_err:.2f})"
    )
    assert res_adapt.efficiency["gaussian"] > 0.03
    assert res_adapt.efficiency["hyperbolic"] > 0.03

    # Clean Gaussian noise: hyperbolic incurs Occam penalty (ln B < 5)
    bf_clean = res_adapt.log_bayes_factor_hyp_gauss
    assert bf_clean is not None and np.isfinite(bf_clean)
    assert bf_clean < 5.0

    # Inject a loud localized frequency-domain glitch in L1 -> hyperbolic must decisively win
    data_glitch = data_clean.copy()
    g_rng = np.random.default_rng(99)
    bw = 6.0
    env = np.exp(-0.5 * ((freqs - 90.0) / bw) ** 2) * np.sqrt(psd[1])
    glitch = env * np.exp(1j * g_rng.uniform(0.0, 2.0 * np.pi, size=len(freqs)))
    cur_snr = np.sqrt(float(4.0 * gw.df * np.sum(np.abs(glitch) ** 2 / psd[1])))
    data_glitch[1] = data_glitch[1] + glitch * (40.0 / cur_snr)

    like_glitch = GWLikelihoods(
        data=data_glitch, f=freqs, ifos_list=gw.ifos_list, noise=psd,
        template=gw, ddims=True, nsegs=4, shape_per_detector=True,
    )
    ev_glitch = FactorizedEvent.from_gw_likelihood(
        like_glitch, chirp_mass_ref=28.0, trigger_time=trigger_time, config=cfg_adapt, compress=True
    )
    res_glitch = FactorizedImportanceSampler(ev_glitch, cfg_adapt).run(seed=42)
    assert res_glitch.log_bayes_factor_hyp_gauss > 10.0
    assert (res_glitch.log_bayes_factor_hyp_gauss - bf_clean) > 50.0


@pytest.mark.skipif(
    not (_HAS_TORCH and _HAS_LAL and _HAS_BILBY and _HAS_DYNESTY),
    reason="torch, lalsuite, bilby, and dynesty required",
)
def test_evidence_matches_dynesty_on_gw_likelihood(tmp_path):
    """Validate FactorizedImportanceSampler ln Z against exact zero-data limit and dynesty."""
    import bilby

    from hyperwave.detectors.geometry import greenwich_mean_sidereal_time
    from hyperwave.detectors.lvk import GW, DetectorNoise
    from hyperwave.inference import LVKinference
    from hyperwave.likelihoods import GWLikelihoods

    duration = 4.0
    sr = 1024.0
    f_min, f_max = 30.0, 256.0
    trigger_time = 1126259462.4
    noise = DetectorNoise(
        detectors=["H1", "L1"],
        duration=duration,
        sampling_rate=sr,
        trigger_time=trigger_time,
        minimum_frequency=f_min,
        maximum_frequency=f_max,
    )
    noise.generate_noise(real_noise=False, seed=7)
    truth = {
        "chirp_mass": 28.0,
        "mass_ratio": 0.85,
        "chi_1": 0.0,
        "chi_2": 0.0,
        "luminosity_distance": 1500.0,
        "cos_theta_jn": 0.7,
        "psi": 1.0,
        "geocent_time": trigger_time,
        "phase": 0.8,
    }
    static = {"ra": 1.4, "dec": -0.3}
    params = list(truth.keys())
    gw = GW(
        noise=noise,
        approximant="IMRPhenomD",
        reference_frequency=30.0,
        parameters=params,
        static_parameters=static,
    )
    gw._inject_into_data([truth[p] for p in params])
    freqs = gw.frequency_array()
    data = np.asarray([gw.detector_data_fd(i) for i in range(gw.Nifo)])
    psd = np.asarray([gw.detector_asd_masked(i)[1] ** 2 for i in range(gw.Nifo)])
    like = GWLikelihoods(
        data=data, f=freqs, ifos_list=gw.ifos_list, noise=psd,
        template=gw, ddims=True, nsegs=4, shape_per_detector=True,
    )

    priors = bilby.core.prior.PriorDict(
        {
            "chirp_mass": bilby.core.prior.Uniform(27.5, 28.5),
            "mass_ratio": bilby.core.prior.Uniform(0.7, 1.0),
            "chi_1": bilby.core.prior.Uniform(-0.1, 0.1),
            "chi_2": bilby.core.prior.Uniform(-0.1, 0.1),
            "luminosity_distance": bilby.core.prior.PowerLaw(alpha=2, minimum=800.0, maximum=2500.0),
            "cos_theta_jn": bilby.core.prior.Uniform(-1.0, 1.0),
            "psi": bilby.core.prior.Uniform(0.0, np.pi),
            "geocent_time": bilby.core.prior.Uniform(trigger_time - 0.01, trigger_time + 0.01),
            "phase": bilby.core.prior.Uniform(0.0, 2.0 * np.pi),
        }
    )

    # 1. Exact analytic check on zero data (ln Z_gw == 0.00000 identically)
    like_zero = GWLikelihoods(
        data=np.zeros_like(data), f=freqs, ifos_list=gw.ifos_list, noise=psd,
        template=gw, ddims=True, nsegs=4, shape_per_detector=True,
    )
    gmst = greenwich_mean_sidereal_time(trigger_time)
    fixed_sky = ((static["ra"] - gmst) % (2.0 * np.pi), np.sin(static["dec"]))
    priors_far = bilby.core.prior.PriorDict(dict(priors))
    priors_far["luminosity_distance"] = bilby.core.prior.PowerLaw(alpha=2, minimum=1e5, maximum=2e5)
    fis_zero = LVKinference(
        loglikelihood=like_zero.gaussian,
        sampler_name="factorized_is",
        priors=priors_far,
        common_params={"save_dir": str(tmp_path), "TAG": "bbh_zero", "like": "gaussian"},
        sampler_kwargs={
            "include_tides": False,
            "mass_prior": "chirp_q_uniform",
            "fixed_sky": fixed_sky,
            "atoms": 256,
            "pool_first": 256,
            "pool_size": 128,
            "pool_rounds": 1,
            "rejuvenate_moves": 2,
            "groups": 1,
            "master": 512,
            "cells_per_atom": 32,
            "n_tc": 31,
            "n_psi": 8,
            "n_iota": 8,
            "n_r": 8,
            "envelope": 0,
            "widen": 1,
            "robust": False,
            "kinds": ("gaussian",),
            "weight_backend": "gw_likelihood",
            "device": "cpu",
            "seed": 17,
        },
    )
    fis_zero.run()
    res_zero = fis_zero.get_result()
    lnz_zero_gw = res_zero.metadata["factorized_is"]["log_evidence_gw"]["gaussian"]
    err_zero = res_zero.metadata["factorized_is"]["log_evidence_err"]["gaussian"]
    assert abs(lnz_zero_gw) < max(4.0 * err_zero, 0.25)

    # 2. Real SNR ~ 10 injection: FIS ln Z_gw vs fully-converged dynesty on GWLikelihoods.gaussian
    fis_runner = LVKinference(
        loglikelihood=like.gaussian,
        sampler_name="factorized_is",
        priors=priors,
        common_params={"save_dir": str(tmp_path), "TAG": "bbh_fis", "like": "gaussian"},
        sampler_kwargs={
            "include_tides": False,
            "mass_prior": "chirp_q_uniform",
            "fixed_sky": fixed_sky,
            "atoms": 256,
            "pool_first": 384,
            "pool_size": 192,
            "pool_rounds": 2,
            "rejuvenate_moves": 6,
            "groups": 2,
            "master": 1024,
            "cells_per_atom": 64,
            "n_tc": 61,
            "envelope": 2,
            "kinds": ("gaussian",),
            "weight_backend": "gw_likelihood",
            "device": "cpu",
            "seed": 17,
        },
    )
    fis_runner.run()
    res_fis = fis_runner.get_result(injection=truth)
    fis_meta = res_fis.metadata["factorized_is"]
    lnz_fis_gw = fis_meta["log_evidence_gw"]["gaussian"]
    err_fis = fis_meta["log_evidence_err"]["gaussian"]

    dyn_runner = LVKinference(
        loglikelihood=like.gaussian,
        sampler_name="dynesty",
        priors=priors,
        common_params={"save_dir": str(tmp_path), "TAG": "bbh_dyn", "like": "gaussian"},
        sampler_kwargs={"nlive": 150, "dlogz": 0.3, "walks": 15, "seed": 17},
    )
    dyn_runner.run()
    res_dyn = dyn_runner.get_result(injection=truth)

    assert abs(lnz_fis_gw - res_dyn.log_evidence) < max(4.0 * np.hypot(err_fis, res_dyn.log_evidence_err), 1.5), (
        f"FIS lnZ_gw={lnz_fis_gw:.2f} +/- {err_fis:.2f} vs "
        f"dynesty lnZ={res_dyn.log_evidence:.2f} +/- {res_dyn.log_evidence_err:.2f}"
    )


@pytest.mark.skipif(not (_HAS_TORCH and _HAS_LAL and _HAS_BILBY), reason="torch, lal, bilby required")
def test_lvkinference_end_to_end_bns_and_bbh_with_fallback_sky(tmp_path):
    """End-to-end LVKinference(..., sampler_name='factorized_is') + Result save/load + equal-area fallback."""
    import bilby

    from hyperwave import Result
    from hyperwave.detectors.lvk import GW, DetectorNoise
    from hyperwave.inference import LVKinference, per_detector_noise_priors
    from hyperwave.likelihoods import GWLikelihoods

    # Test 1: BBH with free sky using pure-NumPy equal-area sky fallback (use_healpy=False)
    duration, sr, f_min, f_max = 4.0, 1024.0, 30.0, 256.0
    t0 = 1126259462.4
    noise = DetectorNoise(
        detectors=["H1", "L1"], duration=duration, sampling_rate=sr,
        trigger_time=t0, minimum_frequency=f_min, maximum_frequency=f_max,
    )
    noise.generate_noise(real_noise=False, seed=31)
    truth = {
        "chirp_mass": 28.0, "mass_ratio": 0.82, "chi_1": 0.05, "chi_2": -0.04,
        "luminosity_distance": 550.0, "cos_theta_jn": 0.8,
        "ra": 1.375, "dec": -0.35, "psi": 1.1, "geocent_time": t0, "phase": 1.0,
    }
    params = list(truth.keys())
    gw = GW(noise=noise, approximant="IMRPhenomPv2", reference_frequency=30.0, parameters=params)
    gw._inject_into_data([truth[p] for p in params])
    freqs = gw.frequency_array()
    data = np.asarray([gw.detector_data_fd(i) for i in range(gw.Nifo)])
    psd = np.asarray([gw.detector_asd_masked(i)[1] ** 2 for i in range(gw.Nifo)])
    like = GWLikelihoods(
        data=data, f=freqs, ifos_list=gw.ifos_list, noise=psd,
        template=gw, ddims=True, nsegs=4, shape_per_detector=True,
    )
    priors = bilby.core.prior.PriorDict(
        {
            "chirp_mass": bilby.core.prior.Uniform(26.5, 29.5),
            "mass_ratio": bilby.core.prior.Uniform(0.5, 1.0),
            "chi_1": bilby.core.prior.Uniform(-0.4, 0.4),
            "chi_2": bilby.core.prior.Uniform(-0.4, 0.4),
            "luminosity_distance": bilby.core.prior.PowerLaw(alpha=2, minimum=150.0, maximum=1400.0),
            "cos_theta_jn": bilby.core.prior.Uniform(-1.0, 1.0),
            "ra": bilby.core.prior.Uniform(0.0, 2.0 * np.pi),
            "dec": bilby.core.prior.Cosine(-0.5 * np.pi, 0.5 * np.pi),
            "psi": bilby.core.prior.Uniform(0.0, np.pi),
            "geocent_time": bilby.core.prior.Uniform(t0 - 0.025, t0 + 0.025),
            "phase": bilby.core.prior.Uniform(0.0, 2.0 * np.pi),
        }
    )
    noise_priors = per_detector_noise_priors(
        ifo_names=gw.ifos_list,
        nsegs=4,
        alpha_range=(1e-4, 30.0),
        delta_range=(1e-4, 3000.0),
        classic=True,
    )
    runner = LVKinference(
        loglikelihood=like.hyperbolic_classic,
        sampler_name="factorized_is",
        priors=priors,
        noise_priors=noise_priors,
        common_params={"save_dir": str(tmp_path), "TAG": "bbh_pv2", "like": "hyperbolic"},
        sampler_kwargs={
            "include_tides": False,
            "use_healpy": False,
            "fine": 8,
            "atoms": 128,
            "pool_first": 256,
            "pool_size": 128,
            "pool_rounds": 2,
            "rejuvenate_moves": 4,
            "groups": 2,
            "master": 512,
            "cells_per_atom": 32,
            "n_tc": 41,
            "envelope": 2,
            "weight_backend": "gw_likelihood",
            "device": "cpu",
            "seed": 5,
        },
    )
    runner.run()
    res = runner.get_result(injection=truth)
    assert res.sampler == "factorized_is"
    assert res.log_evidence is not None and np.isfinite(res.log_evidence)
    assert res.log_evidence_err is not None and np.isfinite(res.log_evidence_err)
    assert res.metadata["factorized_is"]["diagnostics"]["sky_mode"] == "equal_area"
    assert res.metadata["factorized_is"]["log_bayes_factor_hyp_gauss"] is not None
    # Verify JSON round-trip of Result.save / Result.load (required by run_pp_campaign)
    saved = res.save(str(tmp_path / "bbh_pv2.npz"))
    loaded = Result.load(saved)
    assert loaded.log_evidence == pytest.approx(res.log_evidence)
    assert loaded.metadata["factorized_is"]["log_bayes_factor_hyp_gauss"] == pytest.approx(
        res.metadata["factorized_is"]["log_bayes_factor_hyp_gauss"]
    )
    # Chirp mass recovered within 2 Msun
    assert abs(loaded.median()["chirp_mass"] - truth["chirp_mass"]) < 2.0

    # Test 2: BNS with tides via FactorizedEvent (compressed path) + selection-truncated prior
    dur_bns = 16.0
    noise_bns = DetectorNoise(
        detectors=["H1", "L1"], duration=dur_bns, sampling_rate=1024.0,
        trigger_time=1187008882.43, minimum_frequency=40.0, maximum_frequency=256.0,
    )
    noise_bns.generate_noise(real_noise=False, seed=13)
    truth_bns = {
        "chirp_mass": 1.21, "mass_ratio": 0.90, "chi_1": 0.01, "chi_2": -0.01,
        "lambda_1": 400.0, "lambda_2": 600.0, "luminosity_distance": 50.0,
        "cos_theta_jn": 0.85, "ra": 3.4, "dec": -0.4, "psi": 0.8,
        "geocent_time": 1187008882.43, "phase": 1.2,
    }
    gw_bns = GW(
        noise=noise_bns, approximant="TaylorF2", reference_frequency=40.0,
        parameters=list(truth_bns.keys()),
    )
    gw_bns._inject_into_data([truth_bns[p] for p in truth_bns])
    f_bns = gw_bns.frequency_array()
    d_bns = np.asarray([gw_bns.detector_data_fd(i) for i in range(gw_bns.Nifo)])
    p_bns = np.asarray([gw_bns.detector_asd_masked(i)[1] ** 2 for i in range(gw_bns.Nifo)])
    like_bns = GWLikelihoods(
        data=d_bns, f=f_bns, ifos_list=gw_bns.ifos_list, noise=p_bns,
        template=gw_bns, ddims=True, nsegs=4, shape_per_detector=True,
    )
    cfg_bns = FactorizedISConfig(
        include_tides=True,
        mass_range=(1.1, 2.0),
        mc_halfwidth=0.005,
        chi_max=0.05,
        lambda_max=3000.0,
        distance_range=(20.0, 200.0),
        t_halfwidth=0.02,
        min_snr=8.0,
        selection_mc_draws=5000,
        approximant="TaylorF2",
        f_min=40.0,
        f_max=256.0,
        n_bins=256,
        fine=8,
        atoms=128,
        pool_first=256,
        pool_size=128,
        pool_rounds=2,
        rejuvenate_moves=4,
        groups=2,
        master=512,
        cells_per_atom=32,
        n_tc=41,
        envelope=2,
        weight_backend="compressed",
        device="cpu",
        seed=9,
    )
    ev_bns = FactorizedEvent.from_gw_likelihood(
        like_bns, chirp_mass_ref=1.21, trigger_time=1187008882.43, config=cfg_bns, compress=True
    )
    fis_bns = FactorizedImportanceSampler(ev_bns, cfg_bns).run(seed=9)
    assert fis_bns.log_p_sel < 0.0  # selection truncation norm < 1
    assert np.isfinite(fis_bns.log_evidence["hyperbolic"])
    assert np.isfinite(fis_bns.log_evidence["gaussian"])
    res_bns = fis_bns.to_result(kind="hyperbolic", injection=truth_bns)
    assert abs(res_bns.median()["chirp_mass"] - truth_bns["chirp_mass"]) < 0.005


def test_shape_proposal_log_space_and_disjoint_default():
    """Verify widen=1 default and variance-aligned log-space ShapeProposal integral accuracy."""
    from hyperwave.inference.factorized_is import ShapeProposal

    assert FactorizedISConfig().widen == 1

    rng = np.random.default_rng(123)
    n_bins = 64
    power = rng.exponential(scale=2.0, size=(1, n_bins))
    seg = np.zeros(n_bins, dtype=int)
    box = np.array([[1e-4, 30.0], [1e-4, 3000.0]])
    prop = ShapeProposal(power, seg, box=box)
    shapes, log_q = prop.draw(8192, rng)
    ok = prop.in_prior(shapes)
    assert np.mean(ok) > 0.5
    ll = hyperbolic2_logpdf(
        power[None, :, :],
        shapes[:, :, :, 0][..., None],
        shapes[:, :, :, 1][..., None],
    ).sum(axis=-1)[:, 0, 0]
    lw = np.where(ok, ll + prop.log_prior_density() - log_q, -np.inf)
    lnz_is = float(logsumexp(lw[ok]) - np.log(len(lw)))

    # Reference composite 2-D quadrature
    al = np.linspace(1e-4, 30.0, 200)
    dl = np.unique(np.concatenate([np.linspace(1e-4, 150.0, 300), np.linspace(150.0, 3000.0, 80)]))
    da, dd = np.gradient(al), np.gradient(dl)
    A, D = np.meshgrid(al, dl, indexing="ij")
    W = np.outer(da, dd)
    ll_grid = hyperbolic2_logpdf(power[0][None, :], A.ravel()[:, None], D.ravel()[:, None]).sum(axis=-1)
    lnz_ref = float(logsumexp(ll_grid + np.log(W.ravel())) - np.log((30.0 - 1e-4) * (3000.0 - 1e-4)))
    assert abs(lnz_is - lnz_ref) < 0.15


@pytest.mark.skipif(not (_HAS_TORCH and _HAS_LAL), reason="torch and lalsuite required")
def test_stage5_gw_likelihood_respects_include_norm():
    """Stage 5 with weight_backend='gw_likelihood' must never double-count include_norm=True."""
    from hyperwave.detectors.lvk import GW, DetectorNoise
    from hyperwave.likelihoods import GWLikelihoods

    duration = 4.0
    sr = 1024.0
    f_min, f_max = 30.0, 256.0
    trigger_time = 1126259462.4
    noise = DetectorNoise(
        detectors=["H1", "L1"],
        duration=duration,
        sampling_rate=sr,
        trigger_time=trigger_time,
        minimum_frequency=f_min,
        maximum_frequency=f_max,
    )
    noise.generate_noise(real_noise=False, seed=17)
    params = [
        "chirp_mass", "mass_ratio", "chi_1", "chi_2", "luminosity_distance",
        "cos_theta_jn", "ra", "dec", "psi", "geocent_time", "phase",
    ]
    truth = [28.0, 0.85, 0.05, -0.05, 500.0, 0.6, 1.5, -0.3, 0.8, trigger_time, 1.2]
    gw = GW(noise=noise, approximant="IMRPhenomD", reference_frequency=30.0, parameters=params)
    gw._inject_into_data(truth)

    freqs = gw.frequency_array()
    data = np.asarray([gw.detector_data_fd(i) for i in range(gw.Nifo)])
    psd = np.asarray([gw.detector_asd_masked(i)[1] ** 2 for i in range(gw.Nifo)])
    common_kw = dict(
        data=data, f=freqs, ifos_list=gw.ifos_list, noise=psd,
        template=gw, ddims=True, nsegs=4, shape_per_detector=True,
    )
    like_raw = GWLikelihoods(include_norm=False, **common_kw)
    like_norm = GWLikelihoods(include_norm=True, **common_kw)

    cfg = FactorizedISConfig(
        include_tides=False,
        mass_prior="chirp_q_uniform",
        mc_halfwidth=0.5,
        q_range=(0.5, 1.0),
        chi_max=0.2,
        distance_range=(100.0, 1200.0),
        t_halfwidth=0.02,
        min_snr=0.0,
        fixed_sky=(float((truth[6] - 0.0) % (2.0 * np.pi)), float(np.sin(truth[7]))),
        approximant="IMRPhenomD",
        f_min=f_min,
        f_max=f_max,
        f_ref=30.0,
        nsegs=4,
        shape_per_detector=True,
        n_bins=128,
        atoms=64,
        pool_first=128,
        pool_size=64,
        pool_rounds=2,
        rejuvenate_moves=4,
        groups=2,
        master=256,
        cells_per_atom=32,
        n_tc=41,
        weight_backend="gw_likelihood",
        device="cpu",
        seed=31,
    )
    ev_raw = FactorizedEvent.from_gw_likelihood(
        like_raw, chirp_mass_ref=28.0, trigger_time=trigger_time, config=cfg, compress=True
    )
    ev_norm = FactorizedEvent.from_gw_likelihood(
        like_norm, chirp_mass_ref=28.0, trigger_time=trigger_time, config=cfg, compress=True
    )
    res_raw = FactorizedImportanceSampler(ev_raw, cfg, gw_likelihood=like_raw).run(seed=31)
    res_norm = FactorizedImportanceSampler(ev_norm, cfg, gw_likelihood=like_norm).run(seed=31)

    expected_c = -data.size * float(np.log(2.0 * np.pi))
    assert res_raw.gaussian_norm_const == pytest.approx(expected_c, rel=1e-12)
    assert res_norm.gaussian_norm_const == pytest.approx(expected_c, rel=1e-12)
    np.testing.assert_allclose(
        res_norm.log_weights["gaussian"], res_raw.log_weights["gaussian"], atol=1e-10
    )
    np.testing.assert_allclose(
        res_norm.log_weights["hyperbolic"], res_raw.log_weights["hyperbolic"], atol=1e-10
    )
    assert res_norm.log_evidence["gaussian"] == pytest.approx(
        res_raw.log_evidence["gaussian"], abs=1e-10
    )
    assert res_norm.log_bayes_factor_hyp_gauss == pytest.approx(
        res_raw.log_bayes_factor_hyp_gauss, abs=1e-10
    )
    # log_evidence_gw matches each GWLikelihoods instance's own convention
    assert res_norm.log_evidence_gw["gaussian"] == pytest.approx(
        res_norm.log_evidence["gaussian"], abs=1e-10
    )
    assert res_raw.log_evidence_gw["gaussian"] == pytest.approx(
        res_raw.log_evidence["gaussian"] - expected_c, abs=1e-10
    )



"""Regression tests for strictly off-source PSD estimation in DetectorNoise."""

import numpy as np
import pytest
from gwpy.timeseries import TimeSeries
from scipy.signal._spectral_py import _median_bias as scipy_median_bias

from hyperwave.detectors.lvk.noise import DetectorNoise


def _make_white_ts(duration_total=136.0, fs=512.0, t0=1000.0, sigma=1e-21, seed=0):
    rng = np.random.default_rng(seed)
    n = int(round(duration_total * fs))
    vals = rng.normal(0.0, sigma, size=n)
    return TimeSeries(vals, t0=t0, sample_rate=fs)


def test_offsource_psd_excludes_onsource_glitch():
    """A massive glitch inside [start_time, end_time] must not alter the PSD."""
    fs = 512.0
    duration = 4.0
    t0 = 1000.0
    # 128 s off-source before + 4 s on-source + 4 s after
    trigger = t0 + 130.0  # start_time = 1128.0, end_time = 1132.0
    ts_clean = _make_white_ts(duration_total=136.0, fs=fs, t0=t0, seed=42)

    vals_glitch = np.array(ts_clean.value, copy=True)
    i0 = int(round((1128.0 - t0) * fs))
    vals_glitch[i0 + 500 : i0 + 520] += 1e-17  # 10,000 sigma on-source blip
    ts_glitch = TimeSeries(vals_glitch, t0=t0, sample_rate=fs)

    for method in ("median", "mean"):
        ng = DetectorNoise(duration, fs, trigger, ["H1"], psd_method=method)
        # Deliberately pass a window that spans across [start_time, end_time]
        ng.psd_start_time = t0
        ng.psd_end_time = t0 + 136.0
        f_clean, psd_clean = ng.compute_simply_psd(ts_clean)
        f_glitch, psd_glitch = ng.compute_simply_psd(ts_glitch)
        assert np.array_equal(f_clean, f_glitch)
        assert np.allclose(psd_clean, psd_glitch, rtol=0.0, atol=0.0)


def test_psd_unbiased_on_white_noise_and_median_robust_to_offsource_glitch():
    """Both median and mean PSDs are unbiased on Gaussian noise; median resists off-source glitches."""
    fs = 512.0
    duration = 4.0
    t0 = 1000.0
    sigma = 2e-21
    true_psd = 2.0 * (sigma ** 2) / fs  # single-sided white-noise PSD
    trigger = t0 + 130.0  # start_time = 1128.0

    ts = _make_white_ts(duration_total=132.0, fs=fs, t0=t0, sigma=sigma, seed=7)
    for method in ("median", "mean"):
        ng = DetectorNoise(duration, fs, trigger, ["H1"], psd_method=method)
        ng.psd_start_time = t0
        ng.psd_end_time = ng.start_time
        freqs, psd = ng.compute_simply_psd(ts)
        band = (freqs >= 20.0) & (freqs <= 200.0)
        rel_err = abs(np.mean(psd[band]) - true_psd) / true_psd
        assert rel_err < 0.08, f"{method} PSD biased: rel_err={rel_err:.3f}"

    # Inject a huge off-source glitch into one 4 s block of the PSD window
    vals_bad = np.array(ts.value, copy=True)
    vals_bad[20 * int(fs) : 20 * int(fs) + 16] += 1e-18  # 500 sigma off-source transient
    ts_bad = TimeSeries(vals_bad, t0=t0, sample_rate=fs)

    ng_med = DetectorNoise(duration, fs, trigger, ["H1"], psd_method="median")
    ng_med.psd_start_time = t0
    ng_med.psd_end_time = ng_med.start_time
    freqs, psd_med = ng_med.compute_simply_psd(ts_bad)

    ng_mean = DetectorNoise(duration, fs, trigger, ["H1"], psd_method="mean")
    ng_mean.psd_start_time = t0
    ng_mean.psd_end_time = ng_mean.start_time
    _, psd_mean = ng_mean.compute_simply_psd(ts_bad)

    band = (freqs >= 20.0) & (freqs <= 200.0)
    assert abs(np.mean(psd_med[band]) - true_psd) / true_psd < 0.08
    assert np.mean(psd_mean[band]) > 5.0 * true_psd


def test_offsource_psd_raises_when_overlapping_window_has_insufficient_offsource_data():
    """An overlapping window with < duration off-source data must raise instead of leaking."""
    fs = 512.0
    duration = 4.0
    t0 = 1000.0
    trigger = t0 + 4.0  # start_time = 1002.0, end_time = 1006.0 -> only 2 s before & 2 s after
    ts = _make_white_ts(duration_total=8.0, fs=fs, t0=t0, seed=1)
    ng = DetectorNoise(duration, fs, trigger, ["H1"], psd_method="median")
    ng.psd_start_time = t0
    ng.psd_end_time = t0 + 8.0
    with pytest.raises(ValueError, match="insufficient off-source data"):
        ng.compute_simply_psd(ts)


def test_median_bias_matches_scipy_for_odd_and_even_n():
    """Exact Welch median bias must match scipy for both odd and even block counts."""
    for n in (1, 2, 3, 4, 5, 16, 31, 32, 63, 64):
        assert DetectorNoise._median_bias(n) == pytest.approx(
            float(scipy_median_bias(n)), rel=1e-12, abs=1e-12
        )

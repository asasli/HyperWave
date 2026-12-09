"""Tests for the optional JAX / ripplegw waveform backend."""

from __future__ import annotations

import numpy as np
import pytest

from conftest import requires_lal, requires_ripple


def _mismatch(a, b):
    """Phase-aligned (direct) and maximized overlap mismatch between two FD waveforms."""
    ip = np.vdot(a, b)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(1.0 - np.real(ip) / denom)


@requires_ripple
@requires_lal
def test_jax_spin_transform_matches_lalsim_to_machine_precision():
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import lal
    import lalsimulation as lalsim

    from hyperwave.detectors.waveforms.ripple_backend import bilby_spins_to_lalsim_jax

    rng = np.random.default_rng(12345)
    n = 128
    m1 = rng.uniform(5.0, 80.0, n)
    m2 = rng.uniform(1.4, m1, n)
    f_ref = rng.uniform(15.0, 100.0, n)
    theta_jn = rng.uniform(0.05, np.pi - 0.05, n)
    phi_jl = rng.uniform(0.0, 2.0 * np.pi, n)
    tilt_1 = rng.uniform(0.0, np.pi, n)
    tilt_2 = rng.uniform(0.0, np.pi, n)
    phi_12 = rng.uniform(0.0, 2.0 * np.pi, n)
    a_1 = rng.uniform(0.0, 0.99, n)
    a_2 = rng.uniform(0.0, 0.99, n)
    phase = rng.uniform(0.0, 2.0 * np.pi, n)

    # Edge cases: zero spin, aligned/anti-aligned, face-on, maximal in-plane spin.
    a_1[0], a_2[0] = 0.0, 0.0
    tilt_1[1], tilt_2[1] = 0.0, np.pi
    theta_jn[2], tilt_1[2], tilt_2[2] = 0.0, 0.0, 0.0
    a_1[3], a_2[3], tilt_1[3], tilt_2[3] = 0.95, 0.95, 0.5 * np.pi, 0.5 * np.pi

    got = np.column_stack(
        [
            np.asarray(x)
            for x in bilby_spins_to_lalsim_jax(
                jnp,
                jnp.asarray(theta_jn),
                jnp.asarray(phi_jl),
                jnp.asarray(tilt_1),
                jnp.asarray(tilt_2),
                jnp.asarray(phi_12),
                jnp.asarray(a_1),
                jnp.asarray(a_2),
                jnp.asarray(m1),
                jnp.asarray(m2),
                jnp.asarray(f_ref),
                jnp.asarray(phase),
            )
        ]
    )
    ref = np.array(
        [
            lalsim.SimInspiralTransformPrecessingNewInitialConditions(
                float(theta_jn[i]),
                float(phi_jl[i]),
                float(tilt_1[i]),
                float(tilt_2[i]),
                float(phi_12[i]),
                float(a_1[i]),
                float(a_2[i]),
                float(m1[i] * lal.MSUN_SI),
                float(m2[i] * lal.MSUN_SI),
                float(f_ref[i]),
                float(phase[i]),
            )
            for i in range(n)
        ]
    )
    np.testing.assert_allclose(got, ref, rtol=1e-13, atol=1e-13)


@requires_ripple
@requires_lal
@pytest.mark.parametrize(
    "approximant,precessing,mm_tol",
    [
        ("IMRPhenomD", False, 1e-12),
        ("IMRPhenomXAS", False, 1e-12),
        ("IMRPhenomPv2", True, 1e-5),
        ("IMRPhenomXPHM", True, 1e-6),
    ],
)
def test_ripple_polarizations_match_lal(segment, approximant, precessing, mm_tol):
    from hyperwave.detectors.waveforms import LALWaveform, RippleWaveform

    farr = segment["frequency_array"]
    mask = (farr >= segment["minimum_frequency"]) & (farr <= segment["maximum_frequency"])

    if precessing:
        intrinsic = dict(
            mass_1=[36.0, 28.0],
            mass_2=[29.0, 21.0],
            luminosity_distance=[500.0, 750.0],
            theta_jn=[0.7, 2.2],
            phase=[1.23, 4.1],
            a_1=[0.6, 0.3],
            a_2=[0.4, 0.5],
            tilt_1=[0.9, 1.4],
            tilt_2=[1.8, 0.6],
            phi_12=[0.5, 2.7],
            phi_jl=[2.1, 0.8],
        )
    else:
        intrinsic = dict(
            mass_1=[36.0, 28.0],
            mass_2=[29.0, 21.0],
            luminosity_distance=[500.0, 750.0],
            theta_jn=[0.7, 2.2],
            phase=[1.23, 4.1],
            a_1=[0.6, 0.3],
            a_2=[0.4, 0.5],
            tilt_1=[0.0, np.pi],
            tilt_2=[np.pi, 0.0],
            phi_12=[0.0, 0.0],
            phi_jl=[0.0, 0.0],
        )

    kw = dict(
        approximant=approximant,
        reference_frequency=50.0,
        minimum_frequency=segment["minimum_frequency"],
        maximum_frequency=segment["maximum_frequency"],
    )
    hp_l, hc_l = LALWaveform(farr, **kw).polarizations(intrinsic)
    hp_r, hc_r = RippleWaveform(farr, **kw).polarizations(intrinsic)

    assert hp_r.shape == hp_l.shape
    assert hc_r.shape == hc_l.shape
    # Outside [minimum_frequency, maximum_frequency] must be identically zero.
    np.testing.assert_array_equal(hp_r[:, ~mask], 0.0)
    np.testing.assert_array_equal(hc_r[:, ~mask], 0.0)

    for i in range(2):
        assert _mismatch(hp_l[i, mask], hp_r[i, mask]) < mm_tol
        assert _mismatch(hc_l[i, mask], hc_r[i, mask]) < mm_tol


@requires_ripple
@requires_lal
def test_ripple_tidal_approximant_matches_lal():
    from hyperwave.detectors.waveforms import LALWaveform, RippleWaveform

    farr = np.linspace(0.0, 1024.0, 4097)
    mask = (farr >= 30.0) & (farr <= 800.0)
    intrinsic = dict(
        mass_1=[1.45],
        mass_2=[1.35],
        luminosity_distance=[40.0],
        theta_jn=[0.5],
        phase=[0.8],
        a_1=[0.03],
        a_2=[0.02],
        tilt_1=[0.0],
        tilt_2=[0.0],
        lambda_1=[400.0],
        lambda_2=[500.0],
    )
    kw = dict(
        approximant="TaylorF2",
        reference_frequency=50.0,
        minimum_frequency=30.0,
        maximum_frequency=800.0,
    )
    hp_l, hc_l = LALWaveform(farr, **kw).polarizations(intrinsic)
    hp_r, hc_r = RippleWaveform(farr, **kw).polarizations(intrinsic)
    assert _mismatch(hp_l[0, mask], hp_r[0, mask]) < 1e-8
    assert _mismatch(hc_l[0, mask], hc_r[0, mask]) < 1e-8


@requires_ripple
@requires_lal
def test_template_ripple_projection_and_batch_independence(segment, bbh_theta, bbh_parameter_names):
    from hyperwave.detectors.waveforms import Template

    # Include non-trivial precessing spins to exercise the full pipeline.
    theta_prec = list(bbh_theta)
    theta_prec[7] = 0.55   # chi_1
    theta_prec[8] = -0.35  # chi_2
    theta_prec[10] = 0.4   # cos_tilt_1
    theta_prec[11] = -0.2  # cos_tilt_2
    theta_prec[12] = 1.1   # phi_12
    theta_prec[13] = 2.3   # phi_jl

    theta_alt = list(theta_prec)
    theta_alt[0] *= 1.04
    batch_thetas = np.array([theta_prec, theta_alt, theta_prec])

    common = dict(
        detectors=segment["detectors"],
        frequency_array=segment["frequency_array"],
        sampling_rate=segment["sampling_rate"],
        duration=segment["duration"],
        start_time=segment["start_time"],
        minimum_frequency=segment["minimum_frequency"],
        maximum_frequency=segment["maximum_frequency"],
        reference_frequency=50.0,
        approximant="IMRPhenomXPHM",
        parameters=bbh_parameter_names,
        static_parameters={"geocent_time": segment["trigger_time"]},
    )
    lal_batch = Template(backend="lal", **common).make_injections_to_ifo_batch(batch_thetas)
    rip_tmpl = Template(backend="ripple", **common)
    rip_batch = rip_tmpl.make_injections_to_ifo_batch(batch_thetas)

    assert rip_batch.shape == lal_batch.shape
    # XLA SIMD/FMA lane vectorization across batch rows can differ by a few ULPs (~1e-14 rel).
    np.testing.assert_allclose(rip_batch[0], rip_batch[2], rtol=1e-12, atol=0.0)
    for row in range(2):
        for ifo_idx in range(len(segment["detectors"])):
            assert _mismatch(lal_batch[row, ifo_idx], rip_batch[row, ifo_idx]) < 1e-6


@requires_ripple
@requires_lal
def test_ripple_end_to_end_likelihoods_and_heterodyne(segment, bbh_theta, bbh_parameter_names):
    from hyperwave.detectors.waveforms import Template
    from hyperwave.likelihoods import (
        GWLikelihoods,
        HeterodyneLikelihood,
        InterpolatedWaveformTemplate,
    )

    common = dict(
        detectors=segment["detectors"],
        frequency_array=segment["frequency_array"],
        sampling_rate=segment["sampling_rate"],
        duration=segment["duration"],
        start_time=segment["start_time"],
        minimum_frequency=segment["minimum_frequency"],
        maximum_frequency=segment["maximum_frequency"],
        reference_frequency=50.0,
        approximant="IMRPhenomXAS",
        parameters=bbh_parameter_names,
        static_parameters={"geocent_time": segment["trigger_time"]},
    )
    t_lal = Template(backend="lal", **common)
    t_rip = Template(backend="ripple", **common)

    f_m = t_lal.frequency_array_masked()
    data = t_lal.make_injections_to_ifo_batch(np.array([bbh_theta]))[0]
    psd = np.full_like(data.real, 1e-46)

    t_ref = segment["trigger_time"]
    like_kw = dict(
        data=data,
        f=f_m,
        ifos_list=segment["detectors"],
        noise=psd,
        nsegs=2,
        time_bounds=(t_ref - 0.05, t_ref + 0.05),
        time_reference=t_ref,
        time_fs=4096.0,
    )
    ll_lal = GWLikelihoods(template=t_lal, **like_kw)
    ll_rip = GWLikelihoods(template=t_rip, **like_kw)

    th_batch = np.array([bbh_theta, [bbh_theta[0] * 1.01, *bbh_theta[1:]]])
    np.testing.assert_allclose(
        ll_rip.gaussian(th_batch), ll_lal.gaussian(th_batch), rtol=1e-10, atol=1e-10
    )
    np.testing.assert_allclose(
        ll_rip.gaussian_timemarg(th_batch),
        ll_lal.gaussian_timemarg(th_batch),
        rtol=1e-10,
        atol=1e-10,
    )

    # Hyperbolic + time marginalization
    hyp_th = np.hstack([th_batch, np.tile([5.0, 5.0, 2.0, 2.0], (2, 1))])
    np.testing.assert_allclose(
        ll_rip.hyperbolic_timemarg(hyp_th),
        ll_lal.hyperbolic_timemarg(hyp_th),
        rtol=1e-9,
        atol=1e-9,
    )

    # HeterodyneLikelihood + InterpolatedWaveformTemplate preserve ripple backend (sequence=True)
    het_lal = HeterodyneLikelihood.from_lvk_template(
        t_lal, data, f_m, psd, segment["detectors"], bbh_theta, eps=0.2
    )
    het_rip = HeterodyneLikelihood.from_lvk_template(
        t_rip, data, f_m, psd, segment["detectors"], bbh_theta, eps=0.2
    )
    assert het_rip.edge_template.backend_name == "ripple"
    assert het_rip.edge_template.sequence is True
    np.testing.assert_allclose(het_rip.logl(th_batch), het_lal.logl(th_batch), rtol=1e-10, atol=1e-10)

    interp_rip = InterpolatedWaveformTemplate(t_rip, f_m, bbh_theta, eps=0.2)
    assert interp_rip._edge_template.backend_name == "ripple"
    h_interp = interp_rip.make_injections_to_ifo_batch(th_batch)
    assert h_interp.shape == (2, len(segment["detectors"]), f_m.size)


@requires_ripple
def test_ripple_unknown_approximant_and_cpu_fallback(segment):
    from hyperwave.detectors.waveforms import RippleWaveform
    from hyperwave.ripple import jax_gpu_available, ripple_available

    assert ripple_available() is True
    farr = segment["frequency_array"]

    with pytest.raises(ValueError, match="does not implement"):
        RippleWaveform(farr, approximant="SEOBNRv5PHM")

    if not jax_gpu_available():
        with pytest.warns(RuntimeWarning, match="Falling back to JAX CPU"):
            wf = RippleWaveform(
                farr,
                approximant="IMRPhenomXAS",
                minimum_frequency=segment["minimum_frequency"],
                maximum_frequency=segment["maximum_frequency"],
                gpu=True,
            )
        assert wf.is_gpu is False


def test_array_backend_dlpack_zero_copy_dispatch(monkeypatch):
    """Verify ArrayBackend.asarray routes CUDA DLPack arrays through cp.from_dlpack."""
    from hyperwave import backends

    called = {"from_dlpack": 0}

    class _FakeCPArray:
        def __init__(self, arr):
            self._arr = np.asarray(arr)
            self.dtype = self._arr.dtype

        def astype(self, dtype, copy=False):
            return _FakeCPArray(self._arr.astype(dtype, copy=copy))

    class _FakeCuPy:
        ndarray = _FakeCPArray

        @staticmethod
        def dtype(dt):
            return np.dtype(dt)

        @staticmethod
        def asarray(x, dtype=None):
            arr = x._arr if isinstance(x, _FakeCPArray) else np.asarray(x)
            return _FakeCPArray(arr if dtype is None else arr.astype(dtype))

        @staticmethod
        def from_dlpack(obj):
            called["from_dlpack"] += 1
            return _FakeCPArray(obj._arr)

    class _FakeCudaDLPackProducer:
        def __init__(self, arr, dev_type):
            self._arr = np.asarray(arr)
            self._dev_type = dev_type

        def __dlpack__(self):
            return self._arr

        def __dlpack_device__(self):
            return (self._dev_type, 0)

        def __array__(self, dtype=None, copy=None):
            return np.asarray(self._arr, dtype=dtype)

    monkeypatch.setattr(backends, "cp", _FakeCuPy)
    be = backends.ArrayBackend(xp=_FakeCuPy, name="cupy", use_gpu=True)

    # CUDA DLPack producer (kDLCUDA == 2) -> zero-copy cp.from_dlpack
    cuda_prod = _FakeCudaDLPackProducer([1.0 + 2.0j, 3.0 - 4.0j], dev_type=2)
    out = be.asarray(cuda_prod)
    assert called["from_dlpack"] == 1
    assert isinstance(out, _FakeCPArray)
    np.testing.assert_array_equal(out._arr, cuda_prod._arr)

    # Host CPU DLPack producer (kDLCPU == 1) -> falls back to host copy, not CUDA from_dlpack
    cpu_prod = _FakeCudaDLPackProducer([5.0, 6.0], dev_type=1)
    out_cpu = be.asarray(cpu_prod)
    assert called["from_dlpack"] == 1
    np.testing.assert_array_equal(out_cpu._arr, cpu_prod._arr)


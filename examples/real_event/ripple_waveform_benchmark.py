"""Benchmark ``RippleWaveform`` (JAX CPU/GPU) vs ``LALWaveform`` (CPU) in HyperWave.

Runs both:
1. Waveform-only batched throughput across ``IMRPhenomXAS``, ``IMRPhenomPv2``,
   and ``IMRPhenomXPHM`` (and checks direct mismatch against ``LALWaveform``).
2. End-to-end batched ``GWLikelihoods`` throughput (``gaussian_timemarg`` and
   ``hyperbolic_timemarg``) on a GW150914-like 4 s segment (``n_freq ~ 1969``).

Works out-of-the-box on macOS/Linux CPU, and activates the full zero-copy
``JAX CUDA -> DLPack -> CuPy`` pipeline when passed ``--gpu`` on an NVIDIA GPU
host (requires ``jax[cuda12]``, ``ripplegw``, and ``cupy``).

Examples
--------
CPU benchmark (macOS or Linux)::

    python examples/real_event/ripple_waveform_benchmark.py

NVIDIA GPU benchmark (including non-power-of-two batch sizes from Ng et al. 2026)::

    python examples/real_event/ripple_waveform_benchmark.py \\
        --gpu --batches 63 64 255 256 511 512 --approximants IMRPhenomXAS IMRPhenomXPHM
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from hyperwave.backends import gpu_backend_available
from hyperwave.detectors.waveforms import DEFAULT_BBH_PARAMETERS, Template
from hyperwave.likelihoods import GWLikelihoods
from hyperwave.ripple import jax_gpu_available, ripple_available


def _make_batch(n: int, seed: int = 42) -> np.ndarray:
    """Random precessing GW150914-like BBH parameter batch of shape (N, 14)."""
    rng = np.random.default_rng(seed)
    base = np.array(
        [
            28.1,     # chirp_mass
            0.80,     # mass_ratio
            440.0,    # luminosity_distance
            1.2,      # psi
            0.7,      # phase
            1.95,     # ra
            -1.27,    # dec
            0.45,     # chi_1
            -0.30,    # chi_2
            0.65,     # cos_theta_jn
            0.50,     # cos_tilt_1
            -0.25,    # cos_tilt_2
            1.10,     # phi_12
            2.30,     # phi_jl
        ],
        dtype=float,
    )
    scales = np.array(
        [1.5, 0.08, 60.0, 0.4, 0.5, 0.1, 0.1, 0.15, 0.15, 0.15, 0.25, 0.25, 0.5, 0.5]
    )
    batch = base[None, :] + rng.normal(scale=scales[None, :], size=(n, base.size))
    batch[:, 0] = np.clip(batch[:, 0], 15.0, 50.0)
    batch[:, 1] = np.clip(batch[:, 1], 0.25, 0.99)
    batch[:, 2] = np.clip(batch[:, 2], 100.0, 1500.0)
    batch[:, 7] = np.clip(batch[:, 7], -0.85, 0.85)
    batch[:, 8] = np.clip(batch[:, 8], -0.85, 0.85)
    batch[:, 9:12] = np.clip(batch[:, 9:12], -0.98, 0.98)
    return batch


def _sync_if_device(arr):
    """Block on JAX or CuPy device completion for accurate GPU timing."""
    if hasattr(arr, "block_until_ready"):
        arr.block_until_ready()
    elif hasattr(arr, "device") and hasattr(arr.device, "synchronize"):
        arr.device.synchronize()


def _time_fn(fn, n_repeats: int):
    # Warm-up (includes JAX JIT compilation on first call)
    t0 = time.perf_counter()
    out = fn()
    _sync_if_device(out)
    warmup = time.perf_counter() - t0

    times = []
    for _ in range(n_repeats):
        t0 = time.perf_counter()
        out = fn()
        _sync_if_device(out)
        times.append(time.perf_counter() - t0)
    return warmup, float(np.median(times)), out


def _mismatch(a: np.ndarray, b: np.ndarray) -> float:
    ip = np.vdot(a, b)
    return float(1.0 - np.real(ip) / (np.linalg.norm(a) * np.linalg.norm(b)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--approximants",
        nargs="+",
        default=["IMRPhenomXAS", "IMRPhenomPv2", "IMRPhenomXPHM"],
    )
    parser.add_argument("--batches", nargs="+", type=int, default=[16, 63, 64])
    parser.add_argument("--duration", type=float, default=4.0)
    parser.add_argument("--sampling-rate", type=float, default=1024.0)
    parser.add_argument("--f-min", type=float, default=20.0)
    parser.add_argument("--f-max", type=float, default=512.0)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--lal-jobs", type=int, default=1)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--float32", action="store_true", help="Use float32 in RippleWaveform")
    args = parser.parse_args()

    if not ripple_available():
        raise SystemExit(
            "ripplegw/jax not installed. Install with `pip install 'hyperwave[jax]'`."
        )

    use_gpu = bool(args.gpu)
    print("=== Environment ===")
    print(f"  requested gpu     : {use_gpu}")
    print(f"  jax GPU available : {jax_gpu_available()}")
    print(f"  CuPy available    : {gpu_backend_available()}")
    print(f"  precision         : {'float32' if args.float32 else 'float64'}")
    print(f"  LAL n_jobs        : {args.lal_jobs}")

    trigger_time = 1126259462.42
    start_time = trigger_time - 0.5 * args.duration
    farr = np.linspace(
        0.0, 0.5 * args.sampling_rate, int(args.sampling_rate * args.duration) // 2 + 1
    )
    detectors = ["H1", "L1"]
    n_active = int(np.sum((farr >= args.f_min) & (farr <= args.f_max)))
    print(
        f"  grid              : T={args.duration}s, fs={args.sampling_rate}Hz, "
        f"f=[{args.f_min}, {args.f_max}] Hz ({n_active} active bins)\n"
    )

    for approx in args.approximants:
        print(f"--- Approximant: {approx} ---")
        common = dict(
            detectors=detectors,
            frequency_array=farr,
            sampling_rate=args.sampling_rate,
            duration=args.duration,
            start_time=start_time,
            minimum_frequency=args.f_min,
            maximum_frequency=args.f_max,
            reference_frequency=50.0,
            approximant=approx,
            parameters=DEFAULT_BBH_PARAMETERS,
            static_parameters={"geocent_time": trigger_time},
        )
        t_lal = Template(backend="lal", n_jobs=args.lal_jobs, **common)
        t_rip = Template(
            backend="ripple", gpu=use_gpu, x64=not args.float32, **common
        )

        # Quick accuracy check on 1 precessing sample
        p0 = _make_batch(1)
        if approx == "IMRPhenomXAS":
            p0[:, 10] = 1.0
            p0[:, 11] = -1.0
            p0[:, 12:14] = 0.0
        h_lal = t_lal.make_injections_to_ifo_batch(p0)
        h_rip = t_rip.make_injections_to_ifo_batch(p0)
        mm = max(_mismatch(h_lal[0, j], h_rip[0, j]) for j in range(len(detectors)))
        print(f"  max detector mismatch vs LAL: {mm:.3e}")

        # Build synthetic data/PSD for end-to-end likelihood benchmark
        f_m = t_lal.frequency_array_masked()
        psd = np.full((len(detectors), f_m.size), 1e-46, dtype=float)
        like_kw = dict(
            data=h_lal[0],
            f=f_m,
            ifos_list=detectors,
            noise=psd,
            nsegs=2,
            gpu=use_gpu,
            time_bounds=(trigger_time - 0.05, trigger_time + 0.05),
            time_reference=trigger_time,
            time_fs=8192.0,
        )
        ll_lal = GWLikelihoods(template=t_lal, **like_kw)
        ll_rip = GWLikelihoods(template=t_rip, **like_kw)

        for n in args.batches:
            thetas = _make_batch(n)
            if approx == "IMRPhenomXAS":
                thetas[:, 10] = 1.0
                thetas[:, 11] = -1.0
                thetas[:, 12:14] = 0.0
            hyp_thetas = np.hstack([thetas, np.tile([5.0, 5.0, 2.0, 2.0], (n, 1))])

            _, t_wf_lal, _ = _time_fn(
                lambda th=thetas: t_lal.make_injections_to_ifo_batch(th),
                n_repeats=args.repeats,
            )
            jit_wf, t_wf_rip, _ = _time_fn(
                lambda th=thetas: t_rip.make_injections_to_ifo_batch(
                    th, on_device=t_rip.supports_device_batch
                ),
                n_repeats=args.repeats,
            )
            _, t_gt_lal, g_lal = _time_fn(
                lambda th=thetas: ll_lal.gaussian_timemarg(th),
                n_repeats=args.repeats,
            )
            _, t_gt_rip, g_rip = _time_fn(
                lambda th=thetas: ll_rip.gaussian_timemarg(th),
                n_repeats=args.repeats,
            )
            _, t_ht_rip, _ = _time_fn(
                lambda th=hyp_thetas: ll_rip.hyperbolic_timemarg(th),
                n_repeats=args.repeats,
            )
            max_dlogl = float(np.max(np.abs(g_lal - g_rip)))
            print(
                f"  N={n:4d} | wf: LAL={t_wf_lal*1e3:7.2f} ms vs Ripple={t_wf_rip*1e3:7.2f} ms "
                f"({t_wf_lal/t_wf_rip:5.2f}x, jit={jit_wf:.2f}s) | "
                f"gauss_tm: LAL={t_gt_lal*1e3:7.2f} ms vs Ripple={t_gt_rip*1e3:7.2f} ms "
                f"({t_gt_lal/t_gt_rip:5.2f}x, max|dlogL|={max_dlogl:.2e}) | "
                f"hyp_tm(Ripple)={t_ht_rip*1e3:7.2f} ms"
            )
        print()


if __name__ == "__main__":
    main()

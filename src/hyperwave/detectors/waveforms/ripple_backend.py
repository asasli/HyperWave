"""JAX / ``ripplegw`` frequency-domain CBC waveform backend (batched, optional).

``RippleWaveform`` evaluates a whole batch of frequency-domain CBC polarisations
in a single ``jax.jit`` + ``jax.vmap`` call on CPU or GPU via ``ripplegw``
(Edwards et al. 2024; Ng et al. 2026). Compared to the experimental ``ml4gw``
backend, ``ripplegw`` natively operates in the frequency domain, matches
``lalsimulation`` phase and time conventions directly (zero phase/time-offset
patches needed), supports sparse/non-uniform frequency grids (``sequence=True``
for relative binning), and covers modern precessing higher-mode models such as
``IMRPhenomXPHM``, ``IMRPhenomXP``, ``IMRPhenomXAS``, ``IMRPhenomXHM``,
``IMRPhenomPv2``, ``IMRPhenomD``, and NRTidal/TaylorF2 models.

When ``gpu=True`` and CuPy/CUDA are active, :meth:`polarizations_active`
returns raw JAX GPU arrays so :class:`~hyperwave.detectors.waveforms.Template`
and :class:`~hyperwave.likelihoods.GWLikelihoods` can transfer them zero-copy
into CuPy via DLPack without a host round-trip.
"""

from __future__ import annotations

import numpy as np

from ...ripple import require_ripple_modules, resolve_jax_device
from .base import WaveformBackend, normalize_intrinsic_batch

# lal.MTSUN_SI = G * M_sun / c^3 [seconds], matched to 1e-21 for exact
# parity with XLALSimInspiralTransformPrecessingNewInitialConditions.
_MTSUN_SI = 4.9254909476412675e-6

# Canonical FD CBC approximants provided by ripplegw >= 0.5.0.
RIPPLE_APPROXIMANTS = (
    "IMRPhenomD",
    "IMRPhenomD_NRTidalv2",
    "IMRPhenomHM",
    "IMRPhenomNSBH",
    "IMRPhenomPv2",
    "IMRPhenomPv2_NRTidalv2",
    "IMRPhenomXAS",
    "IMRPhenomXAS_NRTidalv3",
    "IMRPhenomXHM",
    "IMRPhenomXP",
    "IMRPhenomXPHM",
    "IMRPhenomXP_NRTidalv3",
    "TaylorF2",
)


def bilby_spins_to_lalsim_jax(
    jnp,
    theta_jn,
    phi_jl,
    tilt_1,
    tilt_2,
    phi_12,
    a_1,
    a_2,
    mass_1,
    mass_2,
    f_ref,
    phase,
):
    """Pure-JAX vectorized port of ``SimInspiralTransformPrecessingNewInitialConditions``.

    Converts bilby/LALInference precessing spin angles and magnitudes into
    ``(iota, s1_x, s1_y, s1_z, s2_x, s2_y, s2_z)`` in the LAL radiation frame
    at ``f_ref``, matching ``lalsimulation`` to ~1e-15 without calling into C
    or requiring ``lalsimulation`` at runtime.
    """
    total_mass = mass_1 + mass_2
    eta = mass_1 * mass_2 / (total_mass * total_mass)
    v = jnp.cbrt(jnp.pi * total_mass * _MTSUN_SI * f_ref)
    l_mag = (mass_1 * mass_2 / v) * (1.0 + (1.5 + eta / 6.0) * v * v)

    s1_mag = a_1 * mass_1 * mass_1
    s2_mag = a_2 * mass_2 * mass_2
    s1x = s1_mag * jnp.sin(tilt_1)
    s1y = jnp.zeros_like(s1x)
    s1z = s1_mag * jnp.cos(tilt_1)
    s2x = s2_mag * jnp.sin(tilt_2) * jnp.cos(phi_12)
    s2y = s2_mag * jnp.sin(tilt_2) * jnp.sin(phi_12)
    s2z = s2_mag * jnp.cos(tilt_2)

    jx = s1x + s2x
    jy = s1y + s2y
    jz = l_mag + s1z + s2z
    j_mag = jnp.sqrt(jx * jx + jy * jy + jz * jz)
    theta_jl = jnp.arccos(jnp.clip(jz / jnp.maximum(j_mag, 1e-300), -1.0, 1.0))
    phi_j = jnp.arctan2(jy, jx)

    def _rot_z(ang, x, y, z):
        c, s = jnp.cos(ang), jnp.sin(ang)
        return c * x - s * y, s * x + c * y, z

    def _rot_y(ang, x, y, z):
        c, s = jnp.cos(ang), jnp.sin(ang)
        return c * x + s * z, y, -s * x + c * z

    def _to_j_frame(x, y, z):
        x, y, z = _rot_z(-phi_j, x, y, z)
        x, y, z = _rot_y(-theta_jl, x, y, z)
        return _rot_z(phi_jl + 0.5 * jnp.pi, x, y, z)

    zeros = jnp.zeros_like(l_mag)
    lx, ly, lz = _to_j_frame(zeros, zeros, l_mag)
    s1x, s1y, s1z = _to_j_frame(s1x, s1y, s1z)
    s2x, s2y, s2z = _to_j_frame(s2x, s2y, s2z)

    lhx, lhy, lhz = lx / l_mag, ly / l_mag, lz / l_mag
    nx = jnp.sin(theta_jn)
    ny = jnp.zeros_like(nx)
    nz = jnp.cos(theta_jn)
    ndotl = nx * lhx + ny * lhy + nz * lhz
    iota = jnp.arccos(jnp.clip(ndotl, -1.0, 1.0))

    npx = nx - ndotl * lhx
    npy = ny - ndotl * lhy
    npz = nz - ndotl * lhz
    np_norm = jnp.sqrt(npx * npx + npy * npy + npz * npz)
    safe_norm = jnp.where(np_norm > 1e-15, np_norm, 1.0)
    xhx = jnp.where(np_norm > 1e-15, npx / safe_norm, 1.0)
    xhy = jnp.where(np_norm > 1e-15, npy / safe_norm, 0.0)
    xhz = jnp.where(np_norm > 1e-15, npz / safe_norm, 0.0)
    yhx = lhy * xhz - lhz * xhy
    yhy = lhz * xhx - lhx * xhz
    yhz = lhx * xhy - lhy * xhx

    ang = phase - 0.5 * jnp.pi
    ca, sa = jnp.cos(ang), jnp.sin(ang)
    xrx = ca * xhx + sa * yhx
    xry = ca * xhy + sa * yhy
    xrz = ca * xhz + sa * yhz
    yrx = -sa * xhx + ca * yhx
    yry = -sa * xhy + ca * yhy
    yrz = -sa * xhz + ca * yhz

    inv_m1_2 = 1.0 / (mass_1 * mass_1)
    inv_m2_2 = 1.0 / (mass_2 * mass_2)
    s1x_o = (s1x * xrx + s1y * xry + s1z * xrz) * inv_m1_2
    s1y_o = (s1x * yrx + s1y * yry + s1z * yrz) * inv_m1_2
    s1z_o = (s1x * lhx + s1y * lhy + s1z * lhz) * inv_m1_2
    s2x_o = (s2x * xrx + s2y * xry + s2z * xrz) * inv_m2_2
    s2y_o = (s2x * yrx + s2y * yry + s2z * yrz) * inv_m2_2
    s2z_o = (s2x * lhx + s2y * lhy + s2z * lhz) * inv_m2_2

    aligned = (
        ((a_1 == 0.0) | (tilt_1 == 0.0) | (tilt_1 == jnp.pi))
        & ((a_2 == 0.0) | (tilt_2 == 0.0) | (tilt_2 == jnp.pi))
    )
    iota = jnp.where(aligned, theta_jn, iota)
    s1x_o = jnp.where(aligned, 0.0, s1x_o)
    s1y_o = jnp.where(aligned, 0.0, s1y_o)
    s1z_o = jnp.where(aligned, a_1 * jnp.cos(tilt_1), s1z_o)
    s2x_o = jnp.where(aligned, 0.0, s2x_o)
    s2y_o = jnp.where(aligned, 0.0, s2y_o)
    s2z_o = jnp.where(aligned, a_2 * jnp.cos(tilt_2), s2z_o)
    return iota, s1x_o, s1y_o, s1z_o, s2x_o, s2y_o, s2z_o


_RIPPLE_INPUT_KEYS = (
    "mass_1",
    "mass_2",
    "luminosity_distance",
    "theta_jn",
    "phase",
    "a_1",
    "a_2",
    "tilt_1",
    "tilt_2",
    "phi_12",
    "phi_jl",
    "lambda_1",
    "lambda_2",
)


def _compile_ripple_batch_kernel(
    jax, jnp, wf, f_active, f_ref, is_precessing, param_names
):
    def _single(row):
        (
            mass_1,
            mass_2,
            luminosity_distance,
            theta_jn,
            phase,
            a_1,
            a_2,
            tilt_1,
            tilt_2,
            phi_12,
            phi_jl,
            lambda_1,
            lambda_2,
        ) = row
        total_mass = mass_1 + mass_2
        chirp_mass = (mass_1 * mass_2) ** 0.6 / total_mass**0.2
        eta = jnp.clip(mass_1 * mass_2 / (total_mass * total_mass), 0.0, 0.25)

        if is_precessing:
            iota, s1_x, s1_y, s1_z, s2_x, s2_y, s2_z = bilby_spins_to_lalsim_jax(
                jnp,
                theta_jn,
                phi_jl,
                tilt_1,
                tilt_2,
                phi_12,
                a_1,
                a_2,
                mass_1,
                mass_2,
                f_ref,
                phase,
            )
        else:
            iota = theta_jn
            s1_x = jnp.zeros_like(a_1)
            s1_y = jnp.zeros_like(a_1)
            s1_z = a_1 * jnp.cos(tilt_1)
            s2_x = jnp.zeros_like(a_2)
            s2_y = jnp.zeros_like(a_2)
            s2_z = a_2 * jnp.cos(tilt_2)

        all_params = {
            "M_c": chirp_mass,
            "eta": eta,
            "s1_x": s1_x,
            "s1_y": s1_y,
            "s1_z": s1_z,
            "s2_x": s2_x,
            "s2_y": s2_y,
            "s2_z": s2_z,
            "d_L": luminosity_distance,
            "phase_c": phase,
            "iota": iota,
            "lambda_1": lambda_1,
            "lambda_2": lambda_2,
        }
        call_params = {k: all_params[k] for k in param_names}
        strain = wf(f_active, call_params)
        return strain["p"], strain["c"]

    return jax.jit(jax.vmap(_single, in_axes=0))


class RippleWaveform(WaveformBackend):
    """Batched JAX / ``ripplegw`` frequency-domain CBC waveform generator.

    Parameters
    ----------
    frequency_array : array_like
        Full 1-D frequency grid in Hz (uniform or sparse/non-uniform when
        ``sequence=True``).
    approximant : str, default ``"IMRPhenomXPHM"``
        Any frequency-domain CBC model registered in ``ripplegw`` (see
        :data:`RIPPLE_APPROXIMANTS` or ``ripplegw.list_waveforms(source_type="cbc", domain="FD")``).
    reference_frequency : float, default 50.0
        Reference frequency in Hz.
    minimum_frequency : float, default 20.0
        Lower active frequency bound in Hz (bins below are zeroed).
    maximum_frequency : float, optional
        Upper active frequency bound in Hz (defaults to ``frequency_array[-1]``).
    gpu : bool, default False
        Run on a JAX GPU device when available (falls back to CPU with a
        warning otherwise).
    jax_device : str or jax.Device, optional
        Explicit JAX device override (e.g. ``"cpu"``, ``"gpu:0"``).
    x64 : bool, default True
        Use float64/complex128 precision in JAX (recommended for phase accuracy).
    sequence : bool, default False
        Accepted for parity with :class:`~hyperwave.detectors.waveforms.LALWaveform`;
        ``ripplegw`` natively evaluates on arbitrary frequency arrays.
    waveform_kwargs : dict, optional
        Extra keyword arguments forwarded to ``ripplegw.waveform(approximant, ...)``.
    """

    def __init__(
        self,
        frequency_array,
        approximant="IMRPhenomXPHM",
        reference_frequency=50.0,
        minimum_frequency=20.0,
        maximum_frequency=None,
        *,
        gpu=False,
        jax_device=None,
        x64=True,
        sequence=False,
        waveform_kwargs=None,
    ):
        self._modules = require_ripple_modules(x64=bool(x64))
        jax = self._modules.jax
        jnp = self._modules.jnp
        ripplegw = self._modules.ripplegw

        self.frequency_array = np.asarray(frequency_array, dtype=float)
        self.approximant_name = str(approximant).strip("'\"")
        self.reference_frequency = float(reference_frequency)
        self.minimum_frequency = float(minimum_frequency)
        self.maximum_frequency = (
            float(self.frequency_array[-1])
            if maximum_frequency is None
            else float(maximum_frequency)
        )
        self.sequence = bool(sequence)
        self.x64 = bool(x64)
        self._dtype = jnp.float64 if self.x64 else jnp.float32

        available = ripplegw.list_waveforms(source_type="cbc", domain="FD")
        if self.approximant_name not in available:
            raise ValueError(
                f"ripplegw FD CBC backend does not implement {self.approximant_name!r}. "
                f"Available approximants: {available}. "
                "Use the 'lal' backend for other approximants."
            )

        wf_kw = dict(waveform_kwargs or {})
        wf_kw.setdefault("f_ref", self.reference_frequency)
        self._waveform = ripplegw.waveform(self.approximant_name, **wf_kw)
        self._metadata = ripplegw.get_waveform_metadata(self.approximant_name)
        self._is_precessing = bool(self._metadata.get("is_precessing", False))
        self._param_names = tuple(self._waveform.parameter_names)

        self._device = resolve_jax_device(gpu=bool(gpu), device=jax_device)
        self._is_gpu = self._device.platform == "gpu"

        self._bounds = (self.frequency_array >= self.minimum_frequency) & (
            self.frequency_array <= self.maximum_frequency
        )
        # Active frequencies only — avoids f=0 singularities and wasted compute
        # outside [minimum_frequency, maximum_frequency].
        f_active = self.frequency_array[self._bounds]
        self._f_active_dev = jax.device_put(
            jnp.asarray(f_active, dtype=self._dtype), self._device
        )

        self._batch_fn = _compile_ripple_batch_kernel(
            jax,
            jnp,
            self._waveform,
            self._f_active_dev,
            self.reference_frequency,
            self._is_precessing,
            self._param_names,
        )

    @property
    def device(self):
        """Resolved ``jax.Device`` executing this waveform backend."""
        return self._device

    @property
    def is_gpu(self) -> bool:
        """``True`` when this backend executes on a JAX GPU device."""
        return self._is_gpu

    def polarizations_active(self, params, *, on_device: bool = False):
        """Return ``(h_plus, h_cross)`` on the active band ``frequency_array[bounds]``.

        Parameters
        ----------
        params : dict
            Batched bilby/lalsimulation intrinsic parameters.
        on_device : bool, default False
            When ``True``, return the raw JAX arrays on :attr:`device` (zero
            host copy on GPU, ready for DLPack handoff to CuPy). When ``False``,
            return host NumPy arrays.

        Returns
        -------
        hp, hc : array of shape ``(N, n_active)``
        """
        jax = self._modules.jax

        keys = list(params)
        n = max((np.asarray(params[k]).size for k in keys), default=1) if keys else 1
        batch = normalize_intrinsic_batch(params, n)

        np_dtype = np.float64 if self.x64 else np.float32
        packed = np.empty((n, len(_RIPPLE_INPUT_KEYS)), dtype=np_dtype)
        for col, k in enumerate(_RIPPLE_INPUT_KEYS):
            packed[:, col] = batch[k]
        packed_dev = jax.device_put(packed, self._device)
        hp_dev, hc_dev = self._batch_fn(packed_dev)
        if on_device:
            return hp_dev, hc_dev
        return np.asarray(hp_dev), np.asarray(hc_dev)

    def polarizations(self, params):
        """Return full-grid ``(h_plus, h_cross)`` of shape ``(N, n_freq)`` (NumPy)."""
        hp_active, hc_active = self.polarizations_active(params, on_device=False)
        n = hp_active.shape[0]
        n_freq = len(self.frequency_array)
        out_dtype = np.complex128 if self.x64 else np.complex64
        if np.all(self._bounds):
            return (
                np.asarray(hp_active, dtype=out_dtype),
                np.asarray(hc_active, dtype=out_dtype),
            )
        hp = np.zeros((n, n_freq), dtype=out_dtype)
        hc = np.zeros((n, n_freq), dtype=out_dtype)
        hp[:, self._bounds] = hp_active
        hc[:, self._bounds] = hc_active
        return hp, hc


__all__ = [
    "RIPPLE_APPROXIMANTS",
    "RippleWaveform",
    "bilby_spins_to_lalsim_jax",
]

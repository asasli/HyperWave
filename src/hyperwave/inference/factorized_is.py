"""Factorized importance sampler for fast, glitch-robust gravitational-wave PE.

Ported from the HERON-BNS network-free factorized posterior sampler into
HyperWave, supporting both binary neutron stars (with tidal deformabilities)
and binary black holes (without tides), optional GPU acceleration via PyTorch,
direct weighting against :class:`~hyperwave.likelihoods.GWLikelihoods`
(``gaussian`` and ``hyperbolic_classic`` with ``shape_per_detector=True``),
and exact Bayesian evidence plus hyperbolic-vs-Gaussian Bayes factors from the
same sample set.

Algorithm overview (all stages carry explicit normalized proposal densities):

1. **Intrinsic pool.** Adaptive defensive Student-t importance sampling (or
   tempered SMC) over ``(delta_chirp_mass, mass_ratio, chi_eff[, lambda_tilde])``
   towards ``t(v) = pi_int(v) * exp(beta * S(v) / 2)``, where ``S(v)`` is the
   sum of per-detector matched-filter peak SNR^2. Also yields an unbiased
   estimate of the normalizing constant ``ln Z_t = ln int t(v) dv``.
2. **Atoms & rejuvenation.** ``K`` intrinsic atoms resampled from the pool and
   optionally rejuvenated by ``t``-invariant Metropolis random-walk moves.
3. **Extrinsic quadrature.** Atoms are grouped by per-detector arrival-time
   lags; each group builds a BAYESTAR-like coherent sky/time/orientation/distance
   quadrature ``Q_0`` (with optional lag-envelope max-pooling to prevent ring
   support holes).
4. **Per-atom refinement.** Multiple-try importance resampling of extrinsic
   candidates per atom under its own coherent factorized likelihood ``g``,
   producing exact unbiased proposal weights.
5. **Exact reweighting, evidence & Bayes factor.** Final importance weights
   against either compressed heterodyned bins or a full HyperWave
   :class:`~hyperwave.likelihoods.GWLikelihoods` instance, for both Gaussian
   and per-detector/per-band hyperbolic likelihoods (two-pass zoomed
   :class:`ShapeProposal` over ``(alpha, delta)``). Evidence is computed as

   .. math::

       \\ln \\hat{Z} = \\ln \\hat{Z}_t + \\mathrm{logmeanexp}(\\ln \\tilde{w})

   including the exact prior normalizations (parameters, shape prior, and
   optional optimal-SNR selection truncation), with uncertainty
   ``sigma(ln Z) = sqrt(max(1/ESS - 1/K, 0) + sigma(ln Z_t)^2)`` and paired
   Bayes factor ``ln B_{hyp/gauss} = ln Z_hyp - ln Z_gauss`` on the identical
   whitened-data normalization.

PyTorch (``torch``) is an optional dependency imported lazily when running the
sampler. ``healpy`` is also optional: NESTED HEALPix pixels are used when
installed, falling back automatically to an exact equal-area ``(phi, sin_dec)``
grid otherwise.
"""

from __future__ import annotations

import copy
import importlib.util
import time
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np
from scipy.special import gammaln, i0e, kve, logsumexp

from ..detectors.geometry import (
    SPEED_OF_LIGHT,
    get_detector,
    greenwich_mean_sidereal_time,
)

MTSUN_SI = 4.925490947641267e-6
PC_SI = 3.0856775814913674e16
TAYLORF2_ORDERS = 16  # PN_PHASING_SERIES_MAX_ORDER + 1

BNS_PARAM_NAMES = (
    "delta_chirp_mass",
    "mass_ratio",
    "chi_1",
    "chi_2",
    "lambda_tilde",
    "luminosity_distance",
    "cos_inclination",
    "phi",
    "sin_dec",
    "psi",
    "delta_tc",
)

BBH_PARAM_NAMES = (
    "delta_chirp_mass",
    "mass_ratio",
    "chi_1",
    "chi_2",
    "luminosity_distance",
    "cos_inclination",
    "phi",
    "sin_dec",
    "psi",
    "delta_tc",
)

DEFAULT_ALPHA_RANGE = (1e-4, 30.0)
DEFAULT_DELTA_RANGE = (1e-4, 3000.0)


# ---------------------------------------------------------------------------
# Optional dependency probes
# ---------------------------------------------------------------------------


def factorized_is_available() -> bool:
    """Return ``True`` when PyTorch is importable for the factorized IS."""
    return importlib.util.find_spec("torch") is not None


def _require_torch():
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - optional dep
        raise ImportError(
            "PyTorch ('torch') is required for the factorized importance sampler. "
            "Install it with `pip install torch` or `pip install hyperwave[factorized]`."
        ) from exc
    return torch


def _has_healpy() -> bool:
    return importlib.util.find_spec("healpy") is not None


# ---------------------------------------------------------------------------
# Physical & waveform helper functions
# ---------------------------------------------------------------------------


def component_masses(delta_chirp_mass, mass_ratio, chirp_mass_ref):
    """Map ``(delta_chirp_mass, q, mc_ref)`` to ``(m1, m2, chirp_mass)``."""
    chirp_mass = float(chirp_mass_ref) + np.asarray(delta_chirp_mass, dtype=float)
    q = np.asarray(mass_ratio, dtype=float)
    m1 = chirp_mass * (1.0 + q) ** 0.2 / q**0.6
    return m1, q * m1, chirp_mass


def lambda_tilde(m1, m2, l1, l2):
    """Combined tidal deformability :math:`\\tilde{\\Lambda}` (Flanagan & Hinderer)."""
    m1 = np.asarray(m1, dtype=float)
    m2 = np.asarray(m2, dtype=float)
    return (
        16.0
        / 13.0
        * ((m1 + 12.0 * m2) * m1**4 * l1 + (m2 + 12.0 * m1) * m2**4 * l2)
        / (m1 + m2) ** 5
    )


def deformabilities(lt, m1, m2, split=None, lambda_max: float = 3000.0):
    """Map ``lambda_tilde`` to component ``(lambda_1, lambda_2)``.

    With ``split=None`` both deformabilities are equal. With ``split`` in
    ``[0, 1]`` the point is placed at that fraction of the conditional uniform
    segment ``{lambda_tilde fixed, 0 <= lambda_1, lambda_2 <= lambda_max}``.
    """
    a1 = lambda_tilde(m1, m2, 1.0, 0.0)
    a2 = lambda_tilde(m1, m2, 0.0, 1.0)
    lt_arr = np.asarray(lt, dtype=float)
    if split is None:
        val = lt_arr / (a1 + a2)
        return val, val
    low = np.maximum(0.0, (lt_arr - a2 * lambda_max) / a1)
    high = np.minimum(lambda_max, lt_arr / a1)
    l1 = low + np.asarray(split, dtype=float) * (high - low)
    l2 = np.clip((lt_arr - a1 * l1) / a2, 0.0, lambda_max)
    return l1, l2


def spin_line(chi, q, chi_max: float):
    """Leading 1.5PN spin-orbit weights ``(c1, c2)`` and conditional line bounds.

    Returns ``(c1, c2, low, high)`` where ``chi_1 = chi + t * c2`` and
    ``chi_2 = chi - t * c1`` stays inside ``[-chi_max, chi_max]^2`` for
    ``t in [low, high]``. The transformation ``(chi, t) -> (chi_1, chi_2)``
    has unit Jacobian since ``c1 + c2 = 1``.
    """
    x1 = 1.0 / (1.0 + np.asarray(q, dtype=float))
    a = 113.0 * x1**2 + 75.0 * x1 * (1.0 - x1)
    b = 113.0 * (1.0 - x1) ** 2 + 75.0 * x1 * (1.0 - x1)
    c1, c2 = a / (a + b), b / (a + b)
    chi_arr = np.asarray(chi, dtype=float)
    low = np.maximum((-chi_max - chi_arr) / c2, (chi_arr - chi_max) / c1)
    high = np.minimum((chi_max - chi_arr) / c2, (chi_arr + chi_max) / c1)
    return c1, c2, low, high


def reference_phase(frequencies, chirp_mass: float) -> np.ndarray:
    """2PN equal-mass non-spinning TaylorF2 reference phase [rad]."""
    f = np.asarray(frequencies, dtype=float)
    eta = 0.25
    v = (np.pi * float(chirp_mass) * eta ** (-0.6) * MTSUN_SI * f) ** (1.0 / 3.0)
    return (
        3.0
        / (128.0 * eta * v**5)
        * (
            1.0
            + (20.0 / 9.0) * (743.0 / 336.0 + 11.0 / 4.0 * eta) * v**2
            - 16.0 * np.pi * v**3
            + 10.0
            * (3058673.0 / 1016064.0 + 5429.0 / 1008.0 * eta + 617.0 / 144.0 * eta**2)
            * v**4
        )
    )


def adaptive_bin_edges(
    frequencies: np.ndarray,
    f_min: float,
    f_max: float,
    n_bins: int,
    weights: tuple[float, float, float] = (0.4, 0.2, 0.4),
) -> np.ndarray:
    """Choose Fourier-index bin edges uniform in PN phase measures.

    If the number of Fourier bins in ``[f_min, f_max]`` is ``<= n_bins``, every
    Fourier bin is kept individually (zero compression).
    """
    freqs = np.asarray(frequencies, dtype=float)
    lo = int(np.searchsorted(freqs, float(f_min), side="left"))
    hi = int(np.searchsorted(freqs, float(f_max), side="right"))
    lo = max(lo, 1 if freqs[0] <= 0.0 else 0)
    hi = min(hi, freqs.size)
    if hi - lo <= 0:
        raise ValueError(f"Empty frequency band [{f_min}, {f_max}] for provided grid.")
    if hi - lo <= int(n_bins):
        return np.arange(lo, hi + 1, dtype=np.int64)
    f = freqs[lo:hi]
    measure = np.zeros(len(f), dtype=float)
    for weight, g in zip(weights, (-f ** (-5.0 / 3.0), -1.0 / f, f)):
        span = g[-1] - g[0]
        if span > 0.0:
            measure += float(weight) * (g - g[0]) / span
    edges = lo + np.searchsorted(measure, np.linspace(0.0, measure[-1], int(n_bins) + 1))
    edges[0], edges[-1] = lo, hi
    for i in range(1, int(n_bins)):
        edges[i] = max(edges[i], edges[i - 1] + 1)
    for i in range(int(n_bins) - 1, 0, -1):
        edges[i] = min(edges[i], edges[i + 1] - 1)
    return edges.astype(np.int64)


def amplitude_scale(chirp_mass):
    """Face-on Newtonian amplitude scale at 1 Mpc: ``|h+| = scale * f^(-7/6) / d_Mpc``."""
    return (
        np.sqrt(5.0 / 24.0)
        * np.pi ** (-2.0 / 3.0)
        * SPEED_OF_LIGHT
        / (1e6 * PC_SI)
        * (np.asarray(chirp_mass, dtype=float) * MTSUN_SI) ** (5.0 / 6.0)
    )


# ---------------------------------------------------------------------------
# Detector geometry (HyperWave LAL-backed, zero ml4gw dependency)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=None)
def _detector_geometry(ifos: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Return cached ``(tensors (D, 3, 3), vertices (D, 3))`` via HyperWave's Detector."""
    dets = [get_detector(ifo) for ifo in ifos]
    tensors = np.stack([d.detector_tensor for d in dets], axis=0).astype(np.float64)
    vertices = np.stack([d.vertex for d in dets], axis=0).astype(np.float64)
    return tensors, vertices


def antenna_grid_numpy(
    phi: np.ndarray,
    sin_dec: np.ndarray,
    ifos: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorised ``(F_plus, F_cross, delays)`` at ``psi = 0`` for Earth-fixed ``phi = ra - GMST``.

    Matches :class:`hyperwave.detectors.geometry.Detector` bit-for-bit.
    Returns arrays of shape ``(n_det, len(phi))``.
    """
    tensors, vertices = _detector_geometry(tuple(ifos))
    phi = np.asarray(phi, dtype=float)
    sin_dec = np.asarray(sin_dec, dtype=float)
    gha = -phi
    cd = np.sqrt(np.clip(1.0 - sin_dec**2, 0.0, None))
    sg, cg = np.sin(gha), np.cos(gha)
    zero = np.zeros_like(phi)
    x = np.array([-sg, -cg, zero])
    y = np.array([-cg * sin_dec, sg * sin_dec, cd])
    plus = np.einsum("ip,dij,jp->dp", x, tensors, x) - np.einsum("ip,dij,jp->dp", y, tensors, y)
    cross = np.einsum("ip,dij,jp->dp", x, tensors, y) + np.einsum("ip,dij,jp->dp", y, tensors, x)
    delays = -vertices @ np.array([cd * cg, -cd * sg, sin_dec]) / SPEED_OF_LIGHT
    return plus, cross, delays


def _antenna_grid_torch(sky_phi, sin_dec, tensors, vertices):
    """PyTorch counterpart of :func:`antenna_grid_numpy` for arbitrary broadcast shapes."""
    torch = _require_torch()
    cd = torch.sqrt((1.0 - sin_dec**2).clamp_min(0.0))
    sg, cg = torch.sin(-sky_phi), torch.cos(-sky_phi)
    zero = torch.zeros_like(sg)
    x = torch.stack([-sg, -cg, zero])
    y = torch.stack([-cg * sin_dec, sg * sin_dec, cd])
    plus = torch.einsum("i...,dij,j...->d...", x, tensors, x) - torch.einsum(
        "i...,dij,j...->d...", y, tensors, y
    )
    cross = torch.einsum("i...,dij,j...->d...", x, tensors, y) + torch.einsum(
        "i...,dij,j...->d...", y, tensors, x
    )
    delays = (
        -torch.einsum("di,i...->d...", vertices, torch.stack([cd * cg, -cd * sg, sin_dec]))
        / SPEED_OF_LIGHT
    )
    return plus, cross, delays


# ---------------------------------------------------------------------------
# Phasing engines (TaylorF2 matrix-product & general LAL FD sequence)
# ---------------------------------------------------------------------------


def taylorf2_coefficients(m1, m2, chi1, chi2, lambda1, lambda2) -> np.ndarray:
    """LAL TaylorF2 phasing coefficients, shape ``(N, 3, 16)``."""
    import lal
    import lalsimulation as ls

    cols = np.broadcast_arrays(
        *[np.atleast_1d(np.asarray(a, dtype=float)) for a in (m1, m2, chi1, chi2, lambda1, lambda2)]
    )
    out = np.empty((len(cols[0]), 3, TAYLORF2_ORDERS), dtype=float)
    for k, (a, b, s1, s2, l1, l2) in enumerate(zip(*cols)):
        extra = lal.CreateDict()
        if l1 != 0.0 or l2 != 0.0:
            ls.SimInspiralWaveformParamsInsertTidalLambda1(extra, float(l1))
            ls.SimInspiralWaveformParamsInsertTidalLambda2(extra, float(l2))
            ls.SimInspiralSetQuadMonParamsFromLambdas(extra)
        series = ls.SimInspiralTaylorF2AlignedPhasing(
            float(a), float(b), float(s1), float(s2), extra
        )
        out[k, 0], out[k, 1], out[k, 2] = series.v, series.vlogv, series.vlogvsq
    return out


class TaylorF2Phase:
    """Batched TaylorF2 phase ``Psi(f)`` via LAL coefficients + single matrix product."""

    def __init__(self, frequencies: np.ndarray, device: str = "cpu"):
        torch = _require_torch()
        third = np.log(np.pi * MTSUN_SI * np.asarray(frequencies, dtype=float)) / 3.0
        powers = np.exp(np.outer(third, np.arange(TAYLORF2_ORDERS) - 5))
        basis = np.concatenate(
            [powers, powers * third[:, None], powers * third[:, None] ** 2], axis=1
        )
        self.basis = torch.tensor(basis, dtype=torch.float64, device=device)
        self.device = device

    @staticmethod
    def weights(m1, m2, chi1, chi2, lambda1, lambda2) -> np.ndarray:
        c = taylorf2_coefficients(m1, m2, chi1, chi2, lambda1, lambda2)
        m = np.log(np.atleast_1d(np.asarray(m1, dtype=float) + np.asarray(m2, dtype=float))) / 3.0
        m = np.broadcast_to(m, (len(c),))[:, None]
        scale = np.exp(m * (np.arange(TAYLORF2_ORDERS) - 5))
        a, b, q = c[:, 0], c[:, 1], c[:, 2]
        return np.concatenate(
            [(a + b * m + q * m**2) * scale, (b + 2.0 * q * m) * scale, q * scale],
            axis=1,
        )

    def __call__(self, m1, m2, chi1, chi2, lambda1, lambda2):
        torch = _require_torch()
        w = torch.tensor(
            self.weights(m1, m2, chi1, chi2, lambda1, lambda2),
            dtype=torch.float64,
            device=self.device,
        )
        return w @ self.basis.T


class LALPhase:
    """Any aligned-spin LAL FD approximant represented as ``Psi(f) + i ln a(f)``.

    Evaluates ``SimInspiralChooseFDWaveformSequence`` on ``~180`` spline nodes
    (when ``nodes=True`` and ``len(frequencies) > 256``) or directly at every
    frequency edge (when ``nodes=False``), unwrapping phase against TaylorF2
    and tracking the amplitude ratio ``a(f)`` relative to the Newtonian
    ``f^(-7/6)`` envelope.
    """

    def __init__(
        self,
        frequencies: np.ndarray,
        approximant: str = "IMRPhenomPv2_NRTidal",
        f_ref: float = 30.0,
        device: str = "cpu",
        cache: int = 50000,
        nodes: str | bool = "auto",
    ):
        import lalsimulation as ls

        self.edges = np.asarray(frequencies, dtype=float)
        self.name = str(approximant).strip("'\"")
        self.approximant = ls.GetApproximantFromString(self.name)
        self.f_ref = float(f_ref)
        self.device = device
        use_nodes = (len(self.edges) > 256) if nodes == "auto" else bool(nodes)
        lo, hi = float(self.edges[0]), float(self.edges[-1])
        self.f = (
            np.unique(np.concatenate([np.linspace(lo, hi, 128), np.geomspace(lo, hi, 48)]))
            if use_nodes
            else self.edges
        )
        self.interpolate = use_nodes
        self.taylorf2 = TaylorF2Phase(self.f, "cpu")
        self.taylorf2_edges = TaylorF2Phase(self.edges, "cpu") if use_nodes else self.taylorf2
        self.newtonian = self.f ** (-7.0 / 6.0)
        self._spline_matrix = None
        if self.interpolate:
            from scipy.interpolate import CubicSpline

            self._spline_matrix = CubicSpline(self.f, np.eye(len(self.f)), axis=0)(self.edges).T
        self._sequence = None
        self.cache: dict[bytes, np.ndarray] = {}
        self.size = int(cache)

    def one(self, m1, m2, chi1, chi2, lambda1, lambda2, psi_tf2):
        """Return ``(Psi - Psi_TF2, amplitude_ratio)`` on ``self.f``."""
        import lal
        import lalsimulation as ls

        extra = lal.CreateDict()
        if lambda1 != 0.0 or lambda2 != 0.0:
            ls.SimInspiralWaveformParamsInsertTidalLambda1(extra, float(lambda1))
            ls.SimInspiralWaveformParamsInsertTidalLambda2(extra, float(lambda2))
        if self._sequence is None:
            self._sequence = lal.CreateREAL8Sequence(len(self.f))
            self._sequence.data = self.f
        hp, _ = ls.SimInspiralChooseFDWaveformSequence(
            0.0,
            float(m1) * lal.MSUN_SI,
            float(m2) * lal.MSUN_SI,
            0.0,
            0.0,
            float(chi1),
            0.0,
            0.0,
            float(chi2),
            self.f_ref,
            1e6 * lal.PC_SI,
            0.0,
            extra,
            self.approximant,
            self._sequence,
        )
        h = hp.data.data
        magnitude = np.abs(h)
        live = magnitude > 0.0
        delta = np.zeros(len(self.f), dtype=float)
        if live.all():
            delta = -np.unwrap(np.angle(h * np.exp(1j * psi_tf2)))
        elif live.any():
            d = -np.unwrap(np.angle(h[live] * np.exp(1j * psi_tf2[live])))
            delta = np.interp(np.arange(len(self.f)), np.flatnonzero(live), d)
        chirp_mass = (m1 * m2) ** 0.6 / (m1 + m2) ** 0.2
        return delta, magnitude / (amplitude_scale(chirp_mass) * self.newtonian)

    def __call__(self, m1, m2, chi1, chi2, lambda1, lambda2):
        torch = _require_torch()
        cols = np.broadcast_arrays(
            *[
                np.atleast_1d(np.asarray(a, dtype=float))
                for a in (m1, m2, chi1, chi2, lambda1, lambda2)
            ]
        )
        rows = np.stack(cols, axis=1)
        out = np.empty((len(rows), len(self.edges)), dtype=np.complex128)
        missing = []
        for k, row in enumerate(rows):
            hit = self.cache.get(row.tobytes())
            if hit is None:
                missing.append(k)
            else:
                out[k] = hit
        if missing:
            sub = rows[missing].T
            psi = self.taylorf2(*sub).numpy()
            parts = [self.one(*rows[k], p) for k, p in zip(missing, psi)]
            delta = np.stack([d for d, _ in parts], axis=0)
            ratio = np.stack([a for _, a in parts], axis=0)
            if self.interpolate:
                delta = delta @ self._spline_matrix
                ratio = ratio @ self._spline_matrix
            full = (self.taylorf2_edges(*sub).numpy() + delta) + 1j * np.log(
                np.maximum(ratio, 1e-30)
            )
            if len(self.cache) + len(missing) > self.size:
                self.cache.clear()
            for k, val in zip(missing, full):
                out[k] = val
                self.cache[rows[k].tobytes()] = val
        return torch.tensor(out, dtype=torch.complex128, device=self.device)


def make_phase_engine(
    frequencies: np.ndarray,
    approximant: str = "TaylorF2",
    f_ref: float = 30.0,
    device: str = "cpu",
    nodes: str | bool = "auto",
):
    """Build either :class:`TaylorF2Phase` or :class:`LALPhase` for ``approximant``."""
    name = str(approximant).strip("'\"")
    if name == "TaylorF2":
        return TaylorF2Phase(frequencies, device=device)
    return LALPhase(frequencies, approximant=name, f_ref=f_ref, device=device, nodes=nodes)


# ---------------------------------------------------------------------------
# Hyperbolic density & zoomed noise-shape proposal
# ---------------------------------------------------------------------------


def hyperbolic2_logpdf(power, alpha, delta):
    """Closed-form normalized bivariate MVH log-density for complex-bin ``power = |r|^2``.

    Numerically stable into the Gaussian limit ``alpha, delta -> inf`` at fixed
    ``delta / alpha``, where it approaches ``-ln(2 pi sigma^2) - power / (2 sigma^2)``
    with ``sigma^2 = delta / alpha``.
    """
    x = alpha * delta
    return (
        1.5 * np.log(alpha / delta)
        - 0.5 * np.log(2.0 * np.pi)
        - np.log(2.0 * alpha)
        - 0.5 * np.log(np.pi / (2.0 * x))
        - np.log1p(1.0 / x)
        - alpha * power / (np.sqrt(delta**2 + power) + delta)
    )


def hyperbolic_mvh_logpdf(power, alpha, delta, d_real: int):
    """Normalized ``d_real``-dimensional symmetric MVH log-density.

    Uses the exact closed form when ``d_real == 2`` and cancellation-free
    ``kve`` otherwise.
    """
    if int(d_real) == 2:
        return hyperbolic2_logpdf(power, alpha, delta)
    lam = (d_real + 1.0) / 2.0
    x = alpha * delta
    kv_e = np.maximum(kve(lam, x), 1e-300)
    log_ke = np.log(kv_e)
    return (
        lam * np.log(alpha / delta)
        + 0.5 * (1.0 - d_real) * np.log(2.0 * np.pi)
        - np.log(2.0 * alpha)
        - log_ke
        - alpha * power / (np.sqrt(delta**2 + power) + delta)
    )


class ShapeProposal:
    """Variance-aligned log-space 2-D grid proposal for hyperbolic shapes ``(alpha, delta)``.

    For each ``(detector, band)`` (when ``d_real == 2``, i.e.
    ``shape_per_detector=True``) or each ``band`` (when shared across detectors),
    iteratively zooms a ``grid x grid`` mesh in ``(u, v) = (ln alpha, ln(delta / alpha))``
    (aligning the clean-noise Gaussian ridge ``delta = alpha`` onto ``v = 0``) onto
    the posterior bulk under the uniform ``(alpha, delta)`` shape prior (including
    the exact Jacobian ``|det d(alpha, delta)/d(u, v)| = alpha * delta = exp(2u + v)``).
    Samples are drawn uniformly in ``(u, v)`` inside each chosen cell, yielding an
    exact normalized proposal density ``log_q`` in ``(alpha, delta)``.
    """

    def __init__(
        self,
        power: np.ndarray,
        segment: np.ndarray,
        *,
        grid: int = 32,
        zooms: int = 4,
        drop: float = 14.0,
        box: Optional[np.ndarray] = None,
        keep: Optional[np.ndarray] = None,
        d_real: int = 2,
    ):
        power_arr = np.asarray(power, dtype=float)
        if power_arr.ndim == 1:
            power_arr = power_arr[None, :]
        seg = np.asarray(segment, dtype=np.int64)
        n_bands = int(seg.max()) + 1
        self.box0 = (
            np.array([DEFAULT_ALPHA_RANGE, DEFAULT_DELTA_RANGE], dtype=float)
            if box is None
            else np.asarray(box, dtype=float).copy()
        )
        self.d_real = int(d_real)
        keep_arr = (
            np.ones(power_arr.shape, dtype=bool)
            if keep is None
            else np.asarray(keep, dtype=bool)
        )
        if keep_arr.ndim == 1:
            keep_arr = keep_arr[None, :]

        a_lo, a_hi = max(float(self.box0[0, 0]), 1e-12), float(self.box0[0, 1])
        d_lo, d_hi = max(float(self.box0[1, 0]), 1e-12), float(self.box0[1, 1])
        uv_box0 = np.array(
            [[np.log(a_lo), np.log(a_hi)], [np.log(d_lo / a_hi), np.log(d_hi / a_lo)]],
            dtype=float,
        )
        self.tables: list[list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = []
        for row, kept in zip(power_arr, keep_arr):
            row_tables = []
            for k in range(n_bands):
                p = row[(seg == k) & kept]
                cur_uv = uv_box0.copy()
                if p.size == 0:
                    edges = [np.linspace(lo, hi, grid + 1) for lo, hi in cur_uv]
                    uu, vv = np.meshgrid(*[0.5 * (e[1:] + e[:-1]) for e in edges], indexing="ij")
                    dd = np.exp(uu + vv)
                    inside = (dd >= d_lo) & (dd <= d_hi)
                    val = np.where(inside, 2.0 * uu + vv, -np.inf)
                    fin = np.isfinite(val)
                    log_pmf = np.where(fin, val - logsumexp(val[fin]), -np.inf)
                    row_tables.append((edges[0], edges[1], log_pmf, np.zeros_like(val)))
                    continue
                for _ in range(int(zooms) + 1):
                    edges = [np.linspace(lo, hi, grid + 1) for lo, hi in cur_uv]
                    uu, vv = np.meshgrid(*[0.5 * (e[1:] + e[:-1]) for e in edges], indexing="ij")
                    aa = np.exp(uu)
                    dd = np.exp(uu + vv)
                    inside = (dd >= d_lo) & (dd <= d_hi)
                    ll = np.full(uu.shape, -np.inf, dtype=float)
                    if inside.any():
                        ll[inside] = hyperbolic_mvh_logpdf(
                            p[None, :],
                            aa[inside][:, None],
                            dd[inside][:, None],
                            self.d_real,
                        ).sum(-1)
                    value = np.where(inside, ll + 2.0 * uu + vv, -np.inf)
                    fin = np.isfinite(value)
                    if not fin.any():
                        break
                    vmax = float(np.max(value[fin]))
                    bulk = np.argwhere(fin & (value > vmax - float(drop)))
                    if bulk.size == 0:
                        bulk = np.array([[0, 0], [grid - 1, grid - 1]])
                    low = np.maximum(bulk.min(0) - 1, 0)
                    high = np.minimum(bulk.max(0) + 2, grid)
                    cur_uv = np.array(
                        [[edges[d][low[d]], edges[d][high[d]]] for d in range(2)], dtype=float
                    )
                fin = np.isfinite(value)
                log_pmf = np.where(fin, value - logsumexp(value[fin]), -np.inf)
                row_tables.append((edges[0], edges[1], log_pmf, ll))
            self.tables.append(row_tables)

    @property
    def n_det(self) -> int:
        return len(self.tables)

    @property
    def n_bands(self) -> int:
        return len(self.tables[0]) if self.tables else 0

    def log_prior_density(self) -> float:
        """Exact normalized uniform log prior density over all ``(det, band)`` blocks."""
        vol_a = float(self.box0[0, 1] - self.box0[0, 0])
        vol_d = float(self.box0[1, 1] - self.box0[1, 0])
        return -self.n_det * self.n_bands * (np.log(vol_a) + np.log(vol_d))

    def in_prior(self, shapes: np.ndarray) -> np.ndarray:
        """Boolean mask ``(N,)`` indicating all ``(alpha, delta)`` lie inside ``self.box0``."""
        a_lo, a_hi = float(self.box0[0, 0]), float(self.box0[0, 1])
        d_lo, d_hi = float(self.box0[1, 0]), float(self.box0[1, 1])
        ok = (
            (shapes[..., 0] >= a_lo)
            & (shapes[..., 0] <= a_hi)
            & (shapes[..., 1] >= d_lo)
            & (shapes[..., 1] <= d_hi)
        )
        return np.all(ok, axis=(1, 2))

    def map_shapes(self) -> np.ndarray:
        """Return MAP ``(alpha, delta)`` per block, shape ``(n_det, n_bands, 2)``."""
        out = np.empty((self.n_det, self.n_bands, 2), dtype=float)
        for d, row in enumerate(self.tables):
            for k, (ues, ves, _log_pmf, ll) in enumerate(row):
                i, j = np.unravel_index(int(np.argmax(ll)), ll.shape)
                u_m = 0.5 * (ues[i] + ues[i + 1])
                v_m = 0.5 * (ves[j] + ves[j + 1])
                out[d, k, 0] = float(np.exp(u_m))
                out[d, k, 1] = float(np.exp(u_m + v_m))
        return out

    def draw(self, count: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """Draw ``(shapes (count, n_det, n_bands, 2), log_q (count,))``."""
        shapes = np.empty((int(count), self.n_det, self.n_bands, 2), dtype=float)
        log_q = np.zeros(int(count), dtype=float)
        for d, row in enumerate(self.tables):
            for k, (ues, ves, log_pmf, _ll) in enumerate(row):
                flat = np.exp(log_pmf).ravel()
                flat = flat / flat.sum()
                cell = rng.choice(len(flat), int(count), p=flat)
                i, j = np.unravel_index(cell, log_pmf.shape)
                du = float(ues[1] - ues[0])
                dv = float(ves[1] - ves[0])
                u = ues[i] + du * rng.uniform(size=int(count))
                v = ves[j] + dv * rng.uniform(size=int(count))
                shapes[:, d, k, 0] = np.exp(u)
                shapes[:, d, k, 1] = np.exp(u + v)
                log_q += log_pmf[i, j] - np.log(du * dv) - (2.0 * u + v)
        return shapes, log_q


# ---------------------------------------------------------------------------
# Sky grid abstraction (healpy NESTED HEALPix + exact equal-area fallback)
# ---------------------------------------------------------------------------


class _SkyGrid:
    """Equal-area sky partition for Stages 3 and 4.

    Uses NESTED HEALPix pixels when ``healpy`` is installed (and
    ``use_healpy != False``), an exact equal-area ``(phi, sin_dec)`` grid
    otherwise, or a single-point sky when ``fixed_sky=(phi, sin_dec)`` is set.
    """

    def __init__(
        self,
        fine: int = 64,
        *,
        use_healpy: str | bool = "auto",
        fixed_sky: Optional[tuple[float, float]] = None,
    ):
        self.fine = int(fine)
        self.fixed_sky = None if fixed_sky is None else (float(fixed_sky[0]), float(fixed_sky[1]))
        if self.fixed_sky is not None:
            self.mode = "fixed"
            self.npix = 1
            self.phi_centers = np.array([self.fixed_sky[0] % (2.0 * np.pi)], dtype=float)
            self.sin_dec_centers = np.array([np.clip(self.fixed_sky[1], -1.0, 1.0)], dtype=float)
            self.pixel_area = 1.0
            return

        want_hp = _has_healpy() if use_healpy == "auto" else bool(use_healpy)
        if want_hp:
            import healpy as hp

            self.mode = "healpy"
            self._hp = hp
            self.npix = int(hp.nside2npix(self.fine))
            theta, sky_phi = hp.pix2ang(self.fine, np.arange(self.npix), nest=True)
            self.phi_centers = np.asarray(sky_phi, dtype=float)
            self.sin_dec_centers = np.asarray(np.cos(theta), dtype=float)
            self.pixel_area = float(hp.nside2pixarea(self.fine))
        else:
            self.mode = "equal_area"
            self._n_dec = max(8, 2 * self.fine)
            self._n_phi = max(16, 4 * self.fine)
            self.npix = self._n_dec * self._n_phi
            self._d_phi = 2.0 * np.pi / self._n_phi
            self._d_dec = 2.0 / self._n_dec
            i_dec = np.repeat(np.arange(self._n_dec), self._n_phi)
            j_phi = np.tile(np.arange(self._n_phi), self._n_dec)
            self.phi_centers = (j_phi + 0.5) * self._d_phi
            self.sin_dec_centers = -1.0 + (i_dec + 0.5) * self._d_dec
            self.pixel_area = float(self._d_phi * self._d_dec)

    def sample_subpixels(
        self,
        pixels: np.ndarray,
        rng: np.random.Generator,
        sub: int = 16,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return uniformly sampled ``(sky_phi, sin_dec)`` inside each pixel index."""
        pix = np.asarray(pixels, dtype=np.int64)
        if self.mode == "fixed":
            return (
                np.full(pix.shape, self.phi_centers[0], dtype=float),
                np.full(pix.shape, self.sin_dec_centers[0], dtype=float),
            )
        if self.mode == "healpy":
            inner = pix * (sub**2) + rng.integers(sub**2, size=pix.shape)
            theta, sky_phi = self._hp.pix2ang(self.fine * sub, inner, nest=True)
            return np.asarray(sky_phi, dtype=float), np.asarray(np.cos(theta), dtype=float)
        i_dec = pix // self._n_phi
        j_phi = pix % self._n_phi
        sky_phi = (j_phi + rng.uniform(size=pix.shape)) * self._d_phi
        sin_dec = -1.0 + (i_dec + rng.uniform(size=pix.shape)) * self._d_dec
        return sky_phi, np.clip(sin_dec, -1.0, 1.0)


# ---------------------------------------------------------------------------
# Configuration & normalized priors
# ---------------------------------------------------------------------------


@dataclass
class FactorizedISConfig:
    """Configuration for :class:`FactorizedImportanceSampler`.

    Defaults match the validated HERON-BNS configuration for BNS and adapt
    cleanly to BBH when ``include_tides=False``.
    """

    # Physical prior specification
    include_tides: bool = True
    mass_prior: str = "component_uniform"  # "component_uniform" or "chirp_q_uniform"
    mass_range: tuple[float, float] = (1.1, 2.0)
    mc_halfwidth: float = 0.01
    q_range: Optional[tuple[float, float]] = None
    chi_max: float = 0.05
    lambda_max: float = 3000.0
    distance_range: tuple[float, float] = (20.0, 300.0)
    distance_power: float = 2.0
    t_halfwidth: float = 0.025
    fixed_sky: Optional[tuple[float, float]] = None  # Earth-fixed (phi, sin_dec)
    min_snr: float = 0.0  # >0 enables selection-truncated prior (e.g. 8.0 for HERON-BNS)

    # Waveform / compression settings
    approximant: str = "TaylorF2"
    f_min: float = 30.0
    f_max: float = 1000.0
    f_ref: Optional[float] = None
    n_bins: int = 1024
    nsegs: int = 4
    shape_per_detector: bool = True
    alpha_range: tuple[float, float] = DEFAULT_ALPHA_RANGE
    delta_range: tuple[float, float] = DEFAULT_DELTA_RANGE

    # Sampler tuning
    atoms: int = 2048
    pool_mode: str = "adaptive"  # "adaptive" or "tempered"
    pool_first: int = 4096
    pool_size: int = 2048
    pool_rounds: int = 6
    pool_df: float = 4.0
    pool_inflate: float = 1.5
    pool_defensive: float = 0.1
    pool_floor: float = 64.0
    rejuvenate_moves: int = 30
    tempered_moves: int = 4
    tempered_ess_fraction: float = 0.5
    tempered_max_levels: int = 200
    tempered_cap: float = 300.0

    # Extrinsic quadrature & refinement
    fine: int = 64
    use_healpy: str | bool = "auto"
    master: int = 16384
    groups: int = 8
    grouping: str = "lags"  # "lags" or "differential"
    envelope: int = 4
    cells_per_atom: Optional[int] = 256  # None -> exact matched-filter refinement (32 cells)
    candidates: int = 16
    widen: int = 1  # 1 -> strictly disjoint tc cells (exact auxiliary-variable IS evidence)
    sub: int = 16
    n_tc: int = 161
    n_psi: int = 16
    n_iota: int = 24
    n_r: int = 32
    quad_margin: float = 30.0
    max_pairs: int = 200000
    pair_chunk: int = 256
    batch: int = 512
    robust: bool = True

    # Execution & evidence
    kinds: tuple[str, ...] = ("gaussian", "hyperbolic")
    weight_backend: str = "auto"  # "auto", "gw_likelihood", "compressed"
    device: str = "cpu"
    seed: int = 0
    selection_mc_draws: int = 50000
    d0: Optional[float] = None  # reference distance scale [Mpc]; None -> auto

    def __post_init__(self) -> None:
        if self.mass_prior not in ("component_uniform", "chirp_q_uniform"):
            raise ValueError(
                f"mass_prior must be 'component_uniform' or 'chirp_q_uniform'; got {self.mass_prior!r}"
            )
        if self.pool_mode not in ("adaptive", "tempered"):
            raise ValueError(f"pool_mode must be 'adaptive' or 'tempered'; got {self.pool_mode!r}")
        if self.grouping not in ("lags", "differential"):
            raise ValueError(f"grouping must be 'lags' or 'differential'; got {self.grouping!r}")
        if self.q_range is None:
            m_lo, m_hi = self.mass_range
            self.q_range = (float(m_lo) / float(m_hi), 1.0)
        if self.f_ref is None:
            self.f_ref = float(self.f_min)
        if self.d0 is None:
            d_lo, d_hi = self.distance_range
            self.d0 = 100.0 if d_hi <= 1000.0 else float(np.sqrt(d_lo * d_hi))

    @property
    def param_names(self) -> tuple[str, ...]:
        return BNS_PARAM_NAMES if self.include_tides else BBH_PARAM_NAMES

    @property
    def intrinsic_dim(self) -> int:
        return 4 if self.include_tides else 3

    def bounds(self) -> np.ndarray:
        """Parameter bounds array, shape ``(ndim, 2)`` matching :attr:`param_names`."""
        q_lo, q_hi = self.q_range
        d_lo, d_hi = self.distance_range
        rows = [
            (-self.mc_halfwidth, self.mc_halfwidth),
            (q_lo, q_hi),
            (-self.chi_max, self.chi_max),
            (-self.chi_max, self.chi_max),
        ]
        if self.include_tides:
            rows.append((0.0, 1.25 * self.lambda_max))  # covers max trapezoid support
        rows.extend(
            [
                (d_lo, d_hi),
                (-1.0, 1.0),
                (0.0, 2.0 * np.pi),
                (-1.0, 1.0),
                (0.0, np.pi),
                (-self.t_halfwidth, self.t_halfwidth),
            ]
        )
        return np.asarray(rows, dtype=float)

    def intrinsic_box(self) -> np.ndarray:
        """Sampling box for the intrinsic vector ``(dmc, q, chi_eff[, lambda_tilde])``."""
        b = self.bounds()
        idx = [0, 1, 2, 4] if self.include_tides else [0, 1, 2]
        return b[idx]

    def mass_prior_volume(self, mc_ref: float) -> float:
        """Exact normalizing volume of the ``(delta_mc, q)`` mass prior."""
        q_lo, q_hi = self.q_range
        if self.mass_prior == "chirp_q_uniform":
            return float(2.0 * self.mc_halfwidth * (q_hi - q_lo))
        # Uniform in component masses m_lo <= m2 <= m1 <= m_hi intersected with
        # |mc - mc_ref| <= mc_halfwidth and q in [q_lo, q_hi].
        # Integral of (m1^2 / mc) dmc dq = integral (1+q)^(2/5) q^(-6/5) * (mc_hi^2 - mc_lo^2)/2 dq.
        m_lo, m_hi = float(self.mass_range[0]), float(self.mass_range[1])
        qs = np.linspace(q_lo, q_hi, 4096)
        mc_min_q = np.maximum(
            float(mc_ref) - self.mc_halfwidth,
            m_lo * (1.0 + qs) ** (-0.2) * qs ** (-0.4),
        )
        mc_max_q = np.minimum(
            float(mc_ref) + self.mc_halfwidth,
            m_hi * (1.0 + qs) ** (-0.2) * qs**0.6,
        )
        valid = mc_max_q > mc_min_q
        integrand = np.where(
            valid,
            0.5 * (mc_max_q**2 - mc_min_q**2) * (1.0 + qs) ** 0.4 * qs ** (-1.2),
            0.0,
        )
        vol = float(np.trapz(integrand, qs))
        if vol <= 0.0:
            raise ValueError(
                f"Empty mass prior support for mc_ref={mc_ref}, mass_range={self.mass_range}, "
                f"mc_halfwidth={self.mc_halfwidth}."
            )
        return vol

    def intrinsic_log_prior(
        self,
        v: np.ndarray,
        mc_ref: float,
        *,
        spin: bool = True,
    ) -> np.ndarray:
        """Normalized log prior over intrinsic ``v`` of shape ``(N, intrinsic_dim)``.

        When ``spin=True``, integrates over the perpendicular spin-difference
        line so ``int exp(intrinsic_log_prior(v, spin=True)) dv = 1``.
        When ``spin=False``, omits the spin-line length factor (used when
        combining with the uniform draw along the spin line to produce a flat
        prior in ``(chi_1, chi_2)``).
        """
        v = np.atleast_2d(np.asarray(v, dtype=float))
        dmc, q, chi = v[:, 0], v[:, 1], v[:, 2]
        q_lo, q_hi = self.q_range
        inside = (
            (np.abs(dmc) <= self.mc_halfwidth)
            & (q >= q_lo)
            & (q <= q_hi)
            & (np.abs(chi) <= self.chi_max)
        )
        q_safe = np.clip(q, max(q_lo, 1e-4), 1.0)
        mc = float(mc_ref) + dmc
        mc_safe = np.maximum(mc, 1e-6)
        inside &= mc > 0.0

        log_vol_m = np.log(self.mass_prior_volume(mc_ref))
        if self.mass_prior == "component_uniform":
            m1 = mc_safe * (1.0 + q_safe) ** 0.2 / q_safe**0.6
            m2 = q_safe * m1
            m_lo, m_hi = self.mass_range
            inside &= (m2 >= m_lo) & (m1 <= m_hi)
            val = 2.0 * np.log(np.maximum(m1, 1e-12)) - np.log(mc_safe) - log_vol_m
        else:
            m1 = mc_safe * (1.0 + q_safe) ** 0.2 / q_safe**0.6
            m2 = q_safe * m1
            val = np.full(len(v), -log_vol_m, dtype=float)

        # Normalized 2-spin prior: 1 / (2 chi_max)^2
        val = val - 2.0 * np.log(2.0 * self.chi_max)
        if spin:
            _, _, lo_s, hi_s = spin_line(chi, q_safe, self.chi_max)
            span = hi_s - lo_s
            inside &= span > 0.0
            val = val + np.log(np.maximum(span, 1e-300))

        if self.include_tides:
            lt = v[:, 3]
            w1 = lambda_tilde(m1, m2, 1.0, 0.0) * self.lambda_max
            w2 = lambda_tilde(m1, m2, 0.0, 1.0) * self.lambda_max
            height = np.minimum(np.minimum(lt, w1 + w2 - lt), np.minimum(w1, w2)) / np.maximum(
                w1 * w2, 1e-300
            )
            inside &= (lt >= 0.0) & (height > 0.0)
            val = val + np.log(np.maximum(height, 1e-300))

        return np.where(inside, val, -np.inf)

    def extrinsic_log_prior(self, d_l, cos_i, phi, sin_dec, psi, dtc) -> np.ndarray:
        """Normalized log prior over extrinsic coordinates ``(d_L, cos_i, sky, psi, dtc)``."""
        d_l = np.asarray(d_l, dtype=float)
        cos_i = np.asarray(cos_i, dtype=float)
        phi = np.asarray(phi, dtype=float)
        sin_dec = np.asarray(sin_dec, dtype=float)
        psi = np.asarray(psi, dtype=float)
        dtc = np.asarray(dtc, dtype=float)

        d_lo, d_hi = self.distance_range
        inside = (
            (d_l >= d_lo)
            & (d_l <= d_hi)
            & (np.abs(cos_i) <= 1.0)
            & (psi >= 0.0)
            & (psi <= np.pi)
            & (np.abs(dtc) <= self.t_halfwidth)
        )
        if self.fixed_sky is None:
            inside &= (phi >= 0.0) & (phi <= 2.0 * np.pi) & (np.abs(sin_dec) <= 1.0)

        p = float(self.distance_power)
        if abs(p + 1.0) < 1e-12:
            log_d_norm = np.log(np.log(d_hi / d_lo))
        else:
            log_d_norm = np.log((d_hi ** (p + 1.0) - d_lo ** (p + 1.0)) / (p + 1.0))
        log_p = (
            p * np.log(np.maximum(d_l, 1e-12))
            - log_d_norm
            - np.log(2.0)  # cos_inclination in [-1, 1]
            - np.log(np.pi)  # psi in [0, pi]
            - np.log(2.0 * self.t_halfwidth)  # dtc in [-t_hw, t_hw]
        )
        if self.fixed_sky is None:
            log_p = log_p - np.log(4.0 * np.pi)
        return np.where(inside, log_p, -np.inf)

    def log_prior(
        self,
        physical: np.ndarray,
        mc_ref: float,
        *,
        log_p_sel: float = 0.0,
    ) -> np.ndarray:
        """Exact normalized log prior over full physical vector ``(N, ndim)``."""
        phys = np.atleast_2d(np.asarray(physical, dtype=float))
        names = self.param_names
        col = {name: phys[:, i] for i, name in enumerate(names)}
        dmc, q = col["delta_chirp_mass"], col["mass_ratio"]
        chi1, chi2 = col["chi_1"], col["chi_2"]
        q_lo, q_hi = self.q_range

        inside = (
            (np.abs(dmc) <= self.mc_halfwidth)
            & (q >= q_lo)
            & (q <= q_hi)
            & (np.abs(chi1) <= self.chi_max)
            & (np.abs(chi2) <= self.chi_max)
        )
        q_safe = np.clip(q, max(q_lo, 1e-4), 1.0)
        mc = float(mc_ref) + dmc
        mc_safe = np.maximum(mc, 1e-6)
        inside &= mc > 0.0

        log_vol_m = np.log(self.mass_prior_volume(mc_ref))
        m1 = mc_safe * (1.0 + q_safe) ** 0.2 / q_safe**0.6
        m2 = q_safe * m1
        if self.mass_prior == "component_uniform":
            m_lo, m_hi = self.mass_range
            inside &= (m2 >= m_lo) & (m1 <= m_hi)
            val = 2.0 * np.log(np.maximum(m1, 1e-12)) - np.log(mc_safe) - log_vol_m
        else:
            val = np.full(len(phys), -log_vol_m, dtype=float)

        val = val - 2.0 * np.log(2.0 * self.chi_max)
        if self.include_tides:
            lt = col["lambda_tilde"]
            w1 = lambda_tilde(m1, m2, 1.0, 0.0) * self.lambda_max
            w2 = lambda_tilde(m1, m2, 0.0, 1.0) * self.lambda_max
            height = np.minimum(np.minimum(lt, w1 + w2 - lt), np.minimum(w1, w2)) / np.maximum(
                w1 * w2, 1e-300
            )
            inside &= (lt >= 0.0) & (height > 0.0)
            val = val + np.log(np.maximum(height, 1e-300))

        ext = self.extrinsic_log_prior(
            col["luminosity_distance"],
            col["cos_inclination"],
            col["phi"],
            col["sin_dec"],
            col["psi"],
            col["delta_tc"],
        )
        total = val + ext - float(log_p_sel)
        return np.where(inside & np.isfinite(ext), total, -np.inf)

    def sample_prior(
        self,
        count: int,
        mc_ref: float,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Exact i.i.d. draws from the untruncated normalized prior ``(count, ndim)``."""
        n = int(count)
        q_lo, q_hi = self.q_range
        if self.mass_prior == "chirp_q_uniform":
            dmc = rng.uniform(-self.mc_halfwidth, self.mc_halfwidth, size=n)
            q = rng.uniform(q_lo, q_hi, size=n)
            m1, m2, _ = component_masses(dmc, q, mc_ref)
        else:
            # Rejection sample exact uniform (m1 >= m2) in [m_lo, m_hi] inside trigger box
            m_lo, m_hi = self.mass_range
            mc_lo, mc_hi = float(mc_ref) - self.mc_halfwidth, float(mc_ref) + self.mc_halfwidth
            dmc_list, q_list = [], []
            got = 0
            # Sample q from exact marginal density, then mc^2 uniformly on [mc_lo(q)^2, mc_hi(q)^2]
            qs = np.linspace(q_lo, q_hi, 4096)
            mc_min_q = np.maximum(mc_lo, m_lo * (1.0 + qs) ** (-0.2) * qs ** (-0.4))
            mc_max_q = np.minimum(mc_hi, m_hi * (1.0 + qs) ** (-0.2) * qs**0.6)
            valid = mc_max_q > mc_min_q
            pdf_q = np.where(
                valid,
                0.5 * (mc_max_q**2 - mc_min_q**2) * (1.0 + qs) ** 0.4 * qs ** (-1.2),
                0.0,
            )
            cdf_q = np.cumsum(pdf_q)
            cdf_q /= cdf_q[-1]
            u_q = rng.uniform(size=n)
            q = np.interp(u_q, cdf_q, qs)
            lo_q = np.maximum(mc_lo, m_lo * (1.0 + q) ** (-0.2) * q ** (-0.4))
            hi_q = np.minimum(mc_hi, m_hi * (1.0 + q) ** (-0.2) * q**0.6)
            mc = np.sqrt(lo_q**2 + rng.uniform(size=n) * np.maximum(hi_q**2 - lo_q**2, 0.0))
            dmc = mc - float(mc_ref)
            m1, m2, _ = component_masses(dmc, q, mc_ref)
            del dmc_list, q_list, got

        chi1 = rng.uniform(-self.chi_max, self.chi_max, size=n)
        chi2 = rng.uniform(-self.chi_max, self.chi_max, size=n)
        d_lo, d_hi = self.distance_range
        p = float(self.distance_power)
        u_d = rng.uniform(size=n)
        if abs(p + 1.0) < 1e-12:
            d_l = d_lo * (d_hi / d_lo) ** u_d
        else:
            d_l = (d_lo ** (p + 1.0) + u_d * (d_hi ** (p + 1.0) - d_lo ** (p + 1.0))) ** (
                1.0 / (p + 1.0)
            )
        cos_i = rng.uniform(-1.0, 1.0, size=n)
        if self.fixed_sky is not None:
            phi = np.full(n, self.fixed_sky[0] % (2.0 * np.pi), dtype=float)
            sin_dec = np.full(n, np.clip(self.fixed_sky[1], -1.0, 1.0), dtype=float)
        else:
            phi = rng.uniform(0.0, 2.0 * np.pi, size=n)
            sin_dec = rng.uniform(-1.0, 1.0, size=n)
        psi = rng.uniform(0.0, np.pi, size=n)
        dtc = rng.uniform(-self.t_halfwidth, self.t_halfwidth, size=n)

        cols = [dmc, q, chi1, chi2]
        if self.include_tides:
            l1 = rng.uniform(0.0, self.lambda_max, size=n)
            l2 = rng.uniform(0.0, self.lambda_max, size=n)
            cols.append(lambda_tilde(m1, m2, l1, l2))
        cols.extend([d_l, cos_i, phi, sin_dec, psi, dtc])
        return np.column_stack(cols)

    def shape_box(self) -> np.ndarray:
        return np.array([self.alpha_range, self.delta_range], dtype=float)


# ---------------------------------------------------------------------------
# Event container (bridging HyperWave FD data/GWLikelihoods & HERON-BNS data)
# ---------------------------------------------------------------------------


class FactorizedEvent:
    """Data, PSD, heterodyned representation and batched templates for one event.

    Can be built from:

    * :meth:`from_gw_likelihood`: directly from a HyperWave
      :class:`~hyperwave.likelihoods.GWLikelihoods` instance.
    * :meth:`from_lvk_gw`: directly from a HyperWave
      :class:`~hyperwave.detectors.lvk.GW` instance.
    * :meth:`from_compressed`: directly from already-heterodyned compressed
      bins (parity with ``HERON-BNS/bns_pe/batched.Event``).
    """

    def __init__(
        self,
        data_whitened: np.ndarray,
        f_edges: np.ndarray,
        widths: np.ndarray,
        psd_bins: np.ndarray,
        duration: float,
        chirp_mass_ref: float,
        ifos: Sequence[str],
        *,
        trigger_time: float = 0.0,
        approximant: str = "TaylorF2",
        f_ref: float = 30.0,
        nsegs: int = 4,
        shape_per_detector: bool = True,
        shape_range: Optional[np.ndarray] = None,
        device: str = "cpu",
        moment: Optional[np.ndarray] = None,
        uncompressed: bool = False,
        segment_indices: Optional[np.ndarray] = None,
        nodes: str | bool = "auto",
    ):
        torch = _require_torch()
        self.torch = torch
        self.device = str(device)
        self.ifos = tuple(str(i) for i in ifos)
        self.n_det = len(self.ifos)
        self.duration = float(duration)
        self.mc_ref = float(chirp_mass_ref)
        self.trigger_time = float(trigger_time)
        self.gmst = (
            float(greenwich_mean_sidereal_time(self.trigger_time))
            if self.trigger_time != 0.0
            else 0.0
        )
        self.approximant = str(approximant)
        self.f_ref = float(f_ref)
        self.uncompressed = bool(uncompressed)
        self.shape_per_detector = bool(shape_per_detector)

        data_arr = np.asarray(data_whitened, dtype=np.complex128)
        psd_arr = np.asarray(psd_bins, dtype=float)
        f_arr = np.asarray(f_edges, dtype=float)
        w_arr = np.asarray(widths, dtype=float)
        if data_arr.shape[0] != self.n_det:
            raise ValueError(f"data has {data_arr.shape[0]} detectors, expected {self.n_det}.")
        self.n_bins = int(data_arr.shape[1])

        f64 = dict(dtype=torch.float64, device=self.device)
        self.f_numpy = f_arr
        self.widths_numpy = w_arr
        self.psd_numpy = psd_arr
        self.f = torch.tensor(f_arr, **f64)
        if self.uncompressed:
            if f_arr.size != self.n_bins:
                raise ValueError(
                    f"uncompressed=True expects len(f_edges)==n_bins ({self.n_bins}), got {f_arr.size}."
                )
            self.f_mid = self.f
            self.df = None
            f_scale = f_arr ** (-7.0 / 6.0)
        else:
            if f_arr.size != self.n_bins + 1:
                raise ValueError(
                    f"Compressed mode expects len(f_edges)==n_bins+1 ({self.n_bins + 1}), got {f_arr.size}."
                )
            self.f_mid = 0.5 * (self.f[1:] + self.f[:-1])
            self.df = self.f[1:] - self.f[:-1]
            f_scale = (f_arr[1:] * f_arr[:-1]) ** (-7.0 / 12.0)

        self.phase = make_phase_engine(
            f_arr, approximant=self.approximant, f_ref=self.f_ref, device=self.device, nodes=nodes
        )
        self.reference = torch.tensor(reference_phase(f_arr, self.mc_ref), **f64)

        asd = np.sqrt(np.maximum(psd_arr, 1e-300))
        envelope = (
            f_scale[None, :]
            * (2.0 / np.sqrt(self.duration))
            / asd
            * np.sqrt(w_arr)[None, :]
            * amplitude_scale(self.mc_ref)
        )
        self.envelope = torch.tensor(envelope, dtype=torch.float32, device=self.device)
        self.data_numpy = data_arr.copy()
        self.data = torch.tensor(self.data_numpy, dtype=torch.complex64, device=self.device)
        self.data_power_per_det = (self.data.abs() ** 2).double()
        self.data_power = self.data_power_per_det.sum(0)

        if segment_indices is not None:
            seg = np.asarray(segment_indices, dtype=np.int64)
        else:
            seg = np.arange(self.n_bins, dtype=np.int64) * int(nsegs) // self.n_bins
        self.nsegs = int(seg.max()) + 1
        self.segment_numpy = seg
        self.segment = torch.tensor(self.segment_numpy, device=self.device)
        self.shape_range = (
            np.array([DEFAULT_ALPHA_RANGE, DEFAULT_DELTA_RANGE], dtype=float)
            if shape_range is None
            else np.asarray(shape_range, dtype=float).copy()
        )
        self.keep = np.ones((self.n_det, self.n_bins), dtype=bool)
        if moment is not None:
            self.moment = np.asarray(moment, dtype=float)
        else:
            # Estimate Newtonian SNR integral moment = sum_b (f^(-7/3) / S_n) * W_b * df
            f_mid_np = f_arr if self.uncompressed else np.sqrt(f_arr[1:] * f_arr[:-1])
            self.moment = np.sum(
                (f_mid_np[None, :] ** (-7.0 / 3.0) / np.maximum(psd_arr, 1e-300))
                * (w_arr[None, :] / self.duration),
                axis=1,
            )

    @classmethod
    def from_compressed(
        cls,
        x: np.ndarray,
        f_edges: np.ndarray,
        widths: np.ndarray,
        duration: float,
        chirp_mass_ref: float,
        ifos: Sequence[str] = ("H1", "L1"),
        *,
        log_asd: Optional[np.ndarray] = None,
        moment: Optional[np.ndarray] = None,
        trigger_time: float = 0.0,
        approximant: str = "TaylorF2",
        f_ref: float = 30.0,
        nsegs: int = 4,
        shape_per_detector: bool = True,
        shape_range: Optional[np.ndarray] = None,
        device: str = "cpu",
    ) -> "FactorizedEvent":
        """Build directly from HERON-BNS compressed array ``x`` of shape ``(n_bins, 3 * n_det)``."""
        x_arr = np.asarray(x, dtype=float)
        n_det = len(ifos)
        data = (x_arr[:, 0 : 2 * n_det : 2] + 1j * x_arr[:, 1 : 2 * n_det : 2]).T
        log_asd_arr = (
            x_arr[:, 2 * n_det :].T if log_asd is None else np.asarray(log_asd, dtype=float)
        )
        psd_bins = (10.0 ** (log_asd_arr - 23.0)) ** 2
        return cls(
            data_whitened=data,
            f_edges=f_edges,
            widths=widths,
            psd_bins=psd_bins,
            duration=duration,
            chirp_mass_ref=chirp_mass_ref,
            ifos=ifos,
            trigger_time=trigger_time,
            approximant=approximant,
            f_ref=f_ref,
            nsegs=nsegs,
            shape_per_detector=shape_per_detector,
            shape_range=shape_range,
            device=device,
            moment=moment,
            uncompressed=False,
        )

    @classmethod
    def from_gw_likelihood(
        cls,
        like,
        chirp_mass_ref: float,
        trigger_time: Optional[float] = None,
        *,
        config: Optional[FactorizedISConfig] = None,
        compress: str | bool = "auto",
        device: Optional[str] = None,
    ) -> "FactorizedEvent":
        """Build a :class:`FactorizedEvent` directly from a HyperWave :class:`GWLikelihoods`."""
        cfg = config or FactorizedISConfig()
        f = np.asarray(like._f, dtype=float)
        df = float(like.df)
        duration = 1.0 / df
        data_fd = np.asarray(like._prepare_outputs(like.data), dtype=np.complex128)
        psd = np.asarray(like._prepare_outputs(like.psd), dtype=float)
        ifos = tuple(like.ifos)

        tmpl = getattr(like, "_template", None)
        low = getattr(tmpl, "template", tmpl) if tmpl is not None else None
        start_time = float(getattr(low, "start_time", 0.0))
        if trigger_time is None:
            static = getattr(low, "static_parameters", None) or {}
            trigger_time = float(
                static.get("geocent_time", getattr(low, "trigger_time", start_time))
            )
        approximant = str(getattr(low, "approximant", cfg.approximant))
        f_ref = float(getattr(low, "reference_frequency", cfg.f_ref or f[0]))
        dev = cfg.device if device is None else str(device)
        nsegs = int(getattr(like, "_nsegs", cfg.nsegs))
        shape_per_det = bool(getattr(like, "_shape_per_detector", cfg.shape_per_detector))

        # Whiten & heterodyne around trigger
        t_offset = float(trigger_time) - start_time
        het_phase = reference_phase(f, chirp_mass_ref) + 2.0 * np.pi * f * t_offset
        whitened = np.sqrt(4.0 * df / np.maximum(psd, 1e-300)) * data_fd * np.exp(1j * het_phase)

        want_compress = (f.size > int(cfg.n_bins)) if compress == "auto" else bool(compress)
        if not want_compress:
            seg_idx = np.asarray(like._prepare_outputs(like._seg_of_freq), dtype=np.int64)
            ev = cls(
                data_whitened=whitened,
                f_edges=f,
                widths=np.ones(f.size, dtype=float),
                psd_bins=psd,
                duration=duration,
                chirp_mass_ref=chirp_mass_ref,
                ifos=ifos,
                trigger_time=float(trigger_time),
                approximant=approximant,
                f_ref=f_ref,
                nsegs=nsegs,
                shape_per_detector=shape_per_det,
                shape_range=cfg.shape_box(),
                device=dev,
                uncompressed=True,
                segment_indices=seg_idx,
            )
            # LAL's uniform SimInspiralChooseFDWaveform uses half-open [f_min, f_max),
            # setting h(f_max) = 0, whereas ChooseFDWaveformSequence evaluates f_max.
            if (
                low is not None
                and not getattr(low, "sequence", False)
                and f.size > 0
                and f[-1] >= float(getattr(low, "maximum_frequency", np.inf)) - 1e-12
            ):
                ev.envelope[:, -1] = 0.0
            return ev

        edges = adaptive_bin_edges(f, float(f[0]), float(f[-1]), int(cfg.n_bins))
        widths = np.diff(edges).astype(float)
        f_edges = f[np.minimum(edges, f.size - 1)]
        data_comp = np.add.reduceat(whitened[:, edges[0] : edges[-1]], edges[:-1] - edges[0], axis=1)
        data_comp = data_comp / np.sqrt(widths)[None, :]
        psd_comp = (
            np.add.reduceat(psd[:, edges[0] : edges[-1]], edges[:-1] - edges[0], axis=1)
            / widths[None, :]
        )
        # Map HyperWave linear frequency segments onto compressed bins
        f_mid = 0.5 * (f_edges[:-1] + f_edges[1:])
        fb = np.linspace(f[0], f[-1], num=nsegs + 1)
        seg_comp = np.clip(np.searchsorted(fb[1:], f_mid, side="right"), 0, nsegs - 1)
        return cls(
            data_whitened=data_comp,
            f_edges=f_edges,
            widths=widths,
            psd_bins=psd_comp,
            duration=duration,
            chirp_mass_ref=chirp_mass_ref,
            ifos=ifos,
            trigger_time=float(trigger_time),
            approximant=approximant,
            f_ref=f_ref,
            nsegs=nsegs,
            shape_per_detector=shape_per_det,
            shape_range=cfg.shape_box(),
            device=dev,
            uncompressed=False,
            segment_indices=seg_comp,
        )

    @classmethod
    def from_lvk_gw(
        cls,
        gw,
        chirp_mass_ref: float,
        trigger_time: Optional[float] = None,
        *,
        config: Optional[FactorizedISConfig] = None,
        compress: str | bool = "auto",
        device: Optional[str] = None,
    ) -> "FactorizedEvent":
        """Build directly from a HyperWave :class:`~hyperwave.detectors.lvk.GW` object."""
        from ..likelihoods import GWLikelihoods

        cfg = config or FactorizedISConfig()
        f = gw.frequency_array()
        data = np.asarray([gw.detector_data_fd(i) for i in range(gw.Nifo)])
        psd = np.asarray([gw.detector_asd_masked(i)[1] ** 2 for i in range(gw.Nifo)])
        like = GWLikelihoods(
            data=data,
            f=f,
            ifos_list=gw.ifos_list,
            noise=psd,
            template=gw,
            ddims=True,
            nsegs=cfg.nsegs,
            shape_per_detector=cfg.shape_per_detector,
        )
        return cls.from_gw_likelihood(
            like,
            chirp_mass_ref=chirp_mass_ref,
            trigger_time=trigger_time,
            config=cfg,
            compress=compress,
            device=device,
        )

    def excise(self, keep: np.ndarray) -> "FactorizedEvent":
        """Mask out excised ``(n_det, n_bins)`` bins (``False`` = removed)."""
        torch = self.torch
        self.keep = np.asarray(keep, dtype=bool) & self.keep
        mask = torch.tensor(self.keep, device=self.device)
        self.data_numpy = np.where(self.keep, self.data_numpy, 0.0)
        self.data = torch.where(
            mask, self.data, torch.zeros((), dtype=self.data.dtype, device=self.device)
        )
        self.envelope = torch.where(
            mask, self.envelope, torch.zeros((), dtype=self.envelope.dtype, device=self.device)
        )
        self.data_power_per_det = (self.data.abs() ** 2).double()
        self.data_power = self.data_power_per_det.sum(0)
        return self

    @property
    def n_kept_bins(self) -> int:
        """Total number of unmasked ``(detector, bin)`` complex entries."""
        return int(np.sum(self.keep))

    @property
    def data_log_norm_gaussian(self) -> float:
        """Normalized Gaussian null constant ``-0.5 sum |d|^2 - N_kept * ln(2 pi)``."""
        dd = float(np.sum(np.abs(self.data_numpy) ** 2))
        return -0.5 * dd - self.n_kept_bins * float(np.log(2.0 * np.pi))

    @property
    def data_dd_const(self) -> float:
        """Unnormalized Gaussian null term ``-0.5 sum |d|^2`` (HyperWave ``GWLikelihoods`` convention)."""
        return -0.5 * float(np.sum(np.abs(self.data_numpy) ** 2))

    # -- template algebra ---------------------------------------------------

    def residual_phase(self, m1, m2, chi1, chi2, lambda1, lambda2):
        """Heterodyned template phase ``reference - Psi``, shape ``(N, F)``."""
        return self.reference - self.phase(m1, m2, chi1, chi2, lambda1, lambda2)

    def carrier(self, phi, tau):
        """Unit complex carrier ``exp(i phase) [* in-bin sinc]`` and amplitude envelope.

        Handles both compressed edge-grid bins and uncompressed exact bins, and
        reads optional complex amplitude ratio ``exp(-Im(phi))`` from
        :class:`LALPhase`.
        """
        torch = self.torch
        tau = torch.as_tensor(tau, dtype=torch.float64, device=self.device)
        view = (len(phi),) + (1,) * (tau.dim() - 1) + (-1,)
        ratio = None
        if phi.is_complex():
            log_ratio = -phi.imag
            if self.uncompressed:
                ratio = torch.exp(log_ratio).float().view(view)
            else:
                ratio = torch.exp(0.5 * (log_ratio[:, 1:] + log_ratio[:, :-1])).float().view(view)
            phi = phi.real

        edge = phi.view(view)
        if self.uncompressed:
            centre = torch.remainder(edge - 2.0 * np.pi * self.f * tau[..., None], 2.0 * np.pi)
            shape = (
                torch.ones_like(centre, dtype=torch.float32)
                if ratio is None
                else ratio.expand_as(centre).float()
            )
            return torch.polar(shape, centre.float()), shape

        step = edge[..., 1:] - edge[..., :-1] - 2.0 * np.pi * self.df * tau[..., None]
        step = torch.remainder(step + np.pi, 2.0 * np.pi) - np.pi
        centre = edge[..., :-1] - 2.0 * np.pi * self.f[:-1] * tau[..., None] + 0.5 * step
        centre = torch.remainder(centre, 2.0 * np.pi).float()
        shape = torch.sinc(step.float() / (2.0 * np.pi))
        if ratio is not None:
            shape = shape * ratio
        return torch.polar(shape, centre), shape

    def matched_filter(self, phi, lags, chunk: int = 64):
        """Batched matched filter ``(z (N, det, L), norm (N, det, L))`` at 1 Mpc, ``mc_ref``."""
        torch = self.torch
        lags = torch.as_tensor(lags, dtype=torch.float64, device=self.device)
        if lags.dim() == 1:
            lags = lags.expand(len(phi), -1)
        weighted = self.envelope * self.data
        power = self.envelope**2
        z = torch.empty(
            len(phi), self.n_det, lags.shape[1], dtype=torch.complex64, device=self.device
        )
        norm = torch.empty(
            len(phi), self.n_det, lags.shape[1], dtype=torch.float32, device=self.device
        )
        for a in range(0, len(phi), int(chunk)):
            carrier, shape = self.carrier(phi[a : a + chunk], lags[a : a + chunk])
            z[a : a + chunk] = torch.einsum("nlb,db->ndl", carrier.conj(), weighted)
            norm[a : a + chunk] = torch.einsum("nlb,db->ndl", shape**2, power)
        return z, norm

    def signals(
        self,
        physical: np.ndarray,
        *,
        include_tides: bool = True,
        split: Optional[np.ndarray] = None,
        lambda_max: float = 3000.0,
    ):
        """Projected whitened heterodyned signals at ``phase = 0``, shape ``(N, det, bins)``."""
        torch = self.torch
        names = BNS_PARAM_NAMES if include_tides else BBH_PARAM_NAMES
        phys = np.atleast_2d(np.asarray(physical, dtype=float))
        v = {name: phys[:, k] for k, name in enumerate(names)}
        m1, m2, chirp_mass = component_masses(v["delta_chirp_mass"], v["mass_ratio"], self.mc_ref)
        if include_tides:
            l1, l2 = deformabilities(
                v["lambda_tilde"], m1, m2, split=split, lambda_max=lambda_max
            )
        else:
            l1 = np.zeros_like(m1)
            l2 = np.zeros_like(m1)
        phi = self.residual_phase(m1, m2, v["chi_1"], v["chi_2"], l1, l2)
        plus, cross, delays = antenna_grid_numpy(v["phi"], v["sin_dec"], self.ifos)
        c2, s2, ci = np.cos(2.0 * v["psi"]), np.sin(2.0 * v["psi"]), v["cos_inclination"]
        response = (
            ((plus * c2 + cross * s2) * (1.0 + ci**2) * 0.5 - 1j * (-plus * s2 + cross * c2) * ci)
            * (chirp_mass / self.mc_ref) ** (5.0 / 6.0)
            / v["luminosity_distance"]
        )
        tau = torch.tensor((v["delta_tc"] + delays).T, dtype=torch.float64, device=self.device)
        carrier, _ = self.carrier(phi, tau)
        resp_t = torch.tensor(response.T, dtype=torch.complex64, device=self.device)
        return carrier * self.envelope * resp_t[..., None]

    def selected(
        self,
        physical: np.ndarray,
        snr2,
        min_snr: float,
        *,
        include_tides: bool = True,
    ) -> np.ndarray:
        """Boolean selection mask ``rho_opt >= min_snr``."""
        phys = np.atleast_2d(np.asarray(physical, dtype=float))
        if min_snr <= 0.0:
            return np.ones(len(phys), dtype=bool)
        if self.moment is None:
            snr2_np = snr2.detach().cpu().numpy() if hasattr(snr2, "detach") else np.asarray(snr2)
            return snr2_np >= (0.985 * float(min_snr)) ** 2
        names = BNS_PARAM_NAMES if include_tides else BBH_PARAM_NAMES
        v = {name: phys[:, k] for k, name in enumerate(names)}
        _, _, chirp_mass = component_masses(v["delta_chirp_mass"], v["mass_ratio"], self.mc_ref)
        plus, cross, _ = antenna_grid_numpy(v["phi"], v["sin_dec"], self.ifos)
        c2, s2, ci = np.cos(2.0 * v["psi"]), np.sin(2.0 * v["psi"]), v["cos_inclination"]
        pattern = ((plus * c2 + cross * s2) * (1.0 + ci**2) * 0.5) ** 2 + (
            (-plus * s2 + cross * c2) * ci
        ) ** 2
        amp = amplitude_scale(chirp_mass) / v["luminosity_distance"]
        exact = amp**2 * 4.0 * (pattern * self.moment[:, None]).sum(0)
        return exact >= float(min_snr) ** 2

    def robust(self) -> "FactorizedEvent":
        """IRLS-reweighted copy of the event so glitches cannot capture Stages 1-4."""
        torch = self.torch
        power = np.abs(self.data_numpy) ** 2
        proposal = ShapeProposal(
            power, self.segment_numpy, box=self.shape_range, keep=self.keep, d_real=2
        )
        maps = proposal.map_shapes()  # (det, bands, 2)
        weight = np.empty_like(power)
        for d in range(self.n_det):
            for k in range(self.nsegs):
                alpha, delta = maps[d, k, 0], maps[d, k, 1]
                band = self.segment_numpy == k
                weight[d, band] = alpha / np.sqrt(delta**2 + power[d, band])
        scale = np.sqrt(weight)
        other = copy.copy(self)
        other.data_numpy = self.data_numpy * scale
        other.data = torch.tensor(other.data_numpy, dtype=torch.complex64, device=self.device)
        other.envelope = self.envelope * torch.tensor(
            scale, dtype=torch.float32, device=self.device
        )
        other.data_power_per_det = (other.data.abs() ** 2).double()
        other.data_power = other.data_power_per_det.sum(0)
        return other

    def shape_proposal(self, signal) -> ShapeProposal:
        """Build a :class:`ShapeProposal` from the phase-aligned residual of ``signal``."""
        sig = np.asarray(signal.detach().cpu() if hasattr(signal, "detach") else signal).astype(
            complex
        )
        overlap = np.sum(np.conj(self.data_numpy) * sig)
        residual = self.data_numpy - sig * np.exp(-1j * np.angle(overlap))
        if self.shape_per_detector:
            return ShapeProposal(
                np.abs(residual) ** 2,
                self.segment_numpy,
                box=self.shape_range,
                keep=self.keep,
                d_real=2,
            )
        power_sum = np.sum(np.abs(residual) ** 2, axis=0, keepdims=True)
        keep_any = np.all(self.keep, axis=0, keepdims=True)
        return ShapeProposal(
            power_sum,
            self.segment_numpy,
            box=self.shape_range,
            keep=keep_any,
            d_real=2 * self.n_det,
        )

    def log_likelihood_gaussian(self, signals, *, normalized: bool = True):
        """Phase-marginalized Gaussian log-likelihood and ``snr2`` on compressed bins.

        With ``normalized=True`` returns the exact normalized whitened-bin log
        density (including ``-0.5 sum |d|^2 - N_kept ln(2 pi)``), directly
        comparable to :meth:`log_likelihood_shapes` for Bayes factors.
        With ``normalized=False`` returns the log-likelihood ratio
        ``ln I_0(|<d, h>|) - 0.5 <h, h>`` (matching ``HERON-BNS/bns_pe/batched.py``).
        """
        torch = self.torch
        cross = (self.data.conj() * signals).sum(1)
        norm = (signals.abs() ** 2).sum(1)
        overlap = cross.sum(-1).abs().double()
        snr2 = norm.sum(-1).double()
        llr = torch.log(torch.special.i0e(overlap)) + overlap - 0.5 * snr2
        if normalized:
            llr = llr + self.data_log_norm_gaussian
        return llr, snr2

    def log_likelihood_shapes(
        self,
        signals,
        shapes: np.ndarray,
        *,
        phases: Optional[int] = None,
        chunk: int = 8,
    ):
        """Phase-marginalized hyperbolic log-likelihood for per-sample ``shapes``.

        Supports both ``shape_per_detector=True`` (``shapes`` of shape
        ``(N, n_det, n_bands, 2)``) and shared-across-detectors
        ``shape_per_detector=False`` (``shapes`` of shape ``(N, 1, n_bands, 2)``).
        Returns float64 ``(N,)`` on ``self.device``.
        """
        torch = self.torch
        sh = torch.as_tensor(shapes, dtype=torch.float64, device=self.device)
        alpha, delta = sh[..., 0], sh[..., 1]  # (N, n_sh_det, n_bands)
        x = alpha * delta

        if self.shape_per_detector:
            constant = (
                1.5 * torch.log(alpha / delta)
                - 0.5 * np.log(2.0 * np.pi)
                - torch.log(2.0 * alpha)
                - 0.5 * torch.log(np.pi / (2.0 * x))
                - torch.log1p(1.0 / x)
            )
            counts = torch.tensor(
                np.stack(
                    [np.bincount(self.segment_numpy[k], minlength=sh.shape[2]) for k in self.keep]
                ),
                dtype=torch.float64,
                device=self.device,
            )
            const_sum = (constant * counts).sum((1, 2))
            alpha_b = alpha[:, :, self.segment].float()
            delta_b = delta[:, :, self.segment].float()
            cross = self.data.conj() * signals
            base = self.data.abs() ** 2 + signals.abs() ** 2
            overlap = cross.sum((1, 2)).abs()
            n_ph = (
                int(np.clip(16.0 * np.sqrt(float(overlap.max()) if len(overlap) else 1.0), 64, 1024))
                if phases is None
                else int(phases)
            )
            values = torch.empty(len(signals), n_ph, dtype=torch.float64, device=self.device)
            for a in range(0, n_ph, int(chunk)):
                angle = (
                    2.0 * np.pi * torch.arange(a, min(a + chunk, n_ph), device=self.device) / n_ph
                )
                rot = torch.polar(torch.ones_like(angle), angle).to(torch.complex64)
                power = (
                    base[:, None] - 2.0 * (cross[:, None] * rot[None, :, None, None]).real
                ).clamp_min(0.0)
                term = alpha_b[:, None] * power / (
                    torch.sqrt(delta_b[:, None] ** 2 + power) + delta_b[:, None]
                )
                values[:, a : a + chunk] = -term.double().sum((2, 3))
            return const_sum + torch.logsumexp(values, dim=1) - np.log(n_ph)

        # Shared across detectors: d_real = 2 * n_det
        d_real = 2 * self.n_det
        lam = 0.5 * (d_real + 1.0)
        x_np = x[:, 0, :].detach().cpu().numpy()
        log_ke = torch.tensor(
            np.log(np.maximum(kve(lam, x_np), 1e-300)), dtype=torch.float64, device=self.device
        )
        a_s, d_s = alpha[:, 0, :], delta[:, 0, :]
        constant = (
            lam * torch.log(a_s / d_s)
            + 0.5 * (1.0 - d_real) * np.log(2.0 * np.pi)
            - torch.log(2.0 * a_s)
            - log_ke
        )
        keep_all = np.all(self.keep, axis=0)
        counts = torch.tensor(
            np.bincount(self.segment_numpy[keep_all], minlength=sh.shape[2]),
            dtype=torch.float64,
            device=self.device,
        )
        const_sum = (constant * counts).sum(1)
        alpha_b = a_s[:, self.segment].float()
        delta_b = d_s[:, self.segment].float()
        cross = (self.data.conj() * signals).sum(1)
        base = self.data_power.float() + (signals.abs() ** 2).sum(1)
        overlap = cross.sum(-1).abs()
        n_ph = (
            int(np.clip(16.0 * np.sqrt(float(overlap.max()) if len(overlap) else 1.0), 64, 1024))
            if phases is None
            else int(phases)
        )
        values = torch.empty(len(signals), n_ph, dtype=torch.float64, device=self.device)
        for a in range(0, n_ph, int(chunk)):
            angle = 2.0 * np.pi * torch.arange(a, min(a + chunk, n_ph), device=self.device) / n_ph
            rot = torch.polar(torch.ones_like(angle), angle).to(torch.complex64)
            power = (
                base[:, None] - 2.0 * (cross[:, None] * rot[None, :, None]).real
            ).clamp_min(0.0)
            term = alpha_b[:, None] * power / (
                torch.sqrt(delta_b[:, None] ** 2 + power) + delta_b[:, None]
            )
            values[:, a : a + chunk] = -term.double().sum(-1)
        return const_sum + torch.logsumexp(values, dim=1) - np.log(n_ph)


# ---------------------------------------------------------------------------
# Stage 1 & 2 helpers: intrinsic pool, rejuvenation, tempered SMC
# ---------------------------------------------------------------------------


def _lag_grids(config: FactorizedISConfig) -> tuple[np.ndarray, np.ndarray]:
    fine = np.arange(-config.t_halfwidth - 0.03, config.t_halfwidth + 0.03 + 1e-9, 1e-4)
    return fine, fine[::3]


def _ess(log_w: np.ndarray) -> float:
    finite = log_w[np.isfinite(log_w)]
    if finite.size == 0:
        return 0.0
    return float(np.exp(2.0 * logsumexp(finite) - logsumexp(2.0 * finite)))


def _phases_for_intrinsic(event: FactorizedEvent, v: np.ndarray, config: FactorizedISConfig):
    m1, m2, chirp_mass = component_masses(v[:, 0], v[:, 1], event.mc_ref)
    if config.include_tides:
        l1, l2 = deformabilities(v[:, 3], m1, m2, lambda_max=config.lambda_max)
    else:
        l1 = np.zeros_like(m1)
        l2 = np.zeros_like(m1)
    return event.residual_phase(m1, m2, v[:, 2], v[:, 2], l1, l2), chirp_mass


def _intrinsic_statistic(
    event: FactorizedEvent,
    v: np.ndarray,
    lags: np.ndarray,
    config: FactorizedISConfig,
    chunk: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-detector peak matched-filter SNR^2 ``S = sum_d peak_d``, ``peak``, and ``lag``."""
    torch = event.torch
    phi, _ = _phases_for_intrinsic(event, v, config)
    z, norm = event.matched_filter(phi, lags, chunk=chunk)
    power = z.abs() ** 2 / norm.clamp_min(1e-30)
    peak, index = power.max(-1)
    index = index.clamp(1, power.shape[-1] - 2)
    left = power.gather(-1, index[..., None] - 1)[..., 0]
    right = power.gather(-1, index[..., None] + 1)[..., 0]
    centre = power.gather(-1, index[..., None])[..., 0]
    curvature = (left - 2.0 * centre + right).clamp_max(-1e-12)
    offset = (0.5 * (left - right) / curvature).clamp(-1.0, 1.0)
    grid = torch.as_tensor(lags, dtype=torch.float64, device=event.device)
    lag = grid[index] + offset.double() * (grid[1] - grid[0])
    return (
        peak.sum(-1).double().cpu().numpy(),
        peak.double().cpu().numpy(),
        lag.cpu().numpy(),
    )


class _UniformBox:
    def __init__(self, box: np.ndarray):
        self.box = np.asarray(box, dtype=float)
        self.log_density = float(-np.sum(np.log(self.box[:, 1] - self.box[:, 0])))

    def draw(self, rng: np.random.Generator, count: int) -> np.ndarray:
        return rng.uniform(self.box[:, 0], self.box[:, 1], (int(count), len(self.box)))

    def logpdf(self, x: np.ndarray) -> np.ndarray:
        inside = np.all((x >= self.box[:, 0]) & (x <= self.box[:, 1]), axis=1)
        return np.where(inside, self.log_density, -np.inf)


class _StudentT:
    def __init__(self, mean: np.ndarray, covariance: np.ndarray, scale: np.ndarray, df: float):
        self.mean = np.asarray(mean, dtype=float)
        self.scale = np.asarray(scale, dtype=float)
        self.df = float(df)
        self.dim = int(len(mean))
        self.cholesky = np.linalg.cholesky(covariance)
        self.constant = float(
            gammaln(0.5 * (self.df + self.dim))
            - gammaln(0.5 * self.df)
            - 0.5 * self.dim * np.log(self.df * np.pi)
            - np.sum(np.log(np.diag(self.cholesky)))
            - np.sum(np.log(self.scale))
        )

    def draw(self, rng: np.random.Generator, count: int) -> np.ndarray:
        z = rng.normal(size=(int(count), self.dim)) @ self.cholesky.T
        denom = np.sqrt(rng.chisquare(self.df, int(count)) / self.df)[:, None]
        return (self.mean + z / denom) * self.scale

    def logpdf(self, x: np.ndarray) -> np.ndarray:
        y = np.linalg.solve(self.cholesky, (x / self.scale - self.mean).T)
        return self.constant - 0.5 * (self.df + self.dim) * np.log1p(
            np.sum(y**2, axis=0) / self.df
        )


def intrinsic_pool(
    event: FactorizedEvent,
    config: FactorizedISConfig,
    rng: np.random.Generator,
    lags: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[float], float, float]:
    """Adaptive defensive Student-t importance sampling towards ``pi_int * exp(S / 2)``.

    Returns ``(points, stats, log_priors, log_weights, ess_history, log_z_t, log_z_t_err)``.
    """
    box = config.intrinsic_box()
    scale = box[:, 1] - box[:, 0]
    uniform = _UniformBox(box)
    components: list[Callable[[np.ndarray], np.ndarray]] = []
    counts: list[int] = []
    points: list[np.ndarray] = []
    stats: list[np.ndarray] = []
    priors: list[np.ndarray] = []
    history: list[float] = []
    weights = np.empty(0, dtype=float)

    for r in range(int(config.pool_rounds) + 1):
        if r == 0:
            proposal = uniform.logpdf
            count = int(config.pool_first)
            draws = uniform.draw(rng, count)
        else:
            x = np.concatenate(points)
            log_w = weights
            beta = 1.0
            while _ess(beta * log_w) < config.pool_floor and beta > 1e-3:
                beta *= 0.7
            finite = np.isfinite(log_w)
            w = np.zeros_like(log_w)
            if finite.any():
                w[finite] = np.exp(beta * log_w[finite] - logsumexp(beta * log_w[finite]))
            else:
                w[:] = 1.0 / len(w)
            mean = w @ (x / scale)
            centred = x / scale - mean
            cov = (centred * w[:, None]).T @ centred * config.pool_inflate / beta + 1e-10 * np.eye(
                len(box)
            )
            student = _StudentT(mean, cov, scale, config.pool_df)
            def_w = float(config.pool_defensive)
            proposal = lambda xx, s=student, dw=def_w: np.logaddexp(  # noqa: E731
                np.log1p(-dw) + s.logpdf(xx), np.log(dw) + uniform.logpdf(xx)
            )
            count = int(config.pool_size)
            from_u = rng.uniform(size=count) < def_w
            draws = np.where(from_u[:, None], uniform.draw(rng, count), student.draw(rng, count))

        prior = config.intrinsic_log_prior(draws, event.mc_ref, spin=True)
        val = np.zeros(count, dtype=float)
        valid = np.isfinite(prior)
        if valid.any():
            val[valid] = _intrinsic_statistic(event, draws[valid], lags, config)[0]
        components.append(proposal)
        counts.append(count)
        points.append(draws)
        stats.append(val)
        priors.append(prior)

        everything = np.concatenate(points)
        total_n = sum(counts)
        mixture = logsumexp(
            [np.log(n / total_n) + c(everything) for n, c in zip(counts, components)], axis=0
        )
        target = np.concatenate(priors) + 0.5 * np.concatenate(stats)
        weights = np.where(np.isfinite(target), target - mixture, -np.inf)
        history.append(_ess(weights))

    n_pool = len(weights)
    finite = np.isfinite(weights)
    if finite.any():
        log_z_t = float(logsumexp(weights[finite]) - np.log(n_pool))
        ess_pool = _ess(weights)
        log_z_t_err = float(np.sqrt(max(1.0 / max(ess_pool, 1.0) - 1.0 / n_pool, 0.0)))
    else:
        log_z_t, log_z_t_err = -np.inf, np.inf
    return (
        np.concatenate(points),
        np.concatenate(stats),
        np.concatenate(priors),
        weights,
        history,
        log_z_t,
        log_z_t_err,
    )


def rejuvenate_atoms(
    event: FactorizedEvent,
    config: FactorizedISConfig,
    rng: np.random.Generator,
    lags: np.ndarray,
    v: np.ndarray,
    s: np.ndarray,
    pool: np.ndarray,
    pool_w: np.ndarray,
    steps: int,
    target_accept: float = 0.3,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Resample-move Metropolis rejuvenation preserving ``pi_int * exp(S / 2)``."""
    if int(steps) <= 0:
        return v, s, 0.0
    box = config.intrinsic_box()
    dim = len(box)
    scale = box[:, 1] - box[:, 0]
    beta = 1.0
    while _ess(beta * pool_w) < config.pool_floor and beta > 1e-3:
        beta *= 0.7
    finite = np.isfinite(pool_w)
    w = np.zeros_like(pool_w)
    if finite.any():
        w[finite] = np.exp(beta * pool_w[finite] - logsumexp(beta * pool_w[finite]))
    else:
        w[:] = 1.0 / len(w)
    x = pool / scale
    centred = x - w @ x
    cov = (centred * w[:, None]).T @ centred + 1e-12 * np.eye(dim)
    v, s = v.copy(), s.copy()
    log_t = config.intrinsic_log_prior(v, event.mc_ref, spin=True) + 0.5 * s
    step = (2.38 / np.sqrt(dim)) * 0.5
    accepted: list[float] = []

    for k in range(int(steps)):
        if k >= 3:
            y = v / scale
            cy = y - y.mean(0)
            pop = cy.T @ cy / len(y) + 1e-12 * np.eye(dim)
            if np.linalg.matrix_rank(pop) == dim:
                cov = pop
        chol = np.linalg.cholesky(cov)
        prop = v + step * (rng.normal(size=v.shape) @ chol.T) * scale
        prior = config.intrinsic_log_prior(prop, event.mc_ref, spin=True)
        val = np.full(len(v), -np.inf, dtype=float)
        ok = np.isfinite(prior)
        if ok.any():
            val[ok] = _intrinsic_statistic(event, prop[ok], lags, config)[0]
        log_new = np.where(ok, prior + 0.5 * val, -np.inf)
        accept = np.log(rng.uniform(size=len(v))) < (log_new - log_t)
        v[accept], s[accept], log_t[accept] = prop[accept], val[accept], log_new[accept]
        rate = float(accept.mean())
        accepted.append(rate)
        step *= float(np.exp(rate - target_accept))

    return v, s, float(np.mean(accepted)) if accepted else 0.0


def tempered_pool(
    event: FactorizedEvent,
    config: FactorizedISConfig,
    rng: np.random.Generator,
    lags: np.ndarray,
    particles: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, int, float, float, float]:
    """Likelihood-tempered SMC intrinsic stage with exact unbiased ``ln Z_t``."""
    box = config.intrinsic_box()
    dim = len(box)
    scale = box[:, 1] - box[:, 0]
    uniform = _UniformBox(box)
    n_p = int(particles)
    x = uniform.draw(rng, n_p)
    prior = config.intrinsic_log_prior(x, event.mc_ref, spin=True)
    s = np.zeros(n_p, dtype=float)
    ok = np.isfinite(prior)
    if ok.any():
        s[ok] = _intrinsic_statistic(event, x[ok], lags, config)[0]
    log_w = np.where(ok, prior - uniform.logpdf(x), -np.inf)
    # Initial SMC normalizing constant Z_0 = mean(pi_int / q_uniform) (should be ~1)
    log_z_t = float(logsumexp(log_w[np.isfinite(log_w)]) - np.log(n_p)) if ok.any() else -np.inf
    var_log_z = float(max(1.0 / max(_ess(log_w), 1.0) - 1.0 / n_p, 0.0)) if ok.any() else np.inf
    # Normalize initial particle weights (keep relative shape for first step)
    beta, levels, accepted = 0.0, 0, []
    step = 2.38 / np.sqrt(dim)

    def resample_sys(lw):
        fin = np.isfinite(lw)
        w = np.zeros_like(lw)
        w[fin] = np.exp(lw[fin] - logsumexp(lw[fin]))
        w /= w.sum()
        u = (rng.uniform() + np.arange(n_p)) / n_p
        return np.minimum(np.searchsorted(np.cumsum(w), u), n_p - 1)

    # Resample once to prior so initial particles have equal weights (Z_0 already accounted for)
    idx0 = resample_sys(log_w)
    x, s, prior = x[idx0], s[idx0], prior[idx0]
    log_w = np.zeros(n_p, dtype=float)

    beta_end = 1.0
    while beta < beta_end and levels < int(config.tempered_max_levels):
        levels += 1
        half = 0.5 * np.where(np.isfinite(s), s, 0.0)
        beta_end = min(beta_end, float(config.tempered_cap) / max(float(half.max()), 1e-9))
        if beta >= beta_end:
            break
        target = float(config.tempered_ess_fraction) * min(_ess(log_w), float(n_p))
        if _ess(log_w + (beta_end - beta) * half) >= target:
            delta = beta_end - beta
        else:
            lo, hi = 0.0, beta_end - beta
            for _ in range(50):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if _ess(log_w + mid * half) >= target else (lo, mid)
            delta = max(lo, 1e-12)
        incr = delta * half
        log_w = log_w + incr
        log_z_t += float(logsumexp(log_w) - np.log(n_p))
        ess_step = _ess(log_w)
        var_log_z += max(1.0 / max(ess_step, 1.0) - 1.0 / n_p, 0.0)
        beta = min(beta_end, beta + delta)

        index = resample_sys(log_w)
        x, s, prior = x[index], s[index], prior[index]
        log_w = np.zeros(n_p, dtype=float)
        log_t = prior + 0.5 * beta * s

        for _ in range(int(config.tempered_moves)):
            y = x / scale
            cy = y - y.mean(0)
            cov = cy.T @ cy / n_p + 1e-14 * np.eye(dim)
            prop = x + step * (rng.normal(size=x.shape) @ np.linalg.cholesky(cov).T) * scale
            p_new = config.intrinsic_log_prior(prop, event.mc_ref, spin=True)
            val = np.zeros(n_p, dtype=float)
            good = np.isfinite(p_new)
            if good.any():
                val[good] = _intrinsic_statistic(event, prop[good], lags, config)[0]
            log_new = np.where(good, p_new + 0.5 * beta * val, -np.inf)
            accept = np.log(rng.uniform(size=n_p)) < (log_new - log_t)
            x[accept] = prop[accept]
            s[accept] = val[accept]
            prior[accept] = p_new[accept]
            log_t[accept] = log_new[accept]
            rate = float(accept.mean())
            accepted.append(rate)
            step *= float(np.exp(rate - 0.3))

    if levels == 0 or beta < beta_end:
        incr = (beta_end - beta) * 0.5 * np.where(np.isfinite(s), s, 0.0)
        log_w = log_w + incr
        log_z_t += float(logsumexp(log_w) - np.log(n_p))
        ess_step = _ess(log_w)
        var_log_z += max(1.0 / max(ess_step, 1.0) - 1.0 / n_p, 0.0)
        index = resample_sys(log_w)
        x, s, prior, beta = x[index], s[index], prior[index], beta_end

    return (
        x,
        s,
        prior,
        beta,
        levels,
        float(np.mean(accepted)) if accepted else 0.0,
        log_z_t,
        float(np.sqrt(max(var_log_z, 0.0))),
    )


# ---------------------------------------------------------------------------
# Stage 3 & 4: coherent extrinsic quadrature & per-atom refinement
# ---------------------------------------------------------------------------


def _lag_groups(
    lag: np.ndarray,
    count: int,
    rng: np.random.Generator,
    iterations: int = 20,
    peak: Optional[np.ndarray] = None,
) -> np.ndarray:
    """k-means clustering of per-detector arrival-time lags."""
    if count <= 1 or len(lag) <= 1:
        return np.zeros(len(lag), dtype=np.int64)
    arr = lag.copy()
    if peak is not None:
        arr = arr - (np.sum(peak * arr, axis=1) / np.maximum(np.sum(peak, axis=1), 1e-30))[:, None]
    x = (arr - arr.mean(0)) / 1e-3
    k = min(int(count), len(x))
    centres = x[rng.choice(len(x), k, replace=False)]
    label = np.zeros(len(x), dtype=np.int64)
    for _ in range(int(iterations)):
        label = np.argmin(((x[:, None] - centres[None]) ** 2).sum(-1), axis=1)
        for c in range(k):
            if np.any(label == c):
                centres[c] = x[label == c].mean(0)
    return label


def sample_extrinsic_cells(
    sky_grid: _SkyGrid,
    z: np.ndarray,
    norm: np.ndarray,
    lags: np.ndarray,
    config: FactorizedISConfig,
    ifos: Sequence[str],
    count: int,
    generator,
    *,
    device: str = "cpu",
    pixel_chunk: int = 16384,
) -> tuple[dict[str, Any], float]:
    """BAYESTAR-like coherent quadrature & cell sampling over extrinsic parameters."""
    torch = _require_torch()
    f64 = dict(device=device, dtype=torch.float64)
    phi = sky_grid.phi_centers
    sin_dec = sky_grid.sin_dec_centers
    plus0, cross0, delays = (torch.tensor(v, **f64) for v in antenna_grid_numpy(phi, sin_dec, ifos))
    z_t = torch.tensor(z, device=device)
    norm_t = torch.tensor(norm, **f64)
    n_det = len(z_t)
    n_tc = int(config.n_tc)
    n_psi = int(config.n_psi)
    n_iota = int(config.n_iota)
    n_r = int(config.n_r)
    d0 = float(config.d0)
    d_lo, d_hi = float(config.distance_range[0]), float(config.distance_range[1])
    p_dist = float(config.distance_power)  # prior r^(-(p_dist + 2)) in r = d0 / d_L
    r_exp = -(p_dist + 2.0)

    tc = torch.linspace(-config.t_halfwidth, config.t_halfwidth, n_tc, **f64)
    step_tc = float(tc[1] - tc[0]) if n_tc > 1 else 2.0 * float(config.t_halfwidth)
    lag0, dlag = float(lags[0]), float(lags[1] - lags[0])
    n_lags = len(lags)

    def filters(pixel, time_val):
        pos = (time_val[None] + delays[:, pixel] - lag0) / dlag
        idx = pos.floor().long().clamp(0, n_lags - 2)
        w = pos - idx
        zd = torch.stack(
            [z_t[d][idx[d]] * (1.0 - w[d]) + z_t[d][idx[d] + 1] * w[d] for d in range(n_det)]
        )
        nd = torch.stack(
            [norm_t[d][idx[d]] * (1.0 - w[d]) + norm_t[d][idx[d] + 1] * w[d] for d in range(n_det)]
        )
        return zd, nd

    psi = (torch.arange(n_psi, **f64) + 0.5) * np.pi / n_psi
    cos_iota = -1.0 + (torch.arange(n_iota, **f64) + 0.5) * 2.0 / n_iota
    c2, s2 = torch.cos(2.0 * psi), torch.sin(2.0 * psi)
    unit = (torch.arange(n_r, **f64) + 0.5) / n_r

    def eval_cells(pixel, j):
        zd, nd = filters(pixel, tc[j])
        fp = plus0[:, pixel, None] * c2 + cross0[:, pixel, None] * s2
        fx = -plus0[:, pixel, None] * s2 + cross0[:, pixel, None] * c2
        response = torch.complex(fp[..., None] * (1.0 + cos_iota**2) * 0.5, -fx[..., None] * cos_iota)
        kappa = torch.einsum("dnsi,dn->nsi", response.conj(), zd).abs()
        rho2 = torch.einsum("dnsi,dn->nsi", response.abs() ** 2, nd).clamp_min(1e-30)
        rho = rho2.sqrt()
        r_floor = torch.full_like(rho, d0 / d_hi)
        if config.min_snr > 0.0:
            r_low = torch.maximum(r_floor, 0.85 * float(config.min_snr) / rho)
        else:
            r_low = r_floor
        peak = kappa / rho2
        start = torch.maximum(r_low, peak - 6.0 / rho)
        stop = torch.minimum(torch.full_like(rho, d0 / d_lo), torch.maximum(peak + 6.0 / rho, start))
        width = (stop - start).clamp_min(0.0)
        r = start[..., None] + width[..., None] * unit
        arg = kappa[..., None] * r
        val = (
            torch.log(torch.special.i0e(arg))
            + arg
            - 0.5 * rho2[..., None] * r**2
            + r_exp * torch.log(r.clamp_min(1e-300))
            + torch.log(width[..., None].clamp_min(1e-300))
        )
        return torch.where(width[..., None] > 0.0, val, -torch.inf), start, width

    bound = torch.empty(len(phi), n_tc, device=device, dtype=torch.float32)
    for a in range(0, len(phi), int(pixel_chunk)):
        pix = torch.arange(a, min(a + pixel_chunk, len(phi)), device=device)
        zd, nd = filters(pix[:, None], tc[None, :])
        bound[a : a + pixel_chunk] = (0.5 * (zd.abs() ** 2 / nd.clamp_min(1e-30)).sum(0)).float()
    pairs = torch.nonzero(bound >= bound.max() - float(config.quad_margin))
    if len(pairs) > int(config.max_pairs):
        top = torch.topk(bound[pairs[:, 0], pairs[:, 1]], int(config.max_pairs)).indices
        pairs = pairs[top]

    pair_chunk = int(config.pair_chunk)
    values = torch.empty(len(pairs), **f64)
    for a in range(0, len(pairs), pair_chunk):
        pix, j = pairs[a : a + pair_chunk].T
        values[a : a + pair_chunk] = torch.logsumexp(eval_cells(pix, j)[0].flatten(1), dim=1)
    total = torch.logsumexp(values, 0)
    chosen = torch.multinomial(
        torch.exp(values - total), int(count), replacement=True, generator=generator
    )
    pix_c, j_c = pairs[chosen].T

    out: dict[str, list] = {
        k: [] for k in ("pixel", "tc", "psi", "cos_iota", "r", "r_width", "log_density")
    }
    for a in range(0, int(count), pair_chunk):
        sl = slice(a, a + pair_chunk)
        val, start, width = eval_cells(pix_c[sl], j_c[sl])
        flat = val.flatten(1)
        cell = torch.multinomial(torch.softmax(flat, 1), 1, generator=generator)[:, 0]
        log_cell = torch.log_softmax(flat, 1).gather(1, cell[:, None])[:, 0]
        i_psi = cell // (n_iota * n_r)
        i_iota = (cell // n_r) % n_iota
        i_r = cell % n_r
        rows = torch.arange(len(cell), device=device)
        cell_w = width[rows, i_psi, i_iota] / n_r
        out["pixel"].append(pix_c[sl])
        out["tc"].append(tc[j_c[sl]] - 0.5 * step_tc)
        out["psi"].append(i_psi * np.pi / n_psi)
        out["cos_iota"].append(-1.0 + i_iota * 2.0 / n_iota)
        out["r"].append(start[rows, i_psi, i_iota] + cell_w * i_r)
        out["r_width"].append(cell_w)
        out["log_density"].append(
            values[chosen[sl]]
            - total
            + log_cell
            - torch.log(cell_w.clamp_min(1e-300))
            - np.log(step_tc * (np.pi / n_psi) * (2.0 / n_iota))
        )

    result: dict[str, Any] = {k: torch.cat(v).cpu().numpy() for k, v in out.items()}
    result["widths"] = dict(tc=step_tc, psi=np.pi / n_psi, cos_iota=2.0 / n_iota)
    result["sky"] = (
        torch.zeros(len(phi), **f64)
        .index_add_(0, pairs[:, 0], torch.exp(values - total))
        .cpu()
        .numpy()
    )
    return result, float(total)


def _draw_extrinsic_exact(
    event: FactorizedEvent,
    phi_phase,
    chirp_mass: np.ndarray,
    cells: dict[str, Any],
    shift: np.ndarray,
    rng: np.random.Generator,
    sky_grid: _SkyGrid,
    config: FactorizedISConfig,
    cells_per_atom: int = 32,
    chunk: int = 8,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Per-atom extrinsic refinement evaluating exact matched filter per candidate."""
    torch = event.torch
    count = len(shift)
    width = cells["widths"]
    n_det = event.n_det
    cands = int(config.candidates)
    widen = int(config.widen)
    d0 = float(config.d0)
    r_exp = -(float(config.distance_power) + 2.0)
    total = int(cells_per_atom) * cands

    member = np.repeat(
        rng.integers(len(cells["pixel"]), size=(count, int(cells_per_atom))), cands, axis=1
    )
    u = rng.uniform(size=(5, count, total))
    sky_phi, sin_dec = sky_grid.sample_subpixels(cells["pixel"][member], rng, sub=int(config.sub))
    tc = cells["tc"][member] + shift[:, None] + width["tc"] * (widen * u[0] - 0.5 * (widen - 1))
    psi = cells["psi"][member] + width["psi"] * u[1]
    cos_iota = cells["cos_iota"][member] + width["cos_iota"] * u[2]
    r = cells["r"][member] + cells["r_width"][member] * u[3]

    plus, cross, delays = antenna_grid_numpy(sky_phi.ravel(), sin_dec.ravel(), event.ifos)
    shape = (n_det, count, total)
    plus, cross, delays = plus.reshape(shape), cross.reshape(shape), delays.reshape(shape)
    c2, s2 = np.cos(2.0 * psi), np.sin(2.0 * psi)
    response = (plus * c2 + cross * s2) * (1.0 + cos_iota**2) * 0.5 - 1j * (
        -plus * s2 + cross * c2
    ) * cos_iota
    arrival = np.concatenate(list(tc[None] + delays), axis=1)
    z, norm = event.matched_filter(
        phi_phase, torch.as_tensor(arrival, dtype=torch.float64, device=event.device), chunk=chunk
    )
    z_np = z.cpu().numpy().astype(complex)
    norm_np = norm.cpu().numpy().astype(float)
    own = [slice(d * total, (d + 1) * total) for d in range(n_det)]
    zd = np.stack([z_np[:, d, own[d]] for d in range(n_det)])
    nd = np.stack([norm_np[:, d, own[d]] for d in range(n_det)])
    unit = (chirp_mass / event.mc_ref)[:, None] ** (5.0 / 6.0) * r / d0
    kappa = np.abs(np.sum(np.conj(response) * zd, axis=0)) * unit
    rho2 = np.sum(np.abs(response) ** 2 * nd, axis=0) * unit**2
    log_g = np.log(i0e(kappa)) + kappa - 0.5 * rho2 + r_exp * np.log(np.maximum(r, 1e-300))
    ratio = log_g - cells["log_density"][member]
    top = ratio.max(1, keepdims=True)
    share = np.exp(ratio - top)
    pick = (np.cumsum(share, 1) >= u[4, :, :1] * share.sum(1, keepdims=True)).argmax(1)
    rows = np.arange(count)
    chosen = dict(
        phi=sky_phi[rows, pick],
        sin_dec=sin_dec[rows, pick],
        tc=tc[rows, pick],
        psi=psi[rows, pick],
        cos_iota=cos_iota[rows, pick],
        r=r[rows, pick],
    )
    return chosen, log_g[rows, pick] - top[:, 0] - np.log(share.mean(1))


def _draw_extrinsic_grid(
    event: FactorizedEvent,
    phi_phase,
    chirp_mass: np.ndarray,
    cells: dict[str, Any],
    shift: np.ndarray,
    rng: np.random.Generator,
    sky_grid: _SkyGrid,
    lags: np.ndarray,
    config: FactorizedISConfig,
    rows_per_chunk: int = 128,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Fast per-atom refinement via linear interpolation on the atom's lag grid."""
    torch = event.torch
    dev = event.device
    count = len(shift)
    width = cells["widths"]
    cpa = int(config.cells_per_atom)
    cands = int(config.candidates)
    widen = int(config.widen)
    d0 = float(config.d0)
    r_exp = -(float(config.distance_power) + 2.0)
    total = cpa * cands

    z, norm = event.matched_filter(phi_phase, lags)
    lag0, dlag, n_lag = float(lags[0]), float(lags[1] - lags[0]), len(lags)
    tensors_np, vertices_np = _detector_geometry(event.ifos)
    tensors = torch.as_tensor(tensors_np, dtype=torch.float64, device=dev)
    vertices = torch.as_tensor(vertices_np, dtype=torch.float64, device=dev)
    table = {
        k: torch.as_tensor(cells[k], dtype=torch.float64, device=dev)
        for k in ("tc", "psi", "cos_iota", "r", "r_width", "log_density")
    }
    pixel_np = np.asarray(cells["pixel"], dtype=np.int64)
    unit0 = torch.as_tensor((chirp_mass / event.mc_ref) ** (5.0 / 6.0) / d0, dtype=torch.float64, device=dev)
    shift_t = torch.as_tensor(shift, dtype=torch.float64, device=dev)
    out = {key: np.empty(count, dtype=float) for key in ("phi", "sin_dec", "tc", "psi", "cos_iota", "r")}
    log_e = np.empty(count, dtype=float)
    gen = torch.Generator(device=dev).manual_seed(int(rng.integers(2**62)))

    for a in range(0, count, int(rows_per_chunk)):
        rows = slice(a, min(a + int(rows_per_chunk), count))
        n = rows.stop - rows.start
        member_t = torch.randint(
            len(pixel_np), (n, cpa), generator=gen, device=dev
        ).repeat_interleave(cands, dim=1)
        u = torch.rand((5, n, total), generator=gen, device=dev, dtype=torch.float64)
        sky_phi_np, sin_dec_np = sky_grid.sample_subpixels(
            pixel_np[member_t.cpu().numpy()], rng, sub=int(config.sub)
        )
        sky_phi = torch.as_tensor(sky_phi_np, dtype=torch.float64, device=dev)
        sin_dec = torch.as_tensor(sin_dec_np, dtype=torch.float64, device=dev)
        tc = (
            table["tc"][member_t]
            + shift_t[rows, None]
            + width["tc"] * (widen * u[0] - 0.5 * (widen - 1))
        )
        psi = table["psi"][member_t] + width["psi"] * u[1]
        cos_iota = table["cos_iota"][member_t] + width["cos_iota"] * u[2]
        r = table["r"][member_t] + table["r_width"][member_t] * u[3]

        plus, cross, delays = _antenna_grid_torch(sky_phi, sin_dec, tensors, vertices)
        c2, s2 = torch.cos(2.0 * psi), torch.sin(2.0 * psi)
        response = torch.complex(
            (plus * c2 + cross * s2) * (1.0 + cos_iota**2) * 0.5,
            -(-plus * s2 + cross * c2) * cos_iota,
        )
        position = ((tc[None] + delays - lag0) / dlag).clamp(0.0, n_lag - 1 - 1e-6)
        low = position.floor().long()
        frac = (position - low).permute(1, 0, 2)
        low = low.permute(1, 0, 2)
        zr, nr = z[rows], norm[rows]
        zd = zr.gather(2, low) * (1.0 - frac) + zr.gather(2, low + 1) * frac
        nd = nr.gather(2, low) * (1.0 - frac) + nr.gather(2, low + 1) * frac
        unit = unit0[rows, None] * r
        kappa = (response.conj().permute(1, 0, 2) * zd).sum(1).abs() * unit
        rho2 = (response.abs().permute(1, 0, 2) ** 2 * nd).sum(1) * unit**2
        log_g = (
            torch.log(torch.special.i0e(kappa))
            + kappa
            - 0.5 * rho2
            + r_exp * torch.log(r.clamp_min(1e-300))
        )
        ratio = log_g - table["log_density"][member_t]
        top = ratio.max(1, keepdim=True).values
        share = torch.exp(ratio - top)
        pick = (
            (torch.cumsum(share, 1) >= u[4, :, :1] * share.sum(1, keepdim=True))
            .double()
            .argmax(1)
        )
        index = torch.arange(n, device=dev)
        for key, value in (
            ("phi", sky_phi),
            ("sin_dec", sin_dec),
            ("tc", tc),
            ("psi", psi),
            ("cos_iota", cos_iota),
            ("r", r),
        ):
            out[key][rows] = value[index, pick].cpu().numpy()
        log_e[rows] = (log_g[index, pick] - top[:, 0] - torch.log(share.mean(1))).cpu().numpy()

    return out, log_e


# ---------------------------------------------------------------------------
# Stage 5 bridge to HyperWave GWLikelihoods
# ---------------------------------------------------------------------------


def _sample_von_mises_phase(
    overlap: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw coalescence phase ``phi_c in [0, 2 pi)`` from exact conditional Gaussian posterior.

    For dominant-mode LAL FD waveforms ``h(phi_c) = h(0) * exp(+2i phi_c)``, so
    ``Re<d, h(phi_c)> = |z| cos(2 phi_c + arg(z))``. Drawing ``2 phi_c`` from
    ``vonMises(-arg(z), |z|)`` and picking ``phi_c`` or ``phi_c + pi`` with
    probability 1/2 yields exact normalized density on ``[0, 2 pi)``:

        q(phi_c | z) = exp(Re(z * exp(2i phi_c))) / (2 pi I_0(|z|)).
    """
    z = np.asarray(overlap, dtype=np.complex128)
    kappa = np.abs(z)
    ang = np.angle(z)
    # Draw psi_rot = 2 * phi_c in [-pi, pi]
    psi_rot = np.array(
        [rng.vonmises(-a, k) if k > 1e-8 else rng.uniform(-np.pi, np.pi) for a, k in zip(ang, kappa)],
        dtype=float,
    )
    half_shift = rng.integers(0, 2, size=len(z)) * np.pi
    phi_c = ((psi_rot % (2.0 * np.pi)) * 0.5 + half_shift) % (2.0 * np.pi)
    log_i0 = np.log(i0e(kappa)) + kappa
    log_q_phi = np.real(z * np.exp(2j * phi_c)) - np.log(2.0 * np.pi) - log_i0
    return phi_c, log_q_phi


def _map_physical_to_gw_columns(
    physical: np.ndarray,
    event: FactorizedEvent,
    config: FactorizedISConfig,
    param_names: Sequence[str],
    rng: np.random.Generator,
    *,
    phase_values: Optional[np.ndarray] = None,
    lambda_split: Optional[np.ndarray] = None,
    extra_prior_samplers: Optional[Mapping[str, Callable[[int, np.random.Generator], np.ndarray]]] = None,
) -> np.ndarray:
    """Convert internal ``physical (N, D)`` array into ``GWLikelihoods`` waveform columns."""
    src_names = config.param_names
    v = {name: physical[:, i] for i, name in enumerate(src_names)}
    n = len(physical)
    m1, m2, mc = component_masses(v["delta_chirp_mass"], v["mass_ratio"], event.mc_ref)
    if config.include_tides:
        l1, l2 = deformabilities(
            v["lambda_tilde"], m1, m2, split=lambda_split, lambda_max=config.lambda_max
        )
    else:
        l1 = np.zeros(n, dtype=float)
        l2 = np.zeros(n, dtype=float)

    ra = (v["phi"] + event.gmst) % (2.0 * np.pi)
    dec = np.arcsin(np.clip(v["sin_dec"], -1.0, 1.0))
    cos_i = np.clip(v["cos_inclination"], -1.0, 1.0)
    theta_jn = np.arccos(cos_i)
    geocent_time = event.trigger_time + v["delta_tc"]
    phase = np.zeros(n, dtype=float) if phase_values is None else np.asarray(phase_values, float)

    mapping = {
        "chirp_mass": mc,
        "mass_ratio": v["mass_ratio"],
        "mass_1": m1,
        "mass_2": m2,
        "chi_1": v["chi_1"],
        "chi_2": v["chi_2"],
        "a_1": np.abs(v["chi_1"]),
        "a_2": np.abs(v["chi_2"]),
        "lambda_1": l1,
        "lambda_2": l2,
        "lambda_tilde": v["lambda_tilde"] if config.include_tides else np.zeros(n),
        "luminosity_distance": v["luminosity_distance"],
        "cos_theta_jn": cos_i,
        "cos_inclination": cos_i,
        "theta_jn": theta_jn,
        "inclination": theta_jn,
        "ra": ra,
        "dec": dec,
        "sin_dec": v["sin_dec"],
        "phi": v["phi"],
        "psi": v["psi"],
        "geocent_time": geocent_time,
        "delta_tc": v["delta_tc"],
        "phase": phase,
    }
    cols = []
    extra = extra_prior_samplers or {}
    for name in param_names:
        if name in mapping:
            cols.append(mapping[name])
        elif name in extra:
            cols.append(np.asarray(extra[name](n, rng), dtype=float))
        elif name in ("cos_tilt_1", "cos_tilt_2"):
            cols.append(np.ones(n, dtype=float))
        elif name in ("phi_12", "phi_jl", "eccentricity"):
            cols.append(np.zeros(n, dtype=float))
        else:
            raise KeyError(
                f"Template parameter {name!r} is not produced by FactorizedImportanceSampler; "
                "supply a prior sampler in `extra_prior_samplers` or fix it in static_parameters."
            )
    return np.column_stack(cols)


def _pack_shapes_for_gw_likelihood(shapes: np.ndarray, shape_per_detector: bool) -> np.ndarray:
    """Pack ``shapes (N, n_sh_det, nsegs, 2)`` into HyperWave ``GWLikelihoods`` column order."""
    n = shapes.shape[0]
    if shape_per_detector:
        # GWLikelihoods expects segment-major order: (seg0_ifo0, seg0_ifo1, ...)
        alpha = np.swapaxes(shapes[..., 0], 1, 2).reshape(n, -1)
        delta = np.swapaxes(shapes[..., 1], 1, 2).reshape(n, -1)
    else:
        alpha = shapes[:, 0, :, 0]
        delta = shapes[:, 0, :, 1]
    return np.concatenate([alpha, delta], axis=1)


# ---------------------------------------------------------------------------
# Result container & evidence / Bayes-factor statistics
# ---------------------------------------------------------------------------


def _evidence_and_error(
    log_w_unnorm: np.ndarray,
    log_z_t: float,
    log_z_t_err: float,
) -> tuple[float, float, float, float]:
    """Compute ``(log_z, log_z_err, ess, efficiency)`` from Stage-5 unnormalized log-weights."""
    n = len(log_w_unnorm)
    finite = np.isfinite(log_w_unnorm)
    if not finite.any():
        return -np.inf, np.inf, 0.0, 0.0
    log_mean = float(logsumexp(log_w_unnorm[finite]) - np.log(n))
    log_z = float(log_z_t) + log_mean
    ess = _ess(log_w_unnorm)
    eff = ess / float(n)
    var_s5 = max(1.0 / max(ess, 1.0) - 1.0 / float(n), 0.0)
    err = float(np.sqrt(var_s5 + float(log_z_t_err) ** 2))
    return log_z, err, ess, eff


def _paired_log_bf(log_w_num: np.ndarray, log_w_den: np.ndarray) -> tuple[float, float]:
    """Exact paired log Bayes factor ``ln(mean(w_num) / mean(w_den))`` and delta-method error."""
    n = len(log_w_num)
    fin_n = np.isfinite(log_w_num)
    fin_d = np.isfinite(log_w_den)
    if not (fin_n.any() and fin_d.any()):
        return np.nan, np.nan
    lmean_n = float(logsumexp(log_w_num[fin_n]) - np.log(n))
    lmean_d = float(logsumexp(log_w_den[fin_d]) - np.log(n))
    log_bf = lmean_n - lmean_d
    # Normalized ratios a_k = w_num_k / mean(w_num), b_k = w_den_k / mean(w_den)
    a = np.where(fin_n, np.exp(np.clip(log_w_num - lmean_n, -700.0, 700.0)), 0.0)
    b = np.where(fin_d, np.exp(np.clip(log_w_den - lmean_d, -700.0, 700.0)), 0.0)
    diff = a - b
    var_bf = float(np.mean(diff**2) / float(n))
    return float(log_bf), float(np.sqrt(max(var_bf, 0.0)))


@dataclass
class FactorizedISResult:
    """Output of :class:`FactorizedImportanceSampler`."""

    physical: np.ndarray
    parameter_names: list[str]
    log_q_unnorm: np.ndarray
    log_weights: dict[str, np.ndarray]
    log_evidence: dict[str, float]
    log_evidence_err: dict[str, float]
    log_evidence_gw: dict[str, float]
    ess: dict[str, float]
    efficiency: dict[str, float]
    log_evidence_t: float
    log_evidence_t_err: float
    log_p_sel: float
    log_shape_prior: float
    gaussian_norm_const: float
    log_bayes_factor_hyp_gauss: Optional[float] = None
    log_bayes_factor_err: Optional[float] = None
    shapes: Optional[np.ndarray] = None
    gw_samples: Optional[np.ndarray] = None
    gw_parameter_names: Optional[list[str]] = None
    atoms: Optional[np.ndarray] = None
    statistic: Optional[np.ndarray] = None
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def normalized_weights(self, kind: str = "hyperbolic") -> np.ndarray:
        """Normalized importance weights summing to 1 for ``kind``."""
        lw = self.log_weights[kind]
        fin = np.isfinite(lw)
        w = np.zeros(len(lw), dtype=float)
        if fin.any():
            w[fin] = np.exp(lw[fin] - logsumexp(lw[fin]))
            w /= w.sum()
        return w

    def resample(
        self,
        kind: str = "hyperbolic",
        *,
        n_samples: Optional[int] = None,
        rng: Optional[np.random.Generator] = None,
        use_gw_samples: bool = False,
    ) -> tuple[np.ndarray, list[str]]:
        """Systematic resampling to equally-weighted posterior samples."""
        gen = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
        w = self.normalized_weights(kind)
        if not np.any(w > 0.0):
            raise RuntimeError(f"No finite importance weights for kind={kind!r}.")
        arr = (
            self.gw_samples
            if (use_gw_samples and self.gw_samples is not None)
            else self.physical
        )
        names = (
            list(self.gw_parameter_names)
            if (use_gw_samples and self.gw_parameter_names is not None)
            else list(self.parameter_names)
        )
        m = len(arr) if n_samples is None else int(n_samples)
        u = (gen.uniform() + np.arange(m)) / float(m)
        idx = np.minimum(np.searchsorted(np.cumsum(w), u), len(arr) - 1)
        return arr[idx].copy(), names

    def to_result(
        self,
        kind: str = "hyperbolic",
        *,
        injection: Optional[Mapping[str, float]] = None,
        n_samples: Optional[int] = None,
        rng: Optional[np.random.Generator] = None,
        use_gw_samples: bool = True,
        priors: Optional[dict[str, tuple[float, float]]] = None,
        include_shapes: bool = False,
        shape_per_detector: bool = True,
    ):
        """Convert to a standard :class:`hyperwave.Result` (equally-weighted samples + evidence)."""
        from ..result import Result

        samples, names = self.resample(
            kind=kind, n_samples=n_samples, rng=rng, use_gw_samples=use_gw_samples
        )
        if include_shapes and kind == "hyperbolic" and self.shapes is not None:
            gen = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
            w = self.normalized_weights(kind)
            m = len(samples)
            u = (gen.uniform() + np.arange(m)) / float(m)
            idx = np.minimum(np.searchsorted(np.cumsum(w), u), len(w) - 1)
            sh_cols = _pack_shapes_for_gw_likelihood(self.shapes[idx], shape_per_detector)
            samples = np.concatenate([samples, sh_cols], axis=1)
            n_sh = sh_cols.shape[1] // 2
            names = names + [f"alpha_{i}" for i in range(n_sh)] + [f"delta_{i}" for i in range(n_sh)]

        meta = {
            "factorized_is": {
                "target_kind": str(kind),
                "log_evidence": {k: float(v) for k, v in self.log_evidence.items()},
                "log_evidence_err": {k: float(v) for k, v in self.log_evidence_err.items()},
                "log_evidence_gw": {k: float(v) for k, v in self.log_evidence_gw.items()},
                "ess": {k: float(v) for k, v in self.ess.items()},
                "efficiency": {k: float(v) for k, v in self.efficiency.items()},
                "log_evidence_t": float(self.log_evidence_t),
                "log_evidence_t_err": float(self.log_evidence_t_err),
                "log_p_sel": float(self.log_p_sel),
                "log_shape_prior": float(self.log_shape_prior),
                "gaussian_norm_const": float(self.gaussian_norm_const),
                "log_bayes_factor_hyp_gauss": (
                    None
                    if self.log_bayes_factor_hyp_gauss is None
                    else float(self.log_bayes_factor_hyp_gauss)
                ),
                "log_bayes_factor_err": (
                    None
                    if self.log_bayes_factor_err is None
                    else float(self.log_bayes_factor_err)
                ),
                "diagnostics": self.diagnostics,
            }
        }
        return Result(
            samples=samples,
            parameter_names=names,
            injection=None if injection is None else dict(injection),
            log_evidence=float(self.log_evidence[kind]),
            log_evidence_err=float(self.log_evidence_err[kind]),
            sampler="factorized_is",
            priors=priors,
            metadata=meta,
        )


# ---------------------------------------------------------------------------
# Main 5-stage FactorizedImportanceSampler driver
# ---------------------------------------------------------------------------


class FactorizedImportanceSampler:
    """Network-free 5-stage factorized importance sampler for HyperWave.

    Parameters
    ----------
    event : FactorizedEvent
        Prepared event data/templates (built via
        :meth:`FactorizedEvent.from_gw_likelihood`,
        :meth:`FactorizedEvent.from_lvk_gw`, or
        :meth:`FactorizedEvent.from_compressed`).
    config : FactorizedISConfig, optional
        Prior, waveform, quadrature, and sampler settings.
    gw_likelihood : GWLikelihoods, optional
        When supplied (and ``config.weight_backend != "compressed"``), Stage 5
        routes exact final weights through ``gw_likelihood.gaussian`` and
        ``gw_likelihood.hyperbolic_classic`` while keeping the exact batch
        contract.
    extra_prior_samplers : mapping, optional
        Optional ``{param_name: callable(n, rng) -> (n,)}`` for extra template
        parameters not modelled by the aligned-spin dominant-mode proposal
        (e.g. precession angles ``cos_tilt_1``, ``cos_tilt_2``, ``phi_12``,
        ``phi_jl`` when testing ``IMRPhenomPv2`` / ``IMRPhenomXPHM``). Because
        they are proposed from their exact prior, their density cancels
        identically in the importance weight.
    custom_log_prior : callable, optional
        Optional ``callable(gw_theta) -> (N,)`` exact normalized log prior in
        ``gw_likelihood`` coordinates (e.g. from Bilby priors in
        :class:`~hyperwave.inference.LVKinference`). When provided, Stage 5
        uses it (with the exact Jacobian from proposal coordinates) instead of
        the built-in analytic prior.
    """

    def __init__(
        self,
        event: FactorizedEvent,
        config: Optional[FactorizedISConfig] = None,
        *,
        gw_likelihood=None,
        extra_prior_samplers: Optional[Mapping[str, Callable]] = None,
        custom_log_prior: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    ):
        _require_torch()
        self.event = event
        self.config = config or FactorizedISConfig()
        self.gw_likelihood = gw_likelihood
        self.extra_prior_samplers = dict(extra_prior_samplers or {})
        self.custom_log_prior = custom_log_prior

    def estimate_selection_log_prob(self, rng: np.random.Generator) -> float:
        """Monte Carlo estimate of ``ln P(rho_opt >= min_snr)`` under the untruncated prior."""
        if self.config.min_snr <= 0.0:
            return 0.0
        draws = self.config.sample_prior(
            int(self.config.selection_mc_draws), self.event.mc_ref, rng
        )
        sel = self.event.selected(
            draws, None, self.config.min_snr, include_tides=self.config.include_tides
        )
        frac = float(np.mean(sel))
        if frac <= 0.0:
            raise RuntimeError(
                f"Selection probability is 0 for min_snr={self.config.min_snr}; "
                "check distance_range and mass_range."
            )
        return float(np.log(frac))

    def run(
        self,
        *,
        seed: Optional[int] = None,
        fixed_intrinsic: Optional[Sequence[float]] = None,
    ) -> FactorizedISResult:
        """Execute all 5 stages and return a :class:`FactorizedISResult`."""
        cfg = self.config
        event = self.event
        torch = event.torch
        run_seed = int(cfg.seed if seed is None else seed)
        rng = np.random.default_rng(run_seed)
        generator = torch.Generator(device=event.device).manual_seed(run_seed)
        started = time.perf_counter()
        seconds: dict[str, float] = {}

        fine_lags, coarse_lags = _lag_grids(cfg)
        sky_grid = _SkyGrid(cfg.fine, use_healpy=cfg.use_healpy, fixed_sky=cfg.fixed_sky)
        atoms = int(cfg.atoms)
        d0 = float(cfg.d0)

        # Selection-truncation normalization
        t_sel = time.perf_counter()
        log_p_sel = self.estimate_selection_log_prob(rng)
        seconds["selection_norm"] = time.perf_counter() - t_sel

        # Stages 1-4 run on the IRLS-robust event copy when cfg.robust=True
        guide = event.robust() if cfg.robust else event
        pool_beta = 1.0
        log_z_t = 0.0
        log_z_t_err = 0.0

        # ---- Stage 1 & 2: Intrinsic pool + atoms -------------------------
        t0 = time.perf_counter()
        if fixed_intrinsic is not None:
            v0 = np.asarray(fixed_intrinsic, dtype=float)
            v = np.tile(v0, (atoms, 1))
            s = np.full(
                atoms, _intrinsic_statistic(guide, v[:1], coarse_lags, cfg)[0][0], dtype=float
            )
            pool_len, history, best, acceptance = 1, [], v[0], 0.0
            log_z_t = float(cfg.intrinsic_log_prior(v[:1], event.mc_ref, spin=True)[0] + 0.5 * s[0])
            seconds["pool"] = time.perf_counter() - t0
        elif cfg.pool_mode == "tempered":
            v, s, v_prior, pool_beta, levels, acceptance, log_z_t, log_z_t_err = tempered_pool(
                guide, cfg, rng, coarse_lags, particles=atoms
            )
            seconds["pool"] = time.perf_counter() - t0
            pool_len, history = len(v), [float(levels), float(pool_beta)]
            best = v[int(np.argmax(np.where(np.isfinite(v_prior), v_prior + 0.5 * s, -np.inf)))]
        else:
            pool, pool_s, pool_prior, pool_w, history, log_z_t, log_z_t_err = intrinsic_pool(
                guide, cfg, rng, coarse_lags
            )
            seconds["pool"] = time.perf_counter() - t0
            fin = np.isfinite(pool_w)
            if not fin.any():
                raise RuntimeError("No valid intrinsic pool points inside the prior support.")
            prob = np.zeros(len(pool_w), dtype=float)
            prob[fin] = np.exp(pool_w[fin] - logsumexp(pool_w[fin]))
            prob /= prob.sum()
            index = rng.choice(len(pool), atoms, p=prob)
            v, s = pool[index], pool_s[index]
            best = pool[
                int(np.argmax(np.where(np.isfinite(pool_prior), pool_prior + 0.5 * pool_s, -np.inf)))
            ]
            pool_len = len(pool)
            t1 = time.perf_counter()
            v, s, acceptance = rejuvenate_atoms(
                guide, cfg, rng, coarse_lags, v, s, pool, pool_w, int(cfg.rejuvenate_moves)
            )
            seconds["moves"] = time.perf_counter() - t1

        # ---- Stage 3 & 4: Lag groups, extrinsic quadrature, refinement ---
        _, peak, lag = _intrinsic_statistic(guide, np.concatenate([best[None], v]), coarse_lags, cfg)
        peak, lag = peak[1:], lag[1:]
        differential = cfg.grouping == "differential"
        group = _lag_groups(
            lag, min(int(cfg.groups), atoms), rng, peak=peak if differential else None
        )
        residual = lag - (
            np.sum(peak * lag, axis=1) / np.maximum(np.sum(peak, axis=1), 1e-30)
        )[:, None]
        phi_atoms, chirp_mass = _phases_for_intrinsic(guide, v, cfg)

        seconds["quadrature"], refine_sec = 0.0, 0.0
        chosen: Optional[dict[str, np.ndarray]] = None
        log_e = np.empty(atoms, dtype=float)
        unique_groups = np.unique(group)
        master_per_group = int(cfg.master) // max(1, len(unique_groups)) + 1024

        for g in unique_groups:
            members = np.flatnonzero(group == g)
            if differential:
                rep = int(
                    members[
                        int(np.argmin(np.sum((residual[members] - residual[members].mean(0)) ** 2, axis=1)))
                    ]
                )
            else:
                rep = int(members[int(np.argmax(s[members]))])
            t_q = time.perf_counter()
            phi0, mc0 = _phases_for_intrinsic(guide, v[rep][None], cfg)
            z0, n0 = guide.matched_filter(phi0, fine_lags)
            if int(cfg.envelope) > 0:
                env = int(cfg.envelope)
                power_f = (z0.abs() ** 2 / n0.clamp_min(1e-30))[0]
                _, where = torch.nn.functional.max_pool1d(
                    power_f[None], 2 * env + 1, 1, env, return_indices=True
                )
                z0 = z0[0].gather(1, where[0])[None]
                n0 = n0[0].gather(1, where[0])[None]
            scale0 = float((mc0[0] / event.mc_ref) ** (5.0 / 6.0) / d0)
            cells, _ = sample_extrinsic_cells(
                sky_grid,
                z0[0].cpu().numpy().astype(complex) * scale0,
                n0[0].cpu().numpy().astype(float) * scale0**2,
                fine_lags,
                cfg,
                event.ifos,
                master_per_group,
                generator,
                device=event.device,
            )
            seconds["quadrature"] += time.perf_counter() - t_q

            t_r = time.perf_counter()
            shift = np.sum(peak[members] * (lag[members] - lag[rep]), axis=1) / np.maximum(
                np.sum(peak[members], axis=1), 1e-30
            )
            if cfg.cells_per_atom is None:
                part, log_part = _draw_extrinsic_exact(
                    guide, phi_atoms[members], chirp_mass[members], cells, shift, rng, sky_grid, cfg
                )
            else:
                part, log_part = _draw_extrinsic_grid(
                    guide,
                    phi_atoms[members],
                    chirp_mass[members],
                    cells,
                    shift,
                    rng,
                    sky_grid,
                    fine_lags,
                    cfg,
                )
            if chosen is None:
                chosen = {key: np.empty(atoms, dtype=float) for key in part}
            for key in part:
                chosen[key][members] = part[key]
            log_e[members] = log_part
            refine_sec += time.perf_counter() - t_r
        seconds["refine"] = refine_sec

        # Assemble physical vectors and unnormalized proposal log density log_q_unnorm = ln(Z_t * q)
        c1, c2, low_s, high_s = spin_line(v[:, 2], v[:, 1], cfg.chi_max)
        split_spin = rng.uniform(low_s, high_s)
        names = list(cfg.param_names)
        physical = np.empty((atoms, len(names)), dtype=float)
        physical[:, 0] = v[:, 0]
        physical[:, 1] = v[:, 1]
        physical[:, 2] = v[:, 2] + split_spin * c2
        physical[:, 3] = v[:, 2] - split_spin * c1
        off = 5 if cfg.include_tides else 4
        if cfg.include_tides:
            physical[:, 4] = v[:, 3]
        physical[:, off + 0] = d0 / chosen["r"]
        physical[:, off + 1] = chosen["cos_iota"]
        physical[:, off + 2] = chosen["phi"]
        physical[:, off + 3] = chosen["sin_dec"]
        physical[:, off + 4] = chosen["psi"]
        physical[:, off + 5] = chosen["tc"]

        log_q_unnorm = (
            cfg.intrinsic_log_prior(v, event.mc_ref, spin=False)
            + pool_beta * 0.5 * s
            + log_e
            - np.log(sky_grid.pixel_area)
            + 2.0 * np.log(chosen["r"])
            - np.log(d0)
        )

        # ---- Stage 5: Exact weights, evidence & Bayes factor -------------
        use_gw = (
            self.gw_likelihood is not None
            and cfg.weight_backend in ("auto", "gw_likelihood")
        )
        if cfg.weight_backend == "gw_likelihood" and self.gw_likelihood is None:
            raise ValueError("weight_backend='gw_likelihood' requires `gw_likelihood` to be set.")

        lambda_split = rng.uniform(size=atoms) if cfg.include_tides else None
        if use_gw:
            res_s5 = self._stage5_gw_likelihood(
                physical, log_q_unnorm, log_p_sel, lambda_split, rng
            )
        else:
            res_s5 = self._stage5_compressed(
                physical, log_q_unnorm, log_p_sel, lambda_split, rng
            )

        seconds.update(res_s5["seconds"])
        seconds["total"] = time.perf_counter() - started

        log_evidence: dict[str, float] = {}
        log_evidence_err: dict[str, float] = {}
        log_evidence_gw: dict[str, float] = {}
        ess: dict[str, float] = {}
        efficiency: dict[str, float] = {}

        for kind, lw in res_s5["log_weights"].items():
            lz, lze, e_val, eff_val = _evidence_and_error(lw, log_z_t, log_z_t_err)
            log_evidence[kind] = lz
            log_evidence_err[kind] = lze
            ess[kind] = e_val
            efficiency[kind] = eff_val
            if kind == "gaussian":
                log_evidence_gw[kind] = lz - float(
                    res_s5.get("gaussian_norm_added", res_s5["gaussian_norm_const"])
                )
            else:
                log_evidence_gw[kind] = lz

        log_bf, log_bf_err = None, None
        if "hyperbolic" in res_s5["log_weights"] and "gaussian" in res_s5["log_weights"]:
            log_bf, log_bf_err = _paired_log_bf(
                res_s5["log_weights"]["hyperbolic"], res_s5["log_weights"]["gaussian"]
            )

        diagnostics = {
            "seconds": seconds,
            "pool_ess": [float(h) for h in history],
            "pool": int(pool_len),
            "distinct_atoms": int(len(np.unique(v, axis=0))),
            "move_acceptance": float(acceptance),
            "in_prior": float(res_s5["in_prior"]),
            "selected": float(res_s5["selected"]),
            "weight_backend": "gw_likelihood" if use_gw else "compressed",
            "sky_mode": sky_grid.mode,
        }

        return FactorizedISResult(
            physical=physical,
            parameter_names=names,
            log_q_unnorm=log_q_unnorm,
            log_weights=res_s5["log_weights"],
            log_evidence=log_evidence,
            log_evidence_err=log_evidence_err,
            log_evidence_gw=log_evidence_gw,
            ess=ess,
            efficiency=efficiency,
            log_evidence_t=float(log_z_t),
            log_evidence_t_err=float(log_z_t_err),
            log_p_sel=float(log_p_sel),
            log_shape_prior=float(res_s5["log_shape_prior"]),
            gaussian_norm_const=float(res_s5["gaussian_norm_const"]),
            log_bayes_factor_hyp_gauss=log_bf,
            log_bayes_factor_err=log_bf_err,
            shapes=res_s5["shapes"],
            gw_samples=res_s5["gw_samples"],
            gw_parameter_names=res_s5["gw_parameter_names"],
            atoms=v,
            statistic=s,
            diagnostics=diagnostics,
        )

    def _stage5_compressed(
        self,
        physical: np.ndarray,
        log_q_unnorm: np.ndarray,
        log_p_sel: float,
        lambda_split: Optional[np.ndarray],
        rng: np.random.Generator,
    ) -> dict[str, Any]:
        """Exact Stage-5 weights on :attr:`event`'s compressed/uncompressed bins."""
        cfg = self.config
        event = self.event
        torch = event.torch
        atoms = len(physical)
        batch = int(cfg.batch)
        seconds: dict[str, float] = {}

        t_g = time.perf_counter()
        prior = cfg.log_prior(physical, event.mc_ref, log_p_sel=log_p_sel)
        signals_list = []
        gaussian = np.empty(atoms, dtype=float)
        keep = np.zeros(atoms, dtype=bool)
        for a in range(0, atoms, batch):
            rows = slice(a, min(a + batch, atoms))
            sp = None if lambda_split is None else lambda_split[rows]
            sig = event.signals(
                physical[rows],
                include_tides=cfg.include_tides,
                split=sp,
                lambda_max=cfg.lambda_max,
            )
            signals_list.append(sig)
            val, snr2 = event.log_likelihood_gaussian(sig, normalized=True)
            gaussian[rows] = val.cpu().numpy()
            keep[rows] = event.selected(
                physical[rows], snr2, cfg.min_snr, include_tides=cfg.include_tides
            )
        signals = torch.cat(signals_list, dim=0)
        valid = keep & np.isfinite(prior)
        base = np.where(np.isfinite(prior), prior, 0.0) - log_q_unnorm
        log_weights: dict[str, np.ndarray] = {}
        lw_gauss = np.where(valid, gaussian + base, -np.inf)
        if "gaussian" in cfg.kinds:
            log_weights["gaussian"] = lw_gauss
        seconds["gaussian"] = time.perf_counter() - t_g

        shapes = None
        log_shape_prior = 0.0
        if "hyperbolic" in cfg.kinds:
            t_h = time.perf_counter()
            log_w = lw_gauss
            for _ in range(2):
                ref = int(np.argmax(np.where(valid, log_w, -np.inf))) if valid.any() else 0
                prop = event.shape_proposal(signals[ref])
                log_shape_prior = prop.log_prior_density()
                shapes, log_qs = prop.draw(atoms, rng)
                valid_sh = valid & prop.in_prior(shapes)
                value = np.empty(atoms, dtype=float)
                for a in range(0, atoms, batch):
                    rows = slice(a, min(a + batch, atoms))
                    value[rows] = event.log_likelihood_shapes(
                        signals[rows], shapes[rows]
                    ).cpu().numpy()
                log_w = np.where(valid_sh, value + base + log_shape_prior - log_qs, -np.inf)
            log_weights["hyperbolic"] = log_w
            seconds["hyperbolic"] = time.perf_counter() - t_h

        # Also provide standard HyperWave physical columns for convenience
        gw_names = [
            "chirp_mass",
            "mass_ratio",
            "chi_1",
            "chi_2",
        ]
        if cfg.include_tides:
            gw_names.append("lambda_tilde")
        gw_names.extend(["luminosity_distance", "cos_theta_jn", "ra", "dec", "psi", "geocent_time"])
        gw_samples = _map_physical_to_gw_columns(
            physical, event, cfg, gw_names, rng, lambda_split=lambda_split
        )
        return {
            "log_weights": log_weights,
            "shapes": shapes,
            "log_shape_prior": log_shape_prior,
            "gaussian_norm_const": -event.n_kept_bins * float(np.log(2.0 * np.pi)),
            "in_prior": float(np.mean(np.isfinite(prior))),
            "selected": float(np.mean(keep)),
            "gw_samples": gw_samples,
            "gw_parameter_names": gw_names,
            "seconds": seconds,
        }

    def _stage5_gw_likelihood(
        self,
        physical: np.ndarray,
        log_q_unnorm: np.ndarray,
        log_p_sel: float,
        lambda_split: Optional[np.ndarray],
        rng: np.random.Generator,
    ) -> dict[str, Any]:
        """Exact Stage-5 weights routed directly through HyperWave :class:`GWLikelihoods`."""
        cfg = self.config
        event = self.event
        like = self.gw_likelihood
        atoms = len(physical)
        batch = int(cfg.batch)
        seconds: dict[str, float] = {}

        if getattr(like, "_time_marginalization", False):
            raise ValueError(
                "FactorizedImportanceSampler samples geocent_time natively; build "
                "GWLikelihoods with time_marginalization=False."
            )
        wf_names = list(like._template.parameters)
        has_phase = "phase" in wf_names

        # Compute matched-filter overlap at phase=0 to draw exact conditional von Mises phase
        t_g = time.perf_counter()
        theta_wf0 = _map_physical_to_gw_columns(
            physical,
            event,
            cfg,
            wf_names,
            rng,
            phase_values=np.zeros(atoms, dtype=float),
            lambda_split=lambda_split,
            extra_prior_samplers=self.extra_prior_samplers,
        )

        # Evaluate signals at phase=0 in chunks to get exact complex overlaps <d, h(0)>
        data_np = np.asarray(like._prepare_outputs(like.data), dtype=np.complex128)
        psd_np = np.asarray(like._prepare_outputs(like.psd), dtype=float)
        four_df = 4.0 * float(like.df)
        n_kept_gw = int(data_np.shape[0] * data_np.shape[1])
        gauss_norm_const = -n_kept_gw * float(np.log(2.0 * np.pi))
        already_normed = bool(
            getattr(like, "_include_norm", getattr(like, "include_norm", False))
        )
        gauss_norm_added = 0.0 if already_normed else gauss_norm_const

        overlaps = np.empty(atoms, dtype=np.complex128)
        snr2_gw = np.empty(atoms, dtype=float)
        for a in range(0, atoms, batch):
            rows = slice(a, min(a + batch, atoms))
            sig = np.asarray(like._prepare_outputs(like._signals_batch(theta_wf0[rows])))
            overlaps[rows] = four_df * np.sum(
                data_np.conj()[None, :, :] * sig / psd_np[None, :, :], axis=(1, 2)
            )
            snr2_gw[rows] = four_df * np.sum(
                (sig.conj() * sig).real / psd_np[None, :, :], axis=(1, 2)
            )

        if has_phase:
            phi_c, log_q_phi = _sample_von_mises_phase(overlaps, rng)
            theta_wf = theta_wf0.copy()
            theta_wf[:, wf_names.index("phase")] = phi_c
            log_phase_prior = -float(np.log(2.0 * np.pi))
        else:
            theta_wf = theta_wf0
            log_q_phi = np.zeros(atoms, dtype=float)
            log_phase_prior = 0.0

        # Evaluate exact normalized log prior (either custom Bilby prior or built-in FactorizedISConfig)
        if self.custom_log_prior is not None:
            prior = np.asarray(self.custom_log_prior(theta_wf), dtype=float) - float(log_p_sel)
            # Account for Jacobian between proposal coordinates (cos_i, sin_dec) and
            # GW coordinates (theta_jn, dec) if those angle coordinates are used in custom_log_prior.
            # Proposal density is per unit (cos_i, sin_dec).
            # If Bilby prior is in (theta_jn, dec), pi(theta_jn, dec) = pi(cos_i, sin_dec) * |sin(theta_jn) cos(dec)|,
            # so pi(cos_i, sin_dec) = pi(theta_jn, dec) / |sin(theta_jn) cos(dec)|.
            # Wait: check coordinate mapping in `LVKinference` where `custom_log_prior` already returns
            # log pi in proposal coordinates! (Handled cleanly by caller.)
            log_phase_term = 0.0  # already included in custom_log_prior if phase is a prior
        else:
            prior = cfg.log_prior(physical, event.mc_ref, log_p_sel=log_p_sel)
            log_phase_term = log_phase_prior

        keep = event.selected(
            physical, snr2_gw, cfg.min_snr, include_tides=cfg.include_tides
        )
        valid = keep & np.isfinite(prior)

        # Exact Gaussian log-likelihood via GWLikelihoods.gaussian (batched)
        ll_gauss_gw = np.empty(atoms, dtype=float)
        for a in range(0, atoms, batch):
            rows = slice(a, min(a + batch, atoms))
            ll_gauss_gw[rows] = np.atleast_1d(like.gaussian(theta_wf[rows]))

        base = np.where(np.isfinite(prior), prior, 0.0) + log_phase_term - log_q_unnorm - log_q_phi
        lw_gauss = np.where(valid, ll_gauss_gw + gauss_norm_added + base, -np.inf)

        log_weights: dict[str, np.ndarray] = {}
        if "gaussian" in cfg.kinds:
            log_weights["gaussian"] = lw_gauss
        seconds["gaussian"] = time.perf_counter() - t_g

        shapes = None
        log_shape_prior = 0.0
        if "hyperbolic" in cfg.kinds:
            if not getattr(like, "_ddims", True):
                raise NotImplementedError(
                    "GWLikelihoods hyperbolic stage requires ddims=True "
                    "(per-segment alpha and delta)."
                )
            t_h = time.perf_counter()
            seg_idx = np.asarray(like._prepare_outputs(like._seg_of_freq), dtype=np.int64)
            shape_pd = bool(like._shape_per_detector)
            box = cfg.shape_box()
            log_w = lw_gauss

            for _ in range(2):
                ref = int(np.argmax(np.where(valid, log_w, -np.inf))) if valid.any() else 0
                ref_sig = np.asarray(
                    like._prepare_outputs(like._signals_batch(theta_wf[ref : ref + 1]))
                )[0]
                res_ref = data_np - ref_sig
                yy_ref = four_df * (res_ref.conj() * res_ref).real / psd_np
                if shape_pd:
                    prop = ShapeProposal(yy_ref, seg_idx, box=box, d_real=2)
                else:
                    prop = ShapeProposal(
                        np.sum(yy_ref, axis=0, keepdims=True),
                        seg_idx,
                        box=box,
                        d_real=2 * like._nchannels,
                    )
                log_shape_prior = prop.log_prior_density()
                shapes, log_qs = prop.draw(atoms, rng)
                valid_sh = valid & prop.in_prior(shapes)
                sh_cols = _pack_shapes_for_gw_likelihood(shapes, shape_pd)
                theta_full = np.concatenate([theta_wf, sh_cols], axis=1)
                ll_hyp = np.empty(atoms, dtype=float)
                for a in range(0, atoms, batch):
                    rows = slice(a, min(a + batch, atoms))
                    ll_hyp[rows] = np.atleast_1d(like.hyperbolic_classic(theta_full[rows]))
                log_w = np.where(valid_sh, ll_hyp + base + log_shape_prior - log_qs, -np.inf)

            log_weights["hyperbolic"] = log_w
            seconds["hyperbolic"] = time.perf_counter() - t_h

        return {
            "log_weights": log_weights,
            "shapes": shapes,
            "log_shape_prior": log_shape_prior,
            "gaussian_norm_const": gauss_norm_const,
            "gaussian_norm_added": gauss_norm_added,
            "in_prior": float(np.mean(np.isfinite(prior))),
            "selected": float(np.mean(keep)),
            "gw_samples": theta_wf,
            "gw_parameter_names": wf_names,
            "seconds": seconds,
        }


__all__ = [
    "BNS_PARAM_NAMES",
    "BBH_PARAM_NAMES",
    "DEFAULT_ALPHA_RANGE",
    "DEFAULT_DELTA_RANGE",
    "FactorizedISConfig",
    "FactorizedEvent",
    "FactorizedISResult",
    "FactorizedImportanceSampler",
    "ShapeProposal",
    "TaylorF2Phase",
    "LALPhase",
    "adaptive_bin_edges",
    "amplitude_scale",
    "antenna_grid_numpy",
    "component_masses",
    "deformabilities",
    "factorized_is_available",
    "hyperbolic2_logpdf",
    "hyperbolic_mvh_logpdf",
    "intrinsic_pool",
    "lambda_tilde",
    "make_phase_engine",
    "reference_phase",
    "rejuvenate_atoms",
    "sample_extrinsic_cells",
    "spin_line",
    "taylorf2_coefficients",
    "tempered_pool",
]

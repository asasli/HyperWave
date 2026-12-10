"""Time-domain whitening operators for gravitational-wave strain.

Provides FFT-free whitening in the likelihood path:

* :func:`levinson_durbin` — Yule-Walker AR(p) prediction-error filter from a
  stationary autocovariance sequence ``R(k)``.
* :func:`acf_from_psd` — Wiener-Khinchin autocovariance from a one-sided PSD
  (called once at start-up; handles out-of-band ``inf``/zero bins cleanly).
* :func:`acf_from_timeseries` — direct time-domain autocovariance estimation
  from off-source noise data (no FFTs even at start-up).
* :class:`ARWhitener` — causal AR(p) prediction-error whitener
  ``W x = (a * x) / sqrt(sigma_p^2)`` producing unit-variance i.i.d.
  innovations for samples ``t >= p`` (conditional likelihood).
* :class:`ToeplitzWhitener` — exact Cholesky whitener ``L^{-1} x`` of the
  stationary Toeplitz covariance matrix for short analysis windows.

All utilities are bilby-free and work directly on NumPy arrays or HyperWave
:class:`~hyperwave.detectors.data.Interferometer` containers.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import cholesky, solve_triangular, toeplitz
from scipy.signal import correlate, lfilter


def levinson_durbin(acf, order: int) -> tuple[np.ndarray, float]:
    """Solve the Yule-Walker equations for an AR(``order``) prediction-error filter.

    Parameters
    ----------
    acf : array_like, shape ``(>= order + 1,)``
        Stationary autocovariance sequence ``R(0), R(1), ..., R(order)``.
    order : int
        Autoregressive filter order ``p >= 0``.

    Returns
    -------
    a : ndarray, shape ``(order + 1,)``
        Monic prediction-error filter coefficients with ``a[0] == 1.0``.
    sigma2 : float
        One-step prediction-error (innovation) variance ``sigma_p^2 > 0``.
    """
    R = np.asarray(acf, dtype=float)
    order = int(order)
    if order < 0:
        raise ValueError(f"AR order must be non-negative; got {order}.")
    if R.ndim != 1 or R.size <= order:
        raise ValueError(
            f"Autocovariance length ({R.size}) must exceed AR order ({order})."
        )
    E = float(R[0])
    if not np.isfinite(E) or E <= 0.0:
        raise ValueError(f"Autocovariance R[0] must be finite and positive; got {E}.")

    a = np.zeros(order + 1, dtype=float)
    a[0] = 1.0
    for k in range(1, order + 1):
        lam = -(R[k] + float(np.dot(a[1:k], R[k - 1 : 0 : -1]))) / E
        if abs(lam) >= 1.0:
            raise ValueError(
                f"Levinson-Durbin reflection coefficient |k_{k}| = {abs(lam):.6f} >= 1; "
                "autocovariance is not strictly positive definite. Reduce `order` or "
                "regularize the PSD/ACF."
            )
        a[: k + 1] = a[: k + 1] + lam * a[k::-1]
        E *= 1.0 - lam * lam
    return a, float(E)


def acf_from_psd(
    psd,
    sampling_frequency: float,
    *,
    zero_dc_nyquist: bool = True,
    nonfinite: str = "edge_clamp",
    diagonal_jitter: float = 0.0,
) -> np.ndarray:
    """Compute the stationary autocovariance ``R(k)`` from a one-sided PSD.

    Uses the discrete Wiener-Khinchin relation
    ``R(k) = (fs / 2) * irfft(S_n)[k]``. This is a one-time setup step on the
    noise model; the likelihood path itself never calls an FFT.

    Parameters
    ----------
    psd : array_like, shape ``(N // 2 + 1,)``
        One-sided power spectral density on the full real-FFT grid
        ``[0, df, ..., fs / 2]``.
    sampling_frequency : float
        Sampling rate in Hz.
    zero_dc_nyquist : bool, default True
        Zero DC and Nyquist bins before transforming (matches synthetic noise
        generation where DC and Nyquist are set to zero).
    nonfinite : {"edge_clamp", "zero", "raise"}, default "edge_clamp"
        How to treat non-finite or non-positive out-of-band PSD values (for
        instance, analytic design curves that return ``inf`` below ``f_low``):

        * ``"edge_clamp"`` — clamp out-of-band low/high bins to the nearest
          finite edge value (preserves the low-frequency seismic wall and keeps
          the AR spectrum smooth and well-conditioned without amplifying
          sub-band signal tapers).
        * ``"zero"`` — set non-finite/non-positive bins to zero.
        * ``"raise"`` — raise ``ValueError`` if any interior bin is non-finite.
    diagonal_jitter : float, default 0.0
        Optional relative ridge added to ``R[0]`` (``R[0] *= 1 + jitter``) for
        numerical stability on nearly singular spectra.
    """
    arr = np.asarray(psd, dtype=float).copy()
    if arr.ndim != 1 or arr.size < 2:
        raise ValueError("PSD must be a 1-D array with at least 2 frequency bins.")
    fs = float(sampling_frequency)
    if not np.isfinite(fs) or fs <= 0.0:
        raise ValueError(f"sampling_frequency must be positive; got {fs}.")

    # Treat interior non-finite / non-positive entries according to `nonfinite`.
    interior = np.ones(arr.size, dtype=bool)
    if zero_dc_nyquist:
        interior[0] = False
        interior[-1] = False
    good = np.isfinite(arr) & (arr > 0.0)
    bad_interior = interior & ~good

    if np.any(bad_interior):
        if nonfinite == "raise":
            raise ValueError(
                f"PSD contains {int(np.sum(bad_interior))} non-finite or non-positive "
                "interior bins."
            )
        if nonfinite == "zero":
            arr[~good] = 0.0
        elif nonfinite == "edge_clamp":
            good_idx = np.where(good)[0]
            if good_idx.size == 0:
                raise ValueError("PSD has no finite positive bins.")
            first_good, last_good = int(good_idx[0]), int(good_idx[-1])
            arr[:first_good] = arr[first_good]
            arr[last_good + 1 :] = arr[last_good]
            # Any isolated interior non-finite bins get linearly interpolated.
            still_bad = ~np.isfinite(arr) | (arr <= 0.0)
            if np.any(still_bad):
                ok = ~still_bad
                arr[still_bad] = np.interp(
                    np.where(still_bad)[0], np.where(ok)[0], arr[ok]
                )
        else:
            raise ValueError(
                f"Unknown nonfinite={nonfinite!r}; expected 'edge_clamp', 'zero', or 'raise'."
            )

    if zero_dc_nyquist:
        arr[0] = 0.0
        arr[-1] = 0.0
    else:
        # Ensure endpoints are finite even if zero_dc_nyquist=False
        if not np.isfinite(arr[0]) or arr[0] < 0.0:
            arr[0] = arr[1]
        if not np.isfinite(arr[-1]) or arr[-1] < 0.0:
            arr[-1] = arr[-2]

    acf = np.fft.irfft(arr) * (fs / 2.0)
    if diagonal_jitter > 0.0:
        acf[0] *= 1.0 + float(diagonal_jitter)
    return acf


def acf_from_timeseries(
    noise_td,
    max_lag: int,
    *,
    demean: bool = True,
    taper: str | None = None,
    method: str = "direct",
    diagonal_jitter: float = 0.0,
) -> np.ndarray:
    """Estimate stationary autocovariance ``R(0..max_lag)`` directly in time.

    Uses the biased sample autocovariance ``(1 / N) sum x[t] x[t + k]``, which
    is guaranteed positive semi-definite (and strictly positive definite for
    non-trivial noise) so Levinson-Durbin is stable.

    Parameters
    ----------
    noise_td : array_like, shape ``(N,)`` or ``(n_segs, N)``
        Off-source stationary noise time series. If 2-D, autocovariances are
        averaged across segments along axis 0.
    max_lag : int
        Maximum lag ``L`` to return (output has shape ``(L + 1,)``).
    demean : bool, default True
        Subtract the sample mean of each segment before correlating.
    taper : {None, "bartlett", "parzen"}, default None
        Optional lag window multiplying ``R(k)`` (both preserve
        positive-definiteness).
    method : {"direct", "fft", "auto"}, default "direct"
        Correlation backend. ``"direct"`` computes lags directly in the time
        domain with zero FFTs.
    diagonal_jitter : float, default 0.0
        Optional relative ridge added to ``R[0]``.
    """
    arr = np.asarray(noise_td, dtype=float)
    if arr.ndim == 1:
        arr = arr[None, :]
    elif arr.ndim != 2:
        raise ValueError(f"Expected 1-D or 2-D noise array; got shape {arr.shape}.")

    n_segs, n = arr.shape
    max_lag = int(max_lag)
    if max_lag < 0 or max_lag >= n:
        raise ValueError(f"max_lag must satisfy 0 <= max_lag < {n}; got {max_lag}.")

    acf = np.zeros(max_lag + 1, dtype=float)
    for row in arr:
        x = row - np.mean(row) if demean else row
        if method == "direct":
            for k in range(max_lag + 1):
                acf[k] += float(np.dot(x[: n - k], x[k:])) / n
        else:
            full = correlate(x, x, mode="full", method=method)
            mid = n - 1
            acf += full[mid : mid + max_lag + 1] / n
    acf /= n_segs

    if taper is not None:
        lags = np.arange(max_lag + 1, dtype=float)
        if taper == "bartlett":
            w = np.maximum(0.0, 1.0 - lags / (max_lag + 1.0))
        elif taper == "parzen":
            u = lags / (max_lag + 1.0)
            w = np.where(
                u <= 0.5,
                1.0 - 6.0 * u**2 + 6.0 * u**3,
                2.0 * (1.0 - u) ** 3,
            )
        else:
            raise ValueError(f"Unknown taper={taper!r}; expected None, 'bartlett', or 'parzen'.")
        acf = acf * w

    if diagonal_jitter > 0.0:
        acf[0] *= 1.0 + float(diagonal_jitter)
    return acf


class ARWhitener:
    """Causal AR(``order``) time-domain whitener via Levinson-Durbin.

    Maps stationary coloured noise ``x`` to unit-variance, approximately
    uncorrelated innovations::

        e[t] = (b * x)[t] = (1 / sigma_p) sum_{k=0}^{p} a[k] x[t - k],   t >= p.

    The first ``order`` samples require data prior to the segment start and are
    dropped in the conditional likelihood.

    Parameters
    ----------
    acf : array_like
        Autocovariance sequence ``R(k)`` of length ``> order``.
    sampling_frequency : float
        Sampling rate in Hz.
    order : int, default 512
        AR prediction-error filter order ``p``.
    """

    def __init__(self, acf, sampling_frequency: float, order: int = 512):
        self.acf = np.asarray(acf, dtype=float).copy()
        self.sampling_frequency = float(sampling_frequency)
        self.order = int(order)
        self.a, self.sigma2 = levinson_durbin(self.acf, self.order)
        self.sigma = float(np.sqrt(self.sigma2))
        self.b = self.a / self.sigma

    @classmethod
    def from_psd(
        cls,
        psd,
        sampling_frequency: float,
        order: int = 512,
        *,
        zero_dc_nyquist: bool = True,
        nonfinite: str = "edge_clamp",
        diagonal_jitter: float = 0.0,
    ) -> ARWhitener:
        """Build an :class:`ARWhitener` from a one-sided PSD array."""
        acf = acf_from_psd(
            psd,
            sampling_frequency,
            zero_dc_nyquist=zero_dc_nyquist,
            nonfinite=nonfinite,
            diagonal_jitter=diagonal_jitter,
        )
        return cls(acf=acf, sampling_frequency=sampling_frequency, order=order)

    @classmethod
    def from_timeseries(
        cls,
        noise_td,
        sampling_frequency: float,
        order: int = 512,
        *,
        demean: bool = True,
        taper: str | None = None,
        method: str = "direct",
        diagonal_jitter: float = 0.0,
    ) -> ARWhitener:
        """Build an :class:`ARWhitener` directly from off-source TD noise (zero FFTs)."""
        acf = acf_from_timeseries(
            noise_td,
            max_lag=order,
            demean=demean,
            taper=taper,
            method=method,
            diagonal_jitter=diagonal_jitter,
        )
        return cls(acf=acf, sampling_frequency=sampling_frequency, order=order)

    @classmethod
    def from_interferometer(
        cls,
        ifo,
        order: int = 512,
        *,
        zero_dc_nyquist: bool = True,
        nonfinite: str = "edge_clamp",
        diagonal_jitter: float = 0.0,
    ) -> ARWhitener:
        """Build an :class:`ARWhitener` from a HyperWave :class:`Interferometer`."""
        return cls.from_psd(
            ifo.power_spectral_density_array,
            sampling_frequency=ifo.sampling_frequency,
            order=order,
            zero_dc_nyquist=zero_dc_nyquist,
            nonfinite=nonfinite,
            diagonal_jitter=diagonal_jitter,
        )

    def whiten(self, x) -> np.ndarray:
        """Apply the causal FIR filter ``b`` along the last axis.

        Samples ``..., :self.order`` are conditioning samples and should be
        discarded by callers (see :meth:`whiten_analysis`).
        """
        arr = np.asarray(x, dtype=float)
        return lfilter(self.b, [1.0], arr, axis=-1)

    def whiten_analysis(self, x) -> np.ndarray:
        """Whiten ``x`` along the last axis and drop the first ``order`` samples."""
        return self.whiten(x)[..., self.order :]

    def whiten_batch(self, x) -> np.ndarray:
        """Alias of :meth:`whiten` for batched arrays ``(..., N)``."""
        return self.whiten(x)

    def whiten_support(self, h) -> np.ndarray:
        """Whiten a finite-support 1-D series ``h`` by direct convolution.

        Returns an array of length ``len(h) + self.order`` representing the
        exact causal response to a signal that is zero outside ``h``.
        """
        h = np.asarray(h, dtype=float)
        if h.size == 0:
            return np.zeros(0, dtype=float)
        return np.convolve(h, self.b)

    def whitened_spectrum(self, nfft: int | None = None) -> np.ndarray:
        """Diagnostic: theoretical whitened spectrum ``|A(f)|^2 S(f) / (2 sigma^2 / fs)``.

        Equals ``1.0`` across frequency for an exact AR(``order``) spectrum.
        """
        nfft = int(nfft) if nfft is not None else int(self.acf.size)
        psd = np.fft.rfft(self.acf, n=nfft).real * (2.0 / self.sampling_frequency)
        a_f = np.fft.rfft(self.a, n=nfft)
        return (np.abs(a_f) ** 2) * psd / (2.0 * self.sigma2 / self.sampling_frequency)


class ToeplitzWhitener:
    """Exact Cholesky time-domain whitener for short stationary segments.

    Constructs the exact lower-triangular Cholesky factor ``L`` of the
    ``(n_samples, n_samples)`` Toeplitz covariance matrix ``C_{ij} = R(|i-j|)``
    and whitens via triangular solves ``e = L^{-1} x``. Unlike
    :class:`ARWhitener`, no conditioning samples are dropped (``order = 0``),
    making this ideal for short time windows (e.g. ringdown / burst slices)
    and exact unit-test references.

    Parameters
    ----------
    acf : array_like, shape ``(>= n_samples,)``
        Stationary autocovariance sequence ``R(0..n_samples-1)``.
    sampling_frequency : float
        Sampling rate in Hz.
    n_samples : int, optional
        Analysis segment length. Defaults to ``len(acf)``.
    diagonal_jitter : float, default 0.0
        Optional relative ridge added to the diagonal of ``C`` before Cholesky.
    """

    def __init__(
        self,
        acf,
        sampling_frequency: float,
        n_samples: int | None = None,
        *,
        diagonal_jitter: float = 0.0,
    ):
        acf = np.asarray(acf, dtype=float)
        self.sampling_frequency = float(sampling_frequency)
        self.n_samples = int(acf.size) if n_samples is None else int(n_samples)
        if self.n_samples <= 0 or self.n_samples > acf.size:
            raise ValueError(
                f"n_samples must lie in [1, {acf.size}]; got {self.n_samples}."
            )
        self.acf = acf[: self.n_samples].copy()
        self.order = 0

        col = self.acf.copy()
        if diagonal_jitter > 0.0:
            col[0] *= 1.0 + float(diagonal_jitter)
        cov = toeplitz(col)
        self.chol = cholesky(cov, lower=True)
        self.log_det = 2.0 * float(np.sum(np.log(np.diag(self.chol))))

    @classmethod
    def from_psd(
        cls,
        psd,
        sampling_frequency: float,
        n_samples: int | None = None,
        *,
        zero_dc_nyquist: bool = True,
        nonfinite: str = "edge_clamp",
        diagonal_jitter: float = 1e-12,
    ) -> ToeplitzWhitener:
        """Build a :class:`ToeplitzWhitener` from a one-sided PSD array."""
        acf = acf_from_psd(
            psd,
            sampling_frequency,
            zero_dc_nyquist=zero_dc_nyquist,
            nonfinite=nonfinite,
        )
        return cls(
            acf=acf,
            sampling_frequency=sampling_frequency,
            n_samples=n_samples,
            diagonal_jitter=diagonal_jitter,
        )

    @classmethod
    def from_timeseries(
        cls,
        noise_td,
        sampling_frequency: float,
        n_samples: int,
        *,
        demean: bool = True,
        taper: str | None = None,
        method: str = "direct",
        diagonal_jitter: float = 1e-12,
    ) -> ToeplitzWhitener:
        """Build a :class:`ToeplitzWhitener` directly from off-source TD noise."""
        acf = acf_from_timeseries(
            noise_td,
            max_lag=n_samples - 1,
            demean=demean,
            taper=taper,
            method=method,
        )
        return cls(
            acf=acf,
            sampling_frequency=sampling_frequency,
            n_samples=n_samples,
            diagonal_jitter=diagonal_jitter,
        )

    def whiten(self, x) -> np.ndarray:
        """Apply ``L^{-1}`` along the last axis (length must equal ``n_samples``)."""
        arr = np.asarray(x, dtype=float)
        if arr.shape[-1] != self.n_samples:
            raise ValueError(
                f"Expected last axis of length {self.n_samples}; got {arr.shape[-1]}."
            )
        if arr.ndim == 1:
            return solve_triangular(self.chol, arr, lower=True, check_finite=False)
        lead = arr.shape[:-1]
        flat = arr.reshape(-1, self.n_samples)
        out = solve_triangular(self.chol, flat.T, lower=True, check_finite=False).T
        return out.reshape(*lead, self.n_samples)

    def whiten_analysis(self, x) -> np.ndarray:
        """Whiten ``x`` (no conditioning samples are dropped for Toeplitz)."""
        return self.whiten(x)

    def whiten_batch(self, x) -> np.ndarray:
        """Alias of :meth:`whiten` for batched arrays ``(..., n_samples)``."""
        return self.whiten(x)


__all__ = [
    "levinson_durbin",
    "acf_from_psd",
    "acf_from_timeseries",
    "ARWhitener",
    "ToeplitzWhitener",
]

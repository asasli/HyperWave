"""Batched, backend-agnostic (NumPy / CuPy) ZoomFFT time marginalization.

Implements exact fine-grid time marginalization for frequency-domain GW
likelihoods whose time dependence enters purely through the phase rotation
``h(f; t_ref + dt) = h(f; t_ref) * exp(-2j * pi * f * dt)`` over a narrow
coalescence-time prior ``[t_min, t_max]``.

Why Bluestein's Chirp-Z Transform (CZT) rather than a native-rate IFFT or
``scipy.signal.ZoomFFT``:

1. **Eliminates coarse-grid timing bias:** Standard native-rate FFT time
   marginalization (e.g. Bilby's ``2 / f_s = 0.488 ms`` spacing at 4096 Hz)
   under-resolves narrow high-frequency BBH time peaks and introduces
   O(0.1-1 nat) log-likelihood / evidence bias. Oversampling to 32,768 Hz
   (``dt <= 30.5 us``) drives midpoint-quadrature errors below ``1e-6 nat``.
2. **CPU and GPU with a single code path:** ``scipy.signal.ZoomFFT`` is
   CPU-only, whereas Bluestein's CZT uses only standard ``xp.fft.fft`` /
   ``xp.fft.ifft`` with precomputed chirp factors and executes natively on
   both NumPy (CPU) and CuPy (GPU) across arbitrary walker batches.
3. **Exact prior-boundary quadrature and notched-band support:** Evaluates
   exact midpoint cells partitioning ``[t_min, t_max]`` with zero boundary
   overhang, and transparently handles notched frequency bands by embedding
   the masked array onto the minimal uniform sub-grid ``[f_min, f_max]``.
"""

from __future__ import annotations

import numpy as np


def _next_pow2(n: int) -> int:
    """Return the smallest power of two >= ``n``."""
    return 1 << (int(n) - 1).bit_length()


class ZoomFFTTimeMarginalizer:
    """Precomputed batched Bluestein ZoomFFT operator on ``[t_min, t_max]``.

    Parameters
    ----------
    f : array_like, shape ``(n_freq,)``
        Analysis frequency grid (ascending). Contiguous uniform grids use a
        zero-copy fast path; notched grids (missing interior bins on an
        otherwise uniform spacing) are automatically scattered onto the
        minimal uniform sub-grid ``[f[0], f[-1]]`` with zeros at missing bins.
    time_bounds : tuple of (float, float)
        Prior interval ``(t_min, t_max)`` for ``geocent_time`` in GPS seconds.
    time_reference : float
        Reference ``geocent_time`` (GPS seconds) at which the frequency-domain
        templates are evaluated before time-shifting by ``dt = t - time_reference``.
    backend : ArrayBackend
        HyperWave array backend (NumPy or CuPy).
    time_fs : float, default 32768.0
        Target fine time-grid sampling rate in Hz (sets ``dt <= 1 / time_fs``).
    log_prior_fn : callable, optional
        Optional callable ``log_prior_fn(t_array) -> array`` returning the
        normalized log prior density ``ln p(t)`` at the midpoint grid ``t_grid``
        (in GPS seconds). When ``None`` (default), a uniform prior on
        ``[t_min, t_max]`` is used.
    """

    def __init__(
        self,
        f,
        time_bounds: tuple[float, float],
        time_reference: float,
        backend,
        time_fs: float = 32768.0,
        log_prior_fn=None,
    ):
        f = np.asarray(f, dtype=float)
        if f.ndim != 1 or f.size < 2:
            raise ValueError("Frequency array `f` must be 1-D with at least 2 bins.")
        diffs = np.diff(f)
        if np.any(diffs <= 0.0):
            raise ValueError("Frequency array `f` must be strictly increasing.")

        t_min, t_max = float(time_bounds[0]), float(time_bounds[1])
        if not np.isfinite(t_min) or not np.isfinite(t_max) or t_max <= t_min:
            raise ValueError(
                f"time_bounds must satisfy finite t_min < t_max; got ({t_min}, {t_max})."
            )
        time_fs = float(time_fs)
        if not np.isfinite(time_fs) or time_fs <= 0.0:
            raise ValueError(f"time_fs must be finite and positive; got {time_fs}.")

        self._backend = backend
        self.xp = backend.xp
        self.t_min = t_min
        self.t_max = t_max
        self.time_reference = float(time_reference)
        self.time_fs = time_fs
        self.width = t_max - t_min

        # Detect uniform frequency spacing (including notched bands with missing bins).
        df = float(np.min(diffs))
        k_float = (f - f[0]) / df
        k_idx = np.rint(k_float).astype(np.int64)
        if np.max(np.abs(k_float - k_idx)) > 1e-5:
            raise ValueError(
                "ZoomFFTTimeMarginalizer requires `f` to lie on a uniform frequency "
                "grid (optional notched/missing bins are supported)."
            )
        self.f0 = float(f[0])
        self.df = df
        self.n_freq_in = int(f.size)
        self.n_freq_uniform = int(k_idx[-1]) + 1
        self._is_contiguous = self.n_freq_uniform == self.n_freq_in
        self._k_idx = None if self._is_contiguous else backend.asarray(k_idx)

        # Exact midpoint partition of [t_min, t_max] with cell width h <= 1 / time_fs.
        # Compute relative offsets dt_grid directly before adding time_reference (~1e9 GPS s)
        # to avoid float64 ULP quantization (~1e-7 s) in the Bluestein phase factors.
        n_time = max(2, int(np.ceil(self.width * time_fs)))
        dt = self.width / n_time
        dt_min = t_min - self.time_reference
        dt_grid = dt_min + (np.arange(n_time, dtype=float) + 0.5) * dt
        t_grid = self.time_reference + dt_grid

        self.n_time = n_time
        self.dt = dt
        self.t_grid = t_grid
        self.dt_grid = dt_grid

        # Log quadrature weights ln(p(t_m) * dt) on host & device.
        if log_prior_fn is None:
            log_w = np.full(n_time, -np.log(n_time), dtype=float)
        else:
            lp = np.asarray(log_prior_fn(t_grid), dtype=float)
            if lp.shape != (n_time,):
                raise ValueError(
                    f"log_prior_fn must return shape ({n_time},); got {lp.shape}."
                )
            log_w = lp + np.log(dt)
        self._log_w_host = log_w
        self._log_w = backend.asarray(log_w)

        # Precompute Bluestein CZT factors for:
        #   Y[m] = sum_{k=0}^{K-1} x[k] * exp(-2j * pi * (f0 + k*df) * (dt0 + m*dt))
        K = self.n_freq_uniform
        M = self.n_time
        L = _next_pow2(K + M - 1)
        self._fft_len = L

        k = np.arange(K, dtype=float)
        m = np.arange(M, dtype=float)
        dt0 = float(dt_grid[0])

        # u[k] = exp(-i * pi * df * (2*k*dt0 + k^2 * dt))
        u = np.exp(-1j * np.pi * df * (2.0 * k * dt0 + (k * k) * dt))
        # v[m] = exp(-i * pi * (2*f0*dt_grid[m] + m^2 * df * dt))
        v = np.exp(-1j * np.pi * (2.0 * self.f0 * dt_grid + (m * m) * df * dt))

        # Convolution kernel h of length L: h[n] = exp(+i*pi*n^2*df*dt) for 0<=n<M,
        # h[L-n] = exp(+i*pi*n^2*df*dt) for 1<=n<K.
        h = np.zeros(L, dtype=np.complex128)
        h[:M] = np.exp(1j * np.pi * (m * m) * df * dt)
        if K > 1:
            n_neg = np.arange(1, K, dtype=float)
            h[L - K + 1 :] = np.exp(1j * np.pi * (n_neg[::-1] ** 2) * df * dt)
        H = np.fft.fft(h)

        self._u = backend.asarray(u)
        self._v = backend.asarray(v)
        self._H = backend.asarray(H)

    def _to_uniform(self, g):
        """Scatter ``(..., n_freq_in)`` onto ``(..., n_freq_uniform)`` if notched."""
        if self._is_contiguous:
            return g
        out = self.xp.zeros(g.shape[:-1] + (self.n_freq_uniform,), dtype=g.dtype)
        out[..., self._k_idx] = g
        return out

    def inner_product_timeseries(self, g):
        """Evaluate ``Re[sum_k g_k * exp(-2j * pi * f_k * dt_m)]`` on ``dt_grid``.

        Parameters
        ----------
        g : array, shape ``(..., n_freq_in)`` (complex, on active backend)
            Frequency-domain cross-term integrand (e.g.
            ``4 * df * sum_ifo conj(d) * h(t_ref) / S_n``).

        Returns
        -------
        array, shape ``(..., n_time)`` (real, on active backend)
            Real matched-filter inner product evaluated at every midpoint
            ``t_grid[m]`` in ``[t_min, t_max]``.
        """
        x = self._to_uniform(g)
        xa = x * self._u
        X = self.xp.fft.fft(xa, n=self._fft_len, axis=-1)
        conv = self.xp.fft.ifft(X * self._H, axis=-1)[..., : self.n_time]
        return (conv * self._v).real

    def log_marginal_factor(self, g):
        """Return ``ln int_{t_min}^{t_max} p(t) exp(Re<d|h(t)>) dt``.

        Parameters
        ----------
        g : array, shape ``(..., n_freq_in)`` (complex, on active backend)

        Returns
        -------
        array, shape ``(...)`` (real, on active backend)
            Log time-marginalized cross-term factor to add to the
            time-independent part of ``log L``.
        """
        ts = self.inner_product_timeseries(g) + self._log_w
        m = self.xp.max(ts, axis=-1, keepdims=True)
        out = m + self.xp.log(self.xp.sum(self.xp.exp(ts - m), axis=-1, keepdims=True))
        return self.xp.squeeze(out, axis=-1)

    def sample_times(self, g, n_draws: int = 1, jitter: bool = True, rng=None):
        """Draw exact conditional ``geocent_time`` samples from ``p(t | theta, d)``.

        Parameters
        ----------
        g : array, shape ``(N, n_freq_in)`` (complex, on active backend)
            Frequency-domain cross-term integrand for each posterior sample.
        n_draws : int, default 1
            Number of conditional ``t_c`` draws per row of ``g``.
        jitter : bool, default True
            Add uniform sub-cell jitter ``U(-dt/2, +dt/2)`` so reconstructed
            times are continuous and strictly within ``[t_min, t_max]``.
        rng : numpy.random.Generator or int, optional
            Random generator or seed for reproducibility.

        Returns
        -------
        numpy.ndarray
            Reconstructed GPS ``geocent_time`` samples of shape ``(N,)`` if
            ``n_draws == 1`` else ``(N, n_draws)``.
        """
        n_draws = int(n_draws)
        if n_draws < 1:
            raise ValueError(f"n_draws must be >= 1; got {n_draws}.")
        gen = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)

        log_p = self.inner_product_timeseries(g) + self._log_w
        log_p = self._backend.to_numpy(log_p)
        log_p = np.atleast_2d(log_p)
        log_p = log_p - np.max(log_p, axis=-1, keepdims=True)
        weights = np.exp(log_p)
        cdf = np.cumsum(weights, axis=-1)
        cdf /= cdf[:, -1:]

        n_rows = cdf.shape[0]
        u = gen.random((n_rows, n_draws))
        idx = np.empty((n_rows, n_draws), dtype=np.int64)
        for i in range(n_rows):
            idx[i] = np.clip(np.searchsorted(cdf[i], u[i], side="right"), 0, self.n_time - 1)

        t_out = self.t_grid[idx]
        if jitter:
            t_out = t_out + gen.uniform(-0.5 * self.dt, 0.5 * self.dt, size=t_out.shape)
            t_out = np.clip(t_out, self.t_min, self.t_max)

        return t_out[:, 0] if n_draws == 1 else t_out


__all__ = ["ZoomFFTTimeMarginalizer"]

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
        self._f_dev = backend.asarray(f)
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
        self._dt_grid_dev = backend.asarray(dt_grid)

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

    def _eval_hyperbolic_subset(
        self, a_k, b_k, alpha_f, delta2_f, const, dt_subset, per_detector: bool = False
    ):
        """Evaluate exact hyperbolic log-likelihood at ``dt_subset`` of shape ``(C, K)``.

        Parameters
        ----------
        a_k, b_k, alpha_f, delta2_f : arrays on active backend
            Shape ``(C, n_freq)`` when ``per_detector=False`` or
            ``(C, n_ifo, n_freq)`` when ``per_detector=True``.
        const : array, shape ``(C,)``
            Time-independent hyperbolic normalization constant per walker.
        dt_subset : array, shape ``(C, K)``
            Relative time offsets ``t - time_reference`` to evaluate.

        Returns
        -------
        array, shape ``(C, K)`` (real, on active backend)
        """
        xp = self.xp
        # Phase rotation exp(-2j * pi * f * dt) of shape (C, n_freq, K)
        phase = xp.exp((-2j * np.pi) * self._f_dev[None, :, None] * dt_subset[:, None, :])
        delta_f = xp.sqrt(xp.maximum(delta2_f, 0.0))
        if per_detector:
            # Broadcast over detector axis: (C, n_ifo, n_freq, K)
            yy = xp.maximum(
                a_k[:, :, :, None] - 2.0 * (b_k[:, :, :, None] * phase[:, None, :, :]).real,
                0.0,
            )
            denom = xp.maximum(
                xp.sqrt(delta2_f[:, :, :, None] + yy) + delta_f[:, :, :, None], 1e-300
            )
            term = alpha_f[:, :, :, None] * (yy / denom)
            return const[:, None] - xp.sum(term, axis=(1, 2))
        yy = xp.maximum(a_k[:, :, None] - 2.0 * (b_k[:, :, None] * phase).real, 0.0)
        denom = xp.maximum(xp.sqrt(delta2_f[:, :, None] + yy) + delta_f[:, :, None], 1e-300)
        term = alpha_f[:, :, None] * (yy / denom)
        return const[:, None] - xp.sum(term, axis=1)

    def _hyperbolic_stage1_surrogate(
        self, a_k, b_k, alpha_f, delta2_f, const, per_detector: bool = False
    ):
        """Stage-1 IRLS-weighted ZoomFFT surrogate ``ll_s1`` of shape ``(N, n_time)``.

        Uses the exact first-order IRLS/Huber cross weight ``alpha * b / sqrt(delta^2 + a)``
        (automatically downweighting loud glitch bins) together with the 4th-order
        mean-squared ``A_0(rho)`` baseline so the off-peak tail is unbiased even at SNR = 0.
        """
        xp = self.xp
        R_k = xp.maximum(delta2_f + a_k, 1e-300)
        sqrt_R = xp.sqrt(R_k)
        delta_f = xp.sqrt(xp.maximum(delta2_f, 0.0))
        rho = xp.clip(2.0 * xp.abs(b_k) / R_k, 0.0, 1.0)
        rho2 = rho * rho
        a0_minus_1 = -rho2 / 16.0 - (15.0 / 1024.0) * (rho2 * rho2)
        # Exact cancellation-free equivalent of alpha * (sqrt_R * a0 - delta)
        baseline_term = alpha_f * (
            a_k / xp.maximum(sqrt_R + delta_f, 1e-300) + sqrt_R * a0_minus_1
        )

        if per_detector:
            base = const - xp.sum(baseline_term, axis=(1, 2))
            g1 = xp.sum((alpha_f / sqrt_R) * b_k, axis=1)
        else:
            base = const - xp.sum(baseline_term, axis=1)
            g1 = (alpha_f / sqrt_R) * b_k

        return base[:, None] + self.inner_product_timeseries(g1)

    def hyperbolic_log_marginal(
        self,
        a_k,
        b_k,
        alpha_f,
        delta2_f,
        const,
        per_detector: bool = False,
        method: str = "hybrid",
        k_peak: int = 256,
        k_bg: int = 64,
        time_chunk: int = 256,
        walker_chunk: int = 8,
    ):
        """Time-marginalized hyperbolic log-likelihood over ``[t_min, t_max]``.

        Parameters
        ----------
        a_k, b_k, alpha_f, delta2_f : arrays on active backend
            Shape ``(N, n_freq)`` (shared shape) or ``(N, n_ifo, n_freq)``
            (``per_detector=True``).
        const : array, shape ``(N,)``
            Time-independent hyperbolic normalization term per walker.
        per_detector : bool, default False
            Set True when shape parameters are per detector.
        method : {'hybrid', 'exact'}, default 'hybrid'
            ``'hybrid'`` runs the deterministic two-stage IRLS-ZoomFFT active-set
            + CDF-stratified control-variate estimator (~20-300x faster than
            brute force, machine-precision on-signal and <3e-4 nat on pure noise).
            ``'exact'`` evaluates the exact hyperbolic kernel on all ``n_time``
            grid nodes in chunks of ``time_chunk`` (useful on CUDA GPUs or as a
            reference cross-check).
        k_peak : int, default 256
            Number of top Stage-1 time nodes evaluated exactly in ``'hybrid'`` mode.
        k_bg : int, default 64
            Number of deterministic CDF-stratified background probe nodes in
            ``'hybrid'`` mode.
        time_chunk : int, default 256
            Time-node chunk size for ``method='exact'``.
        walker_chunk : int, default 8
            Walker batch chunk size to cap temporary ``(C, n_freq, K)`` memory.

        Returns
        -------
        array, shape ``(N,)`` (real, on active backend)
        """
        if method not in ("hybrid", "exact"):
            raise ValueError(
                f"Unsupported hyperbolic time method {method!r}; use 'hybrid' or 'exact'."
            )
        xp = self.xp
        n_walkers = int(const.shape[0])
        M = self.n_time
        w_chunk = max(1, int(walker_chunk))

        if method == "exact" or int(k_peak) >= M:
            out = xp.full(n_walkers, -np.inf, dtype=float)
            t_chunk = max(1, int(time_chunk))
            for w0 in range(0, n_walkers, w_chunk):
                w1 = min(w0 + w_chunk, n_walkers)
                cw = w1 - w0
                running = None
                for t0 in range(0, M, t_chunk):
                    t1 = min(t0 + t_chunk, M)
                    dt_sub = xp.broadcast_to(self._dt_grid_dev[None, t0:t1], (cw, t1 - t0))
                    ll_blk = (
                        self._eval_hyperbolic_subset(
                            a_k[w0:w1], b_k[w0:w1], alpha_f[w0:w1], delta2_f[w0:w1],
                            const[w0:w1], dt_sub, per_detector=per_detector,
                        )
                        + self._log_w[None, t0:t1]
                    )
                    m_blk = xp.max(ll_blk, axis=1, keepdims=True)
                    blk = xp.squeeze(
                        m_blk + xp.log(xp.sum(xp.exp(ll_blk - m_blk), axis=1, keepdims=True)),
                        axis=1,
                    )
                    running = blk if running is None else xp.logaddexp(running, blk)
                out[w0:w1] = running
            return out

        # Two-stage hybrid: Stage 1 IRLS-ZoomFFT across all walkers
        ll_s1 = self._hyperbolic_stage1_surrogate(
            a_k, b_k, alpha_f, delta2_f, const, per_detector=per_detector
        )  # (N, M)
        ll_s1_host = self._backend.to_numpy(ll_s1)
        log_w_host = self._log_w_host

        kp = min(max(1, int(k_peak)), M)
        kb = min(max(0, int(k_bg)), M - kp)
        k_eval = kp + kb
        u_strat = (np.arange(kb, dtype=float) + 0.5) / kb if kb > 0 else None

        out_host = np.full(n_walkers, np.nan, dtype=float)
        eval_idx_all = np.zeros((n_walkers, k_eval), dtype=np.int64)
        bg_logsum_s1 = np.full(n_walkers, -np.inf, dtype=float)
        bg_s1_probe = np.zeros((n_walkers, kb), dtype=float)
        valid_mask = np.zeros(n_walkers, dtype=bool)

        for i in range(n_walkers):
            row_s1 = ll_s1_host[i]
            if not np.all(np.isfinite(row_s1)):
                continue
            valid_mask[i] = True
            weighted = row_s1 + log_w_host
            order = np.argsort(weighted)
            act = order[-kp:]
            eval_idx_all[i, :kp] = act
            if kb > 0:
                bg = order[:-kp]
                w_bg = weighted[bg]
                m_bg = float(np.max(w_bg))
                exp_bg = np.exp(w_bg - m_bg)
                sum_exp = float(np.sum(exp_bg))
                bg_logsum_s1[i] = m_bg + np.log(sum_exp)
                cdf_bg = np.cumsum(exp_bg) / sum_exp
                probe_pos = np.clip(np.searchsorted(cdf_bg, u_strat), 0, bg.size - 1)
                probe = bg[probe_pos]
                eval_idx_all[i, kp:] = probe
                bg_s1_probe[i] = row_s1[probe]

        valid_idx = np.flatnonzero(valid_mask)
        if valid_idx.size == 0:
            return self._backend.asarray(out_host)

        for s in range(0, valid_idx.size, w_chunk):
            sel = valid_idx[s : s + w_chunk]
            sel_dev = self._backend.asarray(sel)
            eidx = eval_idx_all[sel]
            dt_sub = self._backend.asarray(self.dt_grid[eidx])
            ll_ev_dev = self._eval_hyperbolic_subset(
                a_k[sel_dev], b_k[sel_dev], alpha_f[sel_dev], delta2_f[sel_dev],
                const[sel_dev], dt_sub, per_detector=per_detector,
            )
            ll_ev = self._backend.to_numpy(ll_ev_dev)  # (C, kp + kb)

            # Active exact sum (with prior weights)
            act_w = ll_ev[:, :kp] + log_w_host[eidx[:, :kp]]
            m_a = np.max(act_w, axis=1, keepdims=True)
            log_sum_a = np.squeeze(
                m_a + np.log(np.sum(np.exp(act_w - m_a), axis=1, keepdims=True)), axis=1
            )

            if kb > 0:
                diff = ll_ev[:, kp:] - bg_s1_probe[sel]
                m_d = np.max(diff, axis=1, keepdims=True)
                lse_d = np.squeeze(
                    m_d + np.log(np.sum(np.exp(diff - m_d), axis=1, keepdims=True)), axis=1
                )
                log_corr = lse_d - np.log(kb)
                log_sum_b = bg_logsum_s1[sel] + log_corr
                out_host[sel] = np.logaddexp(log_sum_a, log_sum_b)
            else:
                out_host[sel] = log_sum_a

        return self._backend.asarray(out_host)

    def sample_hyperbolic_times(
        self,
        a_k,
        b_k,
        alpha_f,
        delta2_f,
        const,
        per_detector: bool = False,
        method: str = "hybrid",
        k_peak: int = 256,
        k_bg: int = 64,
        time_chunk: int = 256,
        n_draws: int = 1,
        jitter: bool = True,
        rng=None,
    ):
        """Draw conditional ``geocent_time`` samples under the hyperbolic likelihood."""
        n_draws = int(n_draws)
        if n_draws < 1:
            raise ValueError(f"n_draws must be >= 1; got {n_draws}.")
        gen = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)

        n_rows = int(const.shape[0])
        M = self.n_time
        log_w_host = self._log_w_host

        if method == "exact" or int(k_peak) >= M:
            log_p = np.empty((n_rows, M), dtype=float)
            t_chunk = max(1, int(time_chunk))
            for t0 in range(0, M, t_chunk):
                t1 = min(t0 + t_chunk, M)
                dt_sub = self.xp.broadcast_to(self._dt_grid_dev[None, t0:t1], (n_rows, t1 - t0))
                blk = self._eval_hyperbolic_subset(
                    a_k, b_k, alpha_f, delta2_f, const, dt_sub, per_detector=per_detector
                )
                log_p[:, t0:t1] = self._backend.to_numpy(blk) + log_w_host[None, t0:t1]
        else:
            ll_s1 = self._backend.to_numpy(
                self._hyperbolic_stage1_surrogate(
                    a_k, b_k, alpha_f, delta2_f, const, per_detector=per_detector
                )
            )
            kp = min(max(1, int(k_peak)), M)
            kb = min(max(0, int(k_bg)), M - kp)
            u_strat = (np.arange(kb, dtype=float) + 0.5) / kb if kb > 0 else None
            log_p = np.empty((n_rows, M), dtype=float)

            for i in range(n_rows):
                row_s1 = ll_s1[i]
                weighted = row_s1 + log_w_host
                order = np.argsort(weighted)
                act = order[-kp:]
                if kb > 0:
                    bg = order[:-kp]
                    w_bg = weighted[bg]
                    m_bg = float(np.max(w_bg))
                    exp_bg = np.exp(w_bg - m_bg)
                    cdf_bg = np.cumsum(exp_bg) / float(np.sum(exp_bg))
                    probe = bg[np.clip(np.searchsorted(cdf_bg, u_strat), 0, bg.size - 1)]
                    eidx = np.concatenate([act, probe])
                else:
                    probe = np.empty(0, dtype=int)
                    eidx = act

                i_dev = self._backend.asarray(np.array([i], dtype=np.int64))
                dt_sub = self._backend.asarray(self.dt_grid[eidx][None, :])
                ll_ev = self._backend.to_numpy(
                    self._eval_hyperbolic_subset(
                        a_k[i_dev], b_k[i_dev], alpha_f[i_dev], delta2_f[i_dev],
                        const[i_dev], dt_sub, per_detector=per_detector,
                    )
                )[0]
                row_lp = weighted.copy()
                if kb > 0:
                    diff = ll_ev[kp:] - row_s1[probe]
                    m_d = float(np.max(diff))
                    log_corr = m_d + np.log(float(np.mean(np.exp(diff - m_d))))
                    row_lp = row_lp + log_corr
                row_lp[act] = ll_ev[:kp] + log_w_host[act]
                log_p[i] = row_lp

        log_p = log_p - np.max(log_p, axis=-1, keepdims=True)
        weights = np.exp(log_p)
        cdf = np.cumsum(weights, axis=-1)
        cdf /= cdf[:, -1:]

        u = gen.random((n_rows, n_draws))
        idx = np.empty((n_rows, n_draws), dtype=np.int64)
        for i in range(n_rows):
            idx[i] = np.clip(np.searchsorted(cdf[i], u[i], side="right"), 0, M - 1)

        t_out = self.t_grid[idx]
        if jitter:
            t_out = t_out + gen.uniform(-0.5 * self.dt, 0.5 * self.dt, size=t_out.shape)
            t_out = np.clip(t_out, self.t_min, self.t_max)

        return t_out[:, 0] if n_draws == 1 else t_out


__all__ = ["ZoomFFTTimeMarginalizer"]
